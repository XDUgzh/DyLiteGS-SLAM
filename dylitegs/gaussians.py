"""2D Gaussian (surfel) containers, canonical 8 cm tiles, and a differentiable renderer.

Each oriented disk stores center, normal (via rotation quaternion), tangent-plane log scales,
linear RGB color and opacity logit (2DGS parameterization).

``render_surfels`` is a differentiable front-to-back alpha compositor over a pixel crop with
3-sigma screen-space bounding-box frustum culling. For full-frame rendering at 640x480 the
CUDA ``diff_surfel_rasterization`` wrapper in ``cuda_rasterizer.py`` is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def normal_to_quat(n: np.ndarray) -> np.ndarray:
    """Quaternion rotating +z onto n (rows). Zero/invalid normals default to [0, 0, -1]."""
    n = np.asarray(n, dtype=np.float64).copy()
    if n.ndim == 1:
        n = n[None, :]
    nrm = np.linalg.norm(n, axis=1, keepdims=True)
    invalid = (nrm[:, 0] < 1e-6) | ~np.isfinite(nrm[:, 0])
    if np.any(invalid):
        n[invalid] = np.array([0.0, 0.0, -1.0])
        nrm[invalid] = 1.0
    n = n / nrm
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(np.broadcast_to(z, n.shape), n)
    w = 1.0 + n @ z
    q = np.concatenate([w[:, None], v], 1)
    bad = w < 1e-6
    q[bad] = np.array([0.0, 1.0, 0.0, 0.0])
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


@dataclass
class ObjectGaussians:
    """Canonical object map G_o (object frame). Tensors are leaf parameters."""
    means: torch.Tensor          # (N,3)
    quats: torch.Tensor          # (N,4)
    log_scales: torch.Tensor     # (N,2)
    rgb: torch.Tensor            # (N,3) linear [0,1]
    opacity_logit: torch.Tensor  # (N,)
    unmatched: torch.Tensor      # (N,) int counters for deletion

    @classmethod
    def from_points(cls, pts: np.ndarray, normals: np.ndarray, colors: np.ndarray,
                    spacing: float = 0.01, opacity: float = 0.8, device: str | torch.device = "cpu"):
        n = len(pts)
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        return cls(
            means=f(pts),
            quats=f(normal_to_quat(normals)),
            log_scales=torch.full((n, 2), float(np.log(spacing)), dtype=torch.float32, device=device),
            rgb=f(np.clip(colors, 0.0, 1.0)),
            opacity_logit=torch.full((n,), float(np.log(opacity / (1.0 - opacity))), dtype=torch.float32, device=device),
            unmatched=torch.zeros(n, dtype=torch.int32, device=device),
        )

    def to(self, device: str | torch.device) -> "ObjectGaussians":
        return ObjectGaussians(**{k: v.to(device) for k, v in self.__dict__.items()})

    def __len__(self):
        return int(self.means.shape[0])

    @property
    def normals(self) -> torch.Tensor:
        return quat_to_rot(self.quats)[..., :, 2]

    def tensors(self):
        return dict(means=self.means, quats=self.quats, log_scales=self.log_scales,
                    rgb=self.rgb, opacity_logit=self.opacity_logit)

    def select(self, idx):
        return ObjectGaussians(**{k: v[idx] for k, v in self.__dict__.items()})

    def assign(self, idx: torch.Tensor, **vals):
        for k, v in vals.items():
            dst = getattr(self, k)
            dst[idx.to(dst.device)] = v.detach().to(device=dst.device, dtype=dst.dtype)

    def append(self, other: "ObjectGaussians"):
        dev = self.means.device
        for k in self.__dict__:
            setattr(self, k, torch.cat([getattr(self, k), getattr(other, k).to(dev)], 0))

    def remove(self, keep: torch.Tensor):
        keep = keep.to(self.means.device)
        for k in list(self.__dict__):
            setattr(self, k, getattr(self, k)[keep])

    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.__dict__.values())

    def clone(self):
        return ObjectGaussians(**{k: v.detach().clone() for k, v in self.__dict__.items()})


def tile_keys(means: torch.Tensor | np.ndarray, size: float = 0.08) -> np.ndarray:
    """Canonical 8 cm cubic tile indices. Tile identity is preserved under rigid motion."""
    m = means.detach().cpu().numpy() if torch.is_tensor(means) else means
    return np.floor(m / size).astype(np.int64)


def group_tiles(means, size: float = 0.08) -> dict[tuple, np.ndarray]:
    if len(means) == 0:
        return {}
    keys = tile_keys(means, size)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    splits = np.split(order, np.cumsum(np.bincount(inv, minlength=len(uniq)))[:-1])
    return {tuple(int(x) for x in k): s for k, s in zip(uniq, splits)}


def render_surfels(means_c: torch.Tensor, quats_c: torch.Tensor, log_scales: torch.Tensor,
                   rgb: torch.Tensor, opacity_logit: torch.Tensor, K: torch.Tensor,
                   pix: torch.Tensor, bg: torch.Tensor | None = None):
    """Differentiable front-to-back compositing of camera-frame surfels on pixels ``pix`` (P,2 as u,v).

    Applies conservative 3.5-sigma screen-space bounding-box culling before ray-plane
    intersection so large object maps render quickly without allocating huge (P,N,3) tensors.
    Returns rgb (P,3), depth (P,), normal (P,3), alpha (P,).
    """
    P = pix.shape[0]
    dev = pix.device
    if means_c.shape[0] == 0 or P == 0:
        z = torch.zeros(P, device=dev)
        col0 = bg.expand(P, 3) if bg is not None else torch.zeros(P, 3, device=dev)
        return col0, z, torch.zeros(P, 3, device=dev), z

    # Conservative screen-space bbox culling (non-differentiable index filter, exact inside 3.5 sigma)
    with torch.no_grad():
        zc = means_c[:, 2]
        front = zc > 0.04
        if bool(front.any()):
            s_max = torch.exp(log_scales).max(dim=-1).values
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            z_safe = zc.clamp_min(0.04)
            uc = fx * means_c[:, 0] / z_safe + cx
            vc = fy * means_c[:, 1] / z_safe + cy
            rx = 3.5 * fx * s_max / z_safe + 2.0
            ry = 3.5 * fy * s_max / z_safe + 2.0
            u_min, v_min = pix[:, 0].min(), pix[:, 1].min()
            u_max, v_max = pix[:, 0].max(), pix[:, 1].max()
            vis = front & (uc + rx >= u_min) & (uc - rx <= u_max) & (vc + ry >= v_min) & (vc - ry <= v_max)
        else:
            vis = front

    if not bool(vis.any()):
        # Keep zero-multiplied grad connection so backward() never fails if loss uses output
        zero = (means_c.sum() + quats_c.sum() + log_scales.sum() + rgb.sum() + opacity_logit.sum()) * 0.0
        z = torch.zeros(P, device=dev) + zero
        col0 = (bg.expand(P, 3) if bg is not None else torch.zeros(P, 3, device=dev)) + zero
        return col0, z, torch.zeros(P, 3, device=dev) + zero, z

    means_c = means_c[vis]
    quats_c = quats_c[vis]
    log_scales = log_scales[vis]
    rgb = rgb[vis]
    opacity_logit = opacity_logit[vis]

    R = quat_to_rot(quats_c)                     # (M,3,3) columns: tu, tv, n
    tu, tv, n = R[..., 0], R[..., 1], R[..., 2]
    s = torch.exp(log_scales).clamp_min(1e-5)
    rays = torch.stack([(pix[:, 0] - K[0, 2]) / K[0, 0], (pix[:, 1] - K[1, 2]) / K[1, 1],
                        torch.ones(P, device=dev)], -1)                   # (P,3)
    denom = rays @ n.T                                                    # (P,M)
    num = (means_c * n).sum(-1)                                           # (M,)
    safe_denom = torch.where(denom.abs() < 1e-6, torch.where(denom >= 0, torch.full_like(denom, 1e-6), torch.full_like(denom, -1e-6)), denom)
    t = num[None] / safe_denom
    # Chunk over pixels if P*M is large to cap peak VRAM
    M = means_c.shape[0]
    chunk = max(1, min(P, 2_000_000 // max(M, 1)))
    order = torch.argsort(means_c[:, 2])
    rgb_ord = rgb[order]
    n_ord = n[order]
    op_sig = torch.sigmoid(opacity_logit)

    cols, deps, nrms, accs = [], [], [], []
    for p0 in range(0, P, chunk):
        p1 = min(P, p0 + chunk)
        tc = t[p0:p1]
        rc = rays[p0:p1]
        hit = rc[:, None, :] * tc[..., None]
        d = hit - means_c[None]
        us = (d * tu[None]).sum(-1) / s[None, :, 0]
        vs = (d * tv[None]).sum(-1) / s[None, :, 1]
        g = torch.exp(-0.5 * (us ** 2 + vs ** 2).clamp(max=40.0))
        alpha = (op_sig[None] * g).clamp(max=0.99) * (tc > 0.05).float()
        alpha, tc = alpha[:, order], tc[:, order]
        T = torch.cumprod(torch.cat([torch.ones(p1 - p0, 1, device=dev), 1.0 - alpha[:, :-1]], 1), 1)
        w = alpha * T
        acc = w.sum(1)
        col = w @ rgb_ord
        if bg is not None:
            col = col + (1.0 - acc)[:, None] * (bg[p0:p1] if bg.ndim == 2 and bg.shape[0] == P else bg)
        dep = (w * tc).sum(1) / acc.clamp_min(1e-6)
        nrm = F.normalize(w @ n_ord, dim=-1)
        cols.append(col); deps.append(dep); nrms.append(nrm); accs.append(acc)

    return torch.cat(cols, 0), torch.cat(deps, 0), torch.cat(nrms, 0), torch.cat(accs, 0)
