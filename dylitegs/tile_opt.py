"""Action-conditioned local optimization of one canonical tile (Sec. 3.3).

Reuse    : keep parameters, no backprop, no Adam allocation.
Geometry : 4 Adam steps on centers, normal rotations, log scales (color/opacity fixed).
Full     : 4 joint steps on all parameters + qualified insertion/deletion.
Loss     : 0.8 L1 + 0.2 (1-SSIM) + Huber((D-D_obs)/0.10) + 0.01 normal + 0.005 scale (+0.001 opacity, Full).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import LocalOptConfig
from .gaussians import ObjectGaussians, quat_to_rot, render_surfels
from .state import Action


@dataclass
class TileTarget:
    """Fixed valid pixel set (u,v), observed linear RGB / depth / normals for one tile."""
    pix: torch.Tensor                   # (P,2) float (u,v)
    rgb: torch.Tensor                   # (P,3)
    depth: torch.Tensor                 # (P,)
    normal: torch.Tensor | None = None  # (P,3) camera frame
    patch_hw: tuple | None = None       # (h,w) if pix is a dense rectangle (enables windowed SSIM)

    def to(self, device: str | torch.device) -> "TileTarget":
        return TileTarget(
            pix=self.pix.to(device),
            rgb=self.rgb.to(device),
            depth=self.depth.to(device),
            normal=None if self.normal is None else self.normal.to(device),
            patch_hw=self.patch_hw,
        )


def ssim_vec(x: torch.Tensor, y: torch.Tensor, hw: tuple | None) -> torch.Tensor:
    """SSIM on a dense patch (11x11 Gaussian window) or global SSIM for sparse pixel sets."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    if hw is not None and hw[0] >= 11 and hw[1] >= 11:
        h, w = hw
        X = x.T.reshape(1, 3, h, w)
        Y = y.T.reshape(1, 3, h, w)
        g = torch.exp(-((torch.arange(11, dtype=x.dtype, device=x.device) - 5) ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        win = (g[:, None] @ g[None]).expand(3, 1, 11, 11)
        f = lambda t: F.conv2d(t, win, groups=3)
        mx, my = f(X), f(Y)
        sxx, syy, sxy = f(X * X) - mx ** 2, f(Y * Y) - my ** 2, f(X * Y) - mx * my
        return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean()
    mx, my = x.mean(0), y.mean(0)
    sx, sy = x.var(0, unbiased=False), y.var(0, unbiased=False)
    sxy = ((x - mx) * (y - my)).mean(0)
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sx + sy + C2))).mean()


def recon_loss(rgb: torch.Tensor, depth: torch.Tensor, tgt: TileTarget, scale_m: float = 0.10) -> torch.Tensor:
    """Eq. 12 (shared by teacher evaluation and the update branches)."""
    valid = tgt.depth > 0
    l1 = (rgb - tgt.rgb).abs().mean()
    ss = ssim_vec(rgb, tgt.rgb, tgt.patch_hw)
    dz = ((depth - tgt.depth) / scale_m)[valid]
    dl = F.huber_loss(dz, torch.zeros_like(dz), delta=1.0) if dz.numel() else rgb.sum() * 0
    return 0.8 * l1 + 0.2 * (1 - ss) + dl


class TileOptimizer:
    def __init__(self, cfg: LocalOptConfig):
        self.cfg = cfg

    def _render(self, p: dict, T_oc: torch.Tensor, K: torch.Tensor, tgt: TileTarget, ctx: dict | None):
        """Render tile Gaussians (object frame) into the camera (T_oc: object->camera)."""
        R, t = T_oc[:3, :3], T_oc[:3, 3]
        m = p["means"] @ R.T + t
        Rq = R @ quat_to_rot(p["quats"])
        q = _rot_to_quat(Rq)
        means, quats, ls, rgb, op = m, q, p["log_scales"], p["rgb"], p["opacity_logit"]
        if ctx is not None and ctx["means"].shape[0]:   # frozen neighbouring Gaussians for occlusion
            means = torch.cat([means, ctx["means"]])
            quats = torch.cat([quats, ctx["quats"]])
            ls = torch.cat([ls, ctx["log_scales"]])
            rgb = torch.cat([rgb, ctx["rgb"]])
            op = torch.cat([op, ctx["opacity_logit"]])
        return render_surfels(means, quats, ls, rgb, op, K, tgt.pix)

    def prepare_context(self, g: ObjectGaussians, ctx_idx: np.ndarray | torch.Tensor, T_oc: torch.Tensor) -> dict | None:
        """Transform frozen neighboring-tile Gaussians into camera frame once before optimization."""
        if len(ctx_idx) == 0:
            return None
        dev = g.means.device
        idx = torch.as_tensor(ctx_idx, dtype=torch.long, device=dev)
        T_oc = T_oc.to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            R, t = T_oc[:3, :3], T_oc[:3, 3]
            m = g.means[idx] @ R.T + t
            q = _rot_to_quat(R @ quat_to_rot(g.quats[idx]))
            return {
                "means": m,
                "quats": q,
                "log_scales": g.log_scales[idx],
                "rgb": g.rgb[idx],
                "opacity_logit": g.opacity_logit[idx],
            }

    def evaluate(self, g: ObjectGaussians, idx, T_oc, K, tgt: TileTarget, ctx=None) -> float:
        dev = g.means.device
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
        T_oc = T_oc.to(device=dev, dtype=torch.float32)
        K = K.to(device=dev, dtype=torch.float32)
        tgt_d = tgt.to(dev)
        with torch.no_grad():
            p = {k: v[idx_t] for k, v in g.tensors().items()}
            col, dep, _, _ = self._render(p, T_oc, K, tgt_d, ctx)
            return float(recon_loss(col, dep, tgt_d, self.cfg.depth_huber_scale_m))

    def execute(self, action: int, g: ObjectGaussians, idx: torch.Tensor, T_oc: torch.Tensor,
                K: torch.Tensor, tgt: TileTarget, ctx: dict | None = None,
                insert_pts: dict | None = None, defer_topology: bool = False) -> dict:
        """Run one branch in place on ``g`` restricted to ``idx``.

        When ``defer_topology=True``, returns ``new_gaussians`` and ``delete_indices`` without
        resizing ``g`` so multiple tiles on the same object can be updated without shifting indices.
        """
        c = self.cfg
        if action == Action.REUSE or len(idx) == 0:
            return {"steps": 0, "inserted": 0, "deleted": 0, "new_gaussians": None, "delete_indices": None}
        dev = g.means.device
        idx = torch.as_tensor(idx, dtype=torch.long, device=dev)
        T_oc = T_oc.to(device=dev, dtype=torch.float32)
        K = K.to(device=dev, dtype=torch.float32)
        tgt_d = tgt.to(dev)

        full = action == Action.FULL
        src = g.tensors()
        p = {k: src[k][idx].detach().clone().requires_grad_(full or k in ("means", "quats", "log_scales"))
             for k in src}
        groups = [
            {"params": [p["means"]], "lr": c.lr_center},
            {"params": [p["quats"]], "lr": c.lr_rotation},
            {"params": [p["log_scales"]], "lr": c.lr_log_scale},
        ]
        if full:
            groups += [
                {"params": [p["rgb"]], "lr": c.lr_rgb},
                {"params": [p["opacity_logit"]], "lr": c.lr_opacity},
            ]
        opt = torch.optim.Adam(groups, betas=c.betas, eps=c.eps)
        lo, hi = float(np.log(c.scale_min_m)), float(np.log(c.scale_max_m))
        for _ in range(c.steps):
            opt.zero_grad(set_to_none=True)
            col, dep, nrm, acc = self._render(p, T_oc, K, tgt_d, ctx)
            loss = recon_loss(col, dep, tgt_d, c.depth_huber_scale_m)
            if tgt_d.normal is not None:
                valid_n = (acc > 0.5) & (tgt_d.normal.norm(dim=-1) > 0.5)
                if bool(valid_n.any()):
                    loss = loss + c.w_normal * (1.0 - (nrm[valid_n] * tgt_d.normal[valid_n]).sum(-1).abs()).mean()
            loss = loss + c.w_scale * torch.exp(p["log_scales"]).mean()
            if full:
                op = torch.sigmoid(p["opacity_logit"])
                loss = loss + c.w_opacity * (op * (1 - op)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q for gr in groups for q in gr["params"]], c.grad_clip)
            opt.step()
            with torch.no_grad():
                p["quats"].copy_(F.normalize(p["quats"], dim=-1))
                p["rgb"].clamp_(0.0, 1.0)
                p["log_scales"].clamp_(lo, hi)
        g.assign(idx, **{k: v for k, v in p.items()})

        if not full:
            return {"steps": c.steps, "inserted": 0, "deleted": 0, "new_gaussians": None, "delete_indices": None}

        new_g = self._build_inserted(insert_pts, dev)
        del_local = self._find_deleted(g, idx)
        if defer_topology:
            return {
                "steps": c.steps,
                "inserted": 0 if new_g is None else len(new_g),
                "deleted": int(del_local.numel()),
                "new_gaussians": new_g,
                "delete_indices": del_local,
            }
        ins = 0
        if new_g is not None and len(new_g) > 0:
            g.append(new_g)
            ins = len(new_g)
        dele = 0
        if del_local.numel() > 0:
            keep = torch.ones(len(g), dtype=torch.bool, device=dev)
            keep[del_local] = False
            g.remove(keep)
            dele = int(del_local.numel())
        return {"steps": c.steps, "inserted": ins, "deleted": dele, "new_gaussians": None, "delete_indices": None}

    def _build_inserted(self, cand: dict | None, device) -> ObjectGaussians | None:
        if not cand or len(cand["pts"]) == 0:
            return None
        c = self.cfg
        m = (
            (np.asarray(cand["conf"]) >= c.insert_conf)
            & (np.asarray(cand["sep"]) > c.insert_sep_m)
            & (np.asarray(cand["support"]) >= c.insert_support_frames)
        )
        if not np.any(m):
            return None
        return ObjectGaussians.from_points(
            np.asarray(cand["pts"])[m],
            np.asarray(cand["normals"])[m],
            np.asarray(cand["rgb"])[m],
            device=device,
        )

    def _find_deleted(self, g: ObjectGaussians, idx: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        with torch.no_grad():
            op = torch.sigmoid(g.opacity_logit[idx])
            bad = (op < c.delete_opacity) | (g.unmatched[idx] >= c.delete_unmatched)
            return idx[bad]


def _rot_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Batched rotation matrix -> unit quaternion (w,x,y,z), differentiable."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    w = torch.sqrt((1 + tr).clamp_min(1e-8)) / 2
    x = torch.sqrt((1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2]).clamp_min(1e-8)) / 2
    y = torch.sqrt((1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2]).clamp_min(1e-8)) / 2
    z = torch.sqrt((1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2]).clamp_min(1e-8)) / 2
    x = torch.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    y = torch.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    z = torch.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    return F.normalize(torch.stack([w, x, y, z], -1), dim=-1)
