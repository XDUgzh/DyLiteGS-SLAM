"""CUDA 2D Gaussian Splatting (surfel) rasterizer wrapper with PyTorch fallback.

Wraps ``diff_surfel_rasterization`` (PRBonn/2DGS-SLAM) when available on CUDA,
and provides a vectorized PyTorch multi-pixel splatting fallback for CPU tests
or environments without the compiled CUDA extension.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .gaussians import quat_to_rot

C0 = 0.28209479177387814


def _try_load_cuda_ext():
    try:
        from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        return GaussianRasterizationSettings, GaussianRasterizer
    except ImportError:
        pass
    # Search local submodule build directories if not installed in the active environment
    submod = Path(__file__).resolve().parents[1] / "submodules" / "diff-surfel-rasterization"
    search_dirs: list[Path] = []
    build_dir = submod / "build"
    if build_dir.is_dir():
        search_dirs.extend(sorted(build_dir.glob("lib*")))
    pkg_dir = submod / "diff_surfel_rasterization"
    if pkg_dir.is_dir() and any(pkg_dir.glob("_C*")):
        search_dirs.append(submod)
    for lib_dir in search_dirs:
        p = str(lib_dir)
        if p not in sys.path:
            sys.path.insert(0, p)
        try:
            from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
            return GaussianRasterizationSettings, GaussianRasterizer
        except ImportError:
            continue
    return None, None


_SETTINGS_CLS, _RASTERIZER_CLS = _try_load_cuda_ext()


def has_cuda_rasterizer() -> bool:
    return _RASTERIZER_CLS is not None and torch.cuda.is_available()


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    return ((rgb - 0.5) / C0).unsqueeze(1)


def projection_matrix_cv(znear: float, zfar: float, cx: float, cy: float,
                         fx: float, fy: float, W: int, H: int,
                         device: torch.device | str) -> torch.Tensor:
    """Exact OpenCV principal-point projection matrix aligned to integer pixel coords.

    diff-surfel-rasterization converts NDC [-1, 1] via ((x + 1) * W - 1) / 2,
    which shifts projections by -0.5 px relative to integer pixel indices 0..W-1
    used by pinhole backprojection and grid_sample(align_corners=True).
    """
    cx_pix = cx + 0.5
    cy_pix = cy + 0.5
    left = ((2.0 * cx_pix - W) / W - 1.0) * W / 2.0 * znear / fx
    right = ((2.0 * cx_pix - W) / W + 1.0) * W / 2.0 * znear / fx
    top = ((2.0 * cy_pix - H) / H + 1.0) * H / 2.0 * znear / fy
    bottom = ((2.0 * cy_pix - H) / H - 1.0) * H / 2.0 * znear / fy
    P = torch.zeros((4, 4), dtype=torch.float32, device=device)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P.transpose(0, 1).contiguous()


def se3_exp_torch(tau: torch.Tensor) -> torch.Tensor:
    """Left-multiplicative SE(3) exponential map, tau = [rho(3), theta(3)]."""
    rho, theta = tau[:3], tau[3:]
    x, y, z = theta[0], theta[1], theta[2]
    o = torch.zeros((), dtype=tau.dtype, device=tau.device)
    W = torch.stack([
        torch.stack([o, -z, y]),
        torch.stack([z, o, -x]),
        torch.stack([-y, x, o]),
    ])
    W2 = W @ W
    ang = torch.linalg.norm(theta)
    I = torch.eye(3, dtype=tau.dtype, device=tau.device)
    if float(ang.detach()) < 1e-5:
        R = I + W + 0.5 * W2
        V = I + 0.5 * W + (1.0 / 6.0) * W2
    else:
        a = torch.sin(ang) / ang
        b = (1.0 - torch.cos(ang)) / (ang * ang)
        c = (ang - torch.sin(ang)) / (ang * ang * ang)
        R = I + a * W + b * W2
        V = I + b * W + c * W2
    T = torch.eye(4, dtype=tau.dtype, device=tau.device)
    T[:3, :3] = R
    T[:3, 3] = V @ rho
    return T


class SurfelRasterizer:
    """Unified 2DGS full-frame renderer (CUDA diff_surfel_rasterization + fallback)."""

    def __init__(self, device: str = "cuda"):
        self.device = device if (device != "cuda" and not str(device).startswith("cuda")) or torch.cuda.is_available() else "cpu"
        self.use_cuda_ext = str(self.device).startswith("cuda") and has_cuda_rasterizer()

    def render(
        self,
        means_w: torch.Tensor,
        quats_w: torch.Tensor,
        log_scales: torch.Tensor,
        rgb: torch.Tensor,
        opacity_logit: torch.Tensor,
        K: np.ndarray | torch.Tensor,
        T_wc: np.ndarray | torch.Tensor,
        hw: tuple[int, int],
        bg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        theta: torch.Tensor | None = None,
        rho: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Render world-frame 2D Gaussians into camera ``T_wc`` (camera-to-world).

        Returns dict with keys:
          rgb: (H, W, 3) linear RGB in [0, 1]
          depth: (H, W) expected depth in meters (0 where alpha <= 1e-4)
          median_depth: (H, W) median depth in meters
          normal: (H, W, 3) camera-frame surface normal
          alpha: (H, W) accumulated opacity in [0, 1]
          dist: (H, W) depth distortion map
          visibility: (N,) bool mask of visible Gaussians
        """
        H, W = int(hw[0]), int(hw[1])
        dev = self.device
        if means_w.shape[0] == 0:
            z1 = torch.zeros((H, W), dtype=torch.float32, device=dev)
            z3 = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
            bg_t = torch.tensor(bg, dtype=torch.float32, device=dev).view(1, 1, 3).expand(H, W, 3)
            return {
                "rgb": bg_t.clone(),
                "depth": z1,
                "median_depth": z1.clone(),
                "normal": z3,
                "alpha": z1.clone(),
                "dist": z1.clone(),
                "visibility": torch.zeros(0, dtype=torch.bool, device=dev),
            }

        if self.use_cuda_ext:
            return self._render_cuda(means_w, quats_w, log_scales, rgb, opacity_logit, K, T_wc, (H, W), bg, theta, rho)
        return self._render_fallback(means_w, quats_w, log_scales, rgb, opacity_logit, K, T_wc, (H, W), bg, theta, rho)

    def _render_cuda(self, means_w, quats_w, log_scales, rgb, opacity_logit, K, T_wc, hw, bg, theta, rho):
        H, W = hw
        dev = self.device
        K_np = K.detach().cpu().numpy() if torch.is_tensor(K) else np.asarray(K, dtype=np.float64)
        fx, fy, cx, cy = float(K_np[0, 0]), float(K_np[1, 1]), float(K_np[0, 2]), float(K_np[1, 2])
        if torch.is_tensor(T_wc):
            T_cw = torch.linalg.inv(T_wc.to(device=dev, dtype=torch.float32))
        else:
            T_cw = torch.as_tensor(np.linalg.inv(np.asarray(T_wc, dtype=np.float64)), dtype=torch.float32, device=dev)

        viewmatrix = T_cw.transpose(0, 1).contiguous()
        projmatrix_raw = projection_matrix_cv(0.01, 100.0, cx, cy, fx, fy, W, H, dev)
        full_proj = (viewmatrix @ projmatrix_raw).contiguous()
        campos = torch.linalg.inv(T_cw)[:3, 3].contiguous()
        tanfovx = W / (2.0 * fx)
        tanfovy = H / (2.0 * fy)

        means3D = means_w.to(device=dev, dtype=torch.float32).contiguous()
        means2D = torch.zeros_like(means3D, requires_grad=True)
        scales = torch.exp(log_scales.to(device=dev, dtype=torch.float32)).clamp(1e-4, 0.25).contiguous()
        rotations = F.normalize(quats_w.to(device=dev, dtype=torch.float32), dim=-1).contiguous()
        opacities = torch.sigmoid(opacity_logit.to(device=dev, dtype=torch.float32)).unsqueeze(-1).clamp(1e-5, 1.0 - 1e-5).contiguous()
        colors = rgb.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        shs = rgb_to_sh0(colors).contiguous()

        if theta is None:
            theta = torch.zeros(3, dtype=torch.float32, device=dev)
        if rho is None:
            rho = torch.zeros(3, dtype=torch.float32, device=dev)

        # The bundled 2DGS extension passes the principal point explicitly and
        # exposes camera increments as w/trans. Use its exact ABI when loaded.
        if "cx" in _SETTINGS_CLS._fields and "cy" in _SETTINGS_CLS._fields:
            settings_args = {"cx": cx, "cy": cy}
            pose_args = {"w": theta.reshape(1, 3), "trans": rho.reshape(1, 3)}
        else:
            settings_args = {"error_img": torch.ones((H, W), dtype=torch.float32, device=dev)}
            pose_args = {"theta": theta, "rho": rho}

        settings = _SETTINGS_CLS(
            image_height=H,
            image_width=W,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=torch.tensor(bg, dtype=torch.float32, device=dev),
            scale_modifier=1.0,
            viewmatrix=viewmatrix,
            projmatrix=full_proj,
            projmatrix_raw=projmatrix_raw,
            sh_degree=0,
            campos=campos,
            prefiltered=False,
            debug=False,
            **settings_args,
        )
        rasterizer = _RASTERIZER_CLS(raster_settings=settings)
        rendered_img, radii, allmap, _ = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=None,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None,
            **pose_args,
        )
        alpha = allmap[1].clamp(0.0, 1.0)
        depth_exp = torch.nan_to_num(allmap[0] / alpha.clamp_min(1e-6), nan=0.0, posinf=0.0, neginf=0.0)
        depth_exp = torch.where(alpha > 1e-3, depth_exp, torch.zeros_like(depth_exp))
        depth_med = torch.nan_to_num(allmap[5], nan=0.0, posinf=0.0, neginf=0.0)
        normal = allmap[2:5].permute(1, 2, 0).contiguous()
        rgb_out = torch.nan_to_num(rendered_img, nan=0.0, posinf=1.0, neginf=0.0).permute(1, 2, 0).clamp(0.0, 1.0)
        dist = torch.nan_to_num(allmap[6], nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "rgb": rgb_out,
            "depth": depth_exp,
            "median_depth": depth_med,
            "normal": normal,
            "alpha": alpha,
            "dist": dist,
            "visibility": radii > 0,
        }

    def _render_fallback(self, means_w, quats_w, log_scales, rgb, opacity_logit, K, T_wc, hw, bg, theta, rho):
        """Vectorized PyTorch splat renderer (for CPU tests or non-CUDA setups)."""
        H, W = hw
        dev = means_w.device
        K_t = torch.as_tensor(K, dtype=torch.float32, device=dev)
        if torch.is_tensor(T_wc):
            T_cw = torch.linalg.inv(T_wc.to(device=dev, dtype=torch.float32))
        else:
            T_cw = torch.as_tensor(np.linalg.inv(np.asarray(T_wc, dtype=np.float64)), dtype=torch.float32, device=dev)
        if theta is not None and rho is not None:
            T_cw = se3_exp_torch(torch.cat([rho, theta], dim=0)) @ T_cw

        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
        pc = means_w.to(torch.float32) @ R_cw.T + t_cw
        z = pc[:, 2]
        front = z > 0.05
        vis_mask = torch.zeros(means_w.shape[0], dtype=torch.bool, device=dev)
        if not bool(front.any()):
            z1 = torch.zeros((H, W), dtype=torch.float32, device=dev)
            bg_t = torch.tensor(bg, dtype=torch.float32, device=dev).view(1, 1, 3).expand(H, W, 3)
            return {
                "rgb": bg_t.clone(), "depth": z1, "median_depth": z1.clone(),
                "normal": torch.zeros((H, W, 3), dtype=torch.float32, device=dev),
                "alpha": z1.clone(), "dist": z1.clone(), "visibility": vis_mask,
            }

        idx = torch.nonzero(front, as_tuple=False).squeeze(1)
        pc_f = pc[idx]
        zf = pc_f[:, 2]
        fx, fy, cx, cy = K_t[0, 0], K_t[1, 1], K_t[0, 2], K_t[1, 2]
        uf = fx * pc_f[:, 0] / zf + cx
        vf = fy * pc_f[:, 1] / zf + cy

        in_img = (uf >= -4) & (uf < W + 4) & (vf >= -4) & (vf < H + 4)
        idx = idx[in_img]
        if idx.numel() == 0:
            z1 = torch.zeros((H, W), dtype=torch.float32, device=dev)
            bg_t = torch.tensor(bg, dtype=torch.float32, device=dev).view(1, 1, 3).expand(H, W, 3)
            return {
                "rgb": bg_t.clone(), "depth": z1, "median_depth": z1.clone(),
                "normal": torch.zeros((H, W, 3), dtype=torch.float32, device=dev),
                "alpha": z1.clone(), "dist": z1.clone(), "visibility": vis_mask,
            }

        pc_f = pc[idx]
        zf = pc_f[:, 2]
        uf = fx * pc_f[:, 0] / zf + cx
        vf = fy * pc_f[:, 1] / zf + cy
        op = torch.sigmoid(opacity_logit[idx].to(torch.float32))
        col = rgb[idx].to(torch.float32).clamp(0.0, 1.0)
        n_w = quat_to_rot(quats_w[idx].to(torch.float32))[..., :, 2]
        n_c = F.normalize(n_w @ R_cw.T, dim=-1)
        rad_px = (torch.exp(log_scales[idx].to(torch.float32)).max(dim=-1).values * fx / zf).clamp(0.7, 4.0)

        # Splat onto a 3x3 neighborhood with soft Gaussian weights & depth-aware accumulation
        w_acc = torch.zeros((H * W,), dtype=torch.float32, device=dev)
        c_acc = torch.zeros((H * W, 3), dtype=torch.float32, device=dev)
        d_acc = torch.zeros((H * W,), dtype=torch.float32, device=dev)
        n_acc = torch.zeros((H * W, 3), dtype=torch.float32, device=dev)
        z_min = torch.full((H * W,), 1e6, dtype=torch.float32, device=dev)

        u0 = torch.round(uf).long()
        v0 = torch.round(vf).long()
        ok0 = (u0 >= 0) & (u0 < W) & (v0 >= 0) & (v0 < H)
        vis_mask[idx[ok0]] = True

        # First pass: approximate front surface depth per pixel
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                uu, vv = u0 + du, v0 + dv
                ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                if bool(ok.any()):
                    flat = vv[ok] * W + uu[ok]
                    z_min.scatter_reduce_(0, flat, zf[ok].detach(), reduce="amin", include_self=True)

        # Second pass: accumulate front-surface splats (within 4 cm of nearest surface)
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                uu, vv = u0 + du, v0 + dv
                ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                if not bool(ok.any()):
                    continue
                flat = vv[ok] * W + uu[ok]
                near_front = zf[ok] <= z_min[flat] + 0.04
                if not bool(near_front.any()):
                    continue
                flat = flat[near_front]
                dx = uu[ok][near_front].float() - uf[ok][near_front]
                dy = vv[ok][near_front].float() - vf[ok][near_front]
                sig = rad_px[ok][near_front]
                wt = op[ok][near_front] * torch.exp(-0.5 * (dx * dx + dy * dy) / (sig * sig + 1e-6))
                w_acc.index_add_(0, flat, wt)
                c_acc.index_add_(0, flat, wt[:, None] * col[ok][near_front])
                d_acc.index_add_(0, flat, wt * zf[ok][near_front])
                n_acc.index_add_(0, flat, wt[:, None] * n_c[ok][near_front])

        alpha = w_acc.clamp(0.0, 1.0).view(H, W)
        denom = w_acc.clamp_min(1e-6)
        bg_t = torch.tensor(bg, dtype=torch.float32, device=dev)
        rgb_img = (c_acc / denom[:, None]).view(H, W, 3) * (w_acc > 1e-4).float().view(H, W, 1)
        rgb_img = rgb_img + (1.0 - alpha.unsqueeze(-1)) * bg_t
        dep_img = torch.where(w_acc > 1e-4, d_acc / denom, torch.zeros_like(d_acc)).view(H, W)
        nrm_img = F.normalize(n_acc, dim=-1).view(H, W, 3) * (w_acc > 1e-4).float().view(H, W, 1)
        return {
            "rgb": rgb_img.clamp(0.0, 1.0),
            "depth": dep_img,
            "median_depth": dep_img.clone(),
            "normal": nrm_img,
            "alpha": alpha,
            "dist": torch.zeros((H, W), dtype=torch.float32, device=dev),
            "visibility": vis_mask,
        }
