"""Paper-faithful evaluation metrics and statistical analysis (Sec. 4.1 & 4.1.1).

Implements:
  - SE(3) Umeyama trajectory alignment, ATE (RMSE/mean/median/SD), camera coverage R_traj,
    loop-closure start-to-end drift, failure accounting (<90% coverage), and failure-penalized ATE
  - Fixed pixel-domain MSE accumulation before PSNR conversion (Sec. 4.1.1), SSIM, depth L1/RMSE,
    and optional LPIPS (both committed-frame and held-out-view evaluation)
  - Stage-wise runtime statistics (excluding warm-up first 30 frames per Sec. 4.1)
  - Multi-seed Mean +/- SD, Bootstrap 95% CIs, paired Wilcoxon tests, and Wilson score CIs
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from .geometry import umeyama


# ============================================================ Trajectory
def align_trajectory_se3(est_poses: np.ndarray, gt_poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid SE(3) alignment (no scale) aligning est positions onto gt positions."""
    T_align = umeyama(est_poses[:, :3, 3], gt_poses[:, :3, 3], with_scale=False)
    aligned = np.einsum("ij,njk->nik", T_align, est_poses)
    return aligned, T_align


def evaluate_trajectory(
    est_poses: list[np.ndarray] | np.ndarray,
    gt_poses: list[np.ndarray | None],
    coverage_min_pct: float = 90.0,
    penalty_ate_cm: float = 100.0,
) -> dict[str, float | bool | int]:
    """Compute ATE, camera coverage R_traj (Eq. 21), start-to-end drift, and success status."""
    valid_pairs = []
    n_gt_assoc = 0
    n_cam_valid = 0
    for T_est, T_gt in zip(est_poses, gt_poses):
        est_ok = T_est is not None and np.isfinite(T_est).all()
        if T_gt is not None and np.isfinite(T_gt).all():
            n_gt_assoc += 1
            if est_ok:
                n_cam_valid += 1
                valid_pairs.append((np.asarray(T_est, dtype=np.float64), np.asarray(T_gt, dtype=np.float64)))

    denom = max(n_gt_assoc, 1)
    r_traj = 100.0 * n_cam_valid / denom
    if len(valid_pairs) < 3:
        return {
            "success": False,
            "r_traj_pct": float(r_traj),
            "n_valid_poses": len(valid_pairs),
            "n_gt_assoc": n_gt_assoc,
            "ate_rmse_cm": float("nan"),
            "ate_mean_cm": float("nan"),
            "ate_median_cm": float("nan"),
            "ate_max_cm": float("nan"),
            "penalized_ate_cm": float(penalty_ate_cm),
            "end_to_end_drift_cm": float("nan"),
        }

    est_arr = np.stack([p[0] for p in valid_pairs], 0)
    gt_arr = np.stack([p[1] for p in valid_pairs], 0)
    try:
        aligned, _ = align_trajectory_se3(est_arr, gt_arr)
        align_ok = bool(np.isfinite(aligned).all())
    except Exception:
        aligned = est_arr
        align_ok = False

    if not align_ok:
        return {
            "success": False,
            "r_traj_pct": float(r_traj),
            "n_valid_poses": len(valid_pairs),
            "n_gt_assoc": n_gt_assoc,
            "ate_rmse_cm": float("nan"),
            "ate_mean_cm": float("nan"),
            "ate_median_cm": float("nan"),
            "ate_max_cm": float("nan"),
            "penalized_ate_cm": float(penalty_ate_cm),
            "end_to_end_drift_cm": float("nan"),
        }

    errs_cm = np.linalg.norm(aligned[:, :3, 3] - gt_arr[:, :3, 3], axis=1) * 100.0
    rmse_cm = float(np.sqrt(np.mean(errs_cm ** 2)))
    rel_est = np.linalg.inv(est_arr[0]) @ est_arr[-1]
    rel_gt = np.linalg.inv(gt_arr[0]) @ gt_arr[-1]
    drift_cm = float(np.linalg.norm((np.linalg.inv(rel_gt) @ rel_est)[:3, 3]) * 100.0)
    success = bool(r_traj >= coverage_min_pct and align_ok)

    return {
        "success": success,
        "r_traj_pct": float(r_traj),
        "n_valid_poses": len(valid_pairs),
        "n_gt_assoc": n_gt_assoc,
        "ate_rmse_cm": rmse_cm,
        "ate_mean_cm": float(np.mean(errs_cm)),
        "ate_median_cm": float(np.median(errs_cm)),
        "ate_max_cm": float(np.max(errs_cm)),
        "penalized_ate_cm": rmse_cm if success else max(rmse_cm, float(penalty_ate_cm)),
        "end_to_end_drift_cm": drift_cm,
    }


# ============================================================ Rendering
def _ssim_map_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-pixel SSIM map (H, W) on linear RGB images x, y of shape (H, W, 3) in [0, 1]."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    X = x.permute(2, 0, 1).unsqueeze(0)
    Y = y.permute(2, 0, 1).unsqueeze(0)
    g = torch.exp(-((torch.arange(11, dtype=x.dtype, device=x.device) - 5) ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] @ g[None]).expand(3, 1, 11, 11)
    pad = 5
    f = lambda t: F.conv2d(F.pad(t, (pad, pad, pad, pad), mode="reflect"), win, groups=3)
    mx, my = f(X), f(Y)
    sxx = (f(X * X) - mx * mx).clamp_min(0.0)
    syy = (f(Y * Y) - my * my).clamp_min(0.0)
    sxy = f(X * Y) - mx * my
    ssim_c = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return ssim_c[0].mean(0)


@lru_cache(maxsize=None)
def _lpips_model(device: torch.device):
    try:
        import lpips

        return lpips.LPIPS(net="alex").to(device).eval()
    except Exception:
        return None


@dataclass
class PixelDomainAccumulator:
    """Accumulates linear-RGB squared errors over fixed pixel domains before converting to PSNR (Sec. 4.1.1)."""
    sq_err_sum: dict[str, float] = field(default_factory=lambda: {"full": 0.0, "static": 0.0, "dynamic": 0.0})
    pix_count: dict[str, int] = field(default_factory=lambda: {"full": 0, "static": 0, "dynamic": 0})
    ssim_vals: dict[str, list[float]] = field(default_factory=lambda: {"full": [], "static": [], "dynamic": []})
    depth_l1_vals: dict[str, list[float]] = field(default_factory=lambda: {"full": [], "static": [], "dynamic": []})
    lpips_vals: list[float] = field(default_factory=list)

    def add(
        self,
        rendered_rgb: np.ndarray,
        target_rgb: np.ndarray,
        rendered_depth: np.ndarray | None = None,
        target_depth: np.ndarray | None = None,
        dynamic_mask: np.ndarray | None = None,
        static_mask: np.ndarray | None = None,
        device: str = "cpu",
    ) -> None:
        r = np.clip(np.asarray(rendered_rgb, dtype=np.float64), 0.0, 1.0)
        t = np.clip(np.asarray(target_rgb, dtype=np.float64), 0.0, 1.0)
        sq = (r - t) ** 2  # (H, W, 3)

        metric_device = torch.device(device)
        if metric_device.type == "cuda" and metric_device.index is None:
            metric_device = torch.device("cuda", torch.cuda.current_device())
        rt = torch.as_tensor(r, dtype=torch.float32, device=metric_device)
        tt = torch.as_tensor(t, dtype=torch.float32, device=metric_device)
        if metric_device.type == "cuda":
            # Keep the original float32 convolution precision on Tensor Core GPUs.
            cudnn = torch.backends.cudnn
            with cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                             deterministic=cudnn.deterministic, allow_tf32=False):
                ssim_map = _ssim_map_torch(rt, tt).cpu().numpy()
        else:
            ssim_map = _ssim_map_torch(rt, tt).numpy()

        if target_depth is not None:
            valid_obs = (target_depth > 0.05) & np.isfinite(target_depth)
            if not valid_obs.any():
                valid_obs = np.ones(r.shape[:2], dtype=bool)
        else:
            valid_obs = np.ones(r.shape[:2], dtype=bool)

        domains: dict[str, np.ndarray | None] = {
            "full": valid_obs,
            "dynamic": None if dynamic_mask is None else (valid_obs & np.asarray(dynamic_mask, dtype=bool)),
            "static": (
                (valid_obs & np.asarray(static_mask, dtype=bool))
                if static_mask is None and dynamic_mask is not None and False
                else (
                    (valid_obs & np.asarray(static_mask, dtype=bool))
                    if static_mask is not None
                    else (None if dynamic_mask is None else (valid_obs & ~np.asarray(dynamic_mask, dtype=bool)))
                )
            ),
        }

        for name, dom in domains.items():
            if dom is None or not dom.any():
                continue
            self.sq_err_sum[name] += float(sq[dom].sum())
            self.pix_count[name] += int(dom.sum()) * 3
            self.ssim_vals[name].append(float(ssim_map[dom].mean()))
            if rendered_depth is not None and target_depth is not None:
                vd = dom & (rendered_depth > 0.05) & (target_depth > 0.05) & np.isfinite(rendered_depth) & np.isfinite(target_depth)
                if vd.any():
                    self.depth_l1_vals[name].append(float(np.abs(rendered_depth[vd] - target_depth[vd]).mean() * 100.0))

        model = _lpips_model(metric_device)
        if model is not None:
            with torch.no_grad():
                x1 = rt.permute(2, 0, 1)[None] * 2.0 - 1.0
                x2 = tt.permute(2, 0, 1)[None] * 2.0 - 1.0
                self.lpips_vals.append(float(model(x1, x2, normalize=False).mean().cpu()))

    def summary(self, prefix: str = "") -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        p = f"{prefix}_" if prefix else ""
        for name in ("full", "static", "dynamic"):
            cnt = self.pix_count[name]
            if cnt > 0:
                mse = max(self.sq_err_sum[name] / cnt, 1e-12)
                out[f"{p}{name}_psnr_db"] = float(-10.0 * math.log10(mse))
                out[f"{p}{name}_ssim"] = float(np.mean(self.ssim_vals[name])) if self.ssim_vals[name] else None
                out[f"{p}{name}_depth_l1_cm"] = float(np.mean(self.depth_l1_vals[name])) if self.depth_l1_vals[name] else None
            else:
                out[f"{p}{name}_psnr_db"] = None
                out[f"{p}{name}_ssim"] = None
                out[f"{p}{name}_depth_l1_cm"] = None
        out[f"{p}lpips"] = float(np.mean(self.lpips_vals)) if self.lpips_vals else None
        return out


# ============================================================ Timing & Resources
def summarize_runtime_and_resources(frame_logs: list[dict], warmup_frames: int = 30) -> dict[str, float]:
    """Summarize stage-wise timing (excluding warm-up first 30 frames per Sec. 4.1) and persistent state."""
    if not frame_logs:
        return {}
    timed = frame_logs[warmup_frames:] if len(frame_logs) > warmup_frames else frame_logs
    stage_keys = (
        "tracking_ms", "perception_ms", "object_proc_ms", "pre_action_ms",
        "controller_ms", "dynamic_ms", "static_map_ms", "compose_ms", "evaluation_ms", "e2e_ms",
    )
    out: dict[str, float] = {}
    for k in stage_keys:
        vals = np.array([float(r.get(k, 0.0)) for r in timed], dtype=np.float64)
        out[f"mean_{k}"] = float(np.mean(vals))
        out[f"p50_{k}"] = float(np.percentile(vals, 50))
        out[f"p95_{k}"] = float(np.percentile(vals, 95))
    mean_e2e = max(out["mean_e2e_ms"], 1e-6)
    out["throughput_fps"] = float(1000.0 / mean_e2e)
    # C_state is the temporal mean of object-side bytes over the whole run; Storage is sequence-end
    out["mean_object_state_mb"] = float(np.mean([r["object_bytes"] for r in frame_logs]) / (1024.0 ** 2))
    out["end_storage_mb"] = float(frame_logs[-1]["storage_bytes"] / (1024.0 ** 2))
    out["peak_gpu_gb"] = float(max(r.get("peak_gpu_mb", 0.0) for r in frame_logs) / 1024.0)
    out["tcsr_pct"] = float(frame_logs[-1].get("tcsr", 0.0) * 100.0)
    costs = [r["action_cost"] for r in frame_logs if r.get("action_cost") is not None]
    out["realized_action_cost_pct"] = float(np.mean(costs) * 100.0) if costs else 0.0
    return out


# ============================================================ Statistical Tests
def wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score confidence interval (in %) for binomial event proportions."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    return max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def paired_comparison_stats(a: list[float] | np.ndarray, b: list[float] | np.ndarray,
                            n_boot: int = 5000, seed: int = 0) -> dict[str, float | None]:
    """Paired difference (b - a), 95% bootstrap CI, and Wilcoxon signed-rank p-value."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[valid], xb[valid]
    if len(xa) == 0:
        return {"n_pairs": 0, "mean_diff": None, "ci95_low": None, "ci95_high": None, "wilcoxon_p": None}
    diff = xb - xa
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p_val = None
    if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
        try:
            p_val = float(stats.wilcoxon(xa, xb).pvalue)
        except Exception:
            p_val = None
    return {
        "n_pairs": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "wilcoxon_p": p_val,
    }
