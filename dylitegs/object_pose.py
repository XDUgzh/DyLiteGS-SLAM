"""Object pose prediction and refinement (Eqs. object-pose-objective / residual).

T_o^{t,0} = Exp(xi_hat^{t-1} * dt) T_o^{t-1}     (constant-velocity, left-multiplicative)
xi* = argmin sum Huber(n_k^T (Exp(xi^) T_o^{t,0} mu_j - x_k))   via IRLS Gauss-Newton
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from .config import PoseConfig
from .geometry import hat, se3_exp, se3_log, transform


_NN_BLOCK_SIZE = 1500


def _cuda_device(device):
    return device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available()


def _as_numpy(points):
    return points.detach().cpu().numpy() if torch.is_tensor(points) else points


@torch.no_grad()
def _nearest_cuda(query, target, device):
    q = torch.as_tensor(query, dtype=torch.float32, device=device)
    p = torch.as_tensor(target, dtype=torch.float32, device=device)
    if not len(q) or not len(p):
        return q.new_full((len(q),), torch.inf), torch.full((len(q),), len(p), device=q.device, dtype=torch.long)
    origin = q[0]
    centered_q, centered_p = q - origin, p - origin
    all_d = q.new_empty(len(q))
    all_j = torch.empty(len(q), device=q.device, dtype=torch.long)
    # Use bounded matrix tiles for both axes without dropping source rows or
    # map points. Dropping either would corrupt unmatched or insertion votes.
    for lo in range(0, len(q), _NN_BLOCK_SIZE):
        qb = centered_q[lo:lo + _NN_BLOCK_SIZE]
        best_d = q.new_full((len(qb),), torch.inf)
        best_j = all_j.new_zeros(len(qb))
        for start in range(0, len(p), _NN_BLOCK_SIZE):
            pb = centered_p[start:start + _NN_BLOCK_SIZE]
            local_j = torch.cdist(qb, pb).argmin(dim=1)
            # Recompute the winning distance from the difference vector for
            # stable linear thresholds after cancellation in the matmul path.
            local_d = torch.linalg.vector_norm(qb - pb[local_j], dim=1)
            better = local_d < best_d
            best_j = torch.where(better, local_j + start, best_j)
            best_d = torch.minimum(best_d, local_d)
        all_d[lo:lo + len(qb)] = best_d
        all_j[lo:lo + len(qb)] = best_j
    return all_d, all_j


def nearest_distances(query, target, *, device=None) -> np.ndarray:
    """Distance to the nearest target center for each query in its original order."""
    if _cuda_device(device):
        return _nearest_cuda(query, target, device)[0].cpu().numpy()
    return cKDTree(_as_numpy(target)).query(_as_numpy(query))[0]


def predict_pose(T_prev: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
    return se3_exp(twist * dt) @ T_prev


def fixed_correspondences(mu_w: np.ndarray, n_mu_w: np.ndarray, rgb_mu: np.ndarray,
                          x_w: np.ndarray, n_x_w: np.ndarray, rgb_x: np.ndarray,
                          cfg: PoseConfig, depth_mu_cam: np.ndarray | None = None,
                          depth_x_cam: np.ndarray | None = None, *, device=None):
    """One-to-one gated nearest-neighbour correspondences, fixed for the whole refinement.

    Gates: 10 cm distance, 60 deg normal angle, 8 cm depth difference, 0.30 mean linear-RGB difference.
    Returns (j_idx, k_idx).
    """
    if len(mu_w) == 0 or len(x_w) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    if _cuda_device(device):
        return _fixed_correspondences_cuda(
            mu_w, n_mu_w, rgb_mu, x_w, n_x_w, rgb_x, cfg, depth_mu_cam, depth_x_cam, device,
        )
    d, k = cKDTree(x_w).query(mu_w, distance_upper_bound=cfg.gate_dist_m)
    ok = np.isfinite(d)
    j = np.nonzero(ok)[0]
    k = k[ok]
    d = d[ok]
    cos_thr = np.cos(np.deg2rad(cfg.gate_normal_deg))
    m = np.abs((n_mu_w[j] * n_x_w[k]).sum(1)) >= cos_thr
    m &= np.abs(rgb_mu[j] - rgb_x[k]).mean(1) <= cfg.gate_rgb
    if depth_mu_cam is not None and depth_x_cam is not None:
        m &= np.abs(depth_mu_cam[j] - depth_x_cam[k]) <= cfg.gate_depth_m
    j, k, d = j[m], k[m], d[m]
    # enforce one-to-one: keep the closest source for every target
    order = np.argsort(d)
    _, first = np.unique(k[order], return_index=True)
    keep = order[first]
    return j[keep], k[keep]


@torch.no_grad()
def _fixed_correspondences_cuda(mu_w, n_mu_w, rgb_mu, x_w, n_x_w, rgb_x, cfg, depth_mu_cam, depth_x_cam, device):
    d, k = _nearest_cuda(mu_w, x_w, device)
    n_mu, n_x, mu_rgb, x_rgb = (torch.as_tensor(a, dtype=d.dtype, device=device)
                               for a in (n_mu_w, n_x_w, rgb_mu, rgb_x))
    keep = d < cfg.gate_dist_m
    keep &= (n_mu * n_x[k]).sum(1).abs() >= np.cos(np.deg2rad(cfg.gate_normal_deg))
    keep &= (mu_rgb - x_rgb[k]).abs().mean(1) <= cfg.gate_rgb
    if depth_mu_cam is not None and depth_x_cam is not None:
        mu_z = torch.as_tensor(depth_mu_cam, dtype=d.dtype, device=device)
        x_z = torch.as_tensor(depth_x_cam, dtype=d.dtype, device=device)
        keep &= (mu_z - x_z[k]).abs() <= cfg.gate_depth_m

    # Keep the closest eligible source per original target index, with the
    # lowest source index winning exact ties.
    closest = d.new_full((len(x_w),), torch.inf)
    closest.scatter_reduce_(0, k, d.masked_fill(~keep, torch.inf), reduce="amin")
    source = torch.arange(len(mu_w), device=device)
    winners = k.new_full((len(x_w),), len(mu_w))
    winners.scatter_reduce_(0, k, source.masked_fill(~(keep & (d == closest[k])), len(mu_w)), reduce="amin")
    result = torch.stack((winners, torch.arange(len(x_w), device=device)), dim=1)[winners < len(mu_w)]
    j, k = result.cpu().numpy().T
    return j, k


def refine_pose(T0: np.ndarray, mu_c: np.ndarray, x_w: np.ndarray, n_w: np.ndarray, cfg: PoseConfig):
    """Hybrid point-to-plane + tangential point-to-point IRLS Gauss-Newton on SE(3).

    mu_c: canonical centers (N,3) of corresponding Gaussians, x_w/n_w: world points/normals.
    Returns (T, xi_total).
    """
    T = T0.copy()
    eye3 = np.eye(3, dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)
    alpha_pt = 0.15
    huber_pt = 2.0 * cfg.huber_m
    for _ in range(cfg.max_iters):
        p = transform(T, mu_c)
        r = ((p - x_w) * n_w).sum(1)
        a = np.abs(r)
        w = np.where(a <= cfg.huber_m, 1.0, cfg.huber_m / np.maximum(a, 1e-12))
        J = np.hstack([n_w, np.cross(p, n_w)])          # d r / d xi (left perturbation)
        H_pl = (J * w[:, None]).T @ J
        g_pl = (J * w[:, None]).T @ r

        # Isotropic point-to-point anchor prevents tangential drift on rounded objects
        d_pt = p - x_w
        dn = np.linalg.norm(d_pt, axis=1)
        w_pt = alpha_pt * np.where(dn <= huber_pt, 1.0, huber_pt / np.maximum(dn, 1e-12))
        wp = p * w_pt[:, None]
        H_pt = np.empty((6, 6), dtype=np.float64)
        H_pt[:3, :3] = float(w_pt.sum()) * eye3
        H_pt[:3, 3:] = -hat(wp.sum(0))
        H_pt[3:, :3] = H_pt[:3, 3:].T
        H_pt[3:, 3:] = float((w_pt * (p * p).sum(1)).sum()) * eye3 - (wp.T @ p)
        g_pt = np.empty(6, dtype=np.float64)
        g_pt[:3] = (d_pt * w_pt[:, None]).sum(0)
        g_pt[3:] = (np.cross(p, d_pt) * w_pt[:, None]).sum(0)

        H = H_pl + H_pt + 1e-3 * eye6
        g = g_pl + g_pt
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(dx).all():
            break
        tn = float(np.linalg.norm(dx[:3]))
        if tn > 0.08:
            dx[:3] *= 0.08 / tn
        rn = float(np.linalg.norm(dx[3:]))
        if rn > 0.15:
            dx[3:] *= 0.15 / rn
        T = se3_exp(dx) @ T
        if max(float(np.linalg.norm(dx[:3])), float(np.linalg.norm(dx[3:]))) < cfg.stop_increment:
            break
    return T, se3_log(T @ np.linalg.inv(T0))


def update_twist(T_prev: np.ndarray, T_new: np.ndarray, dt: float) -> np.ndarray:
    return se3_log(T_new @ np.linalg.inv(T_prev)) / max(dt, 1e-6)


def keyframe_needed(T_kf: np.ndarray, T_cur: np.ndarray, overlap: float, cfg: PoseConfig) -> bool:
    rel = np.linalg.inv(T_kf) @ T_cur
    from .geometry import rot_angle
    return (np.linalg.norm(rel[:3, 3]) > cfg.kf_trans_m
            or np.rad2deg(rot_angle(rel)) > cfg.kf_rot_deg
            or overlap < cfg.kf_overlap)
