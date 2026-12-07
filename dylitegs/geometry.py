"""SE(3) and RGB-D geometry utilities (numpy)."""
from __future__ import annotations

import numpy as np


def hat(w: np.ndarray) -> np.ndarray:
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=np.float64)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exp map, xi = (rho, phi) with translation first."""
    rho, phi = np.asarray(xi[:3], np.float64), np.asarray(xi[3:], np.float64)
    th = np.linalg.norm(phi)
    W = hat(phi)
    if th < 1e-8:
        R, V = np.eye(3) + W, np.eye(3) + 0.5 * W
    else:
        a, b = np.sin(th) / th, (1 - np.cos(th)) / th ** 2
        c = (1 - a) / th ** 2
        R = np.eye(3) + a * W + b * W @ W
        V = np.eye(3) + b * W + c * W @ W
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, V @ rho
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(cos)
    if th < 1e-8:
        phi = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        Vinv = np.eye(3) - 0.5 * hat(phi)
    else:
        phi = th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        W = hat(phi)
        Vinv = np.eye(3) - 0.5 * W + (1 - th * np.sin(th) / (2 * (1 - np.cos(th)))) / th ** 2 * W @ W
    return np.concatenate([Vinv @ t, phi])


def transform(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


def rot_angle(T: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1.0, 1.0)))


def backproject(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None):
    """Return (N,3) camera points and (N,2) pixel coords (v,u) of valid depth."""
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask.astype(bool)
    v, u = np.nonzero(valid)
    z = depth[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], 1), np.stack([v, u], 1)


def project(pc: np.ndarray, K: np.ndarray):
    z = np.maximum(pc[:, 2], 1e-6)
    return np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]], 1), pc[:, 2]


def depth_normals(depth: np.ndarray, K: np.ndarray, max_rel_jump: float = 0.05) -> np.ndarray:
    """Per-pixel camera-frame normals from central differences of the depth map.

    Pixels on depth discontinuities (relative jump > ``max_rel_jump``) or next to invalid
    depth get a zero normal and must be ignored by callers.
    """
    H, W = depth.shape
    vv, uu = np.mgrid[0:H, 0:W]
    P = np.stack([(uu - K[0, 2]) * depth / K[0, 0], (vv - K[1, 2]) * depth / K[1, 1], depth], -1)
    dx = np.zeros_like(P); dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n[n[..., 2] > 0] *= -1  # face the camera
    z = np.maximum(depth, 1e-6)
    bad = (np.abs(dx[..., 2]) > max_rel_jump * z) | (np.abs(dy[..., 2]) > max_rel_jump * z) | (depth <= 0)
    bad[:, [0, -1]] = True; bad[[0, -1], :] = True
    pad = np.pad(depth <= 0, 1, constant_values=True)
    bad |= pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    n[bad] = 0.0
    return n


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool, copy=False), b.astype(bool, copy=False)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> np.ndarray:
    """Rigid (or similarity) transform aligning src->dst, both (N,3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / xs.var(0).sum() if with_scale else 1.0
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, mu_d - s * R @ mu_s
    return T
