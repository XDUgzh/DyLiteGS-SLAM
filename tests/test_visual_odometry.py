import numpy as np
import pytest
import torch

from dylitegs.config import PoseConfig
from dylitegs.static_map import StaticSurfelMap
from dylitegs.visual_odometry import SparseVisualOdometry


def _textured_rgbd_pair():
    rng = np.random.default_rng(7)
    H, W = 240, 320
    K = np.array([[300.0, 0.0, W / 2.0], [0.0, 300.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    base = rng.uniform(0.05, 0.95, (H // 4, W // 4, 3)).astype(np.float32)
    tex = np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)
    for idx in range(36):
        cy = 24 + (idx // 6) * 34
        cx = 28 + (idx % 6) * 48
        tex[cy - 6 : cy + 6, cx - 6 : cx + 6] = np.array([1.0, 0.0, 0.0], dtype=np.float32) if idx % 2 else 0.0
    depth0 = np.full((H, W), 2.5, dtype=np.float32)
    dx_m = 4.0 * 2.5 / 300.0
    T1 = np.eye(4, dtype=np.float64)
    T1[0, 3] = dx_m
    rgb1 = np.roll(tex, -4, axis=1)
    rgb1[:, -4:] = 0.2
    depth1 = np.full((H, W), 2.5, dtype=np.float32)
    return K, tex, depth0, rgb1, depth1, T1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sparse_vo_is_deterministic_and_excludes_dynamic_mask():
    K, rgb0, dep0, rgb1, dep1, T1_gt = _textured_rgbd_pair()

    def run_once():
        vo = SparseVisualOdometry(device="cuda")
        w_static = np.ones_like(dep0, dtype=np.float32)
        w_static[:, :80] = 0.0
        assert vo.commit_frame(0, rgb0, dep0, K, np.eye(4), w_map=w_static)
        rgb1_corrupt = rgb1.copy()
        rgb1_corrupt[:, :70] = 0.9
        T_est, ninl = vo.track(rgb1_corrupt, dep1, K, np.eye(4), w_mask=w_static)
        return T_est, ninl

    T_a, n_a = run_once()
    T_b, n_b = run_once()
    assert T_a is not None and n_a >= 15
    assert n_a == n_b
    np.testing.assert_allclose(T_a, T_b, atol=1e-7)
    np.testing.assert_allclose(T_a[:3, 3], T1_gt[:3, 3], atol=0.015)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_static_map_falls_back_gracefully_on_small_or_uninitialized_inputs():
    H, W = 77, 93
    K = np.array([[85.0, 0.0, W / 2.0], [0.0, 85.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dep = np.full((H, W), 2.0, dtype=np.float32)
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    w = np.ones_like(dep, dtype=np.float32)
    smap = StaticSurfelMap(device="cuda")
    assert smap.commit_vo_frame(0, rgb, dep, K, np.eye(4), w) is False
    T = smap.track(dep, K, np.eye(4), w, PoseConfig(), rgb=rgb)
    np.testing.assert_allclose(T, np.eye(4))
