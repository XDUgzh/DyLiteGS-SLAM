import numpy as np
import pytest
import torch

from dylitegs import association, object_pose
from dylitegs.config import AssociationConfig, PoseConfig


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def test_nearest_distances_cpu_accepts_tensor_targets_and_empty_target():
    q = np.array([[0., 0., 0.], [2.2, 0., 0.]])
    target = torch.tensor([[0.2, 0., 0.], [2., 0., 0.]])
    np.testing.assert_allclose(object_pose.nearest_distances(q, target, device="cpu"), [.2, .2])
    assert np.isinf(object_pose.nearest_distances(q, target[:0], device="cpu")).all()


@cuda
def test_cuda_candidates_searches_all_points_with_bounded_blocks(monkeypatch):
    target = np.full((1512, 3), 5., dtype=np.float32)
    target[-1] = [.101, .2, .3]
    q = np.full((1511, 3), [.1, .2, .3], dtype=np.float32)
    q[-1] = [.11, .2, .3]
    real_cdist = torch.cdist
    sizes = []

    def bounded_cdist(x, y, **kwargs):
        sizes.append((len(x), len(y)))
        assert x.is_cuda and y.is_cuda and max(len(x), len(y)) <= 1500
        return real_cdist(x, y, **kwargs)

    monkeypatch.setattr(torch, "cdist", bounded_cdist)
    monkeypatch.setattr(object_pose, "cKDTree", lambda *_: pytest.fail("CPU tree used on CUDA"))
    d = object_pose.nearest_distances(q, torch.as_tensor(target, device="cuda"), device="cuda")
    np.testing.assert_allclose(d[:-1], .001, atol=3e-6)
    assert d[-1] == pytest.approx(.009, abs=3e-6)
    assert len(sizes) == 4


@cuda
def test_cuda_fixed_correspondence_uses_original_indices_and_gates(monkeypatch):
    mu = np.array([[.002, 0., 1.], [.004, 0., 1.], [.040, 0., 1.], [.060, 0., 1.], [.082, 0., 1.]])
    points = np.array([[0., 0., 1.], [.040, 0., 1.], [.060, 0., 1.], [.080, 0., 1.]])
    ns = np.tile([0., 0., 1.], (5, 1))
    nd = ns[:4].copy()
    nd[1] = [1., 0., 0.]
    color_mu = np.zeros_like(mu)
    color_dst = np.zeros_like(points)
    color_dst[2] = 1.
    monkeypatch.setattr(object_pose, "cKDTree", lambda *_: pytest.fail("CPU tree used on CUDA"))
    j, k = object_pose.fixed_correspondences(
        mu, ns, color_mu, points, nd, color_dst, PoseConfig(), device="cuda",
    )
    np.testing.assert_array_equal(j, [0, 4])
    np.testing.assert_array_equal(k, [0, 3])


@cuda
@pytest.mark.parametrize("point_noise", [0., .009])
def test_cuda_registration_caps_every_cloud_and_never_builds_a_cpu_tree(monkeypatch, point_noise):
    rng = np.random.default_rng(15)
    p = rng.uniform(-.25, .25, (1024, 3)).astype(np.float32)
    p += [0., 0., 1.]
    normals = rng.normal(size=p.shape).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offset = np.array([.13, -.04, .06], dtype=np.float32)
    observed = p + offset + rng.normal(scale=point_noise, size=p.shape).astype(np.float32)
    monkeypatch.setattr(association, "cKDTree", lambda *_: pytest.fail("CPU tree used on CUDA"))
    T, ok, stats = association.register_reentry(p, normals, observed, normals, AssociationConfig(), device="cuda")
    assert ok, stats
    assert 0 < stats["inliers"] <= 384
    assert stats["chamfer"] < .035
    np.testing.assert_allclose(T[:3, 3], offset, atol=.025)


def test_dense_fpfh_preserves_histogram_weights_near_edges():
    p = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [10., 0., 0.]])
    n = np.tile([1., 0., 0.], (len(p), 1))
    expected = association._fpfh(p, n, 1.1)
    result = association._fpfh_torch(torch.as_tensor(p), torch.as_tensor(n), 1.1)
    np.testing.assert_allclose(result.numpy(), expected)


def test_ransac_spatial_bounds_never_remove_radius_hits_at_cell_edges():
    target = torch.tensor([[0., 0., 0.], [.08, .06, .02], [-.17, 0., .12]], dtype=torch.float64)
    query = torch.cartesian_prod(torch.linspace(-.3, .3, 18), torch.linspace(-.2, .2, 13),
                                torch.linspace(-.02, .18, 11)).double()
    radius = .045
    grid = association._RansacRadiusLookup.build(target, radius)
    certain, possible = grid.classify(query, target, radius)
    exact = torch.cdist(query, target).amin(1) < radius
    assert (certain & ~exact).sum().item() == 0
    assert (exact & ~possible).sum().item() == 0
    assert certain.any() and (~possible).any()
