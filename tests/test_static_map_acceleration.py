import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from dylitegs import static_map
from dylitegs.config import PoseConfig
from dylitegs.geometry import backproject, se3_exp


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def tensor_device(request):
    return request.param


def test_voxel_nearest_neighbors_match_scipy_across_cells(tensor_device):
    rng = np.random.default_rng(2026)
    points = rng.uniform(-0.6, 0.6, (512, 3)).astype(np.float32)
    query = np.vstack([points[30:150] + rng.normal(0, 0.04, (120, 3)), [[5, 5, 5]]])
    radius = 0.08
    reference_dist, reference_idx = cKDTree(points).query(query, distance_upper_bound=radius)
    index = static_map._VoxelIndex(torch.as_tensor(points, device=tensor_device), radius)
    index._MAX_QUERIES = 100
    for max_pairs in (1_000_000, 7):
        index._MAX_PAIRS = max_pairs
        squared, idx = index.query(torch.as_tensor(query, device=tensor_device))
        np.testing.assert_array_equal(idx.cpu(), reference_idx)
        np.testing.assert_allclose(squared.cpu(), reference_dist**2, rtol=1e-12, atol=1e-15)


def test_small_append_reuses_existing_storage():
    surfels = static_map.StaticSurfelMap(device="cpu", max_gaussians=10000)
    pts = np.array([[0, 0, 1], [1, 0, 1]], dtype=np.float32)
    nrm = np.array([[0, 0, -1], [0, 0, -1]], dtype=np.float32)
    rgb = np.ones_like(pts)
    surfels.merge_points(pts, nrm, rgb, frame_idx=3)
    old_points = surfels.pts
    idx = surfels.merge_points(pts[:1] + 3, nrm[:1], rgb[:1], frame_idx=4)

    assert np.shares_memory(old_points, surfels.pts)
    np.testing.assert_array_equal(idx, [2])
    np.testing.assert_array_equal(surfels.pts, [[0, 0, 1], [1, 0, 1], [3, 3, 4]])
    np.testing.assert_array_equal(surfels.keyframe_id, [3, 3, 4])
    assert surfels.total_count() == 3


def test_tensor_map_updates_visible_neighbors(monkeypatch, tensor_device):
    surfels = static_map.StaticSurfelMap(device=tensor_device)
    monkeypatch.setattr(surfels, "_uses_cuda", True, raising=False)
    pts = np.array([[0, 0, 1], [0.05, 0, 1], [0.08, 0, 1]], dtype=np.float32)
    nrm = np.array([[0, 0, -1]] * 3, dtype=np.float32)
    rgb = np.ones_like(pts)
    surfels.merge_points(pts[:2], nrm[:2], rgb[:2])
    query = torch.tensor([[0, 0, 1], [0.08, 0, 1]], dtype=torch.float64, device=tensor_device)

    def nearest():
        active, _ = surfels._active_tensors()
        _, matches = surfels._voxel_index(0.1).query(query)
        return active[matches.cpu().numpy()]

    np.testing.assert_array_equal(nearest(), [0, 1])
    surfels.isolate(np.array([0]))
    np.testing.assert_array_equal(nearest(), [1, 1])
    surfels.restore(np.array([0]))
    np.testing.assert_array_equal(nearest(), [0, 1])
    surfels.merge_points(pts[2:], nrm[2:], rgb[2:])
    np.testing.assert_array_equal(nearest(), [0, 2])
    surfels.pts[2] = [0.15, 0, 1]
    surfels._invalidate()
    np.testing.assert_array_equal(nearest(), [0, 1])
    surfels.remove(np.array([0]))
    np.testing.assert_array_equal(nearest(), [0, 0])


def test_tensor_projective_icp_tracks_static_background_with_one_half_resolution_render(monkeypatch, tensor_device):
    h, w = 77, 93
    depth = np.full((h, w), 2.0, dtype=np.float32)
    depth[:, :60] = 1.94  # Inside the distance gate, but in front of the static model.
    K = np.array([[85.0, 0, w / 2], [0, 85.0, h / 2], [0, 0, 1.0]])
    normals = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (h, w, 3)).copy()
    normals = torch.as_tensor(normals, device=tensor_device)
    surfels = static_map.StaticSurfelMap(device=tensor_device)
    monkeypatch.setattr(surfels, "_uses_cuda", True)
    points, _ = backproject(np.full_like(depth, 2.03), K)
    surfels.merge_points(points, normals.cpu().numpy().reshape(-1, 3), np.full_like(points, 0.5))
    initial = np.eye(4)
    renders = []

    def render_model(K_half, pose, shape):
        renders.append(shape)
        np.testing.assert_array_equal(K_half, K * np.array([[0.5], [0.5], [1.0]]))
        np.testing.assert_array_equal(pose, initial)
        assert shape == (h // 2, w // 2)
        return {
            "depth": torch.full(shape, 2.03, device=tensor_device),
            "normal": normals[:2 * shape[0]:2, :2 * shape[1]:2],
            "alpha": torch.ones(shape, device=tensor_device),
        }

    def disallow_index(*_args, **_kwargs):
        pytest.fail("projective tracking used a three-dimensional nearest-neighbor index")

    monkeypatch.setattr(surfels, "render_full", render_model)
    monkeypatch.setattr(static_map, "cKDTree", disallow_index)
    monkeypatch.setattr(surfels, "_voxel_index", disallow_index)
    weights = np.ones_like(depth)
    weights[:, 60:75] = 0.25
    result = surfels.track(depth, K, initial, weights, PoseConfig(), rgb=np.zeros((h, w, 3)), normals_c=normals)
    assert len(renders) == 1
    expected = np.eye(4)
    expected[2, 3] = 0.03
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=2e-4)


def test_integrate_deduplicates_tensor_map_without_a_cpu_tree(monkeypatch, tensor_device):
    h, w = 24, 24
    depth = np.full((h, w), 2.0, dtype=np.float32)
    rgb = np.full((h, w, 3), 0.5, dtype=np.float32)
    K = np.array([[100.0, 0, w / 2], [0, 100.0, h / 2], [0, 0, 1.0]])
    initial = np.eye(4)
    next_pose = initial.copy()
    next_pose[0, 3] = 0.04
    w_map = np.ones_like(depth)
    cpu_map = static_map.StaticSurfelMap(device="cpu")
    tensor_map = static_map.StaticSurfelMap(device=tensor_device)
    monkeypatch.setattr(tensor_map, "_uses_cuda", True, raising=False)

    def uncovered(_K, _T, hw):
        return np.zeros(hw), np.zeros(hw, dtype=bool)

    for surfels in (cpu_map, tensor_map):
        assert surfels.integrate(depth, rgb, K, initial, w_map, refine_iters=0) > 0
        monkeypatch.setattr(surfels, "render_depth_mask", uncovered)
    expected = cpu_map.integrate(depth, rgb, K, next_pose, w_map, refine_iters=0)

    def disallow_tree(*_args, **_kwargs):
        pytest.fail("tensor deduplication built a CPU tree")

    monkeypatch.setattr(static_map, "cKDTree", disallow_tree)
    actual = tensor_map.integrate(depth, rgb, K, next_pose, w_map, refine_iters=0)
    assert 0 < expected < 100
    assert actual == expected
    np.testing.assert_array_equal(tensor_map.pts, cpu_map.pts)


def test_refinement_updates_mirror_and_index_with_isolated_surfel(monkeypatch, tensor_device):
    class RefinementProbe:
        use_cuda_ext = True

        def render(self, means, _quats, _scales, _colors, _opacity, _K, _T, hw):
            signal = means[:, 0].sum()
            return {
                "visibility": means[:, 0] < 0.03,
                "rgb": (0.1 + signal).expand(*hw, 3),
                "depth": (1.0 + signal).expand(hw),
                "alpha": means.new_ones(hw),
                "dist": means.new_zeros(hw),
            }

    surfels = static_map.StaticSurfelMap(device=tensor_device)
    monkeypatch.setattr(surfels, "_uses_cuda", True, raising=False)
    monkeypatch.setattr(surfels, "rasterizer", RefinementProbe())
    pts = np.array([[0, 0, 1], [0.02, 0, 1], [0.04, 0, 1]], dtype=np.float32)
    nrm = np.array([[0, 0, -1]] * len(pts), dtype=np.float32)
    surfels.merge_points(pts, nrm, np.ones_like(pts))
    surfels.isolate(np.array([0]))
    query = torch.as_tensor(pts[1:2], device=tensor_device)
    radius = 1e-4
    assert surfels._voxel_index(radius).query(query)[0].item() == 0.0
    mask = np.zeros((3, 4), dtype=bool)
    mask[1, 1] = True
    camera = np.array([[2000.0, 0.0, -39.0], [0.0, 2000.0, 1.0], [0.0, 0.0, 1.0]])
    depth = np.ones(mask.shape, dtype=np.float32)
    np.testing.assert_array_equal(surfels.indices_in_mask(mask, camera, np.eye(4), depth, frame_idx=7), [1])

    surfels.optimize_keyframe(np.ones((2, 2), np.float32), np.ones((2, 2, 3), np.float32),
                              np.eye(3), np.eye(4), np.ones((2, 2), np.float32), iters=1)

    np.testing.assert_array_equal(surfels.pts[[0, 2]], pts[[0, 2]])
    assert abs(surfels.pts[1, 0] - pts[1, 0]) > radius
    assert torch.isinf(surfels._voxel_index(radius).query(query)[0]).item()
    assert len(surfels.indices_in_mask(mask, camera, np.eye(4), depth, frame_idx=7)) == 0
    active, tensors = surfels._active_tensors()
    np.testing.assert_array_equal(tensors["means"].cpu(), surfels.pts[active])


def test_gpu_projective_tracking_keeps_pose_when_static_model_is_uncovered(monkeypatch, tensor_device):
    surfels = static_map.StaticSurfelMap(device=tensor_device)
    monkeypatch.setattr(surfels, "_uses_cuda", True)
    depth = np.full((40, 42), 2.0, np.float32)
    points, _ = backproject(depth, np.eye(3))
    normals = np.broadcast_to(np.array([0., 0., -1.], dtype=np.float32), (*depth.shape, 3)).copy()
    surfels.merge_points(points, normals.reshape(-1, 3), np.ones_like(points))
    pose = np.eye(4)
    pose[0, 3] = 3.0

    def no_coverage(_K, _pose, shape):
        return {
            "depth": torch.zeros(shape, device=tensor_device),
            "normal": torch.zeros((*shape, 3), device=tensor_device),
            "alpha": torch.zeros(shape, device=tensor_device),
        }

    monkeypatch.setattr(surfels, "render_full", no_coverage)
    result = surfels.track(depth, np.eye(3), pose, np.ones_like(depth), PoseConfig(), normals_c=normals)
    np.testing.assert_array_equal(result, pose)


def test_projective_tracking_recovers_pose_from_multiple_surface_orientations(monkeypatch, tensor_device):
    shape = (128, 160)
    K = np.array([[85.0, 0.0, 80.0], [0.0, 85.0, 64.0], [0.0, 0.0, 1.0]])
    directions = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    plane_offsets = np.array([-3., -1.0, -0.9])

    def scan(intrinsics, shape, pose):
        rays, _ = backproject(np.ones(shape), intrinsics)
        rays_w = rays @ pose[:3, :3].T
        den = rays_w @ directions.T
        intersections = (plane_offsets - pose[:3, 3] @ directions.T) / np.where(den < -1e-6, den, -1.0)
        intersections[den >= -1e-6] = np.inf
        closest = intersections.argmin(axis=1)
        depth = intersections[np.arange(len(rays)), closest].reshape(shape).astype(np.float32)
        normals = directions[closest] @ pose[:3, :3]
        normals[normals[:, 2] > 0] *= -1.0
        return depth, normals.reshape(*shape, 3).astype(np.float32)

    expected = se3_exp(np.array([0.030, -0.020, 0.025, 0.010, -0.013, 0.006]))
    live_depth, live_normal = scan(K, shape, expected)
    surfels = static_map.StaticSurfelMap(device=tensor_device)
    points, _ = backproject(live_depth[::4, ::4], K * np.array([[0.25], [0.25], [1.0]]))
    surfels.merge_points(points, live_normal[::4, ::4].reshape(-1, 3), np.zeros_like(points))
    monkeypatch.setattr(surfels, "_uses_cuda", True)
    monkeypatch.setattr(static_map, "_PROJECTIVE_POINT_BUDGET", 1_500)

    def render_model(k, pose, hw):
        depth, normal = scan(k, hw, pose)
        return {"depth": torch.as_tensor(depth, device=tensor_device),
                "normal": torch.as_tensor(normal, device=tensor_device),
                "alpha": torch.ones(hw, device=tensor_device)}

    monkeypatch.setattr(surfels, "render_full", render_model)
    actual = surfels.track(torch.as_tensor(live_depth, device=tensor_device), K, np.eye(4),
                           np.ones(shape, dtype=np.float32), PoseConfig(), normals_c=live_normal)
    np.testing.assert_allclose(actual, expected, atol=0.005, rtol=0)


def test_static_insertion_reuses_normals_and_rejects_foreground_and_depth_noise(monkeypatch, tensor_device):
    surfels = static_map.StaticSurfelMap(device=tensor_device)
    surfels.merge_points(np.array([[0., 0., 3.]]), np.array([[0., 0., -1.]]), np.ones((1, 3)))
    depth = np.full((20, 32), 2.0, dtype=np.float32)
    rgb = np.ones((*depth.shape, 3), dtype=np.float32)
    K = np.array([[80.0, 0, 16.0], [0, 80.0, 10.0], [0, 0, 1.0]])
    model = np.asarray([2.09] * 8 + [2.04] * 8 + [0.0] * 8 + [1.85] * 8, dtype=np.float32)
    model = np.broadcast_to(model, depth.shape).copy()
    normals = torch.as_tensor(np.broadcast_to([0.0, 0.0, -1.0], rgb.shape).copy(),
                              dtype=torch.float32, device=tensor_device)

    def reject_regeneration(*_args, **_kwargs):
        pytest.fail("integration recomputed normals instead of using the frame's normals")

    monkeypatch.setattr(static_map, "depth_normals", reject_regeneration)
    inserted = surfels.integrate(depth, rgb, K, np.eye(4), np.ones_like(depth), refine_iters=0,
                                 normals_c=normals, rendered_depth_mask=(model, model > 0))
    assert inserted > 0
    columns = np.rint(surfels.pts[1:, 0] * 40 + 16).astype(int)
    assert columns.min() == 16
    assert columns.max() == 31
    assert np.any(columns < 24) and np.any(columns >= 24)


def test_overlap_and_integration_can_share_a_prewrite_depth_render(monkeypatch):
    surfels = static_map.StaticSurfelMap(device="cpu")
    surfels.merge_points(np.array([[0, 0, 2]]), np.array([[0, 0, -1]]), np.ones((1, 3)))
    depth = np.full((12, 12), 2.0, np.float32)
    K = np.array([[100.0, 0, 6.0], [0, 100.0, 6.0], [0, 0, 1.0]])
    T_wc = np.eye(4)
    rendered = (depth.copy(), np.ones_like(depth, dtype=bool))

    monkeypatch.setattr(surfels, "render_depth_mask", lambda *_args: rendered, raising=False)
    overlap, prewrite_render = surfels.keyframe_overlap_with_render(depth, K, T_wc)
    assert overlap == 1.0 and prewrite_render is rendered

    def unexpected_render(*_args, **_kwargs):
        pytest.fail("overlap or integration rerendered the pre-write static map")

    monkeypatch.setattr(surfels, "render", unexpected_render)
    monkeypatch.setattr(surfels, "render_depth_mask", unexpected_render)
    assert surfels.keyframe_overlap_with_render(depth, K, T_wc, np.zeros_like(depth)) == (1.0, None)
    assert surfels.keyframe_overlap(depth, K, T_wc, rendered_depth_mask=prewrite_render) == 1.0
    assert surfels.integrate(depth, np.ones((12, 12, 3)), K, T_wc, np.ones_like(depth),
                             frame_idx=10, refine_iters=0, rendered_depth_mask=prewrite_render) == 0
    np.testing.assert_array_equal(surfels.last_seen, [10])


def test_candidate_projection_reuses_geometry_with_current_activity(monkeypatch):
    surfels = static_map.StaticSurfelMap(device="cpu")
    pts = np.array([[-0.1, 0, 2], [0, 0, 2], [0.1, 0, 2]], dtype=np.float32)
    nrm = np.array([[0, 0, -1]] * len(pts), dtype=np.float32)
    surfels.merge_points(pts, nrm, np.ones_like(pts))
    depth = np.full((12, 12), 2.0, np.float32)
    mask = np.ones_like(depth, dtype=bool)
    K = np.array([[80.0, 0, 6.0], [0, 80.0, 6.0], [0, 0, 1.0]])
    pose = np.eye(4)
    project_world = static_map.transform
    calls = []

    def counted_transform(T, points):
        calls.append(len(points))
        return project_world(T, points)

    monkeypatch.setattr(static_map, "transform", counted_transform)

    def selected(frame=7):
        return surfels.indices_in_mask(mask, K, pose, depth, frame_idx=frame)

    np.testing.assert_array_equal(selected(), [0, 1, 2])
    surfels.isolate(np.array([0, 1]))
    np.testing.assert_array_equal(selected(), [2])
    surfels.restore(np.array([0]))
    np.testing.assert_array_equal(selected(), [0, 2])
    assert calls == [3]

    surfels.merge_points(pts[1:2], nrm[1:2], np.ones((1, 3)))
    np.testing.assert_array_equal(selected(), [0, 2, 3])
    surfels.remove(np.array([0]))
    np.testing.assert_array_equal(selected(), [1, 2])
    surfels.pts[2, 2] = 3.0
    surfels._invalidate()
    np.testing.assert_array_equal(selected(), [1])
    np.testing.assert_array_equal(selected(frame=8), [1])
    K[0, 2] = 20
    assert len(selected(frame=8)) == 0
    K[0, 2] = 6.0
    pose[2, 3] = 0.1
    assert len(selected(frame=8)) == 0
    assert calls == [3, 4, 3, 3, 3, 3, 3]


def test_integration_reuses_same_projection_for_seen_and_stale_masks(monkeypatch):
    surfels = static_map.StaticSurfelMap(device="cpu")
    pts = np.array([[-0.1, 0, 2], [0, 0, 2], [0.1, 0, 2]], dtype=np.float32)
    nrm = np.array([[0, 0, -1]] * len(pts), dtype=np.float32)
    surfels.merge_points(pts, nrm, np.ones_like(pts))
    depth = np.full((12, 12), 2.0, np.float32)
    K = np.array([[80.0, 0, 6.0], [0, 80.0, 6.0], [0, 0, 1.0]])
    pose = np.eye(4)
    weight = np.zeros_like(depth)
    weight[6, 6] = 1.0
    rendered = (depth.copy(), np.ones_like(depth, dtype=bool))
    project_world = static_map.transform
    calls = []

    def counted_transform(T, points):
        calls.append(len(points))
        return project_world(T, points)

    monkeypatch.setattr(static_map, "transform", counted_transform)
    surfels.integrate(depth, np.ones((12, 12, 3)), K, pose, weight, frame_idx=12, refine_iters=0,
                      rendered_depth_mask=rendered)
    np.testing.assert_array_equal(surfels.last_seen, [0, 12, 0])
    assert calls == [3]



@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_rasterizer_projection_aligns_with_integer_pixels():
    from dylitegs.cuda_rasterizer import SurfelRasterizer, has_cuda_rasterizer

    if not has_cuda_rasterizer():
        pytest.skip("compiled CUDA rasterizer unavailable")
    H, W = 120, 160
    K = np.array([[100.0, 0.0, 75.0], [0.0, 100.0, 55.0], [0.0, 0.0, 1.0]])
    rast = SurfelRasterizer("cuda")
    with torch.no_grad():
        pkg = rast.render(
            torch.tensor([[0.2, -0.1, 2.0]], device="cuda"),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
            torch.tensor([[np.log(0.05), np.log(0.05)]], device="cuda"),
            torch.tensor([[1.0, 1.0, 1.0]], device="cuda"),
            torch.tensor([3.0], device="cuda"),
            K, np.eye(4), (H, W),
        )
    alpha = pkg["alpha"].cpu().numpy()
    ys, xs = np.mgrid[0:H, 0:W]
    cu = float((xs * alpha).sum() / alpha.sum())
    cv = float((ys * alpha).sum() / alpha.sum())
    assert abs(cu - 85.0) < 0.15
    assert abs(cv - 50.0) < 0.15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_surfel_map_zero_bias_self_tracking_and_render_quality():
    from dylitegs.cuda_rasterizer import has_cuda_rasterizer

    if not has_cuda_rasterizer():
        pytest.skip("compiled CUDA rasterizer unavailable")
    H, W = 480, 640
    K = np.array([[540.0, 0.0, 318.5], [0.0, 540.0, 238.5], [0.0, 0.0, 1.0]])
    vv, uu = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(7)
    depth = (2.4 + 0.15 * np.sin(uu / 40.0) * np.cos(vv / 40.0) + rng.normal(0.0, 0.004, (H, W))).astype(np.float32)
    rgb = np.stack([0.4 + 0.3 * np.sin(uu / 9.0), 0.5 + 0.3 * np.cos(vv / 9.0), np.full((H, W), 0.5)], axis=-1).astype(np.float32)
    surfels = static_map.StaticSurfelMap(voxel=0.015, device="cuda")
    w1 = np.ones((H, W), dtype=np.float32)
    surfels.integrate(depth, rgb, K, np.eye(4), w1, frame_idx=0, refine_iters=4)
    T_self = surfels.track(depth, K, np.eye(4), w1, PoseConfig())
    assert np.linalg.norm(T_self[:3, 3]) < 0.005
    r_rgb, _, _ = surfels.render(K, np.eye(4), (H, W))
    psnr = -10.0 * float(np.log10(np.mean((r_rgb - rgb) ** 2)))
    assert psnr >= 24.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_photometric_tracking_recovers_lateral_shift_on_flat_plane():
    from dylitegs.cuda_rasterizer import has_cuda_rasterizer

    if not has_cuda_rasterizer():
        pytest.skip("compiled CUDA rasterizer unavailable")
    H, W = 128, 160
    K = np.array([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]])

    def tex_rgb(xw, yw):
        return np.stack([
            0.5 + 0.4 * np.sin(10.0 * xw) * np.cos(8.0 * yw),
            0.5 + 0.4 * np.cos(9.0 * xw + 7.0 * yw),
            0.5 + 0.3 * np.sin(6.0 * xw - 11.0 * yw),
        ], axis=-1).astype(np.float32)

    vv, uu = np.mgrid[0:H, 0:W]
    z0 = np.full((H, W), 2.0, dtype=np.float32)
    xw0 = (uu - K[0, 2]) * 2.0 / K[0, 0]
    yw0 = (vv - K[1, 2]) * 2.0 / K[1, 1]
    rgb0 = tex_rgb(xw0, yw0)

    surfels = static_map.StaticSurfelMap(voxel=0.015, device="cuda")
    w1 = np.ones((H, W), dtype=np.float32)
    surfels.integrate(z0, rgb0, K, np.eye(4), w1, frame_idx=0, refine_iters=0)

    expected = np.eye(4)
    expected[0, 3] = 0.025
    expected[1, 3] = -0.015
    xw_live = xw0 + expected[0, 3]
    yw_live = yw0 + expected[1, 3]
    rgb_live = tex_rgb(xw_live, yw_live)

    actual = surfels.track(z0, K, np.eye(4), w1, PoseConfig(max_iters=8), iters=8, rgb=rgb_live)
    err = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
    assert err < 0.005, f"photometric lateral tracking error {err:.4f}m >= 0.005m (got {actual[:3, 3]})"
