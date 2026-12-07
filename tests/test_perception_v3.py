import numpy as np
import pytest
import torch

from dylitegs.config import PerceptionConfig
from dylitegs.geometry import depth_normals
from dylitegs.perception import Instance, PerceptionFrontEnd, propagate_masks
from dylitegs.state import Frame


def _frame(index, depth=2.0):
    rgb = np.zeros((24, 32, 3), dtype=np.float32)
    depth = np.broadcast_to(np.asarray(depth, dtype=np.float32), rgb.shape[:2]).copy()
    K = np.array([[100, 0, 16], [0, 100, 12], [0, 0, 1]], dtype=np.float64)
    return Frame(index, index / 30.0, rgb, depth, K)


def _mask(frame, columns=slice(8, 18)):
    mask = np.zeros_like(frame.depth, dtype=bool)
    mask[6:14, columns] = True
    return mask


class FixedFlow:
    def __init__(self, shift):
        self.shift = shift
        self.calls = 0

    def bidirectional(self, a, b):
        self.calls += 1
        forward = np.zeros((*b.shape[:2], 2), dtype=np.float32)
        forward[..., 0] = self.shift
        return forward, -forward


def test_static_rgbd_depth_quantization_does_not_become_motion():
    class Segmenter:
        def detect(self, rgb, frame):
            return [Instance(_mask(frame), 0.95, np.array([1.0], dtype=np.float32))]

    front = PerceptionFrontEnd(PerceptionConfig(sam_min_area_px=1), Segmenter(), FixedFlow(0), None)
    front.observe(_frame(0, 3.552), np.eye(4))
    obs, aux = front.observe(_frame(1, 3.5), np.eye(4))

    assert obs[0].motion_support_3d == 0.0
    assert abs(obs[0].median_res3d) < 1e-7
    assert np.max(aux["res_3d"]) == pytest.approx(0.0, abs=1e-6)


def test_motion_regions_require_flow_and_single_step_displacement():
    cfg = PerceptionConfig(motion_min_area_px=20)
    front = PerceptionFrontEnd(cfg, None, None, None)
    frame = _frame(0)
    moving = _mask(frame)
    residual_3d = np.where(moving, 0.1, 0).astype(np.float32)
    valid = np.ones(frame.depth.shape, dtype=bool)
    only_depth_motion = np.where(moving, 2.1, 0).astype(np.float32)
    corroborated_motion = np.where(moving, 2.3, 0).astype(np.float32)

    assert front.motion_regions(only_depth_motion, residual_3d, valid, frame.depth, []) == []
    assert len(front.motion_regions(corroborated_motion, residual_3d, valid, frame.depth, [])) == 1


def test_static_depth_step_does_not_seed_motion_only_candidate():
    prev_depth = np.full((24, 32), 3.552, dtype=np.float32)
    prev_depth[:, :16] = 2.018
    curr_depth = np.full_like(prev_depth, 3.5)
    curr_depth[:, :16] = 2.0
    front = PerceptionFrontEnd(PerceptionConfig(motion_min_area_px=20), None, FixedFlow(1), None)
    front.observe(_frame(0, prev_depth), np.eye(4))
    observations, aux = front.observe(_frame(1, curr_depth), np.eye(4))
    assert aux["res_3d"][12, 16] > 0.05  # depth discontinuity under a one-pixel flow error
    assert observations == []


def test_initial_exclusion_uses_the_same_filtered_detection_as_observe():
    class SingleDetection:
        def detect(self, rgb, frame):
            assert not hasattr(self, "called")
            self.called = True
            return [Instance(_mask(frame), 0.8, np.array([1.0]))]

    front = PerceptionFrontEnd(PerceptionConfig(sam_min_area_px=1), SingleDetection(), None, None)
    frame = _frame(0)
    prepared = front.prepare_frame(frame)
    assert len(prepared.initial_instances) == 1
    obs, _ = front.observe(frame, np.eye(4), prepared=prepared)
    np.testing.assert_array_equal(obs[0].mask, prepared.initial_instances[0].mask)


def test_motion_only_embedding_waits_for_two_consecutive_geometric_matches():
    masks = iter([[_mask(_frame(0))], [_mask(_frame(1))], [], [_mask(_frame(3))]])

    class ScheduledRegions(PerceptionFrontEnd):
        def motion_regions(self, *args, **kwargs):
            return next(masks)

    class Encoder:
        def encode_many(self, rgb, batch):
            return np.repeat(np.eye(1, 384, 7, dtype=np.float32), len(batch), axis=0)

    front = ScheduledRegions(PerceptionConfig(), None, FixedFlow(0), Encoder())
    observations = [front.observe(_frame(i), np.eye(4))[0] for i in range(4)]

    assert observations[0][0].embedding is None
    assert np.argmax(observations[1][0].embedding) == 7
    assert observations[2] == []
    assert observations[3][0].embedding is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_prepared_frame_reuses_flow_and_gpu_normals_across_pose_queries(device):
    frame = _frame(1)
    frame.depth[7:12, 8:14] = 0
    flow = FixedFlow(3)
    front = PerceptionFrontEnd(PerceptionConfig(), None, flow, None, device=device)
    front.observe(_frame(0), np.eye(4))
    prepared = front.prepare_frame(frame)
    residual = front.camera_flow_residual(prepared, np.eye(4))
    _, aux = front.observe(frame, np.eye(4), prepared=prepared)

    assert flow.calls == 1
    assert residual[13, 13] == pytest.approx(3.0, abs=1e-5)
    assert aux["res_3d"][13, 13] == pytest.approx(0.06, abs=1e-5)
    assert aux["res_px"][0, 0] == 0.0
    np.testing.assert_allclose(aux["normals_c"], depth_normals(frame.depth, frame.K), atol=1e-6)
    if device == "cuda":
        assert aux["normals_tensor"].is_cuda and aux["normals_tensor"].dtype == torch.float32
        assert aux["flow"].is_cuda and aux["flow"].dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prepared_frame_propagates_masks_with_zero_border_and_exact_cross():
    frame = _frame(1)
    base, other = _mask(frame, slice(0, 5)), _mask(frame, slice(20, 30))
    other[9, 25] = False
    front = PerceptionFrontEnd(PerceptionConfig(), None, FixedFlow(1.5), None, device="cuda")
    front.observe(_frame(0), np.eye(4))
    prepared = front.prepare_frame(frame)
    warped = front.propagate_previous_masks([base, other], prepared)
    forward = np.zeros((24, 32, 2), np.float32)
    forward[..., 0] = 1.5
    reference = propagate_masks([base, other], forward, -forward)
    np.testing.assert_array_equal(warped, reference)
