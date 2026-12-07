"""Verify renewed-motion recovery after static merging (Sec. 4.1.1 & Table 14):
Dynamic -> Frozen -> Retired-Merged (merged into Static-2DGS) -> renewed motion ->
original ID restored to Dynamic and merged static Gaussians cleanly removed from Static-2DGS.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.config import load_config  # noqa: E402
from dylitegs.perception import Instance  # noqa: E402
from dylitegs.pipeline import DyLiteGSSLAM  # noqa: E402
from dylitegs.state import Frame, Lifecycle  # noqa: E402

H, W = 96, 128
K = np.array([[120.0, 0, 64], [0, 120.0, 48], [0, 0, 1.0]])


def make_stop_and_go_frame(t: int, box_x: int):
    vv, uu = np.mgrid[0:H, 0:W]
    depth = (2.2 + 0.15 * np.sin(uu / 6.0) * np.cos(vv / 6.0)).astype(np.float32)
    rgb = np.stack([0.3 + 0.2 * np.sin(uu / 7.0), 0.4 + 0.2 * np.cos(vv / 5.0), np.full((H, W), 0.5)], -1)
    m = np.zeros((H, W), dtype=bool)
    m[28:62, box_x:box_x + 32] = True
    bu = uu - box_x
    depth[m] = (1.1 + 0.04 * np.sin(bu[m] / 3.0) + 0.04 * np.cos(vv[m] / 3.0)).astype(np.float32)
    rgb[m] = [0.85, 0.25, 0.15]
    return Frame(t, t / 30.0, rgb.astype(np.float32), depth, K), m


class StopGoSeg:
    def __init__(self):
        self.mask = None

    def detect(self, rgb, frame=None):
        e = np.ones(384, dtype=np.float32) / np.sqrt(384.0)
        return [Instance(self.mask.copy(), 0.95, np.eye(7, dtype=np.float32)[3], embedding=e)]


class StopGoFlow:
    """Exact box-only bidirectional optical flow between prev_x and cur_x."""
    def __init__(self):
        self.prev_x = 20
        self.cur_x = 20
        self.cur_rgb = None

    def __call__(self, rgb0, rgb1):
        f = np.zeros((H, W, 2), dtype=np.float32)
        dx = float(self.cur_x - self.prev_x)
        if dx == 0.0 or self.cur_rgb is None:
            return f
        if np.allclose(rgb1, self.cur_rgb):
            # Forward flow: prev -> cur (defined on prev box coords)
            f[28:62, self.prev_x:self.prev_x + 32, 0] = dx
        else:
            # Backward flow: cur -> prev (defined on cur box coords)
            f[28:62, self.cur_x:self.cur_x + 32, 0] = -dx
        return f


class StopGoEvidence:
    def __init__(self):
        self.is_moving = True

    def __call__(self, x):
        import torch
        if self.is_moving:
            return torch.tensor([[0.05, 0.05, 0.90]], dtype=torch.float32, device=x.device)
        return torch.tensor([[0.90, 0.05, 0.05]], dtype=torch.float32, device=x.device)

    def eval(self):
        return self

    def to(self, _):
        return self


def test_stop_and_go_static_merge_and_renewed_motion_recovery():
    cfg = load_config(None, {
        "device": "cpu",
        "lifecycle": {
            "admit_hits": 3,
            "admit_window": 5,
            "freeze_low_pd_obs": 3,
            "frozen_merge_hits": 4,
            "min_static_keyframes": 1,
        },
        "pose": {"kf_check_interval": 1, "kf_overlap": 1.01},
        "association": {"reentry_min_inliers": 10, "reentry_min_coverage": 0.15},
    })
    seg, flow, ev = StopGoSeg(), StopGoFlow(), StopGoEvidence()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slam = DyLiteGSSLAM(cfg, segmenter=seg, flow=flow, encoder=None, evidence_net=ev)

    # Phase 1: Object moves -> admitted to Dynamic with oid=1
    ev.is_moving = True
    prev_x = 16
    for t in range(6):
        bx = 16 + 6 * t   # 6 px/frame > 5 cm 3D motion at z=1.1 m
        f, m = make_stop_and_go_frame(t, bx)
        seg.mask = m
        flow.prev_x, flow.cur_x, flow.cur_rgb = prev_x, bx, f.rgb
        slam.step(f)
        prev_x = bx
    assert 1 in slam.records and slam.records[1].state == Lifecycle.DYNAMIC

    # Phase 2: Object stops -> Frozen -> Retired-Merged into Static-2DGS
    ev.is_moving = False
    static_before_merge = len(slam.static)
    stop_x = prev_x
    for t in range(6, 18):
        f, m = make_stop_and_go_frame(t, stop_x)
        seg.mask = m
        flow.prev_x, flow.cur_x, flow.cur_rgb = stop_x, stop_x, f.rgb
        slam.step(f)
        if slam.records[1].state == Lifecycle.RETIRED_MERGED:
            break
    assert slam.records[1].state == Lifecycle.RETIRED_MERGED
    assert slam.records[1].merged_static is not None and len(slam.records[1].merged_static) > 0
    n_merged = len(slam.records[1].merged_static)
    assert len(slam.static) >= static_before_merge + n_merged

    # Phase 3: Object resumes motion from the merged location -> recovers original ID=1 & cleans static map!
    ev.is_moving = True
    prev_x = stop_x
    for k_step, t in enumerate(range(19, 26)):
        bx = stop_x + 6 * (k_step + 1)
        f, m = make_stop_and_go_frame(t, bx)
        seg.mask = m
        flow.prev_x, flow.cur_x, flow.cur_rgb = prev_x, bx, f.rgb
        slam.front.request_refresh()
        slam.step(f)
        prev_x = bx
        if slam.records[1].state == Lifecycle.DYNAMIC:
            break

    assert slam.records[1].state == Lifecycle.DYNAMIC, f"Expected DYNAMIC, got {slam.records[1].state}"
    assert slam.records[1].merged_static is None, "Merged static surfels should be removed upon renewed motion"
    assert len([r for r in slam.records.values() if r.state == Lifecycle.DYNAMIC]) == 1
