"""End-to-end smoke test of Algorithm 1 on a synthetic scene: static wall + a box moving
laterally. Oracle segmenter/flow stand in for GroundingDINO+SAM2.1 / RAFT."""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.config import load_config  # noqa: E402
from dylitegs.perception import Instance  # noqa: E402
from dylitegs.pipeline import DyLiteGSSLAM  # noqa: E402
from dylitegs.state import Frame  # noqa: E402

H, W = 96, 128
K = np.array([[70.0, 0, 64], [0, 70.0, 48], [0, 0, 1]])
BOX_Z, WALL_Z, SPEED_PX = 1.0, 2.0, 4


def box_x0(t):
    return 30 + SPEED_PX * t


def make_frame(t):
    vv, uu = np.mgrid[0:H, 0:W]
    # relief background constrains all 6 DOF of point-to-plane ICP (camera static at identity)
    depth = (WALL_Z + 0.15 * np.sin(uu / 6.0) * np.cos(vv / 6.0)).astype(np.float32)
    rgb = np.stack([0.3 + 0.2 * np.sin(uu / 7.0), 0.4 + 0.2 * np.cos(vv / 5.0), np.full((H, W), 0.5)], -1)
    x0 = box_x0(t)
    m = np.zeros((H, W), bool); m[30:60, x0:x0 + 30] = True
    bu = uu - x0                                       # box-attached coordinates (relief moves with it)
    depth[m] = (BOX_Z + 0.03 * np.sin(bu[m] / 3.0) + 0.03 * np.cos(vv[m] / 3.0)).astype(np.float32)
    rgb[m] = [0.9, 0.2, 0.1]
    return Frame(t, t / 30.0, rgb.astype(np.float32), depth, K), m


class OracleSeg:
    def __init__(self):
        self.t = 0

    def detect(self, rgb):
        m = np.zeros((H, W), bool); x0 = box_x0(self.t); m[30:60, x0:x0 + 30] = True
        return [Instance(m, 0.9, np.eye(7)[0])]


class OracleFlow:
    def __init__(self):
        self.t = 0

    def bidirectional(self, a, b):
        forward = np.zeros((H, W, 2), np.float32)
        backward = np.zeros_like(forward)
        prev_x, curr_x = box_x0(self.t - 1), box_x0(self.t)
        forward[30:60, prev_x:prev_x + 30, 0] = SPEED_PX
        backward[30:60, curr_x:curr_x + 30, 0] = -SPEED_PX
        return forward, backward


class OracleEvidence:
    """Stand-in for the trained evidence net: dynamic iff 3D motion support is high."""
    def __call__(self, x):
        import torch
        d = (x[:, 6] > 0.2).float()
        return torch.stack([1 - d, torch.zeros_like(d), d], -1) * 0.9 + 0.1 / 3

    def eval(self):
        return self

    def to(self, _):
        return self


def test_pipeline_runs_and_admits_moving_object():
    cfg = load_config(None, {"device": "cpu"})
    seg, flow = OracleSeg(), OracleFlow()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slam = DyLiteGSSLAM(cfg, segmenter=seg, flow=flow, encoder=None, evidence_net=OracleEvidence())
    outs = []
    for t in range(12):
        seg.t = flow.t = t
        f, _ = make_frame(t)
        outs.append(slam.step(f))
    assert all(np.isfinite(o["pose"]).all() for o in outs)
    states = [tr[3] for tr in slam.log["transitions"]]
    assert "Dynamic" in states, slam.log["transitions"]
    assert outs[-1]["n_active"] >= 1
    assert np.linalg.norm(outs[-1]["pose"][:3, 3]) < 0.01                 # static camera is not dragged
    dyn = [r for r in slam.records.values() if r.state.value == "Dynamic"]
    # Box translates more than 5 cm per frame along x at depth BOX_Z.
    x_true = (box_x0(11) + 14.5 - K[0, 2]) / K[0, 0] * BOX_Z
    assert abs(dyn[0].pose[0, 3] - x_true) < 0.03, dyn[0].pose[:3, 3]
    assert outs[-1]["static_gaussians"] > 0
    assert sum(sum(o["actions"]) for o in outs) > 0          # tiles were scheduled
    rgb, dep = slam.compose(K, outs[-1]["pose"], (H, W))
    assert rgb.shape == (H, W, 3) and (dep > 0).mean() > 0.5
