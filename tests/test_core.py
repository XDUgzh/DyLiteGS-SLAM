import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.association import association_cost, jsd, register_reentry  # noqa: E402
from dylitegs.config import load_config  # noqa: E402
from dylitegs.controller import CostFeedbackDecoder, controller_loss, tcsr_metric, teacher_action  # noqa: E402
from dylitegs.cuda_rasterizer import SurfelRasterizer  # noqa: E402
from dylitegs.datasets import apply_timing_perturbation  # noqa: E402
from dylitegs.evaluation import PixelDomainAccumulator, evaluate_trajectory, wilson_ci  # noqa: E402
from dylitegs.evidence import dynamic_hit, history_feature, pseudo_label  # noqa: E402
from dylitegs.gaussians import ObjectGaussians, group_tiles  # noqa: E402
from dylitegs.geometry import se3_exp, se3_log, transform  # noqa: E402
from dylitegs.lifecycle import LifecycleManager  # noqa: E402
from dylitegs.models import CfCController, GRUController, GRUDController, ObjectEvidenceNet, n_params  # noqa: E402
from dylitegs.object_pose import refine_pose  # noqa: E402
from dylitegs.pipeline import DyLiteGSSLAM  # noqa: E402
from dylitegs.state import Action, Frame, Lifecycle, ObjectRecord, Observation  # noqa: E402
from dylitegs.static_map import StaticSurfelMap  # noqa: E402
from dylitegs.tile_opt import TileOptimizer, TileTarget  # noqa: E402

CFG = load_config(Path(__file__).resolve().parents[1] / "configs/dylitegs_default.yaml")


def test_param_counts_match_paper():
    assert n_params(ObjectEvidenceNet()) == 1459
    assert n_params(CfCController()) == 17511
    assert n_params(GRUController()) == 17539
    assert 16000 <= n_params(GRUDController()) <= 19000


def test_se3_roundtrip():
    xi = np.array([0.1, -0.2, 0.3, 0.2, -0.1, 0.4])
    assert np.allclose(se3_log(se3_exp(xi)), xi, atol=1e-8)


def test_teacher_prefers_cheapest_within_tolerance():
    c = CFG.controller
    assert teacher_action(np.array([0.1005, 0.2, 0.1]), c) == Action.REUSE   # within 1e-3
    assert teacher_action(np.array([0.5, 0.101, 0.1]), c) == Action.GEOMETRY
    assert teacher_action(np.array([0.5, 0.3, 0.1]), c) == Action.FULL
    assert abs(tcsr_metric(20.6, 100.0, 1.0) - 0.794) < 1e-6


def test_budget_feedback_moves_toward_target():
    dec = CostFeedbackDecoder(CFG.controller, CFG.budget)
    n = np.full(10, 50.0)
    for _ in range(200):
        a = dec.decode(np.tile([0.1, 0.1, 0.8], (10, 1)), n)
        dec.update(a, n)
    assert dec.state.lam > 0
    assert dec.update(np.zeros(0, int), np.zeros(0)) is None      # empty set keeps state


def test_controller_loss_finite():
    lg = torch.randn(4, 8, 3, requires_grad=True)
    y = torch.randint(0, 3, (4, 8))
    L = torch.rand(4, 8, 3) + 0.1
    loss = controller_loss(lg, y, L, CFG.controller, torch.ones(4, 8))
    loss.backward()
    assert torch.isfinite(loss)


def test_history_and_hits():
    r = ObjectRecord(1, Lifecycle.CANDIDATE)
    assert history_feature(r) == 0.0
    r.hist_hits.extend([1, 0, 1])
    assert abs(history_feature(r) - 2 / 3) < 1e-9
    assert dynamic_hit(0.7, 0.25, CFG.evidence) == 1
    assert dynamic_hit(0.7, 0.10, CFG.evidence) == 0
    assert pseudo_label([0.3, 0.3, 0.3], [0.06, 0.07, 0.08], 0.2, CFG.evidence) == 2
    assert pseudo_label([0, 0, 0], [0.01, 0.01, 0.01], 0.9, CFG.evidence) == 0


def test_lifecycle_admission_freeze_recover():
    lm = LifecycleManager(CFG.lifecycle)
    r = ObjectRecord(1, Lifecycle.CANDIDATE)
    o = Observation(mask=np.ones((2, 2), bool))
    dyn = np.array([0.1, 0.1, 0.8])
    for f in range(3):
        lm.on_observation(r, o, dyn, 1, 0.1, f, False)
    assert r.state == Lifecycle.DYNAMIC
    for f in range(3, 8):
        lm.on_unmatched(r, f)
    assert r.state == Lifecycle.FROZEN
    for f in range(8, 10):
        lm.on_observation(r, o, np.array([0.2, 0.2, 0.6]), 0, 0.2, f, False)
    assert r.state == Lifecycle.DYNAMIC


def test_candidate_rejected():
    lm = LifecycleManager(CFG.lifecycle)
    r = ObjectRecord(1, Lifecycle.CANDIDATE)
    for f in range(10):
        lm.on_unmatched(r, f)
    assert r.state == Lifecycle.RETIRED_REJECTED


def test_association_cost_identical_is_low():
    m = np.zeros((20, 20), bool); m[5:15, 5:15] = True
    e = np.ones(384) / np.sqrt(384)
    r = ObjectRecord(1, Lifecycle.DYNAMIC, prototype=e, centroid_w=np.zeros(3), median_depth=1.0,
                     semantic_dist=np.array([1, 0, 0.0]))
    o = Observation(mask=m, embedding=e, centroid_w=np.zeros(3), median_depth=1.0, semantic_dist=np.array([1, 0, 0.0]))
    c, ok = association_cost(r, o, m, CFG.association)
    assert ok and c < 1e-6
    assert abs(jsd(np.array([1, 0.0]), np.array([0, 1.0])) - 1.0) < 1e-6


def _box_points(n=600, seed=0):
    rng = np.random.default_rng(seed)
    pts, nrm = [], []
    for ax in range(3):
        for s in (-1, 1):
            p = rng.uniform(-0.1, 0.1, (n // 6, 3)); p[:, ax] = 0.1 * s
            nn = np.zeros((n // 6, 3)); nn[:, ax] = s
            pts.append(p); nrm.append(nn)
    return np.vstack(pts), np.vstack(nrm)


def test_object_pose_refinement_recovers_motion():
    mu, n = _box_points()
    T_true = se3_exp(np.array([0.02, -0.01, 0.015, 0.03, 0.02, -0.04]))
    x = transform(T_true, mu); nw = n @ T_true[:3, :3].T
    T, _ = refine_pose(np.eye(4), mu, x, nw, CFG.pose)
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 2e-3


def test_reentry_registration():
    p, n = _box_points(1800)
    T_true = se3_exp(np.array([0.3, 0.1, 0.0, 0.0, 0.0, 0.5]))
    q = transform(T_true, p); qn = n @ T_true[:3, :3].T
    T, ok, st = register_reentry(p, n, q, qn, CFG.association)
    assert ok, st
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.02


def test_tiles_and_local_branches_including_deferred_topology():
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(-0.1, 0.1, 300), rng.uniform(-0.1, 0.1, 300), np.zeros(300)], 1)
    g = ObjectGaussians.from_points(pts, np.tile([0, 0, -1.0], (300, 1)), np.full((300, 3), 0.5), spacing=0.01)
    tiles = group_tiles(g.means, 0.08)
    assert sum(len(v) for v in tiles.values()) == 300
    K = torch.tensor([[200.0, 0, 32], [0, 200.0, 32], [0, 0, 1]])
    T_oc = torch.eye(4); T_oc[2, 3] = 1.0
    vv, uu = torch.meshgrid(torch.arange(16, 48), torch.arange(16, 48), indexing="ij")
    pix = torch.stack([uu.flatten(), vv.flatten()], 1).float()
    nrm_t = torch.tile(torch.tensor([0.0, 0.0, -1.0]), (len(pix), 1))
    tgt = TileTarget(pix, torch.full((len(pix), 3), 0.8), torch.full((len(pix),), 1.0), nrm_t, (32, 32))
    opt = TileOptimizer(CFG.local_opt)
    idx = torch.arange(300)
    before = g.clone()
    opt.execute(Action.REUSE, g, idx, T_oc, K, tgt)
    assert torch.equal(before.means, g.means)
    l0 = opt.evaluate(g, idx, T_oc, K, tgt)
    opt.execute(Action.GEOMETRY, g, idx, T_oc, K, tgt)
    assert torch.equal(before.rgb, g.rgb)                 # color fixed in Geometry
    cand = {
        "pts": np.array([[0.0, 0.0, -0.05]], np.float32),
        "normals": np.array([[0.0, 0.0, -1.0]], np.float32),
        "rgb": np.array([[0.8, 0.8, 0.8]], np.float32),
        "sep": np.array([0.04]),
        "conf": np.array([0.90]),
        "support": np.array([2]),
    }
    res = opt.execute(Action.FULL, g, torch.arange(len(g)), T_oc, K, tgt, insert_pts=cand)
    assert res["inserted"] == 1 and len(g) == 301
    assert opt.evaluate(g, torch.arange(len(g)), T_oc, K, tgt) < l0


def test_cuda_or_fallback_rasterizer_and_static_isolation():
    smap = StaticSurfelMap(voxel=0.02, device="cuda" if torch.cuda.is_available() else "cpu")
    H, W = 64, 64
    K = np.array([[80.0, 0, 32], [0, 80.0, 32], [0, 0, 1.0]])
    dep = np.full((H, W), 2.0, np.float32)
    rgb = np.full((H, W, 3), 0.6, np.float32)
    n_ins = smap.integrate(dep, rgb, K, np.eye(4), np.ones((H, W), np.float32), frame_idx=0, refine_iters=2)
    assert n_ins > 0
    r_rgb, r_dep, r_mask = smap.render(K, np.eye(4), (H, W))
    assert r_mask.mean() > 0.3 and np.abs(r_dep[r_mask] - 2.0).mean() < 0.1
    # Test Candidate isolation & rollback
    cand_mask = np.zeros((H, W), bool); cand_mask[20:44, 20:44] = True
    iso_idx = smap.indices_in_mask(cand_mask, K, np.eye(4), dep, tol=0.05)
    assert len(iso_idx) > 0
    n_before = len(smap)
    smap.isolate(iso_idx)
    assert len(smap) == n_before - len(iso_idx)
    smap.restore(iso_idx)
    assert len(smap) == n_before


def test_forced_full_skips_controller_and_evaluation_metrics():
    cfg_ff = load_config(None, {"device": "cpu", "controller": {"kind": "forced_full"}})
    slam = DyLiteGSSLAM(cfg_ff)
    H, W = 64, 64
    K = np.array([[80.0, 0, 32], [0, 80.0, 32], [0, 0, 1.0]])
    f = Frame(0, 0.0, np.full((H, W, 3), 0.5, np.float32), np.full((H, W), 2.0, np.float32), K, np.eye(4))
    out = slam.step(f)
    assert out["pre_action_ms"] == 0.0 and out["controller_ms"] == 0.0

    # Evaluation metrics check
    poses = [se3_exp(np.array([0.01 * k, 0, 0, 0, 0, 0])) for k in range(5)]
    tr = evaluate_trajectory(poses, poses)
    assert tr["success"] and tr["ate_rmse_cm"] < 1e-6
    acc = PixelDomainAccumulator()
    acc.add(np.full((32, 32, 3), 0.5), np.full((32, 32, 3), 0.52))
    s = acc.summary()
    assert s["full_psnr_db"] is not None and 30.0 < s["full_psnr_db"] < 36.0
    lo, hi = wilson_ci(18, 20)
    assert 65.0 < lo < 90.0 < hi <= 100.0
    kept, ts = apply_timing_perturbation([k / 30.0 for k in range(100)], drop_rate=0.3, jitter_rel=0.3, seed=42)
    assert len(kept) < 95 and np.all(np.diff(ts) > 0)


def test_scannet_quat_pose_and_intrinsic_loading(tmp_path):
    from PIL import Image
    from dylitegs.datasets import open_sequence

    sdir = tmp_path / "scene0059_00"
    (sdir / "rgb").mkdir(parents=True)
    (sdir / "depth").mkdir(parents=True)
    Image.new("RGB", (640, 480), (120, 100, 80)).save(sdir / "rgb" / "frame_00000.png")
    Image.fromarray(np.full((480, 640), 2000, dtype=np.uint16)).save(sdir / "depth" / "frame_00000.png")
    K4 = np.diag([577.5, 578.5, 1.0, 1.0])
    K4[0, 2] = 319.5; K4[1, 2] = 239.5
    np.savetxt(sdir / "intrinsic.txt", K4)
    (sdir / "gt_pose.txt").write_text("0.0 1.0 2.0 3.0 0.0 0.0 0.0 1.0\n", encoding="utf-8")

    seq = open_sequence("scannet", sdir)
    assert len(seq) == 1
    f = seq[0]
    assert abs(f.K[0, 0] - 577.5) < 1e-6
    assert abs(float(f.depth.mean()) - 2.0) < 1e-3
    assert np.allclose(f.gt_pose[:3, 3], [1.0, 2.0, 3.0])
