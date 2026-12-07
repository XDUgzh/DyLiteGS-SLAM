import warnings

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from dylitegs import association, pipeline
from dylitegs.config import load_config
from dylitegs.gaussians import ObjectGaussians
from dylitegs.geometry import transform, umeyama
from dylitegs.pipeline import DyLiteGSSLAM
from dylitegs.state import Lifecycle, ObjectRecord, Observation


def test_vectorized_fpfh_respects_neighbor_weights_and_histogram_boundaries():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [10., 0., 0.]])
    normals = np.tile([1., 0., 0.], (len(points), 1))
    expected_spfh = np.zeros((4, 33))
    expected_spfh[:3, [5, 27]] = 1
    expected_spfh[:3, 11] = [0., .5, 1.]
    expected_spfh[:3, 21] = [1., .5, 0.]
    expected = expected_spfh.copy()
    expected[:3] += expected_spfh[[1, 0, 1]] / (1. + 1e-6) / np.array([[1.], [2.], [1.]])
    expected[1] += expected_spfh[2] / (1. + 1e-6) / 2
    np.testing.assert_allclose(association._fpfh(points, normals, 1.1, block_size=2), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_batched_ransac_keeps_first_maximum_and_degenerate_sample(device):
    rng = np.random.default_rng(42)
    src = rng.uniform(-.2, .2, (20, 3))
    dst = np.concatenate([src + [.3, .2, .1], src + [-.3, -.2, -.1]])
    corr = np.arange(len(src))
    corr[:7] = [0, 0, 0, 23, 24, 25, 26]
    samples = np.array([[0, 1, 2], [3, 4, 5], [9, 10, 11], [0, 7, 8], [3, 4, 6]])
    tree = cKDTree(dst)
    threshold = .01
    transforms = [umeyama(src[sample], dst[corr[sample]]) for sample in samples]
    scores = [np.count_nonzero(tree.query(transform(T, src))[0] < threshold) for T in transforms]
    assert scores[1] == scores[2] == len(src)
    result = association._ransac_torch(src, dst, corr, samples, threshold, torch.device(device))
    np.testing.assert_allclose(result, transforms[1], atol=1e-10)
    result = association._ransac_torch(src, dst, corr, samples[:1], threshold, torch.device(device))
    np.testing.assert_allclose(result, transforms[0], atol=1e-10)


def test_batched_ransac_can_choose_a_later_hypothesis_after_radius_pruning():
    rng = np.random.default_rng(19)
    src = rng.uniform(-.1, .1, (44, 3))
    dst = src + [.32, -.15, .16]
    corr = np.arange(len(src))
    corr[:8] = 7
    samples = np.array([[0, 1, 2]] * 24 + [[8, 9, 10]] + [[0, 1, 2]] * 16)
    result = association._ransac_torch(src, dst, corr, samples, .01, torch.device("cpu"))
    np.testing.assert_allclose(result, umeyama(src[8:11], dst[8:11]), atol=1e-10)


def test_batched_threshold_scoring_keeps_the_radius_strict():
    dst = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
    queries = torch.tensor([[.1 - 1e-10, 0., 0.], [.1, 0., 0.],
                            [.1 + 1e-10, 0., 0.], [1., 0., .09]], dtype=torch.float64)
    matches = association._threshold_matches(queries, dst, .1)
    assert matches.tolist() == [True, False, False, True]


def test_reentry_rounds_require_a_checkpoint_and_allow_four_frame_retry(monkeypatch):
    cfg = load_config(None, {"device": "cpu"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slam = DyLiteGSSLAM(cfg)
    points = np.array([[0., 0., 1.], [.1, 0., 1.], [0., .1, 1.]])
    normals = np.tile([0., 0., 1.], (len(points), 1))
    recovered_obs = Observation(np.ones((1, 1), bool), points_w=points, normals_w=normals,
                                embedding=np.array([1., 0.]))
    unrelated_obs = Observation(np.zeros((1, 1), bool), points_w=points, normals_w=normals,
                                 embedding=np.array([0., 1.]))
    active = ObjectRecord(1, Lifecycle.DYNAMIC, prototype=recovered_obs.embedding)
    retired = ObjectRecord(2, Lifecycle.RETIRED_LOST, prototype=recovered_obs.embedding)
    slam.records = {1: active, 2: retired}
    slam._next_id = 3
    checked = []

    def register(canon, canon_n, cur, cur_n, cfg, *, device):
        checked.append(cur)
        return np.eye(4), True, {"inliers": len(cur), "coverage": 1., "chamfer": 0.}

    monkeypatch.setattr(pipeline, "register_reentry", register)
    assigned, waiting = slam._associate_reentry([(active, recovered_obs, .1), (None, unrelated_obs, 0.)], 0)
    unrelated = assigned[1][0]
    assert assigned[0][0] is active and not waiting and not checked
    assert slam._reentry_registrations == 0 and slam._reentry_registration_ms == 0
    retired.checkpoint = {
        "pose": np.eye(4),
        "gaussians": ObjectGaussians.from_points(points, normals, np.ones_like(points), device="cpu"),
    }

    assigned, waiting = slam._associate_reentry([(None, recovered_obs, 0.), (unrelated, unrelated_obs, .1)], 1)
    temporary = assigned[0][0]
    assert len(checked) == 1 and checked[0] is recovered_obs.points_w
    assert waiting == {temporary.oid} and retired.reentry_votes == 1
    assert slam._reentry_registrations == 1 and slam._reentry_registration_ms > 0
    for frame in range(1, 5):
        assigned, waiting = slam._associate_reentry([(temporary, recovered_obs, .1), (unrelated, unrelated_obs, .1)], frame)
        assert waiting == {temporary.oid} and retired.reentry_votes == 1
        assert slam._reentry_registrations == 0 and slam._reentry_registration_ms == 0
    assert len(checked) == 1

    assigned, waiting = slam._associate_reentry([(temporary, recovered_obs, .1), (unrelated, unrelated_obs, .1)], 5)
    assert len(checked) == 2 and checked[1] is recovered_obs.points_w
    assert not waiting and assigned[0][0] is retired and retired.state == Lifecycle.DYNAMIC
    assert temporary.oid not in slam.records and assigned[1][0] is unrelated


def test_deferred_candidate_admission_keeps_dynamic_hit_history():
    cfg = load_config(None, {"device": "cpu"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slam = DyLiteGSSLAM(cfg)
    obs = Observation(np.ones((1, 1), bool))
    rec = ObjectRecord(1, Lifecycle.CANDIDATE)
    probs = [0.05, 0.05, 0.90]
    for frame in range(cfg.lifecycle.admit_hits):
        assert slam.lifecycle.on_observation(rec, obs, probs, 1, 0, frame, False,
                                             defer_candidate_admission=True) is None
    assert rec.state == Lifecycle.CANDIDATE
    tr = slam.lifecycle.on_observation(rec, obs, probs, 1, 0, frame + 1, False)
    assert tr.dst == Lifecycle.DYNAMIC
