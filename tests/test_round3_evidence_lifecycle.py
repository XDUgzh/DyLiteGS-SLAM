import numpy as np
import pytest
import torch

from dylitegs.config import EvidenceConfig, LifecycleConfig
from dylitegs.controller import FeatureNormalizer
from dylitegs.evidence import EvidenceRecognizer
from dylitegs.lifecycle import LifecycleManager
from dylitegs.state import Lifecycle, ObjectRecord, Observation


class CapturingEvidence(torch.nn.Module):
    def forward(self, normalized):
        self.normalized = normalized.detach().cpu().numpy()[0]
        return normalized.new_tensor([[0.1, 0.2, 0.7]])


def test_degenerate_semantic_confidence_does_not_dominate_motion():
    expected_mean = np.array([0.92, 0.0, 0.0, 0.0, 0, 0, 0, 0], dtype=np.float32)
    original_std = np.array([8.629e-6, 0.001, 0.01, 1, 1, 1, 1, 1], dtype=np.float32)
    network = CapturingEvidence()
    recognizer = EvidenceRecognizer(network, EvidenceConfig(), normalizer=FeatureNormalizer(expected_mean, original_std))
    record = ObjectRecord(1, Lifecycle.CANDIDATE)
    for confidence in (0.25, 0.92, 0.998):
        obs = Observation(np.ones((4, 4), bool), semantic_conf=confidence, flow_res=500.0, depth_res=0.10)
        recognizer.predict(record, obs)
        np.testing.assert_allclose(network.normalized[:3], [0.0, 6.0, 2.0])
    assert original_std[0] < 1e-4


@pytest.mark.parametrize("level", (1, 2))
def test_early_lifecycle_modes_admit_and_retire_without_frozen_holding(level):
    manager = LifecycleManager(LifecycleConfig(level=level))
    record = ObjectRecord(1, Lifecycle.CANDIDATE)
    obs = Observation(np.ones((4, 4), bool))
    for frame in range(3):
        manager.on_observation(record, obs, [0.1, 0.1, 0.8], 1, 0.0, frame, False)
    assert record.state is Lifecycle.DYNAMIC
    assert manager.on_unmatched(record, 3).dst is Lifecycle.RETIRED_LOST


@pytest.mark.parametrize("level", (3, 4))
def test_frozen_holding_without_static_merge(level):
    manager = LifecycleManager(LifecycleConfig(level=level))
    record = ObjectRecord(1, Lifecycle.DYNAMIC)
    for frame in range(5):
        manager.on_unmatched(record, frame)
    assert record.state is Lifecycle.FROZEN
    obs = Observation(np.ones((4, 4), bool))
    for frame in range(5, 40):
        manager.on_observation(record, obs, [0.95, 0.04, 0.01], 0, 0, frame, True)
    assert record.state is Lifecycle.FROZEN
