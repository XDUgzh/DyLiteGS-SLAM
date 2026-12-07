import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dylitegs import evaluation


def test_accumulators_share_lpips_model(monkeypatch):
    loads = []

    class Model:
        def to(self, device):
            loads.append(str(device))
            return self

        def eval(self):
            return self

        def __call__(self, first, second, normalize):
            assert normalize is False
            return (first - second).abs().mean()

    monkeypatch.setitem(sys.modules, "lpips", SimpleNamespace(LPIPS=lambda net: Model()))
    cache = getattr(evaluation, "_lpips_model", None)
    if cache is not None:
        cache.cache_clear()
    try:
        rgb = np.full((12, 12, 3), 0.5, dtype=np.float32)
        for _ in range(2):
            accumulator = evaluation.PixelDomainAccumulator()
            accumulator.add(rgb, rgb)
            assert accumulator.summary()["lpips"] == 0.0
        assert loads == ["cpu"]
    finally:
        if cache is not None:
            cache.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ssim_uses_requested_cuda_device_and_matches_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "lpips", None)
    evaluation._lpips_model.cache_clear()
    try:
        original = evaluation._ssim_map_torch
        devices = []

        def record_device(first, second):
            devices.append((first.device.type, second.device.type))
            return original(first, second)

        monkeypatch.setattr(evaluation, "_ssim_map_torch", record_device)
        rng = np.random.default_rng(2)
        target = rng.uniform(0.2, 0.8, (20, 20, 3))
        rendered = target + rng.normal(0, 0.01, target.shape)
        dynamic = target[:, :, 0] > 0.5
        cpu = evaluation.PixelDomainAccumulator()
        gpu = evaluation.PixelDomainAccumulator()
        cpu.add(rendered, target, dynamic_mask=dynamic)
        gpu.add(rendered, target, dynamic_mask=dynamic, device="cuda")
        assert devices == [("cpu", "cpu"), ("cuda", "cuda")]
        for field in ("full_ssim", "static_ssim", "dynamic_ssim"):
            assert gpu.summary()[field] == pytest.approx(cpu.summary()[field], abs=2e-5)
    finally:
        evaluation._lpips_model.cache_clear()
