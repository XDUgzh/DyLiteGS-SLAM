import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.config import load_config  # noqa: E402
from dylitegs.models import ObjectEvidenceNet, build_controller, load_checkpoint  # noqa: E402
from dylitegs.training import train_controller, train_evidence  # noqa: E402


def _tile_shard(path, n=64, T=8, seed=0):
    r = np.random.default_rng(seed)
    f = r.normal(size=(n, T, 15)).astype(np.float32); f[..., -1] = 1 / 30
    L = r.uniform(0.05, 0.5, (n, T, 3)).astype(np.float32)
    np.savez(path, feats=f, dt=f[..., -1], losses=L, labels=r.integers(0, 3, (n, T)), mask=np.ones((n, T), bool))


def _obj_shard(path, n=64, T=8, seed=0):
    r = np.random.default_rng(seed)
    np.savez(path, feats=r.normal(size=(n, T, 8)).astype(np.float32),
             labels=r.integers(0, 3, (n, T)), mask=r.random((n, T)) > 0.1)


def test_training_loops_save_loadable_checkpoints(tmp_path):
    cfg = load_config(None, {"train": {"ctrl_epochs": 2, "obj_epochs": 2, "batch_size": 32}})
    for s in ("train", "val"):
        _tile_shard(tmp_path / f"t_{s}.npz", seed=0 if s == "train" else 1)
        _obj_shard(tmp_path / f"o_{s}.npz", seed=0 if s == "train" else 1)
    for kind in ("cfc", "gru"):
        m = build_controller(kind)
        h = train_controller(m, tmp_path / "t_train.npz", tmp_path / "t_val.npz", cfg, tmp_path / f"{kind}.pt")
        assert len(h) == 2 and all(np.isfinite(x[2]) for x in h)
        extra = load_checkpoint(build_controller(kind), str(tmp_path / f"{kind}.pt"), kind)
        assert len(extra["feature_stats"]["mean"]) == 15
    h = train_evidence(ObjectEvidenceNet(), tmp_path / "o_train.npz", tmp_path / "o_val.npz", cfg, tmp_path / "ev.pt")
    assert np.isfinite(h[-1][2])
    load_checkpoint(ObjectEvidenceNet(), str(tmp_path / "ev.pt"), "evidence")
