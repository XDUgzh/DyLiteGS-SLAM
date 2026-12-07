"""Train the object evidence network on causal tracklet shards.

  python scripts/train_evidence.py --train data/dytile/objects_train.npz \
      --val data/dytile/objects_val.npz --out checkpoints/object_evidence.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.config import load_config  # noqa: E402
from dylitegs.models import ObjectEvidenceNet  # noqa: E402
from dylitegs.training import train_evidence  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--config", default=None)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
cfg = load_config(a.config, {"seed": a.seed})
for ep, lt, lv in train_evidence(ObjectEvidenceNet(), a.train, a.val, cfg, a.out, a.device):
    print(f"epoch {ep:3d} train {lt:.4f} val {lv:.4f}")
