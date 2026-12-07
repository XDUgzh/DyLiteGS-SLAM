"""Train the tile controller (CfC / GRU / MLP) on DyTile-Syn counterfactual teacher shards.

  python scripts/train_controller.py --train data/dytile/tiles_train.npz \
      --val data/dytile/tiles_val.npz --kind cfc --out checkpoints/tile_cfc.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.config import load_config  # noqa: E402
from dylitegs.models import build_controller, n_params  # noqa: E402
from dylitegs.training import train_controller  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--kind", default="cfc"); ap.add_argument("--out", required=True)
ap.add_argument("--config", default=None); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
cfg = load_config(a.config, {"seed": a.seed, "controller": {"kind": a.kind}})
c = cfg.controller
m = build_controller(c.kind, c.in_dim, c.hidden, c.gru_hidden, c.head_hidden)
print(f"{a.kind}: {n_params(m)} params")
for ep, lt, lv in train_controller(m, a.train, a.val, cfg, a.out, a.device):
    print(f"epoch {ep:3d} train {lt:.4f} val {lv:.4f}")
