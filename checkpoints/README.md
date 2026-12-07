# Checkpoints

Trained weights generated from `DyTile-Syn` counterfactual teacher rollouts (`scripts/build_dytile_syn.py`):

| File | Model | Params | Produced by |
|---|---|---|---|
| `object_evidence.pt` | `ObjectEvidenceNet` (LayerNorm + 8-32-32-3) | 1,459 | `scripts/train_evidence.py` |
| `tile_cfc.pt` | `CfCController` (H=55, head 55-32-3) | 17,511 | `scripts/train_controller.py --kind cfc` |
| `tile_gru.pt` | `GRUController` (64 states, head 58-32-3) | 17,539 | `scripts/train_controller.py --kind gru` |
| `tile_grud.pt` | `GRUDController` (time-decay GRU) | 17,393 | `scripts/train_controller.py --kind grud` |
| `tile_mlp.pt` | `MLPController` (memoryless baseline) | 11,034 | `scripts/train_controller.py --kind mlp` |

Each controller checkpoint stores `{"state_dict": ..., "feature_stats": {"mean": [...15], "std": [...15]}, "kind": ..., "val_loss": ...}`.
