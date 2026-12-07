# DyLiteGS-SLAM

**DyLiteGS-SLAM: Memory-Lightweight Object-Persistent Dynamic RGB-D Gaussian SLAM With Canonical Tiles and Budgeted Updates**

Zhenghui Guo<sup>1</sup>, Wei Sun<sup>1</sup>, Ruofei He<sup>2</sup>, Yuanchao Ma<sup>2</sup>  
<sup>1</sup>School of Aerospace Science and Technology, Xidian University &nbsp;|&nbsp; <sup>2</sup>365th Research Institute, Northwestern Polytechnical University

<p align="center">
  <img src="assets/teaser.png" alt="DyLiteGS-SLAM Overview" width="100%"/>
</p>

DyLiteGS-SLAM is an object-persistent, memory-lightweight dynamic RGB-D 2D Gaussian Splatting (2DGS) SLAM framework designed for bounded GPU memory and adaptive compute on single-GPU platforms across both public benchmarks and multi-thousand-frame real-world sensor streams. Across **336 controlled runs on a single 24 GB RTX 4090 GPU**, DyLiteGS-SLAM achieves **100% completion (0 OOM failures)** while consuming **1.83–2.84 GB** online peak VRAM (**0.97–2.18 GB** 3-seed mean).

---

## Key Highlights

- **Open-Vocabulary Hybrid Motion Evidence (`ObjectEvidenceNet`, 1,459 params):** Fuses open-set foundation priors (`GroundingDINO` + `SAM 2.1` or self-contained `Mask R-CNN v2`), bidirectional camera-compensated optical-flow residuals (`RAFT-Small` / `DIS`), depth inconsistency, and `DINOv2` embeddings with causal predict-then-write hit history (`dylitegs/evidence.py`, `dylitegs/perception.py`).
- **Five-State Object Lifecycle With Rollback Isolation:** Tracks foreground entities through `Candidate -> Dynamic -> Frozen -> Retired / Staticized` (`dylitegs/lifecycle.py`), equipped with depth-verified rollback isolation (`dylitegs/static_map.py`) and multi-cue Hungarian + `FPFH + RANSAC + ICP` re-entry (`dylitegs/association.py`) to merge settled objects cleanly into the static map without ghosting.
- **0.08 m Canonical Object Voxel Tiles:** Models dynamic objects as compact rigid `SE(3)`-tracked local 2D surfel tiles (`dylitegs/gaussians.py`, `dylitegs/object_pose.py`), decoupling dynamic memory from sequence duration `T`.
- **Dual-Budgeted Temporal Scheduling (`CfCController`, 17,511 params):** Uses a closed-form continuous-time (`CfC`) recurrent policy under target action cost `B = 0.206` (`dylitegs/models.py`, `dylitegs/controller.py`) to allocate `Reuse`, `Geometry`, or `Full` tile updates (`dylitegs/tile_opt.py`).

<p align="center">
  <img src="assets/architecture.png" alt="DyLiteGS-SLAM Architecture" width="100%"/>
</p>

---

## Quantitative Summary (Single 24 GB RTX 4090)

| Benchmark | Mode / Scope | ATE RMSE ↓ (cm) | Fit PSNR ↑ (dB) | E2E Speed ↑ (FPS) | Peak VRAM ↓ (GB) | Comp. |
|---|---|---|---|---|---|---|
| **Bonn RGB-D Dynamic** (9 seqs) | Online `s0` | **3.17** | 25.00 | **3.91** | **1.83** | 9/9 |
| **Bonn RGB-D Dynamic** (9 seqs) | 3-seed mean (`Med: 3.10`) | 3.17 | 25.03 | 4.88 | 0.97 | 27/27 |
| **TUM RGB-D Static-5** | Online `s0` / 3-seed | 5.61 / **5.49** | — | — | — | 5/5 / 15/15 |
| **TUM RGB-D All-11** (5 Stat + 6 Dyn) | Online `s0` / 3-seed (`Med: 2.31`) | 7.58 / 7.03 | 23.42 / **23.54** | **3.30** / 4.56 | **1.88** / 1.10 | 11/11 / 33/33 |
| **ScanNet** (5 scenes) | Online `s0` / 3-seed (`Med: 13.63`) | 23.77 / 21.61 | **23.87** / 23.78 | **3.69** / 4.62 | **2.24** / 1.60 | 5/5 / 15/15 |
| **DynaD435i** (7 seqs, 2,850–5,544 frames) | Online `s0` (`Max: 3.59 GB`) | 92.67 | 16.03 | 3.90 | **2.84** | 7/7 |
| **DynaD435i** (7 seqs, D435i+INS) | 3-seed mean | 96.60 | 16.47 | 4.49 | 2.18 | 21/21 |

- **Lifecycle Progression on DyTile-Syn (`L0 -> L5`):** Cuts ID switches by **91.6%** (`171.7 -> 14.5`) and reaches `35.93%` IDF1 / `49.9%` recall (`29.2%` short-occlusion recovery).
- **Bounded-Motion Physical Accuracy (`DynaD435i`):** Achieves `15.35 cm` ATE (`19.32 dB` Fit PSNR) on `scene_10` and a benchmark-best `21.23 cm` ATE on `scene_20`.

---

## Installation

### 1. Environment & Core Package

Linux with an NVIDIA CUDA GPU is recommended for full 2DGS rasterization speed; a vectorized PyTorch CPU/CUDA fallback in `dylitegs/cuda_rasterizer.py` also allows running unit tests and lightweight evaluations without compiling CUDA extensions.

```bash
conda create -n dylitegs python=3.10 -y
conda activate dylitegs

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Clone and install DyLiteGS-SLAM
git clone https://github.com/XDUgzh/DyLiteGS-SLAM.git
cd DyLiteGS-SLAM
pip install -e ".[eval,test]"
```

### 2. Build the 2D Surfel CUDA Rasterizer (Recommended on CUDA Hosts)

```bash
pip install --no-build-isolation -e submodules/diff-surfel-rasterization
```

GLM C++ headers required by `nvcc` are bundled under `submodules/diff-surfel-rasterization/third_party/glm/`. `dylitegs/cuda_rasterizer.py` automatically detects either an editable/site-packages install or a local `submodules/diff-surfel-rasterization/build/lib*` build directory.

### 3. Optional Foundation Perception Backends (`--perception foundation`)

- `--perception torchvision` works out of the box using `torchvision` (`Mask R-CNN v2` + `RAFT-Small`) and `OpenCV`.
- For `--perception foundation` (`GroundingDINO` + `SAM 2.1` + `RAFT-Small` + `DINOv2`), install `GroundingDINO` and `sam2` from their official repositories and ensure `torch.hub` access for `facebookresearch/dinov2` (`dinov2_vits14`).

---

## Verification & Unit Tests

Run the unit test suite (`62 passed, 21 skipped` on CPU-only hosts; full GPU coverage executes CUDA registration tests automatically when CUDA is available):

```bash
python -m pytest -q tests
```

---

## Quick Start & Reproduction

### 1. Prepare Datasets

See [DATASETS.md](DATASETS.md) for benchmark formats, folder layouts, and download scripts for Bonn, TUM RGB-D, ScanNet, `DyTile-Syn`, and `DynaD435i`.

### 2. Run DyLiteGS-SLAM

```bash
# Self-contained perception (torchvision Mask R-CNN v2 + RAFT-Small)
python scripts/run_slam.py \
  --dataset bonn \
  --root datasets/bonn/rgbd_bonn_balloon \
  --perception torchvision \
  --controller cfc \
  --budget 0.206 \
  --out outputs/bonn_balloon_s0 \
  --seed 0

# Strictly online foundation perception (GroundingDINO + SAM 2.1 + RAFT-Small + DINOv2)
python scripts/run_slam.py \
  --dataset bonn \
  --root datasets/bonn/rgbd_bonn_balloon \
  --perception foundation \
  --controller cfc \
  --budget 0.206 \
  --out outputs/bonn_balloon_online_s0 \
  --seed 0
```

### 3. Cache Foundation Masks & Aggregate Multi-Seed Metrics

```bash
# Optional: precompute foundation masks/flow/DINOv2 features for deterministic multi-seed ablations
python scripts/cache_foundation.py \
  --dataset bonn \
  --root datasets/bonn/rgbd_bonn_balloon \
  --out outputs/_foundation_cache/bonn/rgbd_bonn_balloon

python scripts/run_slam.py \
  --dataset bonn \
  --root datasets/bonn/rgbd_bonn_balloon \
  --perception precomputed \
  --mask-dir outputs/_foundation_cache/bonn/rgbd_bonn_balloon \
  --controller cfc \
  --out outputs/bonn_balloon_s1 \
  --seed 1

# Aggregate per-sequence summaries & statistical CIs
python scripts/evaluate_run.py \
  --runs outputs/bonn_*_s* \
  --out outputs/bonn_summary.json \
  --per-seq-csv outputs/bonn_per_seq.csv
```

### 4. Retrain `ObjectEvidenceNet` and Temporal Controllers (`DyTile-Syn`)

Pretrained paper checkpoints are included under `checkpoints/` (281 KB total; see [checkpoints/README.md](checkpoints/README.md)):
`object_evidence.pt` (1,459 params), `tile_cfc.pt` (17,511 params), `tile_gru.pt` (17,539 params), `tile_grud.pt` (17,393 params), and `tile_mlp.pt` (11,034 params).

```bash
python scripts/build_dytile_syn.py --scenes datasets/dytile_syn/room_10 datasets/dytile_syn/office_06 --out-dir data/dytile_shards --device cuda
python scripts/train_evidence.py --train data/dytile_shards/objects_train.npz --val data/dytile_shards/objects_val.npz --out checkpoints/object_evidence.pt --device cuda
python scripts/train_controller.py --train data/dytile_shards/tiles_train.npz --val data/dytile_shards/tiles_val.npz --kind cfc --out checkpoints/tile_cfc.pt --device cuda
```

---

## Repository Structure

```text
DyLiteGS-SLAM/
├── assets/                          # README visual overview & architecture figures
├── checkpoints/                     # Pretrained lightweight evidence & controller checkpoints
├── configs/dylitegs_default.yaml    # Default hyperparameters matching the manuscript
├── dylitegs/                        # Core SLAM package
│   ├── backends/                    # Foundation perception & cache loaders (GroundingDINO/SAM2/RAFT/DINOv2)
│   ├── association.py               # Multi-cue Hungarian association & FPFH+RANSAC+ICP re-entry
│   ├── config.py                    # YAML & CLI configuration dataclasses
│   ├── controller.py                # Cost-feedback decoder, feature normalization, TCSR policy
│   ├── cuda_rasterizer.py           # CUDA diff_surfel_rasterization wrapper + PyTorch fallback
│   ├── datasets.py                  # Bonn, TUM, Replica, ScanNet, DynaD435i, DyTile-Syn loaders
│   ├── evaluation.py                # SE(3) ATE/RPE, PenATE, PSNR/SSIM/LPIPS/Depth L1, statistical CIs
│   ├── evidence.py                  # ObjectEvidenceNet, causal hit history, pseudo-labeling
│   ├── gaussians.py                 # Oriented 2D Gaussian surfels & 0.08 m canonical voxel tiles
│   ├── geometry.py                  # SE(3) transforms, projection & backprojection
│   ├── lifecycle.py                 # 5-state Candidate/Dynamic/Frozen/Retired/Staticized state machine
│   ├── models.py                    # CfC, GRU, GRU-D, MLP, and Evidence neural modules
│   ├── object_pose.py               # Constant-velocity twist & Huber IRLS Gauss-Newton refinement
│   ├── perception.py                # Flow propagation, camera-compensated residual & evidence extraction
│   ├── pipeline.py                  # End-to-end online DyLiteGS-SLAM pipeline
│   ├── state.py                     # Frame, Observation, TileState, ObjectRecord definitions
│   ├── static_map.py                # Static-2DGS background map & rollback-capable isolation
│   ├── tile_opt.py                  # Reuse / Geometry / Full local tile optimizer
│   └── visual_odometry.py           # Hybrid RGB-D SIFT/PnP visual odometry initialization & fallback
├── scripts/                         # Training, running, foundation caching & evaluation CLIs
├── submodules/
│   └── diff-surfel-rasterization/   # Vendored 2DGS CUDA surfel rasterizer + GLM headers
├── tests/                           # 14 unit test modules (CPU & CUDA)
├── DATASETS.md                      # Dataset preparation guide
├── pyproject.toml                   # Package metadata and dependencies
└── requirements.txt                 # Pip requirements list
```

---

## License & Third-Party Notices

- A standalone top-level license file for the `dylitegs/` codebase has not yet been assigned by the authors; please check with the repository owners regarding licensing terms beyond academic research reference.
- `submodules/diff-surfel-rasterization/` is redistributed under Inria's non-commercial research license ([submodules/diff-surfel-rasterization/LICENSE.md](submodules/diff-surfel-rasterization/LICENSE.md)), building upon [2DGS](https://github.com/hbb1/diff-surfel-rasterization) and [4DTAM](https://muskie82.github.io/4dtam/).
- Bundled GLM headers (`submodules/diff-surfel-rasterization/third_party/glm/`) remain under [copying.txt](submodules/diff-surfel-rasterization/third_party/glm/copying.txt).

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{guo2026dylitegs,
  title   = {DyLiteGS-SLAM: Memory-Lightweight Object-Persistent Dynamic RGB-D Gaussian SLAM With Canonical Tiles and Budgeted Updates},
  author  = {Guo, Zhenghui and Sun, Wei and He, Ruofei and Ma, Yuanchao},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2026},
  note    = {Manuscript under review; code released at https://github.com/XDUgzh/DyLiteGS-SLAM}
}
```

## Acknowledgements

This work was supported in part by the National Natural Science Foundation of China under Grant 62371375. We thank the authors of [2DGS](https://github.com/hbb1/diff-surfel-rasterization), [4DTAM](https://muskie82.github.io/4dtam/), [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [SAM 2](https://github.com/facebookresearch/sam2), [RAFT](https://github.com/princeton-vl/RAFT), and [DINOv2](https://github.com/facebookresearch/dinov2) for making their implementations publicly available.
