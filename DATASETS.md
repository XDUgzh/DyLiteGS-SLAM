# Dataset Preparation Guide

DyLiteGS-SLAM evaluates across five complementary RGB-D suites:

1. **Bonn RGB-D Dynamic** (9 sequences, 332--721 frames): deformable motion, dynamic pedestrians, and displaced static objects.
2. **TUM RGB-D** (11 sequences: 5 static + 6 dynamic, 596--3,669 frames): rigid indoor offices, camera rotation, and human motion.
3. **ScanNet** (5 room-scale scenes, 1,787--2,338 frames): long indoor trajectories for memory scalability and static mapping fidelity.
4. **DyTile-Syn** (2 Kubric-rendered sequences: `office_06`, `room_10`): synthetic lifecycle evaluation with exact object-level ground truth and counterfactual rollout supervision.
5. **DynaD435i** (7 real-world hardware sequences, 2,850--5,544 synchronized `640x480` frames at 30 Hz): long-horizon physical validation captured with an Intel RealSense D435i and Xsens MTi-G-710 INS.

Suggested layout keeps all benchmarks under a shared `datasets/` directory alongside the repository (or symlinked there) so all scripts resolve relative roots consistently.

---

## 1. Benchmark Suites & Sequence Lists

| Benchmark | Sequences | Role in Paper | Directory Format |
|---|---|---|---|
| **Bonn RGB-D Dynamic** | `rgbd_bonn_balloon`, `rgbd_bonn_balloon2`, `rgbd_bonn_person_tracking`, `rgbd_bonn_person_tracking2`, `rgbd_bonn_placing_nonobstructing_box`, `rgbd_bonn_placing_nonobstructing_box2`, `rgbd_bonn_placing_nonobstructing_box3`, `rgbd_bonn_synchronous`, `rgbd_bonn_synchronous2` | Dynamic object separation, lifecycle isolation/merging, ATE, VRAM & throughput | `datasets/bonn/<sequence>/{rgb.txt,depth.txt,groundtruth.txt,rgb/,depth/}` |
| **TUM RGB-D Dynamic** | `rgbd_dataset_freiburg3_sitting_static`, `rgbd_dataset_freiburg3_sitting_xyz`, `rgbd_dataset_freiburg3_sitting_rpy`, `rgbd_dataset_freiburg3_walking_static`, `rgbd_dataset_freiburg3_walking_xyz`, `rgbd_dataset_freiburg3_walking_rpy` | Dynamic trajectory accuracy under foreground pedestrians and rotation | `datasets/tum/<sequence>/{rgb.txt,depth.txt,groundtruth.txt,rgb/,depth/}` |
| **TUM RGB-D Static** | `rgbd_dataset_freiburg1_desk`, `rgbd_dataset_freiburg1_desk2`, `rgbd_dataset_freiburg1_room`, `rgbd_dataset_freiburg2_xyz`, `rgbd_dataset_freiburg3_long_office_household` | Static scene generalization, rendering quality, overhead check | `datasets/tum/<sequence>/{rgb.txt,depth.txt,groundtruth.txt,rgb/,depth/}` |
| **ScanNet** | `scene0059_00`, `scene0106_00`, `scene0169_00`, `scene0181_00`, `scene0207_00` | Multi-room interiors, memory bound on 1.8k--2.3k frame sequences | `datasets/scannet/<scene>/{rgb/,depth/,intrinsic.txt,gt_pose.txt}` |
| **DyTile-Syn** | `office_06`, `room_10` | Lifecycle progression (`L0`--`L5`), object-level IDF1/IDSW, counterfactual teacher shards | `datasets/dytile_syn/<scene>/` (generated or prepared via `scripts/build_dytile_syn.py`) |
| **DynaD435i** | `scene_00`, `scene_01`, `scene_02`, `scene_10`, `scene_11`, `scene_20`, `scene_21` | Physical D435i + INS long-horizon robustness (2,850--5,544 frames) | `datasets/dynad435i/<scene>/{rgb.txt,depth.txt,groundtruth.txt,rgb/,depth/,intrinsics.json}` |

---

## 2. Downloading Public Benchmarks

On Linux/macOS, the bundled helper downloads and unpacks Bonn, TUM RGB-D, and Replica directly:

```bash
DATA_ROOT=datasets bash scripts/download_recommended_datasets.sh bonn
DATA_ROOT=datasets bash scripts/download_recommended_datasets.sh tum-dynamic
DATA_ROOT=datasets bash scripts/download_recommended_datasets.sh tum-static
DATA_ROOT=datasets bash scripts/download_recommended_datasets.sh replica
```

ScanNet requires accepting the official ScanNet Terms of Use before downloading raw scans. After downloading, export each sequence (`color/`, `depth/`, `intrinsic/`, `pose/`) into:

```text
datasets/scannet/<scene>/
  rgb/          # frame_*.png or frame_*.jpg
  depth/        # frame_*.png / *.TIFF (millimeter uint16)
  intrinsic.txt # 4x4 camera intrinsic matrix
  gt_pose.txt   # TUM-format or per-frame 4x4 camera-to-world trajectory
```

---

## 3. Expected Directory Structure

```text
datasets/
  bonn/
    rgbd_bonn_balloon/
      rgb.txt
      depth.txt
      groundtruth.txt
      rgb/
      depth/
  tum/
    rgbd_dataset_freiburg3_walking_xyz/
      rgb.txt
      depth.txt
      groundtruth.txt
      rgb/
      depth/
  scannet/
    scene0059_00/
      rgb/
      depth/
      intrinsic.txt
      gt_pose.txt
  dytile_syn/
    office_06/
    room_10/
  dynad435i/
    scene_00/
      rgb.txt
      depth.txt
      groundtruth.txt
      intrinsics.json
      rgb/
      depth/
```

---

## 4. Caching Foundation Perception Outputs

To isolate SLAM controller and seed variance without repeating foundation segmentation, optical flow, and DINOv2 extraction across seeds:

```bash
python scripts/cache_foundation.py \
  --dataset bonn \
  --root datasets/bonn/rgbd_bonn_balloon \
  --out outputs/_foundation_cache/bonn/rgbd_bonn_balloon
```

Cached `.npz` outputs can then be replayed deterministically using `--perception precomputed --mask-dir outputs/_foundation_cache/bonn/rgbd_bonn_balloon`.
