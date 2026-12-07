"""RGB-D sequence loaders (Bonn, TUM RGB-D, Replica, ScanNet, DynaD435i, DyTile-Syn).

All frames are standardized to linear RGB in [0,1] and depth in meters (0 = invalid).
Supports controlled frame-dropping and timestamp-jitter perturbations (Sec. 4.3, Fig. 6).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from .state import Frame


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


_SRGB_U8_TO_LINEAR = srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0).astype(np.float32)


def _read_list(p: Path) -> list[tuple[float, str]]:
    out = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        s = line.split()
        if len(s) >= 2:
            out.append((float(s[0]), s[1]))
    return out


def _associate(a: list[tuple[float, str]], b: list[tuple[float, str]], max_dt: float = 0.03):
    if not a or not b:
        return []
    tb = np.array([t for t, _ in b], dtype=np.float64)
    out = []
    for t, f in a:
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) < max_dt:
            out.append((t, f, b[j][1]))
    return out


def _quat_pose(tx, ty, tz, qx, qy, qz, qw) -> np.ndarray:
    R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = (tx, ty, tz)
    return T


def _interp_gt_pose(t: float, gt_t: np.ndarray, gt_rows: np.ndarray, max_dt: float = 0.06) -> np.ndarray | None:
    """Linear position interpolation + quaternion SLERP at timestamp t (Sec. 4.1)."""
    if len(gt_t) == 0:
        return None
    idx = int(np.searchsorted(gt_t, t))
    if idx == 0:
        return _quat_pose(*gt_rows[0]) if abs(gt_t[0] - t) <= max_dt else None
    if idx >= len(gt_t):
        return _quat_pose(*gt_rows[-1]) if abs(gt_t[-1] - t) <= max_dt else None
    t0, t1 = float(gt_t[idx - 1]), float(gt_t[idx])
    if min(abs(t - t0), abs(t1 - t)) > max_dt and (t1 - t0) > 2 * max_dt:
        return None
    if t1 - t0 < 1e-9:
        return _quat_pose(*gt_rows[idx])
    alpha = float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
    pos = (1.0 - alpha) * gt_rows[idx - 1, :3] + alpha * gt_rows[idx, :3]
    rots = Rotation.from_quat(gt_rows[[idx - 1, idx], 3:7])
    rot = Slerp([0.0, 1.0], rots)([alpha])[0].as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


def apply_timing_perturbation(timestamps: list[float], drop_rate: float = 0.0,
                              jitter_rel: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (kept_indices, perturbed_timestamps) for Fig. 6 / Table 8 experiments.

    Frame dropping removes observations while retaining original timestamps;
    timing jitter perturbs temporal measurements (+/- jitter_rel of nominal interval) monotonically.
    """
    n = len(timestamps)
    ts = np.asarray(timestamps, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if drop_rate > 0.0 and n > 2:
        keep_mask = rng.random(n) >= drop_rate
        keep_mask[0] = True
        kept = np.flatnonzero(keep_mask)
    else:
        kept = np.arange(n, dtype=np.int64)
    ts_kept = ts[kept].copy()
    if jitter_rel > 0.0 and len(ts_kept) > 2:
        dt_nom = float(np.median(np.diff(ts_kept)))
        noise = rng.uniform(-jitter_rel, jitter_rel, size=len(ts_kept)) * dt_nom
        noise[0] = 0.0
        ts_pert = ts_kept + noise
        # Enforce strictly positive intervals (>= 1 ms)
        for k in range(1, len(ts_pert)):
            if ts_pert[k] <= ts_pert[k - 1] + 1e-3:
                ts_pert[k] = ts_pert[k - 1] + 1e-3
        ts_kept = ts_pert
    return kept, ts_kept


def _resize_rgbd_and_k(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
                       target_hw: tuple[int, int] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if target_hw is None or depth.shape == target_hw:
        return rgb, depth, K
    th, tw = int(target_hw[0]), int(target_hw[1])
    oh, ow = depth.shape
    sx, sy = tw / float(ow), th / float(oh)
    rgb_pil = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).resize((tw, th), Image.BILINEAR)
    rgb_out = np.asarray(rgb_pil, dtype=np.float32) / 255.0
    dep_pil = Image.fromarray(depth).resize((tw, th), Image.NEAREST)
    dep_out = np.array(dep_pil, dtype=np.float32, copy=True)
    K_out = K.copy()
    K_out[0, 0] *= sx; K_out[0, 2] *= sx
    K_out[1, 1] *= sy; K_out[1, 2] *= sy
    return rgb_out, dep_out, K_out


class TUMSequence:
    """TUM RGB-D, Bonn RGB-D Dynamic, ScanNet (TUM-exported), and DynaD435i."""

    INTRINSICS = {
        "fr1": (517.3, 516.5, 318.6, 255.3),
        "fr2": (520.9, 521.0, 325.1, 249.7),
        "fr3": (535.4, 539.2, 320.1, 247.6),
        "bonn": (542.822841, 542.576870, 315.593520, 237.756098),
        "dynad435i": (607.732483, 606.670288, 323.046570, 243.135941),
        "scannet": (577.590698, 578.729797, 318.905426, 242.683609),
    }
    DEFAULT_SCALES = {
        "fr1": 5000.0, "fr2": 5000.0, "fr3": 5000.0,
        "bonn": 5000.0, "dynad435i": 1000.0, "scannet": 1000.0,
    }

    def __init__(self, root: str | Path, kind: str | None = None, depth_scale: float | None = None,
                 max_depth: float = 10.0, stride: int = 1,
                 drop_rate: float = 0.0, jitter_rel: float = 0.0, seed: int = 0):
        self.root = Path(root)
        if kind is None:
            name = self.root.name.lower()
            if "freiburg1" in name or "fr1" in name:
                kind = "fr1"
            elif "freiburg2" in name or "fr2" in name:
                kind = "fr2"
            elif "bonn" in name:
                kind = "bonn"
            elif name.startswith("scene0"):
                kind = "scannet"
            elif name.startswith("scene_"):
                kind = "dynad435i"
            else:
                kind = "fr3"
        fx, fy, cx, cy = self.INTRINSICS[kind]
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.scale = float(self.DEFAULT_SCALES[kind] if depth_scale is None else depth_scale)
        self.max_depth = float(max_depth)

        associated = _associate(_read_list(self.root / "rgb.txt"), _read_list(self.root / "depth.txt"))
        source_indices = np.arange(len(associated), dtype=np.int64)[::stride]
        raw_items = associated[::stride]
        kept, ts_pert = apply_timing_perturbation([t for t, _, _ in raw_items], drop_rate, jitter_rel, seed)
        self.items = [(float(ts_pert[k]), raw_items[i][1], raw_items[i][2], float(raw_items[i][0]))
                      for k, i in enumerate(kept)]
        self.source_indices = source_indices[kept]

        self.gt_t = np.zeros(0, dtype=np.float64)
        self.gt_rows = np.zeros((0, 7), dtype=np.float64)
        gtp = self.root / "groundtruth.txt"
        if gtp.exists():
            rows = np.loadtxt(gtp, comments="#")
            if rows.ndim == 1 and rows.size >= 8:
                rows = rows[None, :]
            if rows.ndim == 2 and rows.shape[1] >= 8:
                order = np.argsort(rows[:, 0])
                self.gt_t = rows[order, 0]
                self.gt_rows = rows[order, 1:8]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Frame:
        t_obs, rf, df, t_true = self.items[i]
        rgb = _SRGB_U8_TO_LINEAR[np.asarray(Image.open(self.root / rf).convert("RGB"), dtype=np.uint8)]
        depth = np.asarray(Image.open(self.root / df), np.float32) / self.scale
        depth[(depth < 0.05) | (depth > self.max_depth) | ~np.isfinite(depth)] = 0.0
        gt = _interp_gt_pose(t_true, self.gt_t, self.gt_rows) if len(self.gt_t) else None
        return Frame(i, t_obs, rgb.astype(np.float32), depth.astype(np.float32), self.K.copy(), gt,
                     source_index=int(self.source_indices[i]))


class ReplicaSequence:
    def __init__(self, root: str | Path, fx: float = 600.0, fy: float = 600.0,
                 cx: float = 599.5, cy: float = 339.5, depth_scale: float = 6553.5,
                 stride: int = 1, standardize_640x480: bool = True,
                 drop_rate: float = 0.0, jitter_rel: float = 0.0, seed: int = 0):
        self.root = Path(root)
        rgb_files = sorted((self.root / "results").glob("frame*.jpg"))
        source_indices = np.arange(len(rgb_files), dtype=np.int64)[::stride]
        rgb_all = rgb_files[::stride]
        dep_all = sorted((self.root / "results").glob("depth*.png"))[::stride]
        poses_all = np.loadtxt(self.root / "traj.txt").reshape(-1, 4, 4)[::stride]
        n = min(len(rgb_all), len(dep_all), len(poses_all))
        ts_raw = [k * stride / 30.0 for k in range(n)]
        kept, ts_pert = apply_timing_perturbation(ts_raw, drop_rate, jitter_rel, seed)
        self.rgb = [rgb_all[k] for k in kept]
        self.depth = [dep_all[k] for k in kept]
        self.poses = poses_all[kept]
        self.timestamps = ts_pert
        self.source_indices = source_indices[kept]
        self.K_native = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.scale = float(depth_scale)
        self.target_hw = (480, 640) if standardize_640x480 else None

    def __len__(self) -> int:
        return len(self.rgb)

    def __getitem__(self, i: int) -> Frame:
        srgb = np.array(Image.open(self.rgb[i]).convert("RGB"), dtype=np.float32, copy=True) / 255.0
        d = np.array(Image.open(self.depth[i]), dtype=np.float32, copy=True) / self.scale
        srgb, d, K = _resize_rgbd_and_k(srgb, d, self.K_native, self.target_hw)
        rgb = srgb_to_linear(srgb)
        d[(d < 0.05) | (d > 15.0) | ~np.isfinite(d)] = 0.0
        return Frame(i, float(self.timestamps[i]), rgb.astype(np.float32), d.astype(np.float32), K,
                     self.poses[i].copy(), source_index=int(self.source_indices[i]))


class ScanNetSequence:
    """Supports both TUM-exported ScanNet (rgb.txt/depth.txt) and raw preprocessed ScanNet (intrinsic.txt/gt_pose.txt)."""

    def __init__(self, root: str | Path, stride: int = 1,
                 drop_rate: float = 0.0, jitter_rel: float = 0.0, seed: int = 0):
        self.root = Path(root)
        K_file = self.root / "intrinsic.txt"
        if K_file.is_file():
            K4 = np.loadtxt(K_file)
            self.K = K4[:3, :3].astype(np.float64)
        else:
            fx, fy, cx, cy = TUMSequence.INTRINSICS["scannet"]
            self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=np.float64)

        self._tum_delegate: TUMSequence | None = None
        if (self.root / "rgb.txt").is_file() and (self.root / "depth.txt").is_file():
            self._tum_delegate = TUMSequence(
                self.root, kind="scannet", depth_scale=1000.0, max_depth=10.0,
                stride=stride, drop_rate=drop_rate, jitter_rel=jitter_rel, seed=seed,
            )
            self._tum_delegate.K = self.K.copy()
            return

        rgb_files = sorted((self.root / "rgb").glob("frame_*.*"))
        source_indices = np.arange(len(rgb_files), dtype=np.int64)[::stride]
        rgb_all = rgb_files[::stride]
        dep_all = sorted((self.root / "depth").glob("frame_*.*"))[::stride]
        poses_all = None
        gt_file = self.root / "gt_pose.txt"
        if gt_file.is_file():
            arr = np.loadtxt(gt_file, comments="#")
            if arr.ndim == 1 and arr.size == 8:
                arr = arr[None, :]
            if arr.ndim == 2 and arr.shape[1] >= 8:
                poses_all = np.stack([_quat_pose(*row[1:8]) for row in arr[::stride]], axis=0)
            elif arr.size % 16 == 0:
                poses_all = arr.reshape(-1, 4, 4)[::stride]
            else:
                raise ValueError(f"Unsupported ScanNet gt_pose.txt shape {arr.shape} in {gt_file}")
        n = min(len(rgb_all), len(dep_all))
        if poses_all is not None:
            n = min(n, len(poses_all))
        ts_raw = [k * stride / 30.0 for k in range(n)]
        kept, ts_pert = apply_timing_perturbation(ts_raw, drop_rate, jitter_rel, seed)
        self.rgb = [rgb_all[k] for k in kept]
        self.depth = [dep_all[k] for k in kept]
        self.poses = None if poses_all is None else poses_all[kept]
        self.timestamps = ts_pert
        self.source_indices = source_indices[kept]

    def __len__(self) -> int:
        return len(self._tum_delegate) if self._tum_delegate is not None else len(self.rgb)

    def __getitem__(self, i: int) -> Frame:
        if self._tum_delegate is not None:
            return self._tum_delegate[i]
        srgb = np.array(Image.open(self.rgb[i]).convert("RGB"), dtype=np.float32, copy=True) / 255.0
        d = np.array(Image.open(self.depth[i]), dtype=np.float32, copy=True)
        if d.max() > 50.0:
            d = d / 1000.0
        srgb, d, K = _resize_rgbd_and_k(srgb, d, self.K, (480, 640))
        rgb = srgb_to_linear(srgb)
        d[(d < 0.05) | (d > 10.0) | ~np.isfinite(d)] = 0.0
        gt = None if self.poses is None else self.poses[i].copy()
        return Frame(i, float(self.timestamps[i]), rgb.astype(np.float32), d.astype(np.float32), K, gt,
                     source_index=int(self.source_indices[i]))


class DyTileSynSequence:
    """Loads a synthetic Kubric/DyTile-Syn scene (e.g. room_10, office_06)."""

    def __init__(self, root: str | Path, stride: int = 1, load_gt_instances: bool = True,
                 drop_rate: float = 0.0, jitter_rel: float = 0.0, seed: int = 0):
        self.root = Path(root)
        intr = json.loads((self.root / "camera_intrinsics.json").read_text(encoding="utf-8"))
        self.K = np.asarray(intr["K"], dtype=np.float64)
        self.scale = 1000.0 if intr.get("depth_unit", "mm") == "mm" else 1.0
        self.load_gt_instances = bool(load_gt_instances)

        ann_path = self.root / "annotations.json"
        if ann_path.is_file():
            ann = json.loads(ann_path.read_text(encoding="utf-8"))
            all_meta = ann["frames"]
        else:
            poses_meta = json.loads((self.root / "camera_poses.json").read_text(encoding="utf-8"))["frames"]
            all_meta = [
                {
                    "frame_id": p["frame_id"],
                    "timestamp": p["timestamp"],
                    "rgb_path": f"rgb/{p['frame_id']:06d}.png",
                    "depth_path": f"depth/{p['frame_id']:06d}.png",
                    "camera_to_world_cv": p["T_world_camera"],
                    "objects": [],
                }
                for p in poses_meta
            ]
        source_indices = np.arange(len(all_meta), dtype=np.int64)[::stride]
        frames_meta = all_meta[::stride]
        kept, ts_pert = apply_timing_perturbation([float(f["timestamp"]) for f in frames_meta], drop_rate, jitter_rel, seed)
        self.frames_meta = [frames_meta[k] for k in kept]
        self.timestamps = ts_pert
        self.source_indices = source_indices[kept]

    def __len__(self) -> int:
        return len(self.frames_meta)

    def __getitem__(self, i: int) -> Frame:
        meta = self.frames_meta[i]
        rgb = _SRGB_U8_TO_LINEAR[np.asarray(Image.open(self.root / meta["rgb_path"]).convert("RGB"), dtype=np.uint8)]
        depth = np.asarray(Image.open(self.root / meta["depth_path"]), np.float32) / self.scale
        depth[(depth < 0.05) | (depth > 15.0) | ~np.isfinite(depth)] = 0.0
        gt_pose = np.asarray(meta["camera_to_world_cv"], dtype=np.float64)
        gt_instances = None
        if self.load_gt_instances and meta.get("objects"):
            gt_instances = []
            for ob in meta["objects"]:
                if not ob.get("exists", True):
                    continue
                # Include movable semantic classes + dynamic objects
                cls_name = str(ob.get("class", "movable object")).lower()
                is_dyn = bool(ob.get("is_dynamic_object", False))
                if not is_dyn and cls_name in ("floor", "wall", "whiteboard", "desk", "cabinet", "notepad"):
                    continue
                mp = self.root / ob["mask_path"]
                if not mp.is_file():
                    continue
                m = np.asarray(Image.open(mp)) > 0
                if int(m.sum()) < 200:
                    continue
                gt_instances.append({
                    "id": ob["id"],
                    "label": cls_name,
                    "score": 0.92,
                    "mask": m,
                    "is_dynamic_gt": is_dyn,
                    "gt_object_pose": ob.get("pose"),
                })
        return Frame(i, float(self.timestamps[i]), rgb.astype(np.float32), depth.astype(np.float32), self.K.copy(),
                     gt_pose, gt_instances, source_index=int(self.source_indices[i]))


def open_sequence(dataset: str, root: str | Path, **kw):
    dataset = dataset.lower()
    if dataset in ("tum", "fr1", "fr2", "fr3"):
        kind = dataset if dataset in ("fr1", "fr2", "fr3") else kw.pop("kind", None)
        return TUMSequence(root, kind=kind, **kw)
    if dataset == "bonn":
        return TUMSequence(root, kind=kw.pop("kind", "bonn"), depth_scale=kw.pop("depth_scale", 5000.0), **kw)
    if dataset in ("dynad435i", "uav", "self_captured"):
        return TUMSequence(root, kind=kw.pop("kind", "dynad435i"), depth_scale=kw.pop("depth_scale", 1000.0), max_depth=kw.pop("max_depth", 8.0), **kw)
    if dataset == "replica":
        return ReplicaSequence(root, **kw)
    if dataset == "scannet":
        return ScanNetSequence(root, **kw)
    if dataset in ("dytile_syn", "dytile", "synthetic"):
        return DyTileSynSequence(root, **kw)
    raise ValueError(f"Unknown dataset type: {dataset}")
