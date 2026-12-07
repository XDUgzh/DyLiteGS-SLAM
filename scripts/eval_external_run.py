"""Unified evaluator for external SLAM baselines matching DyLiteGS-SLAM's exact schema.

Computes:
  - SE(3) & optional Sim(3) ATE (RMSE / mean / median / max), camera coverage R_traj,
    end-to-end drift, and RPE translation (cm/frame) & rotation (deg/frame)
  - Dual-domain rendering metrics (Full-Image vs Static-Background vs Dynamic-Foreground
    PSNR/SSIM/Depth-L1 + optional LPIPS) when rendered RGB/depth frames are supplied
  - Unified resource summary (E2E wall-clock ms/frame, FPS, Peak VRAM GB, Map Storage MB)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.datasets import open_sequence, srgb_to_linear  # noqa: E402
from dylitegs.evaluation import PixelDomainAccumulator, evaluate_trajectory  # noqa: E402
from dylitegs.geometry import umeyama  # noqa: E402


def _load_traj_tum(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Load TUM timestamps and poses, and count rows with non-finite values."""
    rows = []
    nonfinite = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        vals = [float(x) for x in s.split()]
        if len(vals) >= 8:
            if np.isfinite(vals[:8]).all():
                rows.append(vals[:8])
            else:
                nonfinite += 1
    if not rows:
        return np.zeros(0), np.zeros((0, 4, 4)), nonfinite
    arr = np.asarray(rows, dtype=np.float64)
    ts = arr[:, 0]
    poses = np.repeat(np.eye(4)[None], len(arr), axis=0)
    poses[:, :3, 3] = arr[:, 1:4]
    poses[:, :3, :3] = Rotation.from_quat(arr[:, 4:8]).as_matrix()
    return ts, poses, nonfinite


def _associate_by_timestamp(
    seq_ts: list[float],
    seq_gt: list[np.ndarray | None],
    est_ts: np.ndarray,
    est_poses: np.ndarray,
    max_dt: float = 0.05,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    target = np.asarray(seq_ts, dtype=np.float64)
    unique_times, source_indices = np.unique(est_ts, return_index=True)
    if len(unique_times) == len(target) and len(est_ts) == len(target) and np.all(np.abs(est_ts - target) < 1e-3):
        return [p for p in est_poses], seq_gt
    left = np.searchsorted(unique_times, target - max_dt, side="left")
    right = np.searchsorted(unique_times, target + max_dt, side="right")
    candidates = sorted(
        (abs(float(unique_times[j] - t)), i, int(source_indices[j]))
        for i, t in enumerate(target)
        for j in range(int(left[i]), int(right[i]))
    )
    aligned_est: list[np.ndarray | None] = [None] * len(target)
    used_estimates = set()
    for _, i, j in candidates:
        if aligned_est[i] is None and j not in used_estimates:
            aligned_est[i] = est_poses[j]
            used_estimates.add(j)
    return aligned_est, seq_gt


def _compute_rpe(est_poses: list[np.ndarray | None], gt_poses: list[np.ndarray | None]) -> tuple[float, float]:
    trans_errs, rot_errs = [], []
    prev = None
    for pe, pg in zip(est_poses, gt_poses):
        if pe is not None and pg is not None and np.isfinite(pe).all() and np.isfinite(pg).all():
            if prev is not None:
                pe0, pg0 = prev
                d_est = np.linalg.inv(pe0) @ pe
                d_gt = np.linalg.inv(pg0) @ pg
                err = np.linalg.inv(d_gt) @ d_est
                trans_errs.append(float(np.linalg.norm(err[:3, 3]) * 100.0))
                tr = np.clip((np.trace(err[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
                rot_errs.append(float(np.degrees(np.arccos(tr))))
            prev = (pe, pg)
        else:
            prev = None
    if not trans_errs:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(np.square(trans_errs)))), float(np.sqrt(np.mean(np.square(rot_errs))))


def _eval_sim3_ate(est_poses: list[np.ndarray | None], gt_poses: list[np.ndarray | None]) -> float:
    pairs = [
        (e[:3, 3], g[:3, 3]) for e, g in zip(est_poses, gt_poses)
        if e is not None and g is not None and np.isfinite(e).all() and np.isfinite(g).all()
    ]
    if len(pairs) < 3:
        return float("nan")
    ep = np.stack([p[0] for p in pairs], 0)
    gp = np.stack([p[1] for p in pairs], 0)
    T = umeyama(ep, gp, with_scale=True)
    aligned = ep @ T[:3, :3].T + T[:3, 3]
    return float(np.sqrt(np.mean(np.sum((aligned - gp) ** 2, axis=1))) * 100.0)


def _indexed_render_pairs(index_path, rgb_dir, depth_dir, frame_count):
    pairs = []
    observed = set()
    with index_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            index = int(row["frame_index"])
            if index in observed or not 0 <= index < frame_count:
                raise ValueError(f"Duplicate or out-of-range render frame_index {index}")
            observed.add(index)
            rgb_name = row.get("rgb_file") or row.get("file")
            depth_name = row.get("depth_file")
            if not rgb_name or Path(rgb_name).name != rgb_name:
                raise ValueError(f"Invalid render RGB filename for frame_index {index}")
            rgb_path = rgb_dir / rgb_name
            depth_path = None
            scale = None
            if depth_name:
                if depth_dir is None or Path(depth_name).name != depth_name:
                    raise ValueError(f"Invalid render depth filename for frame_index {index}")
                depth_path = depth_dir / depth_name
                scale = float(row.get("depth_scale") or 1000.0)
                if not math.isfinite(scale) or scale <= 0.0:
                    raise ValueError(f"Invalid depth_scale for frame_index {index}")
            if not rgb_path.is_file() or (depth_path is not None and not depth_path.is_file()):
                raise FileNotFoundError(f"Indexed render missing for frame_index {index}")
            stamp = row.get("timestamp")
            timestamp = float(stamp) if stamp else None
            if timestamp is not None and not math.isfinite(timestamp):
                raise ValueError(f"Invalid render timestamp for frame_index {index}")
            pairs.append((index, rgb_path, depth_path, scale, timestamp))
    return sorted(pairs, key=lambda pair: pair[0])


def _evaluate_renders(
    seq,
    render_dir: Path,
    render_depth_dir: Path | None,
    dyn_mask_dir: Path | None,
    static_only_method: bool,
    device: str,
    render_index: Path | None = None,
) -> dict[str, float | None]:
    acc = PixelDomainAccumulator()
    rgb_files = sorted(render_dir.glob("*.png")) + sorted(render_dir.glob("*.jpg"))
    if not rgb_files and render_index is None:
        return {}
    dep_files = sorted(render_depth_dir.glob("*.png")) if render_depth_dir and render_depth_dir.is_dir() else []
    mask_files = sorted(dyn_mask_dir.glob("*.png")) if dyn_mask_dir and dyn_mask_dir.is_dir() else []
    if render_index is not None:
        pairs = _indexed_render_pairs(render_index, render_dir, render_depth_dir, len(seq))
        if not pairs:
            raise ValueError("Render frame index is empty")
        mask_by_index = {int(p.stem): p for p in mask_files if p.stem.isdecimal()}
    else:
        step = max(1, len(seq) // max(len(rgb_files), 1))
        pairs = [(min(k * step, len(seq) - 1), rp, dep_files[k] if k < len(dep_files) else None, None, None)
                 for k, rp in enumerate(rgb_files)]
    for k, (idx, rp, depth_path, scale, timestamp) in enumerate(pairs):
        f = seq[idx]
        if timestamp is not None and abs(timestamp - f.timestamp) > 1e-3:
            raise ValueError(f"Render timestamp {timestamp} does not match frame_index {idx}: {f.timestamp}")
        target_size = (f.rgb.shape[1], f.rgb.shape[0])
        with Image.open(rp) as image:
            rgb = image.convert("RGB")
            if rgb.size != target_size:
                rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
            rrgb = srgb_to_linear(np.asarray(rgb, np.float32) / 255.0)
        rdep = None
        if depth_path is not None:
            with Image.open(depth_path) as image:
                if image.size != target_size:
                    image = image.resize(target_size, Image.Resampling.NEAREST)
                d_raw = np.asarray(image, np.float32)
            if scale is not None:
                rdep = d_raw / scale
            else:
                rdep = d_raw / 1000.0 if d_raw.max() > 50.0 else d_raw
        dmask = None
        mask_file = mask_by_index.get(idx) if render_index is not None else (
            mask_files[k] if k < len(mask_files) else None)
        if mask_file is not None:
            with Image.open(mask_file) as image:
                image = image.convert("L")
                if image.size != target_size:
                    image = image.resize(target_size, Image.Resampling.NEAREST)
                dmask = np.asarray(image) > 0
        elif f.gt_instances:
            dynamic = [item["mask"] for item in f.gt_instances if item.get("is_dynamic_gt", False)]
            dmask = np.logical_or.reduce(dynamic) if dynamic else np.zeros(f.rgb.shape[:2], dtype=bool)
        acc.add(rrgb, f.rgb, rdep, f.depth, dynamic_mask=dmask, device=device)

    out = acc.summary("fit")
    out["render_sample_count"] = len(pairs)
    out["render_frame_alignment"] = "indexed" if render_index is not None else "legacy_inferred"
    if static_only_method:
        out["fit_full_psnr_db"] = None
        out["fit_dynamic_psnr_db"] = None
        out["rendering_scope"] = "static_background_only"
    else:
        out["rendering_scope"] = "full_scene"
    return out


def _splatam_input_dimensions(config_path: Path) -> dict[str, int]:
    if not config_path.is_file():
        return {}
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = config.get("data", {}) if isinstance(config, dict) else {}
    if not isinstance(data, dict):
        return {}
    width = data.get("desired_image_width")
    height = data.get("desired_image_height")
    if type(width) is int and type(height) is int and width > 0 and height > 0:
        return {"input_width": width, "input_height": height}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seq-root", required=True)
    ap.add_argument("--est-traj", required=True, help="TUM-format estimated trajectory file")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wall-time-s", type=float, default=None)
    ap.add_argument("--peak-vram-gb", type=float, default=None)
    ap.add_argument("--storage-mb", type=float, default=None)
    ap.add_argument("--render-rgb-dir", default=None)
    ap.add_argument("--render-depth-dir", default=None)
    ap.add_argument("--render-index", default=None, help="CSV matching render filenames to sequence frame indices")
    ap.add_argument("--dyn-mask-dir", default=None)
    ap.add_argument("--static-only-method", action="store_true",
                    help="Set for dynamic-removal static-only baselines (DG/WildGS/RGD/RoDyn)")
    ap.add_argument("--sim3", action="store_true", help="Also report Sim(3) ATE for monocular baselines (WildGS)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    out_p = Path(a.out_json)
    sampling_path = out_p.with_name("sampling.json")
    sampling = {}
    if a.method == "4DGS-SLAM" and a.dataset == "dynad435i" and sampling_path.is_file():
        sampling = json.loads(sampling_path.read_text(encoding="utf-8"))
        if (sampling.get("method"), sampling.get("dataset"), sampling.get("sequence")) != (
            a.method, a.dataset, Path(a.seq_root).name
        ) or sampling.get("frame_stride") != 2 or sampling.get("source_frames", 0) <= 2500:
            raise ValueError(f"Invalid 4DGS-SLAM frame sampling manifest: {sampling_path}")
    seq = open_sequence(a.dataset, a.seq_root, stride=sampling.get("frame_stride", 1))
    if sampling and sampling.get("sampled_frames") != len(seq):
        raise ValueError(f"Sampled sequence length does not match {sampling_path}")
    seq_ts, seq_gt = [], []
    for i in range(len(seq)):
        frame = seq[i]
        seq_ts.append(frame.timestamp)
        seq_gt.append(frame.gt_pose)

    est_ts, est_poses, nonfinite = _load_traj_tum(Path(a.est_traj))
    aligned_est, aligned_gt = _associate_by_timestamp(seq_ts, seq_gt, est_ts, est_poses)
    traj_summary = evaluate_trajectory(aligned_est, aligned_gt)
    traj_summary["nonfinite_input_pose_rows"] = nonfinite
    if nonfinite:
        traj_summary["success"] = False
        ate = traj_summary["ate_rmse_cm"]
        traj_summary["penalized_ate_cm"] = max(100.0, ate) if math.isfinite(ate) else 100.0
    rpe_t, rpe_r = _compute_rpe(aligned_est, aligned_gt)
    traj_summary["rpe_trans_rmse_cm"] = rpe_t
    traj_summary["rpe_rot_rmse_deg"] = rpe_r
    if a.sim3:
        traj_summary["sim3_ate_rmse_cm"] = _eval_sim3_ate(aligned_est, aligned_gt)

    render_summary = {}
    if a.render_rgb_dir and Path(a.render_rgb_dir).is_dir():
        render_summary = _evaluate_renders(
            seq,
            Path(a.render_rgb_dir),
            Path(a.render_depth_dir) if a.render_depth_dir else None,
            Path(a.dyn_mask_dir) if a.dyn_mask_dir else None,
            a.static_only_method,
            a.device,
            Path(a.render_index) if a.render_index else None,
        )

    n_frames = len(seq)
    wall_s = a.wall_time_s
    runtime_summary = {
        "wall_time_s": wall_s,
        "mean_e2e_ms": (1000.0 * wall_s / max(n_frames, 1)) if wall_s else None,
        "throughput_fps": (n_frames / wall_s) if wall_s and wall_s > 0 else None,
        "peak_gpu_gb": a.peak_vram_gb,
        "end_storage_mb": a.storage_mb,
    }

    payload = {
        "method": a.method,
        "dataset": a.dataset,
        "sequence": Path(a.seq_root).name,
        "seed": a.seed,
        "frames_total": n_frames,
        "static_only_method": bool(a.static_only_method),
        "trajectory": traj_summary,
        "rendering": render_summary,
        "runtime_resources": runtime_summary,
    }
    if a.method == "SplaTAM":
        payload.update(_splatam_input_dimensions(out_p.parent / "official" / "config.yaml"))
    if sampling:
        payload.update(frame_stride=sampling["frame_stride"], source_frames=sampling["source_frames"],
                       coverage_scope="sampled_sequence")
        traj_summary["tracked_pose_pct_of_source_frames"] = (
            100.0 * traj_summary["n_valid_poses"] / sampling["source_frames"]
        )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[{a.method}] {a.dataset}/{Path(a.seq_root).name}: "
        f"ATE={traj_summary['ate_rmse_cm']:.2f}cm cov={traj_summary['r_traj_pct']:.1f}% "
        f"RPE={rpe_t:.2f}cm"
    )


if __name__ == "__main__":
    main()
