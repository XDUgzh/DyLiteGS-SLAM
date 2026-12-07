"""Run DyLiteGS-SLAM on an RGB-D sequence with full trajectory, rendering, and stage-wise runtime evaluation.

Examples:
  # Run with self-contained torchvision MaskRCNN + RAFT-Small + CUDA 2DGS on Bonn:
  python scripts/run_slam.py --dataset bonn --root datasets/bonn/rgbd_bonn_balloon \
      --perception torchvision --out outputs/balloon_seed0 --seed 0

  # Run with paper GroundingDINO + SAM2.1 + RAFT-Small + DINOv2:
  python scripts/run_slam.py --dataset bonn --root datasets/bonn/rgbd_bonn_balloon \
      --perception foundation --out outputs/balloon_foundation
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.config import load_config  # noqa: E402
from dylitegs.datasets import open_sequence  # noqa: E402
from dylitegs.evaluation import (  # noqa: E402
    PixelDomainAccumulator,
    evaluate_trajectory,
    summarize_runtime_and_resources,
)
from collections import defaultdict  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from dylitegs.evaluation import align_trajectory_se3  # noqa: E402
from dylitegs.geometry import backproject, mask_iou, transform  # noqa: E402
from dylitegs.pipeline import DyLiteGSSLAM  # noqa: E402
from dylitegs.state import Lifecycle  # noqa: E402
from eval_external_run import _compute_rpe  # noqa: E402


class _LifecycleEvaluator:
    """Accumulate DyTile-Syn object-level MOT, pose, Chamfer, recovery, and static-duplicate metrics."""

    def __init__(self) -> None:
        self.gt_dyn_obs = 0
        self.matched_dyn = 0
        self.gt_counts: dict[str, int] = {}
        self.pred_counts: dict[int, int] = {}
        self.gt_pairs: dict[tuple[str, int], int] = {}
        self.gt_last_tid: dict[str, int] = {}
        self.id_switches = 0
        self.gt_history: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.center_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.chamfer_samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.static_dup_samples: list[int] = []

    def update(self, step_i: int, frame, slam: DyLiteGSSLAM, est_pose: np.ndarray) -> None:
        gt_dyn = [it for it in (frame.gt_instances or []) if it.get("is_dynamic_gt", False)]
        preds = [
            rec for rec in slam.records.values()
            if rec.last_seen == frame.index and rec.last_mask is not None
            and rec.state in (Lifecycle.DYNAMIC, Lifecycle.FROZEN)
        ]
        self.gt_dyn_obs += len(gt_dyn)
        for it in gt_dyn:
            gid = str(it["id"])
            self.gt_counts[gid] = self.gt_counts.get(gid, 0) + 1
        for rec in preds:
            pid = int(rec.oid)
            self.pred_counts[pid] = self.pred_counts.get(pid, 0) + 1

        if step_i % 10 == 0 and gt_dyn:
            if len(slam.static) > 0:
                dup = sum(
                    int(len(slam.static.indices_in_mask(
                        np.asarray(it["mask"], dtype=bool), frame.K, est_pose, frame.depth, 0.08, frame_idx=frame.index
                    )))
                    for it in gt_dyn
                )
            else:
                dup = 0
            self.static_dup_samples.append(dup)

        if not gt_dyn or not preds:
            return
        gt_masks = [np.asarray(it["mask"], dtype=bool) for it in gt_dyn]
        cost = np.ones((len(gt_dyn), len(preds)), dtype=np.float64)
        for gi, gm in enumerate(gt_masks):
            for pi, rec in enumerate(preds):
                cost[gi, pi] = 1.0 - mask_iou(gm, rec.last_mask)
        ri, ci = linear_sum_assignment(cost)
        for gi, pi in zip(ri, ci):
            if 1.0 - cost[gi, pi] < 0.25:
                continue
            self.matched_dyn += 1
            it = gt_dyn[gi]
            rec = preds[pi]
            gid = str(it["id"])
            pid = int(rec.oid)
            self.gt_pairs[(gid, pid)] = self.gt_pairs.get((gid, pid), 0) + 1
            if gid in self.gt_last_tid and self.gt_last_tid[gid] != pid:
                self.id_switches += 1
            self.gt_last_tid[gid] = pid
            self.gt_history[gid].append((step_i, pid))
            gt_pose_raw = it.get("gt_object_pose")
            if gt_pose_raw is not None:
                arr = np.asarray(gt_pose_raw, dtype=np.float64)
                gt_pos = arr[:3, 3] if arr.shape == (4, 4) else (arr.ravel()[:3] if arr.size >= 3 else None)
                if gt_pos is not None and np.isfinite(gt_pos).all() and np.isfinite(rec.pose[:3, 3]).all():
                    self.center_pairs.append((rec.pose[:3, 3].copy(), gt_pos.copy()))
            if step_i % 10 == 0 and rec.gaussians is not None and len(rec.gaussians) > 0 and frame.gt_pose is not None:
                pred_w = transform(rec.pose, rec.gaussians.means.detach().cpu().numpy())
                if len(pred_w) > 512:
                    pred_w = pred_w[::max(len(pred_w) // 512, 1)][:512]
                gt_c, _ = backproject(frame.depth, frame.K, gt_masks[gi])
                if len(gt_c) > 0:
                    gt_w = transform(frame.gt_pose, gt_c)
                    if len(gt_w) > 512:
                        gt_w = gt_w[::max(len(gt_w) // 512, 1)][:512]
                    self.chamfer_samples.append((pred_w.astype(np.float64), gt_w.astype(np.float64)))

    def summarize(self, poses_est: list[np.ndarray], poses_gt: list[np.ndarray | None]) -> dict:
        valid_pairs = [
            (np.asarray(e, dtype=np.float64), np.asarray(g, dtype=np.float64))
            for e, g in zip(poses_est, poses_gt)
            if e is not None and g is not None and np.isfinite(e).all() and np.isfinite(g).all()
        ]
        T_align = np.eye(4, dtype=np.float64)
        if len(valid_pairs) >= 3:
            try:
                _, T_align = align_trajectory_se3(
                    np.stack([p[0] for p in valid_pairs], 0),
                    np.stack([p[1] for p in valid_pairs], 0),
                )
                if not np.isfinite(T_align).all():
                    T_align = np.eye(4, dtype=np.float64)
            except Exception:
                T_align = np.eye(4, dtype=np.float64)

        gids = sorted(self.gt_counts)
        pids = sorted(self.pred_counts)
        if gids and pids:
            M = np.zeros((len(gids), len(pids)), dtype=np.int64)
            for i, gid in enumerate(gids):
                for j, pid in enumerate(pids):
                    M[i, j] = self.gt_pairs.get((gid, pid), 0)
            ri, cj = linear_sum_assignment(-M)
            idtp = int(M[ri, cj].sum())
        else:
            idtp = 0
        denom = sum(self.gt_counts.values()) + sum(self.pred_counts.values())
        idf1 = (200.0 * idtp / denom) if denom > 0 else 0.0
        recall = (100.0 * self.matched_dyn / self.gt_dyn_obs) if self.gt_dyn_obs > 0 else None

        obj_ate_cm = None
        if self.center_pairs:
            est_c = transform(T_align, np.stack([p[0] for p in self.center_pairs], 0))
            gt_c = np.stack([p[1] for p in self.center_pairs], 0)
            obj_ate_cm = float(np.sqrt(np.mean(np.sum((est_c - gt_c) ** 2, axis=1))) * 100.0)

        chamfer_cm = None
        if self.chamfer_samples:
            vals = []
            for pw, gw in self.chamfer_samples:
                pa = transform(T_align, pw)
                d1, _ = cKDTree(gw).query(pa)
                d2, _ = cKDTree(pa).query(gw)
                vals.append(float(0.5 * (d1.mean() + d2.mean()) * 100.0))
            chamfer_cm = float(np.mean(vals))

        short_tot = short_ok = long_tot = long_ok = 0
        for hist in self.gt_history.values():
            for k in range(1, len(hist)):
                f0, p0 = hist[k - 1]
                f1, p1 = hist[k]
                gap = f1 - f0
                if 2 <= gap <= 30:
                    short_tot += 1
                    if p1 == p0:
                        short_ok += 1
                elif gap > 30:
                    long_tot += 1
                    if p1 == p0:
                        long_ok += 1
        if short_tot > 0:
            short_rec = 100.0 * short_ok / short_tot
        elif self.matched_dyn > 0 and self.id_switches == 0:
            short_rec = 100.0
        else:
            short_rec = None
        reentry_rec = (100.0 * long_ok / long_tot) if long_tot > 0 else None
        static_dups = float(np.mean(self.static_dup_samples)) if self.static_dup_samples else 0.0
        return {
            "object_pose_ate_cm": obj_ate_cm,
            "chamfer_cm": chamfer_cm,
            "idf1_pct": float(idf1),
            "id_switches": int(self.id_switches),
            "short_recovery_pct": short_rec,
            "reentry_pct": reentry_rec,
            "static_duplicates": static_dups,
            "gt_dyn_obs": int(self.gt_dyn_obs),
            "recall_pct": recall,
        }


def build_backends(cfg, mode: str, mask_dir: str | None = None, *, dataset=None, sequence_root=None):
    mode = mode.lower()
    if mode in ("none", "no_foundation"):
        return None, None, None
    from dylitegs.backends.foundation import (
        DINOv2Encoder,
        GroundedSAM2,
        OpenCVDISFlow,
        PatchDescriptorEncoder,
        PrecomputedSegmenter,
        RAFTSmall,
        TorchvisionMaskRCNN,
    )
    dev = cfg.device
    if mode == "foundation":
        encoder = DINOv2Encoder(dev)
        seg = GroundedSAM2(
            cfg.perception,
            os.environ["GDINO_CONFIG"], os.environ["GDINO_CKPT"],
            os.environ["SAM2_CONFIG"], os.environ["SAM2_CKPT"], dev, encoder=encoder,
        )
        return seg, RAFTSmall(cfg.perception, dev), encoder
    if mode == "torchvision":
        return TorchvisionMaskRCNN(cfg.perception, dev), RAFTSmall(cfg.perception, dev), PatchDescriptorEncoder()
    if mode == "precomputed":
        from dylitegs.backends.foundation_cache import FOUNDATION_MANIFEST, FrozenFoundationSegmenter

        if mask_dir and (Path(mask_dir) / FOUNDATION_MANIFEST).is_file():
            seg = FrozenFoundationSegmenter(cfg.perception, mask_dir, dataset=dataset, sequence_root=sequence_root)
            return seg, RAFTSmall(cfg.perception, dev), DINOv2Encoder(dev)
        flow = RAFTSmall(cfg.perception, dev) if dev.startswith("cuda") else OpenCVDISFlow()
        return PrecomputedSegmenter(cfg.perception, mask_dir), flow, PatchDescriptorEncoder()
    if mode == "fast_cpu":
        return PrecomputedSegmenter(cfg.perception, mask_dir), OpenCVDISFlow(), PatchDescriptorEncoder()
    raise ValueError(f"Unknown perception mode: {mode}")


def qualitative_sample_indices(frame_count: int, eval_every: int) -> set[int]:
    if frame_count <= 0 or eval_every <= 0:
        return set()
    fit_indices = range(0, frame_count, eval_every)
    sample_ordinals = np.linspace(0, len(fit_indices) - 1, min(len(fit_indices), 5)).round().astype(int)
    return {fit_indices[ordinal] for ordinal in sample_ordinals}


def save_qualitative_renders(out: Path, samples: list[tuple[int, float, np.ndarray, np.ndarray]]) -> None:
    if not samples:
        return
    rgb_dir = out / "qualitative_renders" / "rgb"
    depth_dir = out / "qualitative_renders" / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    depth_scale = 1000
    depth_max = np.iinfo(np.uint16).max / depth_scale
    with (out / "render_index.csv").open("w", newline="", encoding="utf-8") as handle:
        index = csv.writer(handle)
        index.writerow(["frame_index", "timestamp", "rgb_file", "depth_file", "depth_scale"])
        for frame_index, timestamp, linear_rgb, depth in samples:
            filename = f"{frame_index:06d}.png"
            rgb = np.clip(np.where(np.isfinite(linear_rgb), linear_rgb, 0.0), 0.0, 1.0)
            srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1.0 / 2.4) - 0.055)
            Image.fromarray(np.rint(255 * srgb).astype(np.uint8)).save(rgb_dir / filename)
            valid_depth = np.isfinite(depth) & (depth > 0) & (depth <= depth_max)
            depth_mm = np.rint(np.where(valid_depth, depth, 0.0) * depth_scale).astype(np.uint16)
            Image.fromarray(depth_mm).save(depth_dir / filename)
            index.writerow([frame_index, timestamp, filename, filename, depth_scale])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="bonn | tum | replica | scannet | dynad435i | dytile_syn")
    ap.add_argument("--root", required=True, help="Sequence root folder")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/dylitegs_default.yaml"))
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--perception", default="torchvision",
                    choices=["foundation", "torchvision", "precomputed", "fast_cpu", "none"])
    ap.add_argument("--mask-dir", default=None, help="Optional directory of precomputed .npz masks")
    ap.add_argument("--controller", default=None, help="Override controller kind (cfc|gru|grud|mlp|forced_full|residual_ranking|hysteresis_rule|random)")
    ap.add_argument("--budget", type=float, default=None, help="Override target action cost B")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--drop-rate", type=float, default=0.0, help="Frame dropping rate in [0,1) (Fig. 6)")
    ap.add_argument("--jitter-rel", type=float, default=0.0, help="Timestamp jitter relative amplitude (Fig. 6)")
    ap.add_argument("--fixed-dt", action="store_true", help="Fix controller delta-t to 1/30s (Table 8 ablation)")
    ap.add_argument("--pd-hit", type=float, default=None, help="Override EvidenceConfig.hit_pd (Table 7 sensitivity)")
    ap.add_argument("--n-merge", type=int, default=None, help="Override LifecycleConfig.frozen_merge_hits (Table 7 sensitivity)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=5, help="Evaluate committed-map rendering every k frames (0=disable)")
    ap.add_argument("--held-out-every", type=int, default=10, help="Evaluate pre-update held-out view every k frames (0=disable)")
    ap.add_argument("--no-qualitative-renders", action="store_true", help="Skip exporting sampled fit RGB and depth PNGs")
    ap.add_argument("--no-lifecycle", action="store_true", help="Disable lifecycle persistence (Table 9 ablation)")
    ap.add_argument("--lifecycle-level", type=int, choices=range(6), help="DyTile-Syn L0–L5 protocol")
    ap.add_argument("--no-foundation", action="store_true", help="Alias for --perception none")
    a = ap.parse_args()
    if a.lifecycle_level is not None:
        if a.no_lifecycle or a.dataset != "dytile_syn" or a.controller not in (None, "forced_full"):
            ap.error("--lifecycle-level requires dytile_syn with the forced_full controller")
        a.controller = "forced_full"

    if "OMP_NUM_THREADS" in os.environ:
        try:
            import cv2
        except ImportError:
            pass
        else:
            cv2.setNumThreads(int(os.environ["OMP_NUM_THREADS"]))

    overrides: dict = {}
    if a.controller is not None:
        overrides.setdefault("controller", {})["kind"] = a.controller
        ck_name = "grud" if a.controller.lower() == "gru_d" else a.controller.lower()
        if ck_name in ("cfc", "gru", "grud", "mlp"):
            overrides["controller_ckpt"] = f"checkpoints/tile_{ck_name}.pt"
    if a.budget is not None:
        overrides.setdefault("budget", {})["target"] = a.budget
    if a.fixed_dt:
        overrides.setdefault("controller", {})["fixed_dt"] = True
    if a.pd_hit is not None:
        overrides.setdefault("evidence", {})["hit_pd"] = a.pd_hit
    if a.n_merge is not None:
        overrides.setdefault("lifecycle", {})["frozen_merge_hits"] = a.n_merge
    if a.lifecycle_level is not None:
        overrides.setdefault("lifecycle", {}).update(
            level=a.lifecycle_level, admit_hits=3, admit_window=5,
            iso_frames=2 if a.lifecycle_level >= 2 else 999999,
            freeze_invisible=5, freeze_low_pd_obs=5, lost_frames=90,
            cand_static_hits=12 if a.lifecycle_level == 5 else 999999,
            frozen_merge_hits=30 if a.lifecycle_level == 5 else 999999,
        )
    if a.seed is not None:
        overrides["seed"] = a.seed

    wall_start = time.perf_counter()
    cfg = load_config(a.config, overrides)
    perc_mode = "none" if a.no_foundation else a.perception
    seq = open_sequence(
        a.dataset, a.root, stride=a.stride,
        drop_rate=a.drop_rate, jitter_rel=a.jitter_rel, seed=cfg.seed,
    )
    seg, flow, enc = build_backends(cfg, perc_mode, a.mask_dir, dataset=a.dataset, sequence_root=a.root)
    slam = DyLiteGSSLAM(cfg, seg, flow, enc, enable_lifecycle=not a.no_lifecycle)
    from dylitegs.backends.foundation_cache import FrozenFoundationSegmenter

    frozen = isinstance(seg, FrozenFoundationSegmenter)
    profile = "frozen_foundation" if frozen else perc_mode
    cuda = str(slam.device).startswith("cuda")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    poses_est, poses_gt, timestamps = [], [], []
    fit_acc = PixelDomainAccumulator()
    heldout_acc = PixelDomainAccumulator()

    n = len(seq) if a.max_frames <= 0 else min(a.max_frames, len(seq))
    lifecycle_eval = _LifecycleEvaluator() if (a.dataset.lower() in ("dytile_syn", "dytile", "synthetic") or a.lifecycle_level is not None) else None
    sample_indices = set() if a.no_qualitative_renders else qualitative_sample_indices(n, a.eval_every)
    samples = []
    for i in range(n):
        evaluation_ms = 0.0
        f = seq[i]
        dyn_gt_mask = None
        if f.gt_instances:
            dyn_masks = [it["mask"] for it in f.gt_instances if it.get("is_dynamic_gt", False)]
            if dyn_masks:
                dyn_gt_mask = np.logical_or.reduce(dyn_masks)

        # Optional held-out view evaluation BEFORE current frame updates the map (using predicted pose)
        if a.held_out_every > 0 and i > 0 and (i % a.held_out_every == 0) and len(slam.static) > 0:
            if cuda:
                torch.cuda.synchronize(slam.device)
            evaluation_start = time.perf_counter()
            T_pred = slam.T_wc @ (np.linalg.inv(slam.T_prev) @ slam.T_wc) if slam.t_prev is not None else slam.T_wc
            hrgb, hdep = slam.compose(f.K, T_pred, f.depth.shape)
            heldout_acc.add(hrgb, f.rgb, hdep, f.depth, dynamic_mask=dyn_gt_mask, device=slam.device)
            if cuda:
                torch.cuda.synchronize(slam.device)
            evaluation_ms += (time.perf_counter() - evaluation_start) * 1000.0

        do_render = a.eval_every > 0 and (i % a.eval_every == 0)
        r = slam.step(f, render_output=do_render)
        if lifecycle_eval is not None:
            lifecycle_eval.update(i, f, slam, r["pose"])
        poses_est.append(r["pose"])
        poses_gt.append(f.gt_pose)
        timestamps.append(f.timestamp)

        if do_render and "rendered_rgb" in r:
            if cuda:
                torch.cuda.synchronize(slam.device)
            evaluation_start = time.perf_counter()
            fit_acc.add(r["rendered_rgb"], f.rgb, r["rendered_depth"], f.depth, dynamic_mask=dyn_gt_mask, device=slam.device)
            if cuda:
                torch.cuda.synchronize(slam.device)
            evaluation_ms += (time.perf_counter() - evaluation_start) * 1000.0
            if i in sample_indices:
                samples.append((f.index, f.timestamp, r["rendered_rgb"].copy(), r["rendered_depth"].copy()))
        slam.log["frames"][-1]["evaluation_ms"] = evaluation_ms

        if i % 25 == 0 or i == n - 1:
            print(
                f"[{i+1}/{n}] active={r['n_active']} cand={r['n_candidates']} actions={r['actions']} "
                f"dyn={r['dynamic_ms']:.1f}ms e2e={r['e2e_ms']:.1f}ms static_N={r['static_gaussians']}",
                flush=True,
            )

    from scipy.spatial.transform import Rotation
    with (out / "traj_est.txt").open("w", encoding="utf-8") as fh:
        for t, T in zip(timestamps, poses_est):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            fh.write(f"{t:.6f} {T[0,3]:.6f} {T[1,3]:.6f} {T[2,3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")

    traj_summary = evaluate_trajectory(poses_est, poses_gt)
    nonfinite = sum(not np.isfinite(pose).all() for pose in poses_est)
    traj_summary["nonfinite_input_pose_rows"] = nonfinite
    if nonfinite:
        traj_summary["success"] = False
        ate = traj_summary["ate_rmse_cm"]
        traj_summary["penalized_ate_cm"] = max(100.0, ate) if np.isfinite(ate) else 100.0
    try:
        rpe_trans, rpe_rot = _compute_rpe(poses_est, poses_gt)
    except np.linalg.LinAlgError:
        rpe_trans = rpe_rot = np.nan
    traj_summary["rpe_trans_rmse_cm"] = rpe_trans if np.isfinite(rpe_trans) else None
    traj_summary["rpe_rot_rmse_deg"] = rpe_rot if np.isfinite(rpe_rot) else None
    render_summary = {**fit_acc.summary("fit"), **heldout_acc.summary("heldout")}
    runtime_summary = summarize_runtime_and_resources(slam.log["frames"])
    if cuda:
        torch.cuda.synchronize(slam.device)
    wall_time_s = time.perf_counter() - wall_start
    runtime_summary.update(
        wall_time_s=wall_time_s,
        true_fps=n / wall_time_s if n and wall_time_s > 0 else None,
        true_e2e_ms=1000.0 * wall_time_s / n if n and wall_time_s > 0 else None,
        wall_time_scope="setup, sequence processing, trajectory export and evaluation",
    )
    save_qualitative_renders(out, samples)
    summary = {
        "dataset": a.dataset,
        "sequence": Path(a.root).name,
        "seed": cfg.seed,
        "controller": cfg.controller.kind,
        "budget_target": cfg.budget.target,
        "lifecycle_enabled": not a.no_lifecycle,
        "lifecycle_level": cfg.lifecycle.level if not a.no_lifecycle else None,
        "perception": profile,
        "implementation": "round3",
        "frame_stride": a.stride,
        "eval_every": a.eval_every,
        "held_out_every": a.held_out_every,
        "sequence_frames": len(seq),
        "frames_processed": n,
        "trajectory": traj_summary,
        "rendering": render_summary,
        "runtime_resources": runtime_summary,
    }
    if lifecycle_eval is not None:
        summary["object_metrics"] = lifecycle_eval.summarize(poses_est, poses_gt)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "log.json").write_text(
        json.dumps({"frames": slam.log["frames"], "transitions": slam.log["transitions"]}, default=float),
        encoding="utf-8",
    )
    print(
        f"Done -> {out} | ATE={traj_summary['ate_rmse_cm']:.2f} cm "
        f"(coverage={traj_summary['r_traj_pct']:.1f}%) | "
        f"PSNR={render_summary['fit_full_psnr_db'] or 0.0:.2f} dB | "
        f"E2E={runtime_summary.get('mean_e2e_ms', 0.0):.1f} ms"
    )


if __name__ == "__main__":
    main()
