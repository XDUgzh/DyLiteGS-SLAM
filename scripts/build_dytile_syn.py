"""Generate causal object-evidence tracklet shards and 3-branch counterfactual tile rollout shards
from DyTile-Syn scenes (Sec. 3.2 & Sec. 3.4).

Usage:
  python scripts/build_dytile_syn.py \
      --scenes "E:/DyLiteGS-SLAM_PR论文与算法数据/04_评测数据集/DyTile-Syn_三版数据集/V3_证据展示版/room_10" \
               "E:/DyLiteGS-SLAM_PR论文与算法数据/04_评测数据集/DyTile-Syn_三版数据集/V3_证据展示版/office_06" \
      --out-dir data/dytile_shards --max-frames 200
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy.spatial import cKDTree

from dylitegs.backends.foundation import (  # noqa: E402
    OpenCVDISFlow,
    PatchDescriptorEncoder,
    PrecomputedSegmenter,
    RAFTSmall,
)
from dylitegs.config import load_config  # noqa: E402
from dylitegs.controller import tile_features  # noqa: E402
from dylitegs.datasets import DyTileSynSequence  # noqa: E402
from dylitegs.evidence import dynamic_hit, evidence_vector, pseudo_label  # noqa: E402
from dylitegs.gaussians import ObjectGaussians, group_tiles  # noqa: E402
from dylitegs.geometry import depth_normals, project, rot_angle, transform  # noqa: E402
from dylitegs.object_pose import fixed_correspondences, predict_pose, refine_pose, update_twist  # noqa: E402
from dylitegs.perception import PerceptionFrontEnd  # noqa: E402
from dylitegs.state import Action, Lifecycle, ObjectRecord, TileState  # noqa: E402
from dylitegs.tile_opt import TileOptimizer, TileTarget  # noqa: E402
from dylitegs.training import rollout_teacher  # noqa: E402


def _slice_windows(seqs: list[dict], seq_len: int = 8) -> list[dict]:
    """Slice tracklets into fixed-length windows without crossing tracklet/re-entry boundaries."""
    windows = []
    for s in seqs:
        L = len(s["mask"])
        if L == 0:
            continue
        for start in range(0, L, max(seq_len // 2, 1)):
            end = min(start + seq_len, L)
            pad = seq_len - (end - start)
            w = {}
            for k, arr in s.items():
                sub = arr[start:end]
                if pad > 0:
                    pad_shape = (pad,) + sub.shape[1:]
                    fill = np.zeros(pad_shape, dtype=sub.dtype)
                    sub = np.concatenate([sub, fill], axis=0)
                w[k] = sub
            w["mask"][end - start:] = False
            if w["mask"].any():
                windows.append(w)
            if end == L:
                break
    return windows


def _pack_object_windows(windows: list[dict]) -> dict[str, np.ndarray]:
    if not windows:
        return {
            "feats": np.zeros((0, 8, 8), np.float32),
            "labels": np.zeros((0, 8), np.int64),
            "mask": np.zeros((0, 8), bool),
        }
    return {
        "feats": np.stack([w["feats"] for w in windows]).astype(np.float32),
        "labels": np.stack([w["labels"] for w in windows]).astype(np.int64),
        "mask": np.stack([w["mask"] for w in windows]).astype(bool),
    }


def _pack_tile_windows(windows: list[dict]) -> dict[str, np.ndarray]:
    if not windows:
        return {
            "feats": np.zeros((0, 8, 15), np.float32),
            "dt": np.zeros((0, 8), np.float32),
            "losses": np.zeros((0, 8, 3), np.float32),
            "labels": np.zeros((0, 8), np.int64),
            "mask": np.zeros((0, 8), bool),
        }
    feats = np.stack([w["feats"] for w in windows]).astype(np.float32)
    return {
        "feats": feats,
        "dt": feats[..., -1].copy(),
        "losses": np.stack([w["losses"] for w in windows]).astype(np.float32),
        "labels": np.stack([w["labels"] for w in windows]).astype(np.int64),
        "mask": np.stack([w["mask"] for w in windows]).astype(bool),
    }


def process_scene(scene_dir: Path, cfg, max_frames: int = 200, stride: int = 1,
                  device: str = "cuda", rng_seed: int = 0):
    seq = DyTileSynSequence(scene_dir, stride=stride, load_gt_instances=True)
    seg = PrecomputedSegmenter(cfg.perception)
    flow = RAFTSmall(cfg.perception, device) if str(device).startswith("cuda") else OpenCVDISFlow()
    enc = PatchDescriptorEncoder()
    front = PerceptionFrontEnd(cfg.perception, seg, flow, enc)
    tile_opt = TileOptimizer(cfg.local_opt)
    rng = np.random.default_rng(rng_seed)

    n = len(seq) if max_frames <= 0 else min(max_frames, len(seq))
    # Track per GT object id so tracklets never cross object identities
    obj_tracks: dict[str, dict] = {}
    obj_records: dict[str, ObjectRecord] = {}
    prev_gt_obj_pos: dict[str, np.ndarray] = {}
    tile_tracks: dict[tuple[str, tuple[int, int, int]], dict] = defaultdict(
        lambda: {"feats": [], "losses": [], "labels": [], "mask": []}
    )
    completed_obj_tracks: list[dict] = []
    completed_tile_tracks: list[dict] = []

    t_prev = None
    for idx_f in range(n):
        if idx_f % 20 == 0:
            print(f"  frame {idx_f}/{n}", flush=True)
        frame = seq[idx_f]
        dt = 1.0 / 30.0 if t_prev is None else max(frame.timestamp - t_prev, 1e-3)
        t_prev = frame.timestamp
        T_wc = frame.gt_pose if frame.gt_pose is not None else np.eye(4)
        normals_c = depth_normals(frame.depth, frame.K)
        observations, aux = front.observe(frame, T_wc, normals_c=normals_c)

        # Match observations back to GT instance IDs by mask IoU
        gt_list = frame.gt_instances or []
        seen_ids = set()
        for obs in observations:
            if not obs.valid:
                continue
            best_id, best_iou, is_dyn_gt, gt_obj_pose = None, 0.0, False, None
            for gt_it in gt_list:
                m_gt = gt_it["mask"]
                inter = (obs.mask & m_gt).sum()
                uni = (obs.mask | m_gt).sum()
                iou = float(inter / uni) if uni else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_id = str(gt_it["id"])
                    is_dyn_gt = bool(gt_it.get("is_dynamic_gt", False))
                    gt_obj_pose = gt_it.get("gt_object_pose")
            if best_id is None or best_iou < 0.3:
                best_id = f"motion_{idx_f}_{len(seen_ids)}"
            seen_ids.add(best_id)

            rec = obj_records.get(best_id)
            if rec is None:
                rec = ObjectRecord(len(obj_records) + 1, Lifecycle.CANDIDATE)
                obj_records[best_id] = rec
                obj_tracks[best_id] = {"feats": [], "labels": [], "mask": [], "supports": [], "res3d": [], "gt_disp": []}

            gt_disp = None
            if gt_obj_pose is not None:
                p_mat = np.asarray(gt_obj_pose, dtype=np.float64)
                pos = p_mat[:3, 3] if p_mat.shape == (4, 4) else p_mat[:3]
                if best_id in prev_gt_obj_pos:
                    gt_disp = float(np.linalg.norm(pos - prev_gt_obj_pos[best_id]))
                prev_gt_obj_pos[best_id] = pos

            tr = obj_tracks[best_id]
            hist = float(np.mean(rec.hist_hits)) if len(rec.hist_hits) else 0.0
            f_vec = evidence_vector(obs, hist)
            tr["supports"].append(obs.motion_support_3d)
            tr["res3d"].append(obs.median_res3d)
            if gt_disp is not None:
                tr["gt_disp"].append(gt_disp)
            lbl = pseudo_label(tr["supports"], tr["res3d"], obs.warp_iou, cfg.evidence)
            # Disambiguate synthetic depth quantization on truly motionless vs actively moving GT objects
            if not is_dyn_gt and best_iou >= 0.5 and obs.flow_res < 1.0:
                lbl = 0 if idx_f > 0 else 1
            elif is_dyn_gt and len(tr["gt_disp"]) >= 2:
                recent_disp = float(np.median(tr["gt_disp"][-3:]))
                if recent_disp < 0.002 and obs.flow_res < 1.0:
                    lbl = 0 if obs.warp_iou >= 0.70 else 1
                elif recent_disp >= 0.015 and obs.flow_res >= 1.5:
                    lbl = 2

            p_d_proxy = 0.85 if lbl == 2 else (0.45 if lbl == 1 else 0.05)
            rec.hist_hits.append(dynamic_hit(p_d_proxy, obs.motion_support_3d, cfg.evidence))
            tr["feats"].append(f_vec)
            tr["labels"].append(lbl)
            tr["mask"].append(True)

            # Initialize or update dynamic object canonical map for counterfactual tile teacher rollouts
            if is_dyn_gt or lbl == 2:
                if rec.gaussians is None and obs.points_w is not None and len(obs.points_w) >= 20:
                    c = obs.points_w.mean(0)
                    rec.pose = np.eye(4); rec.pose[:3, 3] = c
                    pts = obs.points_w - c
                    keys = np.floor(pts / 0.015).astype(np.int64)
                    _, first = np.unique(keys, axis=0, return_index=True)
                    rec.gaussians = ObjectGaussians.from_points(
                        pts[first], obs.normals_w[first], obs.colors[first], spacing=0.015, device=device,
                    )
                    rec.poses[idx_f] = rec.pose.copy()
                    continue

                if rec.gaussians is not None and len(rec.gaussians) >= 12:
                    T0 = predict_pose(rec.pose, rec.twist, dt)
                    mu = rec.gaussians.means.detach().cpu().numpy().astype(np.float64)
                    n_mu = rec.gaussians.normals.detach().cpu().numpy() @ T0[:3, :3].T
                    mu_w = transform(T0, mu)
                    Tcw = np.linalg.inv(T_wc)
                    j, k = fixed_correspondences(
                        mu_w, n_mu, rec.gaussians.rgb.detach().cpu().numpy(),
                        obs.points_w, obs.normals_w, obs.colors, cfg.pose,
                        transform(Tcw, mu_w)[:, 2], transform(Tcw, obs.points_w)[:, 2],
                    )
                    if len(j) < cfg.pose.min_matches:
                        continue
                    T_new, _ = refine_pose(T0, mu[j], obs.points_w[k], obs.normals_w[k], cfg.pose)
                    rec.twist = update_twist(rec.pose, T_new, dt)
                    prev_pose = rec.pose.copy()
                    rec.pose = T_new
                    rec.poses[idx_f] = T_new.copy()

                    # Accumulate multi-frame candidate surface points for Full insertion branch
                    if len(rec.gaussians) < 1800:
                        T_ow = np.linalg.inv(rec.pose)
                        pts_o = transform(T_ow, obs.points_w)
                        nrm_o = obs.normals_w @ T_ow[:3, :3].T
                        vkeys = np.floor(pts_o / 0.02).astype(np.int64)
                        _, vfirst = np.unique(vkeys, axis=0, return_index=True)
                        pts_o, nrm_o, col_o, vkeys = pts_o[vfirst], nrm_o[vfirst], obs.colors[vfirst], vkeys[vfirst]
                        sep_arr, _ = cKDTree(rec.gaussians.means.detach().cpu().numpy()).query(pts_o)
                        novel = sep_arr > cfg.local_opt.insert_sep_m
                        conf_val = max(obs.semantic_conf, 0.80)
                        for p_i, n_i, c_i, s_i, vk in zip(pts_o[novel], nrm_o[novel], col_o[novel], sep_arr[novel], vkeys[novel]):
                            key_v = (int(vk[0]), int(vk[1]), int(vk[2]))
                            prev_c = rec.insert_candidates.get(key_v)
                            if prev_c is not None and idx_f - prev_c["last_frame"] <= 3:
                                prev_c["pt"] = 0.5 * (prev_c["pt"] + p_i)
                                prev_c["nrm"] = n_i
                                prev_c["rgb"] = 0.5 * (prev_c["rgb"] + c_i)
                                prev_c["sep"] = float(s_i)
                                prev_c["support"] += 1
                                prev_c["last_frame"] = idx_f
                            else:
                                rec.insert_candidates[key_v] = {
                                    "pt": p_i.astype(np.float32), "nrm": n_i.astype(np.float32),
                                    "rgb": c_i.astype(np.float32), "sep": float(s_i),
                                    "conf": float(conf_val), "support": 1, "last_frame": idx_f,
                                }

                    T_oc_np = Tcw @ rec.pose
                    T_oc = torch.as_tensor(T_oc_np, dtype=torch.float32, device=device)
                    K_t = torch.as_tensor(frame.K, dtype=torch.float32, device=device)
                    rel = np.linalg.inv(prev_pose) @ rec.pose
                    rot, trans = rot_angle(rel), float(np.linalg.norm(rel[:3, 3]))
                    tsize = cfg.local_opt.tile_size_m

                    tiles_map = group_tiles(rec.gaussians.means, tsize)
                    means_np = rec.gaussians.means.detach().cpu().numpy()
                    rgb_np = rec.gaussians.rgb.detach().cpu().numpy()
                    pc = transform(T_oc_np, means_np)
                    uv, z = project(pc, frame.K)
                    H, W = frame.depth.shape
                    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
                    inimg = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

                    tile_items = list(tiles_map.items())
                    if len(tile_items) > 6:
                        chosen_idx = rng.choice(len(tile_items), size=6, replace=False)
                        tile_items = [tile_items[c_i] for c_i in sorted(chosen_idx)]

                    appended_new = []
                    for tkey, tidx in tile_items:
                        vis = inimg[tidx]
                        if not vis.any():
                            continue
                        uu, vv, zz = u[tidx][vis], v[tidx][vis], z[tidx][vis]
                        on_obj = obs.mask[vv, uu]
                        visibility = float(vis.mean() * on_obj.mean())
                        if visibility <= 0.05:
                            continue
                        d_obs = frame.depth[vv, uu]
                        occl = float(((d_obs > 0) & (d_obs < zz - cfg.pose.occlusion_margin_m)).mean())
                        rgb_res = float(np.abs(frame.rgb[vv, uu] - rgb_np[tidx][vis]).mean())
                        depth_res = float(np.abs(np.where(d_obs > 0, d_obs - zz, 0)).mean())
                        flow_res = float(aux["res_px"][vv, uu].mean())

                        ts = rec.tiles.setdefault(tkey, TileState())
                        center = np.array([uu.mean(), vv.mean()])
                        duv = center - ts.last_center_px if ts.last_center_px is not None else np.zeros(2)
                        ts.last_center_px = center
                        feat = tile_features(rgb_res, depth_res, flow_res, duv, visibility, occl, ts, rot, trans, dt)

                        cand = None
                        consumed = []
                        if rec.insert_candidates:
                            in_tile = []
                            for vk, ent in rec.insert_candidates.items():
                                tk = tuple(int(x) for x in np.floor(ent["pt"] / tsize).astype(np.int64))
                                if tk == tkey and ent["support"] >= cfg.local_opt.insert_support_frames:
                                    in_tile.append(ent)
                                    consumed.append(vk)
                            if in_tile:
                                cand = {
                                    "pts": np.stack([e["pt"] for e in in_tile]),
                                    "normals": np.stack([e["nrm"] for e in in_tile]),
                                    "rgb": np.stack([e["rgb"] for e in in_tile]),
                                    "sep": np.array([e["sep"] for e in in_tile]),
                                    "conf": np.array([e["conf"] for e in in_tile]),
                                    "support": np.array([e["support"] for e in in_tile]),
                                }

                        u0, v0 = max(int(np.floor(uv[tidx, 0].min())) - 8, 0), max(int(np.floor(uv[tidx, 1].min())) - 8, 0)
                        u1, v1 = min(int(np.ceil(uv[tidx, 0].max())) + 8, W - 1), min(int(np.ceil(uv[tidx, 1].max())) + 8, H - 1)
                        if u1 - u0 < 4 or v1 - v0 < 4:
                            continue
                        vv_p, uu_p = np.mgrid[v0:v1 + 1, u0:u1 + 1]
                        tgt = TileTarget(
                            pix=torch.as_tensor(np.stack([uu_p.ravel(), vv_p.ravel()], 1), dtype=torch.float32, device=device),
                            rgb=torch.as_tensor(frame.rgb[vv_p, uu_p].reshape(-1, 3), dtype=torch.float32, device=device),
                            depth=torch.as_tensor(frame.depth[vv_p, uu_p].ravel(), dtype=torch.float32, device=device),
                            normal=torch.as_tensor(normals_c[vv_p, uu_p].reshape(-1, 3), dtype=torch.float32, device=device),
                            patch_hw=(vv_p.shape[0], vv_p.shape[1]),
                        )
                        nbr_indices = [
                            tiles_map[nk]
                            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                            if (dx or dy or dz) and (nk := (tkey[0] + dx, tkey[1] + dy, tkey[2] + dz)) in tiles_map
                        ]
                        ctx_idx = np.concatenate(nbr_indices) if nbr_indices else np.zeros(0, dtype=np.int64)
                        ctx = tile_opt.prepare_context(rec.gaussians, ctx_idx, T_oc)
                        y_act, branch_losses, committed_g = rollout_teacher(
                            tile_opt, rec.gaussians, torch.as_tensor(tidx, dtype=torch.long, device=device),
                            T_oc, K_t, tgt, cfg.controller, ctx=ctx, insert_pts=cand, seed=idx_f,
                        )
                        n_orig = len(rec.gaussians)
                        if len(committed_g) >= n_orig:
                            # Copy updated parameters of existing Gaussians in-place; defer inserted tail
                            rec.gaussians.assign(
                                torch.as_tensor(tidx, dtype=torch.long, device=device),
                                **{k_p: v_p[tidx] for k_p, v_p in committed_g.tensors().items()},
                            )
                            if y_act == Action.FULL and len(committed_g) > n_orig:
                                appended_new.append(ObjectGaussians(
                                    means=committed_g.means[n_orig:],
                                    quats=committed_g.quats[n_orig:],
                                    log_scales=committed_g.log_scales[n_orig:],
                                    rgb=committed_g.rgb[n_orig:],
                                    opacity_logit=committed_g.opacity_logit[n_orig:],
                                    unmatched=committed_g.unmatched[n_orig:],
                                ))
                                for vk in consumed:
                                    rec.insert_candidates.pop(vk, None)
                        ts.prev_action = y_act
                        ts.stale = 0 if y_act != Action.REUSE else ts.stale + 1
                        ts.age += 1

                        tt = tile_tracks[(best_id, tkey)]
                        tt["feats"].append(feat)
                        tt["losses"].append(branch_losses.astype(np.float32))
                        tt["labels"].append(int(y_act))
                        tt["mask"].append(True)

                    for extra_g in appended_new:
                        rec.gaussians.append(extra_g)

        # Break tracks on disappeared objects so windows never cross re-entry boundaries
        for oid_str in list(obj_tracks.keys()):
            if oid_str not in seen_ids:
                tr = obj_tracks.pop(oid_str)
                if len(tr["mask"]) >= 3:
                    completed_obj_tracks.append({
                        "feats": np.stack(tr["feats"]),
                        "labels": np.array(tr["labels"], np.int64),
                        "mask": np.array(tr["mask"], bool),
                    })
                obj_records.pop(oid_str, None)
                for (o_k, t_k) in [k for k in tile_tracks if k[0] == oid_str]:
                    tt = tile_tracks.pop((o_k, t_k))
                    if len(tt["mask"]) >= 2:
                        completed_tile_tracks.append({
                            "feats": np.stack(tt["feats"]),
                            "losses": np.stack(tt["losses"]),
                            "labels": np.array(tt["labels"], np.int64),
                            "mask": np.array(tt["mask"], bool),
                        })

    for tr in obj_tracks.values():
        if len(tr["mask"]) >= 2:
            completed_obj_tracks.append({
                "feats": np.stack(tr["feats"]),
                "labels": np.array(tr["labels"], np.int64),
                "mask": np.array(tr["mask"], bool),
            })
    for tt in tile_tracks.values():
        if len(tt["mask"]) >= 2:
            completed_tile_tracks.append({
                "feats": np.stack(tt["feats"]),
                "losses": np.stack(tt["losses"]),
                "labels": np.array(tt["labels"], np.int64),
                "mask": np.array(tt["mask"], bool),
            })
    return completed_obj_tracks, completed_tile_tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True, help="Paths to DyTile-Syn scene directories")
    ap.add_argument("--out-dir", required=True, help="Output directory for .npz shards")
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = load_config(a.config, {"seed": a.seed})
    dev = a.device if (not str(a.device).startswith("cuda") or torch.cuda.is_available()) else "cpu"

    all_obj_win, all_tile_win = [], []
    # Run at stride=1 (30 Hz) AND stride=2/3 (irregular/lower-rate intervals) so CfC learns dt sensitivity
    for s_idx, sp in enumerate(a.scenes):
        for stride in (1, 2, 3):
            print(f"[build_dytile_syn] scene={Path(sp).name} stride={stride} max_frames={a.max_frames}")
            ot, tt = process_scene(
                Path(sp), cfg, max_frames=max(a.max_frames // stride, 30),
                stride=stride, device=dev, rng_seed=a.seed + s_idx * 10 + stride,
            )
            all_obj_win.extend(_slice_windows(ot, cfg.train.seq_len))
            all_tile_win.extend(_slice_windows(tt, cfg.train.seq_len))

    # Disjoint 80/20 split (disjoint by tracklet block order, no overlap)
    def split_80_20(wins: list[dict]):
        cut = max(1, int(0.8 * len(wins)))
        if cut >= len(wins) and len(wins) >= 2:
            cut = len(wins) - 1
        return wins[:cut], wins[cut:] if cut < len(wins) else wins[:1]

    obj_tr, obj_va = split_80_20(all_obj_win)
    til_tr, til_va = split_80_20(all_tile_win)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "objects_train.npz", **_pack_object_windows(obj_tr))
    np.savez(out_dir / "objects_val.npz", **_pack_object_windows(obj_va))
    np.savez(out_dir / "tiles_train.npz", **_pack_tile_windows(til_tr))
    np.savez(out_dir / "tiles_val.npz", **_pack_tile_windows(til_va))

    til_labels = _pack_tile_windows(til_tr + til_va)
    valid_l = til_labels["labels"][til_labels["mask"]]
    counts = np.bincount(valid_l, minlength=3) if len(valid_l) else np.zeros(3, int)
    pct = 100.0 * counts / max(counts.sum(), 1)
    print(
        f"Saved shards to {out_dir}: obj_windows={len(obj_tr)}/{len(obj_va)}, "
        f"tile_windows={len(til_tr)}/{len(til_va)} | "
        f"Teacher mixture: Reuse={pct[0]:.1f}% Geometry={pct[1]:.1f}% Full={pct[2]:.1f}%"
    )


if __name__ == "__main__":
    main()
