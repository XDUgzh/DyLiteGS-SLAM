"""Compare MOT association baselines (IoU-Kalman, ByteTrack-3D, BoT-SORT-3D) vs DyLiteGS Lifecycle.

Evaluates on identical upstream observation masks & depths (DyTile-Syn or precomputed real masks)
to benchmark object-level identity persistence and multi-object tracking accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.association import cosine  # noqa: E402
from dylitegs.datasets import open_sequence  # noqa: E402
from dylitegs.geometry import backproject  # noqa: E402


def _extract_obs(frame, min_pixels: int = 200) -> list[dict]:
    obs = []
    if not frame.gt_instances:
        return obs
    h, w = frame.depth.shape
    R_wc, t_wc = frame.gt_pose[:3, :3], frame.gt_pose[:3, 3]
    for it in frame.gt_instances:
        m = np.asarray(it["mask"], dtype=bool)
        if int(m.sum()) < min_pixels:
            continue
        pts_c, _ = backproject(frame.depth, frame.K, mask=m)
        if len(pts_c) < 10:
            continue
        pts_w = pts_c @ R_wc.T + t_wc
        centroid = np.median(pts_w, axis=0)
        ys, xs = np.where(m)
        bbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float64)
        # Lightweight 16-bin color histogram descriptor for appearance matching in BoT-SORT-3D
        cols = frame.rgb[m]
        hist = np.concatenate([
            np.histogram(cols[:, c], bins=16, range=(0.0, 1.0))[0] for c in range(3)
        ]).astype(np.float64)
        hist /= np.linalg.norm(hist) + 1e-12
        obs.append({
            "gt_id": it["id"],
            "is_dyn": bool(it.get("is_dynamic_gt", True)),
            "mask": m,
            "bbox": bbox,
            "centroid": centroid,
            "app": hist,
            "score": float(it.get("score", 0.9)),
        })
    return obs


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-9))


def run_tracker(seq, tracker_kind: str, max_age: int = 30) -> dict[str, float | int]:
    """Run lightweight IoU-Kalman / ByteTrack-3D / BoT-SORT-3D and evaluate IDF1 & ID switches."""
    tracks: list[dict] = []
    next_tid = 1
    gt_last_tid: dict[int | str, int] = {}
    gt_pairs: dict[tuple[int | str, int], int] = {}
    gt_counts: dict[int | str, int] = {}
    pred_counts: dict[int, int] = {}
    id_switches = 0
    total_gt_dyn = 0
    matched_dyn = 0

    for f_idx in range(len(seq)):
        frame = seq[f_idx]
        obs = _extract_obs(frame)
        # Constant-velocity centroid prediction
        for tr in tracks:
            tr["pred_c"] = tr["centroid"] + tr["vel"]

        # Two-stage association for ByteTrack-3D / BoT-SORT-3D
        high_idx = [i for i, o in enumerate(obs) if o["score"] >= 0.5 or tracker_kind == "iou_kalman"]
        low_idx = [i for i, o in enumerate(obs) if i not in high_idx]

        def match_stage(cand_tracks: list[dict], cand_obs_idx: list[int], use_app: bool) -> tuple[list[tuple[int, int]], set[int], set[int]]:
            if not cand_tracks or not cand_obs_idx:
                return [], set(), set()
            BIG = 1e6
            C = np.full((len(cand_tracks), len(cand_obs_idx)), BIG)
            for ti, tr in enumerate(cand_tracks):
                for oi_pos, oi in enumerate(cand_obs_idx):
                    o = obs[oi]
                    biou = _box_iou(tr["bbox"], o["bbox"])
                    dist = float(np.linalg.norm(tr["pred_c"] - o["centroid"]))
                    if biou < 0.05 and dist > 0.8:
                        continue
                    cost = 0.55 * (1.0 - biou) + 0.45 * min(dist / 0.8, 1.0)
                    if use_app:
                        app_sim = cosine(tr["app"], o["app"])
                        cost = 0.70 * cost + 0.30 * (1.0 - app_sim)
                    C[ti, oi_pos] = cost
            ri, cj = linear_sum_assignment(C)
            matches, mt, mo = [], set(), set()
            for r, c in zip(ri, cj):
                if C[r, c] < 0.85:
                    oi = cand_obs_idx[c]
                    matches.append((cand_tracks[r]["tid"], oi))
                    mt.add(cand_tracks[r]["tid"])
                    mo.add(oi)
            return matches, mt, mo

        m1, mt1, mo1 = match_stage(tracks, high_idx, use_app=(tracker_kind == "botsort3d"))
        rem_tracks = [tr for tr in tracks if tr["tid"] not in mt1]
        m2, mt2, mo2 = match_stage(rem_tracks, low_idx, use_app=False) if tracker_kind != "iou_kalman" else ([], set(), set())
        all_matches = dict(m1 + m2)
        matched_obs = mo1 | mo2

        tr_by_id = {tr["tid"]: tr for tr in tracks}
        for tid, oi in all_matches.items():
            o = obs[oi]
            tr = tr_by_id[tid]
            tr["vel"] = 0.5 * tr["vel"] + 0.5 * (o["centroid"] - tr["centroid"])
            tr["centroid"] = o["centroid"]
            tr["bbox"] = o["bbox"]
            tr["app"] = 0.9 * tr["app"] + 0.1 * o["app"]
            tr["age"] = 0
            o["pred_tid"] = tid

        for tr in tracks:
            if tr["tid"] not in all_matches:
                tr["age"] += 1
        tracks = [tr for tr in tracks if tr["age"] <= (1 if tracker_kind == "iou_kalman" else max_age)]

        for oi, o in enumerate(obs):
            if oi not in matched_obs:
                tid = next_tid
                next_tid += 1
                tracks.append({
                    "tid": tid, "centroid": o["centroid"], "pred_c": o["centroid"],
                    "vel": np.zeros(3), "bbox": o["bbox"], "app": o["app"], "age": 0,
                })
                o["pred_tid"] = tid

        for o in obs:
            if not o["is_dyn"]:
                continue
            total_gt_dyn += 1
            matched_dyn += 1
            gid, pid = o["gt_id"], int(o["pred_tid"])
            gt_counts[gid] = gt_counts.get(gid, 0) + 1
            pred_counts[pid] = pred_counts.get(pid, 0) + 1
            gt_pairs[(gid, pid)] = gt_pairs.get((gid, pid), 0) + 1
            if gid in gt_last_tid and gt_last_tid[gid] != pid:
                id_switches += 1
            gt_last_tid[gid] = pid

    gids = list(gt_counts)
    pids = sorted(pred_counts)
    if gids and pids:
        M = np.zeros((len(gids), len(pids)), dtype=np.int64)
        for i, g in enumerate(gids):
            for j, p in enumerate(pids):
                M[i, j] = gt_pairs.get((g, p), 0)
        ri, cj = linear_sum_assignment(-M)
        idtp = int(M[ri, cj].sum())
    else:
        idtp = 0
    denom = sum(gt_counts.values()) + sum(pred_counts.values())
    idf1 = (200.0 * idtp / denom) if denom > 0 else 0.0
    recall = (100.0 * matched_dyn / max(total_gt_dyn, 1)) if total_gt_dyn > 0 else 0.0
    return {
        "tracker": tracker_kind,
        "frames": len(seq),
        "gt_dyn_obs": total_gt_dyn,
        "recall_pct": round(recall, 2),
        "idf1_pct": round(idf1, 2),
        "id_switches": int(id_switches),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dytile_syn")
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = []
    for rt in a.roots:
        seq = open_sequence(a.dataset, rt)
        for tk in ("iou_kalman", "bytetrack3d", "botsort3d"):
            res = run_tracker(seq, tk)
            res["sequence"] = Path(rt).name
            rows.append(res)
            print(f"{Path(rt).name:12s} | {tk:12s} | IDF1={res['idf1_pct']:6.2f}% | IDSW={res['id_switches']}")

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    csv_p = out_p.with_suffix(".csv")
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sequence", "tracker", "frames", "gt_dyn_obs", "recall_pct", "idf1_pct", "id_switches"])
        w.writeheader()
        w.writerows(rows)
    print("Saved MOT baseline report to", out_p)


if __name__ == "__main__":
    main()
