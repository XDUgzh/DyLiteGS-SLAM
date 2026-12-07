"""Aggregate multi-seed / multi-sequence run summaries with Mean +/- SD, 95% CIs, and Wilcoxon tests.

Usage:
  python scripts/evaluate_run.py --runs outputs/bonn_cfc_s* --ref outputs/bonn_full_s* --out outputs/agg.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.evaluation import paired_comparison_stats  # noqa: E402


def _load_summaries(paths: list[str]) -> list[dict]:
    items = []
    for p in paths:
        fp = Path(p)
        sf = fp / "summary.json" if fp.is_dir() else fp
        if sf.is_file():
            items.append(json.loads(sf.read_text(encoding="utf-8")))
    return items


def _stat_row(vals: list[float]) -> dict[str, float | int | None]:
    arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "sd": None}
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def summarize_group(runs: list[dict]) -> dict:
    succ = [r for r in runs if r["trajectory"]["success"]]
    return {
        "total_runs": len(runs),
        "successful_runs": len(succ),
        "success_rate_pct": 100.0 * len(succ) / max(len(runs), 1),
        "conditional_ate_cm": _stat_row([r["trajectory"]["ate_rmse_cm"] for r in succ]),
        "penalized_ate_cm": _stat_row([r["trajectory"]["penalized_ate_cm"] for r in runs]),
        "coverage_pct": _stat_row([r["trajectory"]["r_traj_pct"] for r in runs]),
        "fit_psnr_db": _stat_row([r["rendering"]["fit_full_psnr_db"] for r in succ]),
        "fit_dynamic_psnr_db": _stat_row([r["rendering"]["fit_dynamic_psnr_db"] for r in succ]),
        "heldout_psnr_db": _stat_row([r["rendering"]["heldout_full_psnr_db"] for r in succ]),
        "e2e_ms": _stat_row([r["runtime_resources"].get("mean_e2e_ms") for r in runs]),
        "dynamic_ms": _stat_row([r["runtime_resources"].get("mean_dynamic_ms") for r in runs]),
        "peak_gpu_gb": _stat_row([r["runtime_resources"].get("peak_gpu_gb") for r in runs]),
        "storage_mb": _stat_row([r["runtime_resources"].get("end_storage_mb") for r in runs]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Run directories or summary.json files")
    ap.add_argument("--ref", nargs="*", default=[], help="Optional reference runs for paired comparison")
    ap.add_argument("--out", required=True, help="Output JSON summary path")
    ap.add_argument("--per-seq-csv", default=None, help="Optional CSV output of per-run metrics")
    a = ap.parse_args()

    runs = _load_summaries(a.runs)
    report: dict = {"primary": summarize_group(runs), "per_run": runs}
    if a.ref:
        refs = _load_summaries(a.ref)
        report["reference"] = summarize_group(refs)
        if len(runs) == len(refs):
            report["paired_ate_vs_ref"] = paired_comparison_stats(
                [r["trajectory"]["penalized_ate_cm"] for r in refs],
                [r["trajectory"]["penalized_ate_cm"] for r in runs],
            )
            report["paired_e2e_vs_ref"] = paired_comparison_stats(
                [r["runtime_resources"].get("mean_e2e_ms", np.nan) for r in refs],
                [r["runtime_resources"].get("mean_e2e_ms", np.nan) for r in runs],
            )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if a.per_seq_csv:
        with Path(a.per_seq_csv).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "dataset", "sequence", "seed", "controller", "success", "r_traj_pct",
                "ate_rmse_cm", "penalized_ate_cm", "fit_psnr_db", "heldout_psnr_db",
                "mean_dynamic_ms", "mean_e2e_ms", "peak_gpu_gb", "end_storage_mb",
            ])
            for r in runs:
                w.writerow([
                    r["dataset"], r["sequence"], r["seed"], r["controller"],
                    r["trajectory"]["success"], r["trajectory"]["r_traj_pct"],
                    r["trajectory"]["ate_rmse_cm"], r["trajectory"]["penalized_ate_cm"],
                    r["rendering"]["fit_full_psnr_db"], r["rendering"]["heldout_full_psnr_db"],
                    r["runtime_resources"].get("mean_dynamic_ms"),
                    r["runtime_resources"].get("mean_e2e_ms"),
                    r["runtime_resources"].get("peak_gpu_gb"),
                    r["runtime_resources"].get("end_storage_mb"),
                ])
    print("Saved aggregated report to", out)


if __name__ == "__main__":
    main()
