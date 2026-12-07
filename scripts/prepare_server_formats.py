"""Prepare zero-copy server directory views and YAML configs for external SLAM baselines.

Creates idempotent symlinks/configs inside the standardized datasets directory so
2DGS-SLAM, MonoGS, SplaTAM, Gaussian-SLAM, ORB-SLAM3, DynaSLAM, DynaGSLAM,
DG-SLAM, WildGS-SLAM, RGD-SLAM, RoDyn-SLAM, Flow4DGS-SLAM, and 4DGS-SLAM
can all consume `datasets/{bonn,tum,scannet,dynad435i,dytile_syn}` without copying PNGs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

INTRINSICS_PRESETS = {
    "fr1": (517.3, 516.5, 318.6, 255.3, 5000.0),
    "fr2": (520.9, 521.0, 325.1, 249.7, 5000.0),
    "fr3": (535.4, 539.2, 320.1, 247.6, 5000.0),
    "bonn": (542.822841, 542.576870, 315.593520, 237.756098, 5000.0),
    "dynad435i": (607.732483, 606.670288, 323.046570, 243.135941, 1000.0),
    "scannet": (577.590698, 578.729797, 318.905426, 242.683609, 1000.0),
}


def _safe_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst, target_is_directory=src.is_dir())


def _write_orbslam_yaml(path: Path, fx: float, fy: float, cx: float, cy: float,
                        depth_scale: float, w: int = 640, h: int = 480) -> None:
    content = (
        "%YAML:1.0\n"
        "File.version: \"1.0\"\n"
        "Camera.type: \"PinHole\"\n"
        f"Camera1.fx: {fx}\n"
        f"Camera1.fy: {fy}\n"
        f"Camera1.cx: {cx}\n"
        f"Camera1.cy: {cy}\n"
        "Camera1.k1: 0.0\nCamera1.k2: 0.0\nCamera1.p1: 0.0\nCamera1.p2: 0.0\n"
        "Camera.fps: 30\n"
        "Camera.RGB: 1\n"
        f"Camera.width: {w}\n"
        f"Camera.height: {h}\n"
        "Stereo.ThDepth: 40.0\n"
        "Stereo.b: 0.07732\n"
        f"RGBD.DepthMapFactor: {depth_scale}\n"
        "ORBextractor.nFeatures: 1000\n"
        "ORBextractor.scaleFactor: 1.2\n"
        "ORBextractor.nLevels: 8\n"
        "ORBextractor.iniThFAST: 20\n"
        "ORBextractor.minThFAST: 7\n"
    )
    path.write_text(content, encoding="utf-8")


def _sequence_counts(seq: Path, dataset: str) -> dict:
    return {
        "dataset": dataset,
        "sequence": seq.name,
        "rgb": sum(p.is_file() for p in (seq / "rgb").glob("*")),
        "depth": sum(p.is_file() for p in (seq / "depth").glob("*")),
    }


def prepare_scannet_views(scan_root: Path) -> list[dict]:
    records = []
    if not scan_root.is_dir():
        return records
    for seq in sorted(p for p in scan_root.iterdir() if p.is_dir()):
        frames = seq / "frames"
        frames.mkdir(exist_ok=True)
        for sub_src, sub_dst in [("rgb", "color"), ("depth", "depth"), ("pose", "pose")]:
            sp = seq / sub_src
            if sp.is_dir():
                _safe_symlink(sp, frames / sub_dst)
        intr_file = seq / "intrinsic.txt"
        intr_dir = frames / "intrinsic"
        intr_dir.mkdir(exist_ok=True)
        if intr_file.is_file():
            _safe_symlink(intr_file, intr_dir / "intrinsic_depth.txt")
            _safe_symlink(intr_file, intr_dir / "intrinsic_color.txt")
        records.append(_sequence_counts(seq, "scannet"))
    return records


def prepare_tum_like_configs(ds_root: Path, ds_name: str) -> list[dict]:
    records = []
    if not ds_root.is_dir():
        return records
    for seq in sorted(p for p in ds_root.iterdir() if p.is_dir()):
        sname = seq.name.lower()
        if ds_name == "bonn":
            key = "bonn"
        elif ds_name == "dynad435i":
            key = "dynad435i"
        elif "freiburg1" in sname:
            key = "fr1"
        elif "freiburg2" in sname:
            key = "fr2"
        else:
            key = "fr3"
        fx, fy, cx, cy, dscale = INTRINSICS_PRESETS[key]
        orb_yaml = seq / "orbslam3.yaml"
        if not orb_yaml.is_file():
            _write_orbslam_yaml(orb_yaml, fx, fy, cx, cy, dscale)
        records.append(_sequence_counts(seq, ds_name))
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-root", required=True, help="Path containing bonn/, tum/, scannet/, dynad435i/, dytile_syn/")
    ap.add_argument("--manifest", default=None, help="Optional dataset_manifest.json for strict count verification")
    a = ap.parse_args()

    root = Path(a.datasets_root)
    summary = []
    summary.extend(prepare_tum_like_configs(root / "bonn", "bonn"))
    summary.extend(prepare_tum_like_configs(root / "tum", "tum"))
    summary.extend(prepare_scannet_views(root / "scannet"))
    summary.extend(prepare_tum_like_configs(root / "dynad435i", "dynad435i"))
    synthetic_root = root / "dytile_syn"
    if synthetic_root.is_dir():
        summary.extend(_sequence_counts(seq, "dytile_syn") for seq in sorted(synthetic_root.iterdir()) if seq.is_dir())

    print(f"Prepared server format views for {len(summary)} sequences under {root}")
    for row in summary:
        print(f"  {row['dataset']:10s} | {row['sequence']:42s} | rgb={row['rgb']:5d} | depth={row['depth']:5d}")

    if a.manifest:
        if not Path(a.manifest).is_file():
            raise SystemExit(f"Dataset manifest not found: {a.manifest}")
        exp = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        expected = exp["sequences"]
        exp_map = {(x["dataset"], x["sequence"]): x for x in expected}
        if len(exp_map) != len(expected) or len(expected) != exp.get("total_sequences", len(expected)):
            raise SystemExit("Dataset manifest has duplicate entries or an inconsistent total_sequences")
        observed = {(row["dataset"], row["sequence"]): row for row in summary}
        missing = sorted(exp_map.keys() - observed.keys())
        unexpected = sorted(observed.keys() - exp_map.keys())
        if missing or unexpected:
            raise SystemExit(f"Dataset sequence mismatch: missing={missing}, unexpected={unexpected}")
        mismatches = []
        for key, row in observed.items():
            expected_row = exp_map[key]
            if (row["rgb"], row["depth"]) != (expected_row["rgb_count"], expected_row["depth_count"]):
                mismatches.append((key, row, expected_row))
        if mismatches:
            raise SystemExit(f"Dataset verification mismatches: {mismatches}")
        print("Manifest count verification PASSED.")


if __name__ == "__main__":
    main()
