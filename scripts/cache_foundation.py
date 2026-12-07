"""Freeze raw Foundation detections for an unstrided, unperturbed RGB-D sequence.

Example:
    python scripts/cache_foundation.py --dataset bonn --root datasets/bonn/rgbd_bonn_balloon \
        --out foundation_cache/bonn/rgbd_bonn_balloon
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dylitegs.backends.foundation import DINOv2Encoder, GroundedSAM2  # noqa: E402
from dylitegs.backends.foundation_cache import FoundationCacheWriter  # noqa: E402
from dylitegs.config import load_config  # noqa: E402
from dylitegs.datasets import open_sequence  # noqa: E402


def _file_identity(path: str | Path) -> dict:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"file": path.name, "sha256": digest.hexdigest()}


def _provenance(detector: GroundedSAM2, encoder: DINOv2Encoder, gdino_config: str, gdino_ckpt: str,
                sam2_config: str, sam2_ckpt: str) -> dict:
    import sam2

    sam2_cfg_path = Path(sam2_config)
    if not sam2_cfg_path.is_file():
        sam2_cfg_path = Path(sam2.__file__).parent / sam2_config
    return {
        "torch_version": str(torch.__version__),
        "groundingdino": {
            "precision": "bf16_autocast_fp32_deformable_attention" if detector.use_bf16 else "fp32",
            "model_source": _file_identity(inspect.getfile(type(detector.gdino))),
            "config": _file_identity(gdino_config),
            "checkpoint": _file_identity(gdino_ckpt),
        },
        "sam2": {
            "precision": "bf16_autocast" if detector.use_bf16 else "fp32",
            "model_source": _file_identity(inspect.getfile(type(detector.sam.model))),
            "config": _file_identity(sam2_cfg_path),
            "checkpoint": _file_identity(sam2_ckpt),
        },
        "dinov2": {
            "variant": "dinov2_vits14",
            "precision": "bf16_autocast" if encoder.use_bf16 else "fp32",
            "model_source": _file_identity(inspect.getfile(type(encoder.net))),
            "checkpoint": _file_identity(Path(torch.hub.get_dir()) / "checkpoints/dinov2_vits14_pretrain.pth"),
            "max_batch_size": encoder.max_batch_size,
        },
    }


def cache_detections(sequence, writer: FoundationCacheWriter, detector: GroundedSAM2, device: str) -> dict:
    if writer.completed_report is not None:
        return writer.completed_report
    cuda = torch.device(device).type == "cuda"
    for i in range(writer.frame_count):
        frame = sequence[i]
        if not writer.contains(frame):
            if cuda:
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            detections = detector.detect(frame.rgb, frame)
            if cuda:
                torch.cuda.synchronize(device)
            detector_ms = 1000.0 * (time.perf_counter() - start)
            writer.write(frame, detections, detector_ms=detector_ms)
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == writer.frame_count:
            print(f"{writer.identity['sequence']} {i + 1}/{writer.frame_count} source frames", flush=True)
    return writer.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", required=True, help="Sequence root folder")
    parser.add_argument("--out", required=True, help="Output cache directory")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/dylitegs_default.yaml"))
    parser.add_argument("--max-frames", type=int, default=0, help="Cache a source-frame prefix for benchmarking (0=all)")
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")

    start = time.perf_counter()
    cfg = load_config(args.config)
    sequence = open_sequence(args.dataset, args.root)
    frame_count = min(args.max_frames or len(sequence), len(sequence))
    if frame_count == 0:
        parser.error(f"no RGB-D source frames in {args.root}")
    model_args = tuple(os.environ[k] for k in ("GDINO_CONFIG", "GDINO_CKPT", "SAM2_CONFIG", "SAM2_CKPT"))
    encoder = DINOv2Encoder(cfg.device)
    detector = GroundedSAM2(cfg.perception, *model_args, cfg.device, encoder=encoder)
    writer = FoundationCacheWriter(cfg.perception, args.out, args.dataset, args.root, frame_count,
                                  _provenance(detector, encoder, *model_args), sequence_frames=len(sequence))
    report = cache_detections(sequence, writer, detector, cfg.device)
    print(json.dumps({**report, "invocation_wall_time_s": time.perf_counter() - start}), flush=True)


if __name__ == "__main__":
    main()
