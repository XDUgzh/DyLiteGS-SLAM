"""Lossless, source-frame-addressed storage for frozen Foundation detections."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ..config import PerceptionConfig
from ..perception import Instance
from ..state import Frame


FOUNDATION_MANIFEST = "foundation_manifest.json"
_FORMAT = "dylitegs.foundation.v1"


def _detector_config(cfg: PerceptionConfig) -> dict:
    return {
        "prompts": list(cfg.prompts),
        "gdino_box_threshold": cfg.gdino_box_threshold,
        "gdino_text_threshold": cfg.gdino_text_threshold,
        "dino_dim": cfg.dino_dim,
    }


def _fingerprint(rgb: np.ndarray, K: np.ndarray) -> str:
    """Bind detections to the exact standardized/resized RGB and calibration."""
    image = np.ascontiguousarray(rgb, dtype="<f4")
    h = hashlib.sha256(np.asarray(image.shape, dtype="<i8").tobytes())
    h.update(memoryview(image).cast("B"))
    h.update(np.asarray(K, dtype="<f8").tobytes())
    return h.hexdigest()


def _frame_path(cache_dir: Path, source_index: int) -> Path:
    return cache_dir / "frames" / f"{source_index:06d}.npz"


def _check_fingerprint(data, path: Path, rgb: np.ndarray, frame: Frame) -> None:
    if str(data["fingerprint"].item()) != _fingerprint(rgb, frame.K):
        raise ValueError(f"Foundation cache input fingerprint mismatch in {path}")


def _atomic_write(path: Path, write) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temp.replace(path)
        finally:
            handle.close()
            temp.unlink(missing_ok=True)


class FoundationCacheWriter:
    """Resume atomically written detections and publish a manifest after all frames are present."""

    def __init__(self, cfg: PerceptionConfig, cache_dir: str | Path, dataset: str, sequence_root: str | Path,
                 frame_count: int, provenance: dict, *, sequence_frames: int | None = None):
        if frame_count <= 0:
            raise ValueError("Foundation cache requires at least one source frame")
        self.cfg = cfg
        self.cache_dir = Path(cache_dir)
        self.manifest_path = self.cache_dir / FOUNDATION_MANIFEST
        self.frame_count = frame_count
        self.identity = {
            "format": _FORMAT,
            "dataset": dataset.lower(),
            "sequence": Path(sequence_root).name,
            "source_frames": frame_count if sequence_frames is None else sequence_frames,
            "cached_frames": frame_count,
            "detector_config": _detector_config(cfg),
            "provenance": provenance,
        }
        (self.cache_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.completed_report = None
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing["identity"] != self.identity:
                raise ValueError(f"Foundation cache inputs differ from {self.manifest_path}")
            self.completed_report = existing["report"] if existing["complete"] else None
        else:
            self._write_manifest(None)

    def _write_manifest(self, report: dict | None) -> None:
        payload = {"identity": self.identity, "complete": report is not None, "report": report}
        body = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        _atomic_write(self.manifest_path, lambda handle: handle.write(body))

    def _path(self, frame: Frame) -> Path:
        index = frame.source_index
        if index is None or not 0 <= index < self.frame_count:
            raise ValueError(f"Invalid Foundation cache source index {index}")
        return _frame_path(self.cache_dir, index)

    def contains(self, frame: Frame) -> bool:
        path = self._path(frame)
        if not path.is_file():
            return False
        with np.load(path, allow_pickle=False) as data:
            _check_fingerprint(data, path, frame.rgb, frame)
        return True

    def write(self, frame: Frame, detections: list[Instance], *, detector_ms: float) -> None:
        path = self._path(frame)
        if self.completed_report is not None:
            raise ValueError(f"Foundation cache already finalized in {self.manifest_path}")
        count = len(detections)
        height, width = frame.depth.shape
        masks = np.empty((count, height, width), dtype=bool)
        scores = np.empty(count, dtype=np.float64)
        distributions = np.empty((count, len(self.cfg.prompts)), dtype=np.float32)
        embeddings = np.empty((count, self.cfg.dino_dim), dtype=np.float32)
        labels = []
        for k, detection in enumerate(detections):
            if detection.embedding is None or detection.label is None:
                raise ValueError("Foundation detections require a label and a DINOv2 embedding")
            masks[k] = detection.mask
            scores[k] = detection.score
            labels.append(detection.label)
            distributions[k] = detection.label_dist
            embeddings[k] = detection.embedding
        packed_masks = np.packbits(masks.reshape(count, height * width), axis=1)
        fingerprint = _fingerprint(frame.rgb, frame.K)
        _atomic_write(path, lambda handle: np.savez_compressed(
            handle, packed_masks=packed_masks, shape=(height, width), scores=scores, labels=np.asarray(labels, dtype=str),
            label_distributions=distributions, embeddings=embeddings, fingerprint=fingerprint, detector_ms=detector_ms,
        ))

    def finish(self) -> dict:
        if self.completed_report is not None:
            return self.completed_report
        detector_times = []
        bytes_written = 0
        for source_index in range(self.frame_count):
            path = _frame_path(self.cache_dir, source_index)
            bytes_written += path.stat().st_size
            with np.load(path, allow_pickle=False) as data:
                detector_times.append(float(data["detector_ms"].item()))
        report = {
            "frames": self.frame_count,
            "frame_file_bytes": bytes_written,
            "detector_total_s": float(np.sum(detector_times) / 1000.0),
            "mean_detector_ms": float(np.mean(detector_times)),
            "median_detector_ms": float(np.median(detector_times)),
            "p90_detector_ms": float(np.percentile(detector_times, 90)),
            "detector_timing_scope": "GroundingDINO, SAM2.1, and batched detection-crop DINOv2 with preprocessing",
        }
        self._write_manifest(report)
        self.completed_report = report
        return report


class FrozenFoundationSegmenter:
    """Serve raw detections at live refresh events; flow and filtering remain with the front end."""

    exact_detection_interval = True

    def __init__(self, cfg: PerceptionConfig, cache_dir: str | Path, *, dataset: str | None = None,
                 sequence_root: str | Path | None = None):
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / FOUNDATION_MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        identity = manifest["identity"]
        if identity["format"] != _FORMAT or not manifest["complete"]:
            raise ValueError(f"Unsupported or incomplete Foundation cache in {manifest_path}")
        if (dataset is not None and identity["dataset"] != dataset.lower()) or (
            sequence_root is not None and identity["sequence"] != Path(sequence_root).name
        ):
            raise ValueError(f"Foundation cache dataset or sequence differs from {manifest_path}")
        if identity["detector_config"] != _detector_config(cfg):
            raise ValueError(f"Foundation cache detector configuration differs from {manifest_path}")
        self.identity = identity

    def detect(self, rgb: np.ndarray, frame: Frame | None = None) -> list[Instance]:
        if frame is None or frame.source_index is None:
            raise ValueError("Frozen Foundation detections require an original sequence-frame index")
        path = _frame_path(self.cache_dir, frame.source_index)
        if not path.is_file():
            raise FileNotFoundError(f"Missing Foundation detections for source frame {frame.source_index}: {path}")
        with np.load(path, allow_pickle=False) as data:
            _check_fingerprint(data, path, rgb, frame)
            height, width = data["shape"]
            if (height, width) != frame.depth.shape:
                raise ValueError(f"Foundation cache mask dimensions differ from frame in {path}")
            packed = data["packed_masks"]
            masks = np.unpackbits(packed, axis=1, count=int(height * width)).view(bool)
            masks = masks.reshape(len(masks), height, width)
            return [
                Instance(mask, float(score), label_dist, embedding, str(label), refresh_only_embedding=True)
                for mask, score, label_dist, embedding, label in zip(
                    masks, data["scores"], data["label_distributions"], data["embeddings"], data["labels"], strict=True
                )
            ]
