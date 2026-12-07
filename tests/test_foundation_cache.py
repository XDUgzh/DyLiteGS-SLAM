import numpy as np
from PIL import Image
import pytest
import torch

from dylitegs.backends.foundation import DINOv2Encoder, PrecomputedSegmenter
from dylitegs.config import PerceptionConfig
from dylitegs.datasets import open_sequence
from dylitegs.perception import Instance, PerceptionFrontEnd
from dylitegs.state import Frame


def test_dino_batches_nonempty_crops_without_reordering(monkeypatch):
    class ToyVisionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward_features(self, crops):
            self.batch_sizes.append(len(crops))
            tokens = crops.new_zeros((len(crops), 256, 384))
            # One known signature for black crops and another for white crops.
            bright = crops[:, 0, 0, 0] > 0
            tokens[:, :, 0] = (~bright)[:, None]
            tokens[:, :, 42] = bright[:, None]
            return {"x_norm_patchtokens": tokens}

    model = ToyVisionModel()
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: model)
    encoder = DINOv2Encoder("cpu")
    rgb = np.zeros((21, 23, 3), np.float32)
    rgb[10:] = 1.0
    top = np.zeros((21, 23), bool)
    bottom = top.copy()
    top[2:5, 3:11] = True
    bottom[12:20, 3:11] = True
    actual = encoder.encode_many(rgb, [top, np.zeros_like(top), bottom])

    expected = np.zeros((3, 384), np.float32)
    expected[0, 0] = expected[2, 42] = 1.0
    np.testing.assert_array_equal(actual, expected)
    assert model.batch_sizes == [2]


def _write_bonn(tmp_path):
    root = tmp_path / "scene"
    root.mkdir()
    rgb_rows, depth_rows = [], []
    for i in range(9):
        rgb_name, depth_name = f"rgb_{i}.png", f"depth_{i}.png"
        Image.fromarray(np.full((17, 19, 3), 20 * i, np.uint8)).save(root / rgb_name)
        Image.fromarray(np.full((17, 19), 5000, np.uint16)).save(root / depth_name)
        rgb_rows.append(f"{i / 30:.6f} {rgb_name}\n")
        depth_rows.append(f"{i / 30:.6f} {depth_name}\n")
    (root / "rgb.txt").write_text("".join(rgb_rows), encoding="utf-8")
    (root / "depth.txt").write_text("".join(depth_rows), encoding="utf-8")
    return root


def test_source_index_survives_stride_drop_and_jitter(tmp_path):
    root = _write_bonn(tmp_path)
    full = open_sequence("bonn", root)
    sampled = open_sequence("bonn", root, stride=2, drop_rate=0.35, jitter_rel=0.3, seed=3)

    assert [sampled[i].index for i in range(len(sampled))] == [0, 1, 2]
    assert [sampled[i].source_index for i in range(len(sampled))] == [0, 4, 6]
    for i, source_index in enumerate((0, 4, 6)):
        np.testing.assert_array_equal(sampled[i].rgb, full[source_index].rgb)


class _FrozenModels:
    exact_detection_interval = True

    def detect(self, rgb, frame):
        m = np.zeros(frame.depth.shape, dtype=bool)
        m[3:13, 4:12] = True
        emb = np.zeros(384, np.float32)
        emb[11] = 1
        return [Instance(m, 0.83, np.array([0.31, 0.69], np.float32), emb,
                         label="bag", refresh_only_embedding=True)]


def _frame(index, source_index):
    rgb = np.full((17, 19, 3), 0.125 + index / 32.0, np.float32)
    depth = np.ones(rgb.shape[:2], np.float32)
    return Frame(index, index / 30.0, rgb, depth, np.eye(3), source_index=source_index)


def test_foundation_detection_interval_counts_processed_frames():
    front = PerceptionFrontEnd(PerceptionConfig(sam_min_area_px=1), _FrozenModels(), None, None)
    flow = np.zeros((17, 19, 2), np.float32)
    refreshes = []
    for index in range(12):
        front.instances(_frame(index, 3 * index), flow, flow, 0.0)
        if front.last_detection_refresh:
            refreshes.append(index)
    assert refreshes == [0, 5, 10]


def test_persistent_motion_and_association_do_not_refresh_every_frame():
    front = PerceptionFrontEnd(PerceptionConfig(sam_min_area_px=1), _FrozenModels(), None, None)
    flow = np.zeros((17, 19, 2), np.float32)
    refreshes = []
    for index in range(15):
        front.instances(_frame(index, index), flow, flow, 0.2 if index > 0 else 0.0)
        front.note_association({7}, {8})
        if front.last_detection_refresh:
            refreshes.append(index)
    assert refreshes == [0, 4, 9, 14]


def test_frozen_cache_replays_raw_refreshes_and_keeps_live_flow_appearance(tmp_path):
    from dylitegs.backends.foundation_cache import FoundationCacheWriter, FrozenFoundationSegmenter

    cfg = PerceptionConfig(prompts=("chair", "bag"), sam_min_area_px=1)
    root = tmp_path / "scene"
    cache_dir = tmp_path / "cache"
    writer = FoundationCacheWriter(cfg, cache_dir, "bonn", root, 15, {"models": "test"})
    segmenter = _FrozenModels()
    for source_index in range(15):
        frame = _frame(source_index // 2, source_index)
        detections = [] if source_index == 12 else segmenter.detect(frame.rgb, frame)
        writer.write(frame, detections, detector_ms=9.0)
    report = writer.finish()
    assert report["mean_detector_ms"] == 9.0

    replay = FrozenFoundationSegmenter(cfg, cache_dir, dataset="bonn", sequence_root=root)
    assert replay.detect(_frame(6, 12).rgb, _frame(6, 12)) == []
    with pytest.raises(FileNotFoundError, match="000015"):
        replay.detect(_frame(7, 15).rgb, _frame(7, 15))
    altered = _frame(1, 2)
    altered.K[0, 0] *= 2
    with pytest.raises(ValueError, match="fingerprint"):
        replay.detect(altered.rgb, altered)

    class MotionFlow:
        def bidirectional(self, rgb0, rgb1):
            forward = np.zeros((17, 19, 2), np.float32)
            forward[..., 0] = 1
            return forward, -forward

    class RuntimeEncoder:
        def encode_many(self, rgb, masks):
            vectors = np.zeros((len(masks), 384), np.float32)
            vectors[:, 31] = 1
            return vectors

    direct_front = PerceptionFrontEnd(cfg, segmenter, MotionFlow(), RuntimeEncoder())
    frozen_front = PerceptionFrontEnd(cfg, replay, MotionFlow(), RuntimeEncoder())
    normals = np.zeros((17, 19, 3), np.float32)
    normals[..., 2] = 1
    for index, source_index in enumerate((0, 2, 4, 6)):
        if index == 2:
            direct_front.request_refresh()
            frozen_front.request_refresh()
        frame = _frame(index, source_index)
        online, _ = direct_front.observe(frame, np.eye(4), normals)
        frozen, _ = frozen_front.observe(frame, np.eye(4), normals)
        assert direct_front.last_detection_refresh == frozen_front.last_detection_refresh == (index % 2 == 0)
        assert len(online) == len(frozen) == 1
        np.testing.assert_array_equal(frozen[0].embedding, online[0].embedding)
        np.testing.assert_array_equal(frozen[0].semantic_dist, online[0].semantic_dist)
        assert frozen[0].semantic_conf == online[0].semantic_conf
        np.testing.assert_array_equal(frozen[0].mask, online[0].mask)
        assert np.argmax(frozen[0].embedding) == (11 if index % 2 == 0 else 31)
        assert np.flatnonzero(frozen[0].mask[5])[0] == (4 if index % 2 == 0 else 5)


def test_legacy_precomputed_embeddings_propagate(tmp_path):
    cfg = PerceptionConfig(prompts=("bag",), sam_min_area_px=1)
    mask = np.zeros((17, 19), bool)
    mask[3:13, 4:12] = True
    embedding = np.eye(1, 384, 9, dtype=np.float32)
    np.savez(tmp_path / "000000.npz", masks=mask[None], scores=[0.9], labels=["bag"], embeddings=embedding)
    front = PerceptionFrontEnd(cfg, PrecomputedSegmenter(cfg, tmp_path), None, None)
    flow = np.zeros((17, 19, 2), np.float32)
    front.instances(_frame(0, 0), flow, flow, 0.0)
    result = front.instances(_frame(1, 13), flow, flow, 0.0)
    np.testing.assert_array_equal(result[0].embedding, embedding[0])


def test_frozen_extraction_resumes_and_commits_source_frames(tmp_path):
    from dylitegs.backends.foundation_cache import FoundationCacheWriter, FrozenFoundationSegmenter
    from scripts.cache_foundation import cache_detections

    cfg = PerceptionConfig(prompts=("chair", "bag"))
    src = [_frame(i, i) for i in range(3)]
    cache_dir = tmp_path / "cache"
    root = tmp_path / "scene"
    models = _FrozenModels()
    writer = FoundationCacheWriter(cfg, cache_dir, "bonn", root, len(src), {"models": "test"})
    writer.write(src[0], models.detect(src[0].rgb, src[0]), detector_ms=1.0)
    with pytest.raises(ValueError, match="incomplete"):
        FrozenFoundationSegmenter(cfg, cache_dir)

    class ResumingDetector:
        def detect(self, rgb, frame):
            assert frame.source_index != 0
            return models.detect(rgb, frame)

    resumed = FoundationCacheWriter(cfg, cache_dir, "bonn", root, len(src), {"models": "test"})
    report = cache_detections(src, resumed, ResumingDetector(), "cpu")
    assert report["frames"] == 3
    segmenter = FrozenFoundationSegmenter(cfg, cache_dir, dataset="bonn", sequence_root=root)
    assert segmenter.detect(src[2].rgb, src[2])[0].label == "bag"
