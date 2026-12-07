"""Perception backends:
  * Paper frozen foundation models: GroundedSAM2, RAFTSmall, DINOv2Encoder
  * Precomputed / GT instance adapter: PrecomputedSegmenter (NPZ or Frame.gt_instances)
  * Self-contained torchvision/OpenCV fallbacks: TorchvisionMaskRCNN, OpenCVDISFlow, PatchDescriptorEncoder
"""
from __future__ import annotations

from functools import wraps
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import PerceptionConfig
from ..perception import Instance
from ..state import Frame


def _supports_cuda_bf16(device: str) -> bool:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.version.hip is not None or torch.cuda.get_device_capability(dev)[0] >= 8


def _fp32_deformable_attention(forward):
    """GroundingDINO's CUDA deformable attention op cannot accept BF16 tensors."""
    def as_fp32(value):
        if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16:
            return value.float()
        return value

    @wraps(forward)
    def wrapped(*args, **kwargs):
        with torch.amp.autocast("cuda", enabled=False):
            return forward(*(as_fp32(arg) for arg in args),
                           **{key: as_fp32(value) for key, value in kwargs.items()})

    return wrapped


def _linear_to_srgb_uint8(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _linear_to_srgb_tensor(rgb: np.ndarray | torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """Convert linear RGB (H,W,3) to quantized sRGB float32 [0,1] on device matching _linear_to_srgb_uint8."""
    t = torch.as_tensor(rgb, dtype=torch.float32, device=device).clamp_(0.0, 1.0)
    srgb = torch.where(t <= 0.0031308, 12.92 * t, 1.055 * t.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055)
    return srgb.mul_(255.0).round().clamp_(0.0, 255.0).div_(255.0)


def _prompt_dist(label: str, score: float, prompts: tuple) -> np.ndarray:
    P = max(len(prompts), 1)
    lg = float(np.clip(score, 0.05, 0.99))
    dist = np.full(P, (1.0 - lg) / max(P - 1, 1), dtype=np.float32)
    lbl = label.lower()
    matched = False
    for k, p in enumerate(prompts):
        if p.lower() in lbl or lbl in p.lower():
            dist[k] = lg
            matched = True
    if not matched and P > 0:
        dist[-1] = lg  # "movable object" catch-all slot
    return dist / max(float(dist.sum()), 1e-8)


class GroundedSAM2:
    """GroundingDINO-T (box 0.35 / text 0.25) + SAM2.1-Hiera-Small masks."""

    exact_detection_interval = True

    def __init__(self, cfg: PerceptionConfig, gdino_config: str, gdino_ckpt: str,
                 sam2_config: str, sam2_ckpt: str, device: str = "cuda", *,
                 encoder: DINOv2Encoder | None = None, bf16: bool = True):
        import groundingdino.datasets.transforms as T
        from groundingdino.models.GroundingDINO.ms_deform_attn import MultiScaleDeformableAttention
        from groundingdino.util.inference import load_model
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.cfg, self.device = cfg, device
        self.encoder = encoder
        self.use_bf16 = bf16 and _supports_cuda_bf16(device)
        self.gdino = load_model(gdino_config, gdino_ckpt, device=device)
        if self.use_bf16:
            for module in self.gdino.modules():
                if isinstance(module, MultiScaleDeformableAttention):
                    module.forward = _fp32_deformable_attention(module.forward)
        self.sam = SAM2ImagePredictor(build_sam2(sam2_config, sam2_ckpt, device=device))
        self.caption = " . ".join(cfg.prompts) + " ."
        self.transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def detect(self, rgb: np.ndarray, frame: Frame | None = None) -> list[Instance]:
        from groundingdino.util.inference import predict
        from PIL import Image

        img8 = _linear_to_srgb_uint8(rgb)
        im, _ = self.transform(Image.fromarray(img8), None)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            boxes, logits, phrases = predict(
                self.gdino, im, self.caption,
                self.cfg.gdino_box_threshold, self.cfg.gdino_text_threshold, device=self.device,
            )
        if len(boxes) == 0:
            return []
        H, W = rgb.shape[:2]
        b = boxes.float().cpu().numpy() * np.array([W, H, W, H])
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            self.sam.set_image(img8)
            masks, scores, _ = self.sam.predict(box=xyxy, multimask_output=False)
        masks = np.asarray(masks).reshape(len(xyxy), -1, H, W)[:, 0]
        scores = np.asarray(scores).reshape(len(xyxy), -1)[:, 0]
        out = []
        for m, s, ph, lg in zip(masks, scores, phrases, logits.float().cpu().numpy()):
            out.append(Instance(m.astype(bool), float(s), _prompt_dist(str(ph), float(lg), self.cfg.prompts), label=str(ph)))
        if self.encoder is not None:
            embeddings = self.encoder.encode_many(rgb, [instance.mask for instance in out])
            for instance, embedding in zip(out, embeddings):
                instance.embedding = embedding
                instance.refresh_only_embedding = True
        return out


class TorchvisionMaskRCNN:
    """Self-contained Mask R-CNN v2 segmenter (works out of the box with torchvision)."""

    COCO_MAP = {
        1: "person",
        27: "bag", 28: "movable object", 31: "bag", 32: "movable object", 33: "bag",
        34: "movable object", 37: "movable object", 38: "movable object", 41: "movable object",
        43: "movable object", 44: "bottle", 46: "movable object", 47: "movable object",
        51: "movable object", 62: "chair", 63: "chair", 64: "movable object",
        72: "monitor", 73: "movable object", 74: "movable object", 75: "movable object",
        76: "movable object", 77: "movable object", 84: "box", 85: "movable object",
        86: "movable object", 88: "movable object",
    }

    def __init__(self, cfg: PerceptionConfig, device: str = "cuda"):
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        self.cfg, self.device = cfg, device
        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.net = maskrcnn_resnet50_fpn_v2(weights=weights).eval().to(device)

    @torch.no_grad()
    def detect(self, rgb: np.ndarray, frame: Frame | None = None) -> list[Instance]:
        img8 = _linear_to_srgb_uint8(rgb)
        x = torch.from_numpy(img8).permute(2, 0, 1).float().to(self.device) / 255.0
        use_amp = str(self.device).startswith("cuda") and torch.cuda.is_available()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = self.net([x])[0]
        scores = pred["scores"].float().cpu().numpy()
        labels = pred["labels"].cpu().numpy()
        masks = (pred["masks"][:, 0] >= 0.5).cpu().numpy()
        out = []
        for m, s, lab in zip(masks, scores, labels):
            if float(s) < self.cfg.gdino_box_threshold:
                continue
            mapped = self.COCO_MAP.get(int(lab))
            if mapped is None:
                continue
            out.append(Instance(m.astype(bool), float(s), _prompt_dist(mapped, float(s), self.cfg.prompts)))
        return out


class PrecomputedSegmenter:
    """Loads per-frame instances from Frame.gt_instances or a directory of .npz/.png masks."""

    def __init__(self, cfg: PerceptionConfig, mask_dir: str | Path | None = None):
        self.cfg = cfg
        self.mask_dir = Path(mask_dir) if mask_dir else None

    def detect(self, rgb: np.ndarray, frame: Frame | None = None) -> list[Instance]:
        if frame is not None and frame.gt_instances:
            return [
                Instance(
                    mask=np.asarray(it["mask"], dtype=bool),
                    score=float(it.get("score", 0.95)),
                    label_dist=_prompt_dist(str(it.get("label", "movable object")), float(it.get("score", 0.95)), self.cfg.prompts),
                    embedding=it.get("embedding"),
                )
                for it in frame.gt_instances
            ]
        if self.mask_dir is None or frame is None:
            return []
        npz_path = self.mask_dir / f"{frame.index:06d}.npz"
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as d:
                masks = d["masks"].astype(bool)
                scores = d["scores"].astype(np.float32)
                labels = d["labels"].astype(str)
                embs = d["embeddings"].astype(np.float32) if "embeddings" in d else None
            return [
                Instance(
                    masks[k], float(scores[k]),
                    _prompt_dist(str(labels[k]), float(scores[k]), self.cfg.prompts),
                    None if embs is None else embs[k],
                )
                for k in range(len(masks))
            ]
        return []


class RAFTSmall:
    """torchvision RAFT-Small, 12 refinement updates (expects sRGB [-1, 1] inputs)."""

    def __init__(self, cfg: PerceptionConfig, device: str = "cuda"):
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        self.w = Raft_Small_Weights.DEFAULT
        self.net = raft_small(weights=self.w).eval().to(device)
        self.iters, self.device = cfg.raft_iters, device
        self._cached_rgb: np.ndarray | None = None
        self._cached_tensor: torch.Tensor | None = None

    def _prep_padded(self, x: np.ndarray, ph: int, pw: int) -> torch.Tensor:
        if self._cached_rgb is x and self._cached_tensor is not None:
            return self._cached_tensor
        t = _linear_to_srgb_tensor(x, self.device).permute(2, 0, 1)[None] * 2.0 - 1.0
        return F.pad(t, (0, pw, 0, ph), mode="replicate")

    @torch.no_grad()
    def __call__(self, rgb0: np.ndarray, rgb1: np.ndarray) -> np.ndarray:
        return self.bidirectional(rgb0, rgb1)[0]

    @torch.no_grad()
    def bidirectional(self, rgb0: np.ndarray, rgb1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tuple(flow.cpu().numpy() for flow in self.bidirectional_tensors(rgb0, rgb1))

    @torch.no_grad()
    def bidirectional_tensors(self, rgb0: np.ndarray, rgb1: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        H, W = rgb0.shape[:2]
        ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
        a = self._prep_padded(rgb0, ph, pw)
        b = self._prep_padded(rgb1, ph, pw)
        self._cached_rgb = rgb1
        self._cached_tensor = b
        use_amp = str(self.device).startswith("cuda") and torch.cuda.is_available()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            flows = self.net(torch.cat([a, b], dim=0), torch.cat([b, a], dim=0), num_flow_updates=self.iters)[-1]
        ff = flows[0, :, :H, :W].float().permute(1, 2, 0)
        fb = flows[1, :, :H, :W].float().permute(1, 2, 0)
        return ff, fb


class OpenCVDISFlow:
    """Fast CPU Dense Inverse Search optical flow fallback."""

    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, rgb0: np.ndarray, rgb1: np.ndarray) -> np.ndarray:
        g0 = self.cv2.cvtColor(_linear_to_srgb_uint8(rgb0), self.cv2.COLOR_RGB2GRAY)
        g1 = self.cv2.cvtColor(_linear_to_srgb_uint8(rgb1), self.cv2.COLOR_RGB2GRAY)
        return self.dis.calc(g0, g1, None).astype(np.float32)


class DINOv2Encoder:
    """Frozen DINOv2 ViT-S/14; masked mean of patch tokens -> 384-d prototype."""

    def __init__(self, device: str = "cuda", *, bf16: bool = True, max_batch_size: int = 16):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        self.net = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vits14", trust_repo=True).eval().to(device)
        self.device = device
        self.use_bf16 = bf16 and _supports_cuda_bf16(device)
        self.max_batch_size = max_batch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.encode_many(rgb, [mask])[0]

    @torch.no_grad()
    def encode_many(self, rgb: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
        embeddings = np.zeros((len(masks), 384), dtype=np.float32)
        if not masks:
            return embeddings
        rgb_srgb = _linear_to_srgb_tensor(rgb, self.device).permute(2, 0, 1)
        for offset in range(0, len(masks), self.max_batch_size):
            crop_batch, mask_batch, indices = [], [], []
            for index, mask in enumerate(masks[offset:offset + self.max_batch_size], start=offset):
                rows = np.flatnonzero(mask.any(axis=1))
                if len(rows) == 0:
                    continue
                cols = np.flatnonzero(mask.any(axis=0))
                y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
                crop = rgb_srgb[:, y0:y1, x0:x1]
                crop_mask = torch.from_numpy(mask[y0:y1, x0:x1].astype(np.float32)).to(self.device)
                crop_batch.append(F.interpolate(crop[None], (224, 224), mode="bilinear", align_corners=False)[0])
                mask_batch.append(F.interpolate(crop_mask[None, None], (16, 16), mode="nearest").flatten())
                indices.append(index)
            if not indices:
                continue

            crops = (torch.stack(crop_batch) - self.mean) / self.std
            weights = torch.stack(mask_batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                tokens = self.net.forward_features(crops)["x_norm_patchtokens"]
            pooled = (tokens.float() * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1.0)
            embeddings[indices] = F.normalize(pooled, dim=1).cpu().numpy()
        return embeddings


class PatchDescriptorEncoder:
    """Offline-safe 384-d masked color-histogram + spatial chromatic descriptor fallback."""

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            v = np.ones(384, dtype=np.float32)
            return v / np.linalg.norm(v)
        pix = np.clip(rgb[ys, xs], 0.0, 1.0).astype(np.float32)
        # 1) Rotation/deformation-invariant masked color histograms (3 x 64 = 192-d)
        hists = [np.histogram(pix[:, c], bins=64, range=(0.0, 1.0))[0].astype(np.float32) for c in range(3)]
        h_vec = np.concatenate(hists, axis=0)
        h_vec /= np.linalg.norm(h_vec) + 1e-8
        # 2) Coarse 4x8 spatial grid mean + std (4 x 8 x 6 = 192-d)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = torch.from_numpy(np.ascontiguousarray(rgb[y0:y1, x0:x1])).permute(2, 0, 1).float()[None]
        m = torch.from_numpy(mask[y0:y1, x0:x1].astype(np.float32))[None, None]
        c_sp = F.interpolate(crop * m, (4, 8), mode="bilinear", align_corners=False)[0]
        c2_sp = F.interpolate((crop ** 2) * m, (4, 8), mode="bilinear", align_corners=False)[0]
        w = F.interpolate(m, (4, 8), mode="bilinear", align_corners=False)[0].clamp_min(1e-3)
        mu = c_sp / w
        sd = (c2_sp / w - mu ** 2).clamp_min(0.0).sqrt()
        s_vec = F.normalize(torch.cat([mu.flatten(), sd.flatten()], dim=0), dim=0, eps=1e-8).numpy().astype(np.float32)
        desc = np.concatenate([0.75 * h_vec, 0.66 * s_vec], axis=0)
        return (desc / (np.linalg.norm(desc) + 1e-8)).astype(np.float32)
