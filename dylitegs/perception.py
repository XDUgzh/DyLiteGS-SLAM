"""Perception front-end (Sec. 3.2): instances, flow, motion-only regions, evidence scalars.

Frozen perception networks are wrapped behind small protocols:

* ``InstanceSegmenter``  -> GroundingDINO-T + SAM2.1-Hiera-Small (or MaskRCNN / Precomputed)
* ``FlowEstimator``      -> RAFT-Small, 12 updates, forward-backward check (or OpenCV DIS)
* ``AppearanceEncoder``  -> frozen DINOv2 (384-d) (or patch descriptor fallback)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from .config import PerceptionConfig
from .geometry import backproject, depth_normals, transform
from .state import Frame, Observation


_WARP_BINARY_TOLERANCE = 1e-4


@dataclass
class Instance:
    mask: np.ndarray
    score: float
    label_dist: np.ndarray       # distribution over prompts
    embedding: np.ndarray | None = None
    label: str | None = None
    refresh_only_embedding: bool = False


class InstanceSegmenter(Protocol):
    def detect(self, rgb: np.ndarray, frame: Frame | None = None) -> list[Instance]: ...


class FlowEstimator(Protocol):
    def __call__(self, rgb0: np.ndarray, rgb1: np.ndarray) -> np.ndarray: ...   # (H,W,2) u,v


class AppearanceEncoder(Protocol):
    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray: ...    # (384,)


# ----------------------------------------------------------------------- helpers
@lru_cache(maxsize=4)
def _pixel_axes(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(height, dtype=np.float32)[:, None], np.arange(width, dtype=np.float32)[None, :]


def _flow_maps(flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vv, uu = _pixel_axes(*flow.shape[:2])
    return (uu + flow[..., 0]).astype(np.float32, copy=False), (vv + flow[..., 1]).astype(np.float32, copy=False)


def warp_by_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Backward-sample ``img`` using displacement field ``flow`` (dx, dy)."""
    map_x, map_y = _flow_maps(flow)
    try:
        import cv2
        return cv2.remap(
            np.ascontiguousarray(img, dtype=np.float32),
            map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
    except ImportError:
        coords = [map_y, map_x]
        if img.ndim == 2:
            return ndimage.map_coordinates(img.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
        return np.stack(
            [ndimage.map_coordinates(img[..., c].astype(np.float32), coords, order=1, mode="constant", cval=0.0)
             for c in range(img.shape[2])],
            axis=-1,
        )


def propagate_mask(mask_prev: np.ndarray, flow_f: np.ndarray | None, flow_b: np.ndarray | None = None) -> np.ndarray:
    """Propagate a mask from t-1 to t. Uses hole-free inverse warping with flow_b (t->t-1) when available."""
    if flow_b is not None:
        warped = warp_by_flow(mask_prev.astype(np.float32), flow_b) >= 0.5
        return ndimage.binary_closing(warped, iterations=1)
    if flow_f is not None:
        return forward_warp_mask(mask_prev, flow_f)
    return mask_prev.copy()


def propagate_masks(masks: list[np.ndarray], flow_f: np.ndarray | None,
                    flow_b: np.ndarray | None = None) -> list[np.ndarray]:
    """Propagate independent masks with one backward coordinate field."""
    if not masks:
        return []
    if flow_b is None:
        return [propagate_mask(mask, flow_f) for mask in masks]
    if any(mask.dtype != np.bool_ for mask in masks):
        return [propagate_mask(mask, flow_f, flow_b) for mask in masks]
    try:
        import cv2
    except ImportError:
        return [propagate_mask(mask, flow_f, flow_b) for mask in masks]

    map_x, map_y = _flow_maps(flow_b)
    offset_map, weight_map = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    result = []
    for offset in range(0, len(masks), 16):
        batch = masks[offset:offset + 16]
        # For binary uint8 inputs, OpenCV rounds the bilinear value at exactly 0.5.
        image = np.stack(batch, axis=-1, dtype=np.uint8)
        warped = cv2.remap(image, offset_map, weight_map, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        closed = cv2.morphologyEx(warped, cv2.MORPH_CLOSE, cross,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        result.extend(np.ascontiguousarray(mask, dtype=bool)
                      for mask in np.moveaxis(closed.reshape(*batch[0].shape, len(batch)), -1, 0))
    return result


def forward_warp_mask(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Propagate a mask at t-1 to t with forward flow."""
    H, W = mask.shape
    v, u = np.nonzero(mask)
    if len(v) == 0:
        return np.zeros_like(mask, bool)
    u2 = np.round(u + flow[v, u, 0]).astype(int)
    v2 = np.round(v + flow[v, u, 1]).astype(int)
    ok = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
    out = np.zeros_like(mask, bool)
    out[v2[ok], u2[ok]] = True
    return ndimage.binary_closing(out, iterations=1)


def fb_consistent(flow_primary: np.ndarray, flow_reverse: np.ndarray, thr: float) -> np.ndarray:
    back = warp_by_flow(flow_reverse, flow_primary)
    return np.linalg.norm(flow_primary + back, axis=-1) < thr


def ego_flow(depth_src: np.ndarray, K: np.ndarray, T_dst_from_src: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flow induced purely by rigid camera motion T_dst_from_src = T_wc_dst^-1 @ T_wc_src."""
    H, W = depth_src.shape
    vv, uu = _pixel_axes(H, W)
    z = depth_src
    P = np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], -1).reshape(-1, 3)
    Q = transform(T_dst_from_src, P).reshape(H, W, 3)
    zq = np.maximum(Q[..., 2], 1e-6)
    u1 = K[0, 0] * Q[..., 0] / zq + K[0, 2]
    v1 = K[1, 1] * Q[..., 1] / zq + K[1, 2]
    f = np.stack([u1 - uu, v1 - vv], -1)
    f[z <= 0] = 0.0
    return f.astype(np.float32), Q[..., 2].astype(np.float32)


@lru_cache(maxsize=8)
def _pixel_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    rows = torch.arange(height, device=device, dtype=torch.float32)
    cols = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def _backproject_tensor(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    pixels = _pixel_grid(*depth.shape, depth.device)
    xy = (pixels - K[:2, 2]) * depth[..., None] / K.diagonal()[:2]
    return torch.cat((xy, depth[..., None]), dim=-1)


def _depth_normals_from_xyz(depth: torch.Tensor, xyz: torch.Tensor, max_rel_jump: float) -> torch.Tensor:
    normal = torch.zeros_like(xyz)
    dx = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    dy = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    n = torch.linalg.cross(dx, dy)
    n /= torch.linalg.vector_norm(n, dim=-1, keepdim=True) + 1e-12
    n = torch.where(n[..., 2:] > 0, -n, n)
    good = (depth > 0) & torch.isfinite(depth)
    jump = max_rel_jump * depth[1:-1, 1:-1].clamp_min(1e-6)
    reliable = (good[1:-1, 1:-1] & good[1:-1, :-2] & good[1:-1, 2:]
                & good[:-2, 1:-1] & good[2:, 1:-1]
                & (dx[..., 2].abs() <= jump) & (dy[..., 2].abs() <= jump))
    normal[1:-1, 1:-1] = torch.where(reliable[..., None], n, 0)
    return normal


def depth_normals_cuda(depth: torch.Tensor, K: torch.Tensor, max_rel_jump: float = 0.05) -> torch.Tensor:
    """Compute camera-facing normals once on-device from float32 RGB-D geometry."""
    depth, K = depth.float(), K.float()
    return _depth_normals_from_xyz(depth, _backproject_tensor(depth, K), max_rel_jump)


def _sampling_grid(flow: torch.Tensor) -> torch.Tensor:
    height, width = flow.shape[:2]
    pixels = _pixel_grid(height, width, flow.device) + flow
    # Match the 5-bit fractional coordinates used by the CPU OpenCV remap.
    pixels = torch.round(pixels * 32) / 32
    return torch.stack(((pixels[..., 0] + 0.5) * (2 / width) - 1,
                        (pixels[..., 1] + 0.5) * (2 / height) - 1), dim=-1)[None]


def _warp_tensor(channels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(channels[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def _dilate_cross(channels: torch.Tensor) -> torch.Tensor:
    horizontal = F.max_pool2d(channels, (1, 3), stride=1, padding=(0, 1))
    vertical = F.max_pool2d(channels, (3, 1), stride=1, padding=(1, 0))
    return torch.maximum(horizontal, vertical)


def _close_cross(channels: torch.Tensor) -> torch.Tensor:
    closed = 1 - _dilate_cross(1 - _dilate_cross(channels))
    # Erosion sees constant-false pixels beyond the image.
    closed[..., [0, -1], :] = 0
    closed[..., :, [0, -1]] = 0
    return closed


@dataclass
class PreparedPerceptionFrame:
    frame: Frame
    depth_interior: np.ndarray | torch.Tensor
    depth_valid: np.ndarray | torch.Tensor
    _normals_c: np.ndarray | None = None
    normals_tensor: torch.Tensor | None = None
    initial_instances: list[Instance] = field(default_factory=list)
    flow_f: np.ndarray | torch.Tensor | None = None
    flow_b: np.ndarray | torch.Tensor | None = None
    grid_f: torch.Tensor | None = None
    grid_b: torch.Tensor | None = None
    xyz: torch.Tensor | None = None
    K: torch.Tensor | None = None
    rgb_tensor: torch.Tensor | None = None
    prev_from_world: np.ndarray | None = None
    warped_depth: np.ndarray | torch.Tensor | None = None
    rgb_residual: np.ndarray | torch.Tensor | None = None
    valid: np.ndarray | torch.Tensor | None = None
    previous_mask_projections: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    residual_pose: np.ndarray | None = None
    camera_px: np.ndarray | torch.Tensor | None = None
    projected_depth: np.ndarray | torch.Tensor | None = None

    @property
    def normals_c(self) -> np.ndarray:
        if self._normals_c is None:
            self._normals_c = self.normals_tensor.cpu().numpy()
        return self._normals_c


def _call_segmenter(seg: InstanceSegmenter, frame: Frame) -> list[Instance]:
    try:
        return seg.detect(frame.rgb, frame)
    except TypeError:
        return seg.detect(frame.rgb)


# --------------------------------------------------------------------- front-end
class PerceptionFrontEnd:
    def __init__(self, cfg: PerceptionConfig, segmenter: InstanceSegmenter | None,
                 flow: FlowEstimator | None, encoder: AppearanceEncoder | None,
                 *, device: str | torch.device = "cpu"):
        self.cfg, self.seg, self.flow, self.enc = cfg, segmenter, flow, encoder
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.prev: Frame | None = None
        self.prev_pose: np.ndarray | None = None
        self.prev_instances: list[Instance] = []
        self._prev_device_images: tuple[torch.Tensor, torch.Tensor] | None = None
        self._prev_motion_masks: list[np.ndarray] = []
        self.since_refresh = 10 ** 9
        self.force_refresh = False
        self.last_detection_refresh = False
        self.last_detection_reason = "propagated"
        self._motion_alarm = False
        self._motion_pending = False
        self._association_pending = False
        self._high_cost_oids: set[int] = set()
        self._consecutive_misses: dict[int, int] = {}

    @torch.no_grad()
    @torch.amp.autocast("cuda", enabled=False)
    def prepare_frame(self, frame: Frame, normals_c: np.ndarray | None = None) -> PreparedPerceptionFrame:
        """Prepare masks and geometry independent of the current estimated camera pose."""
        if self.use_cuda:
            depth = torch.as_tensor(frame.depth, device=self.device, dtype=torch.float32)
            K = torch.as_tensor(frame.K, device=self.device, dtype=torch.float32)
            xyz = _backproject_tensor(depth, K)
            gy, gx = torch.gradient(depth)
            interior = torch.hypot(gx, gy) <= self.cfg.motion_depth_jump_m
            valid = (depth > 0) & torch.isfinite(depth)
            prepared = PreparedPerceptionFrame(frame, interior, valid, _normals_c=normals_c)
            prepared.xyz, prepared.K = xyz, K
            prepared.rgb_tensor = torch.as_tensor(frame.rgb, device=self.device, dtype=torch.float32)
            prepared.normals_tensor = (_depth_normals_from_xyz(depth, xyz, 0.05) if normals_c is None
                                       else torch.as_tensor(normals_c, device=self.device, dtype=torch.float32))
        else:
            gy, gx = np.gradient(frame.depth)
            valid = (frame.depth > 0) & np.isfinite(frame.depth)
            normals = normals_c if normals_c is not None else depth_normals(frame.depth, frame.K)
            prepared = PreparedPerceptionFrame(frame, np.hypot(gx, gy) <= self.cfg.motion_depth_jump_m,
                                                valid, _normals_c=normals)

        prepared.valid = valid
        if self.prev is None or self.flow is None:
            if self.seg is not None:
                prepared.initial_instances = self._filter(_call_segmenter(self.seg, frame), frame.depth)
            return prepared

        prepared.prev_from_world = np.linalg.inv(self.prev_pose)
        tensor_flow = getattr(self.flow, "bidirectional_tensors", None)
        if self.use_cuda and tensor_flow is not None:
            flow_f, flow_b = tensor_flow(self.prev.rgb, frame.rgb)
        elif hasattr(self.flow, "bidirectional"):
            flow_f, flow_b = self.flow.bidirectional(self.prev.rgb, frame.rgb)
        else:
            flow_f = self.flow(self.prev.rgb, frame.rgb)
            flow_b = self.flow(frame.rgb, self.prev.rgb)

        if self.use_cuda:
            flow_f = torch.as_tensor(flow_f, device=self.device, dtype=torch.float32)
            flow_b = torch.as_tensor(flow_b, device=self.device, dtype=torch.float32)
            prepared.grid_f, prepared.grid_b = _sampling_grid(flow_f), _sampling_grid(flow_b)
            if self._prev_device_images is None:
                prev_depth = torch.as_tensor(self.prev.depth, device=self.device, dtype=torch.float32)
                prev_rgb = torch.as_tensor(self.prev.rgb, device=self.device, dtype=torch.float32)
            else:
                prev_depth, prev_rgb = self._prev_device_images
            channels = torch.cat((flow_f.permute(2, 0, 1), prev_depth[None], prev_rgb.permute(2, 0, 1)))
            warped = _warp_tensor(channels, prepared.grid_b)
            fb_error = torch.linalg.vector_norm(flow_b + warped[:2].permute(1, 2, 0), dim=-1)
            prepared.warped_depth = warped[2]
            prepared.rgb_residual = (warped[3:].permute(1, 2, 0) - prepared.rgb_tensor).abs().mean(dim=-1)
            prepared.valid = valid & (fb_error < self.cfg.fb_consistency_px) & (warped[2] > 0)
        else:
            prepared.warped_depth = warp_by_flow(self.prev.depth, flow_b)
            prepared.rgb_residual = np.abs(warp_by_flow(self.prev.rgb, flow_b) - frame.rgb).mean(-1)
            prepared.valid = valid & fb_consistent(flow_b, flow_f, self.cfg.fb_consistency_px) & (prepared.warped_depth > 0)
        prepared.flow_f, prepared.flow_b = flow_f, flow_b
        return prepared

    def dilate_mask(self, mask: np.ndarray, iterations: int) -> np.ndarray:
        """Expand an exclusion mask with the same cross neighborhood at either device."""
        return self._dilate_masks([mask], iterations)[0]

    def _dilate_masks(self, masks: list[np.ndarray], iterations: int) -> list[np.ndarray]:
        if not masks:
            return []
        if iterations < 1:
            return [mask.copy() for mask in masks]
        if not self.use_cuda:
            return [ndimage.binary_dilation(mask, iterations=iterations) for mask in masks]
        channels = torch.as_tensor(np.stack(masks), device=self.device, dtype=torch.float32)
        for _ in range(iterations):
            channels = _dilate_cross(channels)
        return list((channels > 0).cpu().numpy())

    def propagate_previous_masks(self, masks: list[np.ndarray], prepared: PreparedPerceptionFrame) -> list[np.ndarray]:
        """Reuse projected previous-frame masks for tracking, association and refresh propagation."""
        projections = prepared.previous_mask_projections
        missing = {id(mask): mask for mask in masks if id(mask) not in projections}
        if missing:
            inputs = list(missing.values())
            if prepared.grid_b is None:
                warped = propagate_masks(inputs, prepared.flow_f, prepared.flow_b)
            else:
                warped = []
                for offset in range(0, len(inputs), 16):
                    channels = torch.as_tensor(np.stack(inputs[offset:offset + 16]),
                                               device=self.device, dtype=torch.float32)
                    sampled = _warp_tensor(channels, prepared.grid_b)
                    closed = _close_cross((sampled >= 0.5 - _WARP_BINARY_TOLERANCE).float())
                    warped.extend((closed > 0).cpu().numpy())
            projections.update({key: (mask, result) for key, mask, result in zip(missing, inputs, warped, strict=True)})
        return [projections[id(mask)][1] for mask in masks]

    @torch.amp.autocast("cuda", enabled=False)
    def _camera_residual(self, prepared: PreparedPerceptionFrame, T_wc: np.ndarray):
        if prepared.residual_pose is not None and np.array_equal(prepared.residual_pose, T_wc):
            return prepared.camera_px, prepared.projected_depth
        frame = prepared.frame
        depth_in_prev = None
        if prepared.flow_b is None:
            px = (torch.zeros_like(prepared.depth_valid, dtype=torch.float32) if self.use_cuda
                  else np.zeros_like(frame.depth, dtype=np.float32))
        else:
            T = prepared.prev_from_world @ T_wc
            if self.use_cuda:
                T = torch.as_tensor(T, device=self.device, dtype=torch.float32)
                # Explicit three-term projection retains float32 independent of TF32 settings.
                x, y, z = prepared.xyz.unbind(dim=-1)
                q = x[..., None] * T[:3, 0] + y[..., None] * T[:3, 1] + z[..., None] * T[:3, 2] + T[:3, 3]
                depth_in_prev = q[..., 2]
                uv = prepared.K.diagonal()[:2] * q[..., :2] / depth_in_prev.clamp_min(1e-6)[..., None]
                ego = uv + prepared.K[:2, 2] - _pixel_grid(*frame.depth.shape, self.device)
                r = torch.linalg.vector_norm(prepared.flow_b - ego, dim=-1)
                px = torch.where(prepared.depth_valid & torch.isfinite(r), r, 0)
            else:
                ego, depth_in_prev = ego_flow(frame.depth, frame.K, T)
                r = np.linalg.norm(prepared.flow_b - ego, axis=-1)
                px = np.where(prepared.depth_valid & np.isfinite(r), r, 0)
        prepared.residual_pose = T_wc.copy()
        prepared.camera_px, prepared.projected_depth = px, depth_in_prev
        return px, depth_in_prev

    def camera_flow_residual(self, prepared: PreparedPerceptionFrame, T_wc: np.ndarray) -> np.ndarray:
        """Dense residual for tracking exclusions, including bidirectionally occluded pixels."""
        residual, _ = self._camera_residual(prepared, T_wc)
        return residual.cpu().numpy() if self.use_cuda else residual

    def request_refresh(self) -> None:
        """Low-confidence association / two unmatched frames trigger early detection."""
        self.force_refresh = True

    def note_association(self, high_cost_oids: set[int], missed_oids: set[int]) -> None:
        if not getattr(self.seg, "exact_detection_interval", False):
            if high_cost_oids or len(missed_oids) >= 2:
                self.request_refresh()
            return
        self._consecutive_misses = {oid: self._consecutive_misses.get(oid, 0) + 1 for oid in missed_oids}
        if high_cost_oids - self._high_cost_oids or self.cfg.refresh_unmatched_frames in self._consecutive_misses.values():
            self._association_pending = True
        self._high_cost_oids = high_cost_oids

    def _filter(self, inst: list[Instance], depth: np.ndarray) -> list[Instance]:
        c = self.cfg
        ranked = sorted(inst, key=lambda x: float(x.score), reverse=True)
        out: list[Instance] = []
        max_area = int(0.40 * depth.size)
        for i in ranked:
            area = int(i.mask.sum())
            if i.score < c.sam_min_confidence or area < c.sam_min_area_px or area > max_area:
                continue
            if (depth[i.mask] > 0).mean() < c.sam_min_valid_depth_ratio:
                continue
            # Mask NMS to avoid duplicate overlapping detections of the same object
            if any(
                float((i.mask & prev.mask).sum()) / max(float((i.mask | prev.mask).sum()), 1.0) > 0.55
                for prev in out
            ):
                continue
            out.append(i)
        return out

    def instances(self, frame: Frame, flow_f: np.ndarray | torch.Tensor | None,
                  flow_b: np.ndarray | torch.Tensor | None,
                  motion_ratio: float, prepared: PreparedPerceptionFrame | None = None) -> list[Instance]:
        c = self.cfg
        has_flow = (flow_f is not None) or (flow_b is not None)
        exact_interval = getattr(self.seg, "exact_detection_interval", False)
        elapsed = self.since_refresh + int(exact_interval)
        moving = motion_ratio > c.refresh_motion_area_ratio
        if exact_interval:
            self._motion_pending |= moving and not self._motion_alarm
            self._motion_alarm = moving
        eligible_early = not exact_interval or elapsed >= max(1, c.detection_interval - 1)
        reason = "propagated"
        if self.seg is not None:
            if not has_flow:
                reason = "no_flow"
            elif elapsed >= c.detection_interval:
                reason = "scheduled"
            elif self.force_refresh or (eligible_early and self._association_pending):
                reason = "association"
            elif eligible_early and (self._motion_pending if exact_interval else moving):
                reason = "motion"
        refresh = reason != "propagated"
        self.last_detection_refresh = refresh
        self.last_detection_reason = reason
        if refresh:
            if not has_flow and prepared is not None:
                inst = prepared.initial_instances
            else:
                inst = self._filter(_call_segmenter(self.seg, frame), frame.depth)
            self.since_refresh, self.force_refresh = 0, False
            self._motion_pending = False
            self._association_pending = False
        else:
            masks = [i.mask for i in self.prev_instances] if has_flow else []
            masks = (self.propagate_previous_masks(masks, prepared) if prepared is not None
                     else propagate_masks(masks, flow_f, flow_b))
            inst = [Instance(mask, i.score, i.label_dist, None if i.refresh_only_embedding else i.embedding,
                             label=i.label) for i, mask in zip(self.prev_instances, masks)]
            inst = [i for i in inst if i.mask.sum() >= c.sam_min_area_px]
            self.since_refresh += 1
        self.prev_instances = inst
        return inst

    def motion_regions(self, residual_px: np.ndarray, residual_3d: np.ndarray, valid: np.ndarray,
                       depth: np.ndarray, sem_masks: list[np.ndarray],
                       depth_interior: np.ndarray | None = None,
                       motion_support: np.ndarray | None = None) -> list[np.ndarray]:
        """Motion-connected regions lacking semantic support (can enter Candidate)."""
        c = self.cfg
        support = (self._motion_support(residual_px, residual_3d, valid) if motion_support is None else motion_support)
        if depth_interior is None:
            gy, gx = np.gradient(depth)
            depth_interior = np.hypot(gx, gy) <= c.motion_depth_jump_m
        moving = support & depth_interior
        if not moving.any():
            return []
        lab, n = ndimage.label(moving)
        if n == 0:
            return []
        counts = np.bincount(lab.ravel())
        min_area = max(c.motion_min_area_px, int(0.005 * depth.size))
        max_area = int(0.35 * depth.size)
        big_labels = np.flatnonzero((counts[1:] >= min_area) & (counts[1:] <= max_area)) + 1
        # Keep top regions by area so stereo flying-pixel speckles never flood Candidates
        big_labels = sorted(big_labels, key=lambda lbl_id: int(counts[lbl_id]), reverse=True)[:4]
        regions = []
        for k in big_labels:
            m = lab == int(k)
            area = int(counts[k])
            if any((m & s).sum() / area > c.motion_semantic_overlap for s in sem_masks):
                continue
            regions.append(m)
        out = []
        for dilated in self._dilate_masks(regions, iterations=2):
            region = dilated & (depth > 0)
            if region.any() and moving[region].mean() >= c.motion_min_support:
                out.append(region)
        return out

    def _motion_support(self, residual_px, residual_3d, valid):
        return (valid & (residual_px >= max(2.2, self.cfg.motion_flow_residual_px))
                & (residual_3d >= self.cfg.motion_3d_residual_m))

    @torch.amp.autocast("cuda", enabled=False)
    def _dense_evidence(self, prepared: PreparedPerceptionFrame, T_wc: np.ndarray):
        frame = prepared.frame
        camera_px, depth_in_prev = self._camera_residual(prepared, T_wc)
        valid = prepared.valid
        if self.use_cuda:
            zeros = torch.zeros_like(camera_px)
            res_px, res_d, res_rgb, res_3d = zeros, zeros, zeros, zeros
            if depth_in_prev is not None:
                z = prepared.xyz[..., 2].clamp_min(1e-3)
                noise_floor = 0.004 * z.square() + 0.008
                raw_d = (prepared.warped_depth - depth_in_prev).abs()
                if int(valid.sum()) >= 100:
                    bg_d_med = torch.median(raw_d[valid])
                    noise_floor = torch.maximum(noise_floor, 2.5 * bg_d_med)
                depth_error = (raw_d - noise_floor).clamp_min(0)
                lateral = camera_px * z / prepared.K[0, 0]
                res_px = torch.where(valid, camera_px, 0)
                res_d = torch.where(valid, depth_error, 0)
                res_rgb = torch.where(valid, prepared.rgb_residual, 0)
                res_3d = torch.where(valid, torch.hypot(lateral, depth_error), 0)
            motion = self._motion_support(res_px, res_3d, valid)
            packed = torch.stack((res_px, res_d, res_rgb, res_3d, camera_px,
                                  valid, prepared.depth_interior, motion)).cpu().numpy()
            return *packed[:5], *(channel.astype(bool) for channel in packed[5:])

        zeros = np.zeros_like(camera_px)
        res_px, res_d, res_rgb, res_3d = zeros, zeros, zeros, zeros
        if depth_in_prev is not None:
            z = np.maximum(frame.depth, 1e-3)
            noise_floor = 0.004 * z ** 2 + 0.008
            raw_d = np.abs(prepared.warped_depth - depth_in_prev)
            if int(valid.sum()) >= 100:
                bg_d_med = float(np.median(raw_d[valid]))
                noise_floor = np.maximum(noise_floor, 2.5 * bg_d_med)
            depth_error = np.maximum(raw_d - noise_floor, 0)
            lateral = camera_px * z / frame.K[0, 0]
            res_px = np.where(valid, camera_px, 0).astype(np.float32)
            res_d = np.where(valid, depth_error, 0).astype(np.float32)
            res_rgb = np.where(valid, prepared.rgb_residual, 0).astype(np.float32)
            res_3d = np.where(valid, np.hypot(lateral, depth_error), 0).astype(np.float32)
        return res_px, res_d, res_rgb, res_3d, camera_px, valid, prepared.depth_interior, self._motion_support(res_px, res_3d, valid)

    def _mature_motion_regions(self, labels: list[Observation], prepared: PreparedPerceptionFrame) -> set[int]:
        current = {i: o.mask for i, o in enumerate(labels) if o.valid and o.motion_only}
        consistently_matched = set()
        if current and self._prev_motion_masks and prepared.flow_b is not None:
            previous = self.propagate_previous_masks(self._prev_motion_masks, prepared)
            proposals = []
            for prev_index, prev_mask in enumerate(previous):
                for curr_index, curr_mask in current.items():
                    overlap = np.count_nonzero(prev_mask & curr_mask)
                    if overlap:
                        iou = overlap / np.count_nonzero(prev_mask | curr_mask)
                        if iou >= 0.30:
                            proposals.append((-iou, prev_index, curr_index))
            used_previous = set()
            for _, prev_index, curr_index in sorted(proposals):
                if prev_index not in used_previous and curr_index not in consistently_matched:
                    used_previous.add(prev_index)
                    consistently_matched.add(curr_index)
        self._prev_motion_masks = list(current.values())
        return consistently_matched

    def _cycle_masks(self, masks: list[np.ndarray], prepared: PreparedPerceptionFrame) -> list[np.ndarray]:
        flow_f, flow_b = prepared.flow_f, prepared.flow_b
        if prepared.grid_f is None or prepared.grid_b is None:
            if flow_f is None:
                return [mask.copy() for mask in masks]
            previous = [warp_by_flow(mask.astype(np.float32), flow_f) > 0.5 for mask in masks]
            return propagate_masks(previous, flow_f, flow_b)

        result = []
        for offset in range(0, len(masks), 16):
            channels = torch.as_tensor(np.stack(masks[offset:offset + 16]), device=self.device, dtype=torch.float32)
            previous = _warp_tensor(channels, prepared.grid_f) > 0.5 + _WARP_BINARY_TOLERANCE
            cycle = _warp_tensor(previous.float(), prepared.grid_b) >= 0.5 - _WARP_BINARY_TOLERANCE
            result.extend((_close_cross(cycle.float()) > 0).cpu().numpy())
        return result

    def observe(self, frame: Frame, T_wc: np.ndarray, normals_c: np.ndarray | None = None, *,
                prepared: PreparedPerceptionFrame | None = None) -> tuple[list[Observation], dict]:
        """Build observations using one set of frame geometry and optical flow."""
        prepared = self.prepare_frame(frame, normals_c) if prepared is None else prepared
        if prepared.frame is not frame:
            raise ValueError("Prepared perception geometry belongs to a different frame")
        c = self.cfg
        flow_f, flow_b = prepared.flow_f, prepared.flow_b
        res_px, res_d, res_rgb, res_3d, camera_px, valid, depth_interior, motion_support = self._dense_evidence(prepared, T_wc)
        refresh_support = valid & (res_px >= max(2.2, c.motion_flow_residual_px))
        if getattr(self.seg, "exact_detection_interval", False):
            refresh_support &= depth_interior
        motion_ratio = float(refresh_support.mean())
        inst = self.instances(frame, flow_f, flow_b, motion_ratio, prepared)
        sem_masks = [i.mask for i in inst]
        motion = self.motion_regions(res_px, res_3d, valid, frame.depth, sem_masks, depth_interior, motion_support)

        normals_c = prepared.normals_c
        obs: list[Observation] = []
        n_prompts = len(c.prompts)
        items = (
            [(i.mask, i.score, i.label_dist, False, i.embedding) for i in inst]
            + [(m, 0.0, np.full(n_prompts, 1.0 / n_prompts, dtype=np.float32), True, None) for m in motion]
        )
        for m, conf, dist, motion_only, _ in items:
            o = self._make_obs(
                frame, T_wc, m, conf, dist, normals_c,
                res_px, res_d, res_rgb, res_3d, valid, motion_support,
            )
            o.motion_only = motion_only
            obs.append(o)

        valid_obs = [o for o in obs if o.valid]
        if (flow_f is not None or flow_b is not None) and valid_obs:
            cycles = self._cycle_masks([o.mask for o in valid_obs], prepared)
            for o, mask in zip(valid_obs, cycles, strict=True):
                o.warped_prev_mask = mask
                union = np.count_nonzero(o.mask | mask)
                o.warp_iou = float(np.count_nonzero(o.mask & mask) / union) if union else 0.0
                o.warp_inconsistency = 1.0 - o.warp_iou

        mature_motion = self._mature_motion_regions(obs, prepared)
        pending_embeddings: list[Observation] = []
        for i, (o, item) in enumerate(zip(obs, items, strict=True)):
            if not o.valid:
                continue
            pre_emb = item[-1]
            if pre_emb is not None:
                o.embedding = _normalize_embedding(pre_emb)
            elif self.enc is not None and (not o.motion_only or i in mature_motion):
                pending_embeddings.append(o)
        if pending_embeddings:
            masks = [o.mask for o in pending_embeddings]
            encode_many = getattr(self.enc, "encode_many", None)
            embeddings = encode_many(frame.rgb, masks) if encode_many else [self.enc(frame.rgb, m) for m in masks]
            for o, embedding in zip(pending_embeddings, embeddings, strict=True):
                o.embedding = _normalize_embedding(embedding)
        self.prev, self.prev_pose = frame, T_wc.copy()
        if self.use_cuda:
            self._prev_device_images = prepared.xyz[..., 2], prepared.rgb_tensor
        return obs, {
            "flow": flow_f, "flow_b": flow_b,
            "res_px": res_px, "res_3d": res_3d, "valid": valid, "camera_flow_residual": camera_px,
            "normals_c": normals_c, "normals_tensor": prepared.normals_tensor,
        }

    def _make_obs(self, frame, T_wc, m, conf, dist, normals_c, res_px, res_d, res_rgb,
                  res_3d, valid, motion_support):
        o = Observation(mask=m, semantic_conf=float(conf), semantic_dist=dist)
        rows = np.flatnonzero(m.any(axis=1))
        if len(rows) == 0:
            o.valid = False
            return o
        cols = np.flatnonzero(m.any(axis=0))
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        sl = (slice(y0, y1), slice(x0, x1))

        m_c = m[sl]
        d_c = frame.depth[sl]
        v_c = valid[sl]
        n_c = normals_c[sl]

        d_pos = np.isfinite(d_c) & (d_c > 0)
        m_d = m_c & d_pos
        m_area = int(m_c.sum())
        m_d_count = int(m_d.sum())
        ok_c = m_c & v_c
        n_valid = int(ok_c.sum())
        if m_d_count < 8 or (self.prev is not None and self.flow is not None and n_valid == 0):
            o.valid = False
            return o

        v_loc, u_loc = np.nonzero(m_d)
        nc = n_c[v_loc, u_loc]
        good_n = (nc[:, 0] * nc[:, 0] + nc[:, 1] * nc[:, 1] + nc[:, 2] * nc[:, 2]) > 0.25
        v_loc, u_loc, nc = v_loc[good_n], u_loc[good_n], nc[good_n]
        if len(v_loc) < 8:
            o.valid = False
            return o
        if n_valid == 0:
            ok_c = m_d
            n_valid = m_d_count
            if n_valid == 0:
                o.valid = False
                return o

        z = d_c[v_loc, u_loc]
        o.median_depth = float(np.median(z[::max(len(z) // 1024, 1)])) if len(z) > 1024 else float(np.median(z))
        v_abs = v_loc + y0
        u_abs = u_loc + x0
        if len(z) > 4000:
            stride_2d = max(2, int(np.ceil(np.sqrt(len(z) / 4000.0))))
            keep_2d = ((v_abs % stride_2d) == 0) & ((u_abs % stride_2d) == 0)
            if int(keep_2d.sum()) >= 8:
                v_abs, u_abs, z, nc = v_abs[keep_2d], u_abs[keep_2d], z[keep_2d], nc[keep_2d]
            else:
                step_pt = max(len(z) // 4000, 1)
                v_abs, u_abs, z, nc = v_abs[::step_pt], u_abs[::step_pt], z[::step_pt], nc[::step_pt]

        K = frame.K
        x = (u_abs - K[0, 2]) * z / K[0, 0]
        y = (v_abs - K[1, 2]) * z / K[1, 1]
        pc = np.stack([x, y, z], axis=1)
        o.points_w = transform(T_wc, pc).astype(np.float32)
        nw = (nc @ T_wc[:3, :3].T).astype(np.float32)
        nw /= np.linalg.norm(nw, axis=1, keepdims=True) + 1e-12
        o.normals_w = nw
        o.colors = frame.rgb[v_abs, u_abs].astype(np.float32)
        o.centroid_w = o.points_w.mean(0)
        if n_valid > 2048:
            st = max(2, int(np.ceil(np.sqrt(n_valid / 1024.0))))
            ok_s = ok_c[::st, ::st]
            if int(ok_s.sum()) >= 32:
                sub_sl = (slice(y0, y1, st), slice(x0, x1, st))
            else:
                ok_s, sub_sl = ok_c, sl
        else:
            ok_s, sub_sl = ok_c, sl
        o.flow_res = float(np.median(res_px[sub_sl][ok_s]))
        o.depth_res = float(np.median(res_d[sub_sl][ok_s]))
        o.rgb_res = float(np.median(res_rgb[sub_sl][ok_s]))
        o.median_res3d = float(np.median(res_3d[sub_sl][ok_s]))
        o.motion_support_3d = float(motion_support[sub_sl][ok_s].mean())
        o.invisible_frac = float(1.0 - m_d_count / max(m_area, 1))
        return o


def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    e = np.asarray(embedding, dtype=np.float32)
    return e / (np.linalg.norm(e) + 1e-12)


def forward_warp_values(val: np.ndarray, flow: np.ndarray) -> np.ndarray:
    H, W = val.shape
    v, u = np.nonzero(val > 0)
    u2 = np.round(u + flow[v, u, 0]).astype(int)
    v2 = np.round(v + flow[v, u, 1]).astype(int)
    ok = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
    out = np.zeros_like(val)
    np.maximum.at(out, (v2[ok], u2[ok]), val[v[ok], u[ok]])
    return out
