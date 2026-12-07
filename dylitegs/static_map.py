"""Static-2DGS map with CUDA 2DGS rasterization, weighted tracking, keyframe overlap,
densification/refinement, and rollback-capable Candidate isolation (Secs. 3.1 & 3.3).

Weights (Sec. 3.1):
  camera tracking : w_trk = p_S + 0.25 p_U
  static writing  : w_map = p_S
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .config import PoseConfig
from .cuda_rasterizer import SurfelRasterizer, se3_exp_torch
from .gaussians import normal_to_quat, quat_to_rot
from .geometry import backproject, depth_normals, project, se3_exp, transform

_STATIC_OCCLUSION_ABS_M = 0.08
_STATIC_OCCLUSION_REL = 0.03
_PROJECTIVE_POINT_BUDGET = 24_000


def _denoise_depth_tensor(depth: torch.Tensor) -> torch.Tensor:
    """5x5 edge-preserving bilateral depth smoothing that preserves noiseless planes."""
    d = depth.float()
    if d.shape[0] < 5 or d.shape[1] < 5:
        return d
    valid = torch.isfinite(d) & (d > 0.05) & (d < 12.0)
    if not bool(valid.any()):
        return d
    pad = F.pad(torch.where(valid, d, 0.0)[None, None], (2, 2, 2, 2), mode="replicate")
    v_pad = F.pad(valid.float()[None, None], (2, 2, 2, 2), mode="constant", value=0.0)
    patches = F.unfold(pad, 5).view(25, d.shape[0], d.shape[1])
    v_patches = F.unfold(v_pad, 5).view(25, d.shape[0], d.shape[1]) > 0.5
    diff = (patches - d[None]).abs()
    v_patches = v_patches & (diff <= 0.025)
    yy, xx = torch.meshgrid(
        torch.arange(-2, 3, dtype=torch.float32, device=d.device),
        torch.arange(-2, 3, dtype=torch.float32, device=d.device),
        indexing="ij",
    )
    w_sp = torch.exp(-0.5 * (xx * xx + yy * yy) / (1.5 * 1.5)).reshape(25, 1, 1)
    w_r = torch.exp(-0.5 * (diff / 0.020).square())
    w = torch.where(v_patches, w_sp * w_r, 0.0)
    d_sm = (patches * w).sum(0) / w.sum(0).clamp_min(1e-6)
    keep_raw = (~valid) | ((d_sm - d).abs() <= 1e-4) | (w.sum(0) < 1e-4)
    return torch.where(keep_raw, d, d_sm)


def _fill_depth_holes_tensor(depth: torch.Tensor) -> torch.Tensor:
    """Fast GPU multi-scale pull-push inpainting for missing sensor depth (depth <= 0.05)."""
    d = depth.float()
    valid = torch.isfinite(d) & (d > 0.05) & (d < 12.0)
    if bool(valid.all()) or not bool(valid.any()):
        return d
    cur_d = torch.where(valid, d, 0.0)[None, None]
    cur_w = valid.float()[None, None]
    pyr = [(cur_d, cur_w)]
    for _ in range(5):
        if cur_d.shape[-2] < 4 or cur_d.shape[-1] < 4:
            break
        w_down = F.avg_pool2d(cur_w, 2, stride=2, ceil_mode=True)
        d_down = F.avg_pool2d(cur_d * cur_w, 2, stride=2, ceil_mode=True)
        d_down = torch.where(w_down > 1e-6, d_down / w_down.clamp_min(1e-6), 0.0)
        w_bin = (w_down > 1e-6).float()
        pyr.append((d_down, w_bin))
        cur_d, cur_w = d_down, w_bin
    up_d, up_w = pyr[-1]
    if not bool((up_w > 0).all()):
        med = d[valid].median()
        up_d = torch.where(up_w > 0, up_d, med)
    for lvl_d, lvl_w in reversed(pyr[:-1]):
        up = F.interpolate(up_d, size=lvl_d.shape[-2:], mode="bilinear", align_corners=False)
        up_d = torch.where(lvl_w > 0.5, lvl_d, up)
    return up_d[0, 0].clamp(0.4, 8.0)


@dataclass(frozen=True)
class _ProjectionCache:
    frame_idx: int
    hw: tuple[int, int]
    K: np.ndarray
    T_wc: np.ndarray
    projected: tuple[np.ndarray, np.ndarray, np.ndarray]

    def matches(self, frame_idx: int, hw: tuple[int, int], K: np.ndarray, T_wc: np.ndarray) -> bool:
        return (self.frame_idx == frame_idx and self.hw == hw and self.K.dtype == K.dtype
                and self.T_wc.dtype == T_wc.dtype and np.array_equal(self.K, K) and np.array_equal(self.T_wc, T_wc))


class _VoxelIndex:
    """Exact bounded nearest neighbors over 27 adjacent cells on the tensor device."""

    _MAX_PAIRS = 1_048_576
    _MAX_QUERIES = 8_192
    _OFFSETS = tuple(product((-1, 0, 1), repeat=3))
    _COORD_MASK = (1 << 21) - 1

    def __init__(self, points: torch.Tensor, radius: float):
        self.points = points
        self.radius = radius
        self.offsets = torch.tensor(self._OFFSETS, dtype=torch.int64, device=points.device)
        keys = self._encode(self._cells(points))
        keys, self.order = keys.sort()
        self.keys, counts = torch.unique_consecutive(keys, return_counts=True)
        self.ends = counts.cumsum(0)
        self.starts = self.ends - counts

    def _cells(self, points: torch.Tensor) -> torch.Tensor:
        return (points.double() / self.radius).floor().to(torch.int64)

    @classmethod
    def _encode(cls, cells: torch.Tensor) -> torch.Tensor:
        # Wrap each coordinate independently. Very distant cells can share a key
        # and the final Euclidean radius check discards those extra candidates.
        x, y, z = (cells & cls._COORD_MASK).unbind(-1)
        return (x << 42) | (y << 21) | z

    def query(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return squared distances and active-local indices, using inf/n for misses."""
        if len(query) <= self._MAX_QUERIES:
            return self._query_batch(query)
        parts = [self._query_batch(rows) for rows in query.split(self._MAX_QUERIES)]
        return torch.cat([d2 for d2, _ in parts]), torch.cat([idx for _, idx in parts])

    def _query_batch(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dev = query.device
        n = len(self.points)
        best_d2 = torch.full((len(query),), torch.inf, dtype=torch.float64, device=dev)
        best_idx = torch.full((len(query),), n, dtype=torch.int64, device=dev)
        if len(query) == 0 or n == 0:
            return best_d2, best_idx

        query = query.double()
        keys = self._encode(self._cells(query)[:, None, :] + self.offsets).flatten()
        bins = torch.searchsorted(self.keys, keys).clamp_max_(len(self.keys) - 1)
        starts = self.starts[bins]
        counts = torch.where(self.keys[bins] == keys, self.ends[bins] - starts, 0)
        ends = counts.cumsum(0)
        total = int(ends[-1])
        cell_count = len(self._OFFSETS)

        # Large, dense neighborhoods are traversed in bounded batches of pairs.
        for start in range(0, total, self._MAX_PAIRS):
            pair = torch.arange(start, min(start + self._MAX_PAIRS, total), device=dev)
            if total <= self._MAX_PAIRS:
                cells = torch.repeat_interleave(torch.arange(len(keys), device=dev), counts, output_size=total)
            else:
                cells = torch.searchsorted(ends, pair, right=True)
            candidate = self.order[starts[cells] + pair - ends[cells] + counts[cells]]
            row = cells // cell_count
            delta = self.points[candidate] - query[row]
            d2 = delta.square_().sum(1)
            d2.masked_fill_(~(d2 <= self.radius**2), torch.inf)
            chunk_d2 = torch.full_like(best_d2, torch.inf)
            chunk_d2.scatter_reduce_(0, row, d2, reduce="amin")
            nearest = torch.isfinite(d2) & (d2 == chunk_d2[row])
            chunk_idx = torch.full_like(best_idx, n)
            chunk_idx.scatter_reduce_(0, row, torch.where(nearest, candidate, n), reduce="amin")
            replace = (chunk_d2 < best_d2) | ((chunk_d2 == best_d2) & (chunk_idx < best_idx))
            best_d2 = torch.where(replace, chunk_d2, best_d2)
            best_idx = torch.where(replace, chunk_idx, best_idx)
        return best_d2, best_idx


class StaticSurfelMap:
    """2D Gaussian Splatting static background map supporting CUDA rasterization and rollback isolation."""

    _ARRAYS = {
        "pts": ((3,), np.float32),
        "nrm": ((3,), np.float32),
        "quats": ((4,), np.float32),
        "log_scales": ((2,), np.float32),
        "rgb": ((3,), np.float32),
        "opacity_logit": ((), np.float32),
        "conf": ((), np.float32),
        "active": ((), np.bool_),
        "keyframe_id": ((), np.int32),
        "last_seen": ((), np.int32),
    }
    _TENSOR_FIELDS = {
        "means": "pts", "normals": "nrm", "quats": "quats", "log_scales": "log_scales",
        "rgb": "rgb", "opacity_logit": "opacity_logit",
    }
    def __init__(self, voxel: float = 0.015, device: str = "cuda", max_gaussians: int = 600_000):
        self.voxel = float(voxel)
        self.device = device if (device != "cuda" and not str(device).startswith("cuda")) or torch.cuda.is_available() else "cpu"
        self._uses_cuda = str(self.device).startswith("cuda")
        self.max_gaussians = int(max_gaussians)
        self.rasterizer = SurfelRasterizer(self.device)

        self._capacity = 0
        self._buffers = {name: np.empty((0, *shape), dtype=dtype) for name, (shape, dtype) in self._ARRAYS.items()}
        self._set_size(0)
        self.keyframes: list[tuple[int, np.ndarray]] = []
        self.remove_hooks: list = []
        self._tree: cKDTree | None = None
        self._tensor_buffers: dict[str, torch.Tensor] | None = None
        self._tensor_indices: torch.Tensor | None = None
        self._tensor_cache: tuple[np.ndarray, dict[str, torch.Tensor]] | None = None
        self._voxel_indexes: dict[float, _VoxelIndex] = {}
        self._projection_cache: _ProjectionCache | None = None
        self.vo = None

    def __len__(self) -> int:
        return int(np.count_nonzero(self.active))

    def total_count(self) -> int:
        return int(len(self.pts))

    def nbytes(self) -> int:
        # 2DGS disk: center(3) + quat(4) + scale(2) + rgb(3) + opacity(1) float32 = 52 bytes
        return int(len(self.pts) * 13 * 4)

    def _set_size(self, size: int) -> None:
        for name, buffer in self._buffers.items():
            setattr(self, name, buffer[:size])

    def _reserve(self, size: int) -> None:
        if size <= self._capacity:
            return
        logical_size = len(self.pts)
        capacity = max(size, min(self.max_gaussians, max(1024, self._capacity * 3 // 2)))
        grown = {}
        for name, (shape, dtype) in self._ARRAYS.items():
            buffer = np.empty((capacity, *shape), dtype=dtype)
            buffer[:logical_size] = self._buffers[name][:logical_size]
            grown[name] = buffer
        grown_tensors = None
        if self._tensor_buffers is not None:
            grown_tensors = {}
            for name, old in self._tensor_buffers.items():
                buffer = old.new_empty((capacity, *old.shape[1:]))
                buffer[:logical_size].copy_(old[:logical_size])
                grown_tensors[name] = buffer
        self._capacity = capacity
        self._buffers = grown
        self._tensor_buffers = grown_tensors
        self._set_size(logical_size)
        self._invalidate(refresh_tensor_buffers=False)

    def _invalidate(self, *, refresh_tensor_buffers: bool = True, geometry_changed: bool = True) -> None:
        self._tree = None
        self._tensor_indices = None
        self._tensor_cache = None
        self._voxel_indexes.clear()
        if refresh_tensor_buffers:
            self._tensor_buffers = None
        if geometry_changed:
            self._projection_cache = None

    def _upload_rows(self, rows: slice) -> None:
        assert self._tensor_buffers is not None
        for name, column in self._TENSOR_FIELDS.items():
            self._tensor_buffers[name][rows].copy_(torch.from_numpy(self._buffers[column][rows]))

    @property
    def tree(self) -> cKDTree | None:
        if self._tree is None:
            act = self.active
            self._tree = cKDTree(self.pts[act]) if act.any() else None
        return self._tree

    def _active_tensors(self) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        if self._tensor_cache is not None:
            return self._tensor_cache
        act_idx = np.flatnonzero(self.active)
        full = len(act_idx) == len(self.pts)
        if self._uses_cuda:
            if self._tensor_buffers is None:
                self._tensor_buffers = {
                    name: torch.empty((self._capacity, *self._ARRAYS[column][0]), dtype=torch.float32, device=self.device)
                    for name, column in self._TENSOR_FIELDS.items()
                }
                self._upload_rows(slice(0, len(self.pts)))
            if full:
                tensors = {name: buffer[:len(act_idx)] for name, buffer in self._tensor_buffers.items()}
            else:
                self._tensor_indices = torch.as_tensor(act_idx, device=self.device)
                tensors = {name: buffer[self._tensor_indices] for name, buffer in self._tensor_buffers.items()}
        else:
            rows = slice(None) if full else act_idx
            tensors = {
                name: torch.as_tensor(getattr(self, column)[rows], device=self.device)
                for name, column in self._TENSOR_FIELDS.items()
            }
        self._tensor_cache = (act_idx, tensors)
        return self._tensor_cache

    def _voxel_index(self, radius: float) -> _VoxelIndex:
        if radius not in self._voxel_indexes:
            _, tensors = self._active_tensors()
            self._voxel_indexes[radius] = _VoxelIndex(tensors["means"], radius)
        return self._voxel_indexes[radius]

    def _project_map_points(self, K: np.ndarray, T_wc: np.ndarray, hw: tuple[int, int],
                            frame_idx: int | None, points_idx: np.ndarray | None = None,
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project centers to global row indices, flat pixels and camera depths."""
        cache = self._projection_cache
        if frame_idx is not None and cache is not None and cache.matches(frame_idx, hw, K, T_wc):
            return cache.projected

        points = self.pts if points_idx is None else self.pts[points_idx]
        pc = transform(np.linalg.inv(T_wc), points)
        front = pc[:, 2] > 0.05
        uv, z = project(pc[front], K)
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        H, W = hw
        in_frame = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        front_idx = np.flatnonzero(front) if points_idx is None else points_idx[front]
        projected = front_idx[in_frame], v[in_frame] * W + u[in_frame], z[in_frame]
        if frame_idx is not None and points_idx is None:
            # Keep a single view and defer activity checks to each consumer.
            self._projection_cache = _ProjectionCache(frame_idx, hw, K.copy(), T_wc.copy(), projected)
        return projected

    # ----------------------------------------------------------------- integrate & refine
    def integrate(self, depth: np.ndarray, rgb: np.ndarray, K: np.ndarray, T_wc: np.ndarray,
                  w_map: np.ndarray, frame_idx: int = 0, refine_iters: int = 4, *,
                  rendered_depth_mask: tuple[np.ndarray, np.ndarray] | None = None,
                  normals_c: np.ndarray | torch.Tensor | None = None) -> int:
        """Fuse static pixels, optionally reusing a depth/mask render of the current map and view."""
        sel = (w_map > 0.5) & np.isfinite(depth) & (depth > 0.05) & (depth < 12.0)
        hole_mask = (
            (w_map > 0.5) & (~np.isfinite(depth) | (depth <= 0.05))
            if self.rasterizer.use_cuda_ext else None
        )
        # Check existing rendered depth so we densify uncovered / under-reconstructed surfaces
        if len(self) > 0:
            if rendered_depth_mask is None:
                rendered_depth_mask = self.render_depth_mask(K, T_wc, depth.shape)
            rdep, rmask = rendered_depth_mask
            uncertainty = np.maximum(2.5 * self.voxel, 0.025 * depth)
            error = np.abs(rdep - depth)
            margin = np.maximum(_STATIC_OCCLUSION_ABS_M, _STATIC_OCCLUSION_REL * rdep)
            foreground = rmask & (depth < rdep - margin)
            need_new = (~rmask | (error > uncertainty)) & ~foreground
            # Update last_seen on well-explained pixels
            explained = sel & rmask & (error <= uncertainty)
            if explained.any():
                idx, pixels, z = self._project_map_points(K, T_wc, depth.shape, frame_idx)
                hit = self.active[idx] & explained.flat[pixels] & (np.abs(depth.flat[pixels] - z) <= 0.04)
                self.last_seen[idx[hit]] = int(frame_idx)
            sel_insert = sel & need_new
            if hole_mask is not None:
                hole_mask &= ~rmask
        else:
            sel_insert = sel

        depth_for_map = depth
        d_sm_t = None
        if self._uses_cuda and sel.any():
            d_t = torch.as_tensor(depth, dtype=torch.float32, device=self.device)
            d_sm_t = _denoise_depth_tensor(d_t)
            if not torch.equal(d_sm_t, d_t):
                depth_for_map = d_sm_t.detach().cpu().numpy()

        pc, vu = backproject(depth_for_map, K, sel_insert)
        inserted = 0
        if len(pc) > 0 and len(self.pts) < self.max_gaussians:
            if depth_for_map is not depth and d_sm_t is not None:
                normals_c = self._depth_normals_tensor(d_sm_t, K)
            elif normals_c is None:
                normals_c = self._depth_normals_tensor(depth, K) if self._uses_cuda else depth_normals(depth, K)
            if torch.is_tensor(normals_c):
                vu_device = torch.as_tensor(vu, device=normals_c.device)
                n_c = normals_c[vu_device[:, 0], vu_device[:, 1]].detach().cpu().numpy()
            else:
                n_c = normals_c[vu[:, 0], vu[:, 1]]
            good = np.linalg.norm(n_c, axis=1) > 0.5
            pc, vu, n_c = pc[good], vu[good], n_c[good]
            if len(pc) > 0:
                pw = transform(T_wc, pc).astype(np.float32)
                nw = (n_c @ T_wc[:3, :3].T).astype(np.float32)
                nw /= np.linalg.norm(nw, axis=1, keepdims=True) + 1e-12
                col = np.clip(rgb[vu[:, 0], vu[:, 1]], 0.0, 1.0).astype(np.float32)
                wt = w_map[vu[:, 0], vu[:, 1]].astype(np.float32)
                z_val = pc[:, 2].astype(np.float32)

                keys = np.floor(pw / self.voxel).astype(np.int64)
                _, first = np.unique(keys, axis=0, return_index=True)
                if len(first) > 1:
                    first = first[np.random.default_rng(int(frame_idx) & 0xFFFFFFFF).permutation(len(first))]
                pw, nw, col, wt, z_val = pw[first], nw[first], col[first], wt[first], z_val[first]

                if len(self) > 0:
                    radius = self.voxel * 0.85
                    if self._uses_cuda:
                        d2, _ = self._voxel_index(radius).query(torch.as_tensor(pw, device=self.device))
                        new = torch.isinf(d2).cpu().numpy()
                    else:
                        d, _ = self.tree.query(pw)
                        new = d > radius
                    pw, nw, col, wt, z_val = pw[new], nw[new], col[new], wt[new], z_val[new]

                cap = max(0, self.max_gaussians - len(self.pts))
                if len(pw) > cap:
                    pw, nw, col, wt, z_val = pw[:cap], nw[:cap], col[:cap], wt[:cap], z_val[:cap]

                if len(pw) > 0:
                    # Tight pixel-matched tangent radius avoids front-to-back overlapping-disk depth bias
                    rad = np.clip(np.maximum(self.voxel * 0.75, 1.05 * z_val / float(K[0, 0])), 0.002, 0.028)
                    ls = np.log(np.stack([rad, rad], axis=1)).astype(np.float32)
                    q = normal_to_quat(nw)
                    op_init = np.full(len(pw), float(np.log(0.85 / 0.15)), dtype=np.float32)
                    self._append_raw(pw, nw, q, ls, col, op_init, wt, frame_idx)
                    inserted = len(pw)

        # Seed low-weight appearance surfels on missing-depth static sensor dropouts (depth == 0)
        if hole_mask is not None and hole_mask.any() and sel.any() and len(self.pts) < self.max_gaussians:
            hole_sub = np.zeros_like(hole_mask)
            hole_sub[::2, ::2] = hole_mask[::2, ::2]
            if hole_sub.any():
                base_t = d_sm_t if d_sm_t is not None else torch.as_tensor(depth_for_map, dtype=torch.float32, device=self.device)
                d_fill = _fill_depth_holes_tensor(base_t).detach().cpu().numpy()
                pc_h, vu_h = backproject(d_fill, K, hole_sub)
                if len(pc_h) > 0:
                    pw_h = transform(T_wc, pc_h).astype(np.float32)
                    nw_h = np.broadcast_to((np.array([0.0, 0.0, -1.0], dtype=np.float32) @ T_wc[:3, :3].T), (len(pw_h), 3)).copy()
                    col_h = np.clip(rgb[vu_h[:, 0], vu_h[:, 1]], 0.0, 1.0).astype(np.float32)
                    z_h = pc_h[:, 2].astype(np.float32)
                    keys_h = np.floor(pw_h / (2.0 * self.voxel)).astype(np.int64)
                    _, first_h = np.unique(keys_h, axis=0, return_index=True)
                    if len(first_h) > 1:
                        first_h = first_h[np.random.default_rng((int(frame_idx) + 131071) & 0xFFFFFFFF).permutation(len(first_h))]
                    pw_h, nw_h, col_h, z_h = pw_h[first_h], nw_h[first_h], col_h[first_h], z_h[first_h]
                    if len(self) > 0:
                        d2_h, _ = self._voxel_index(self.voxel * 1.2).query(torch.as_tensor(pw_h, device=self.device))
                        new_h = torch.isinf(d2_h).cpu().numpy()
                        pw_h, nw_h, col_h, z_h = pw_h[new_h], nw_h[new_h], col_h[new_h], z_h[new_h]
                    cap_h = max(0, self.max_gaussians - len(self.pts))
                    if len(pw_h) > cap_h:
                        pw_h, nw_h, col_h, z_h = pw_h[:cap_h], nw_h[:cap_h], col_h[:cap_h], z_h[:cap_h]
                    if len(pw_h) > 0:
                        rad_h = np.clip(np.maximum(self.voxel * 1.40, 2.0 * z_h / float(K[0, 0])), 0.005, 0.050)
                        ls_h = np.log(np.stack([rad_h, rad_h], axis=1)).astype(np.float32)
                        q_h = normal_to_quat(nw_h)
                        op_h = np.full(len(pw_h), float(np.log(0.80 / 0.20)), dtype=np.float32)
                        wt_h = np.full(len(pw_h), 0.15, dtype=np.float32)
                        self._append_raw(pw_h, nw_h, q_h, ls_h, col_h, op_h, wt_h, frame_idx)
                        inserted += len(pw_h)

        self.keyframes.append((int(frame_idx), T_wc.copy()))
        if refine_iters > 0 and self.rasterizer.use_cuda_ext and len(self) > 0:
            self.optimize_keyframe(depth, rgb, K, T_wc, w_map, iters=refine_iters)
        self.prune_front_outliers(depth, K, T_wc, w_map, frame_idx=frame_idx)
        return inserted

    def _append_raw(self, pw, nw, q, ls, col, op_logit, wt, frame_idx: int) -> np.ndarray:
        start = len(self.pts)
        end = start + len(pw)
        self._reserve(end)
        rows = slice(start, end)
        values = {
            "pts": pw, "nrm": nw, "quats": q, "log_scales": ls, "rgb": np.clip(col, 0.0, 1.0),
            "opacity_logit": op_logit, "conf": wt, "active": True, "keyframe_id": frame_idx, "last_seen": frame_idx,
        }
        for name, value in values.items():
            self._buffers[name][rows] = value
        if self._tensor_buffers is not None:
            self._upload_rows(rows)
        self._set_size(end)
        self._invalidate(refresh_tensor_buffers=False)
        return np.arange(start, end, dtype=np.int64)

    def optimize_keyframe(self, depth: np.ndarray, rgb: np.ndarray, K: np.ndarray,
                          T_wc: np.ndarray, w_map: np.ndarray, iters: int = 4) -> None:
        """Short gradient-based 2DGS optimization on visible active static surfels."""
        if not self.rasterizer.use_cuda_ext or len(self) == 0 or iters <= 0:
            return
        dev = self.device
        act_idx, tensors = self._active_tensors()
        with torch.no_grad():
            pkg0 = self.rasterizer.render(
                tensors["means"], tensors["quats"], tensors["log_scales"],
                tensors["rgb"], tensors["opacity_logit"], K, T_wc, depth.shape,
            )
            vis = pkg0["visibility"]
        if int(vis.sum()) == 0:
            return

        vis_local = torch.nonzero(vis, as_tuple=False).squeeze(1)
        # Optimize visible subset while keeping other visible/frustum surfels frozen
        m_opt = tensors["means"][vis_local].detach().clone().requires_grad_(True)
        q_opt = tensors["quats"][vis_local].detach().clone().requires_grad_(True)
        s_opt = tensors["log_scales"][vis_local].detach().clone().requires_grad_(True)
        c_opt = tensors["rgb"][vis_local].detach().clone().requires_grad_(True)
        o_opt = tensors["opacity_logit"][vis_local].detach().clone().requires_grad_(True)

        opt = torch.optim.Adam([
            {"params": [m_opt], "lr": 1.5e-3},
            {"params": [q_opt], "lr": 1.5e-3},
            {"params": [s_opt], "lr": 5e-3},
            {"params": [c_opt], "lr": 3e-2},
            {"params": [o_opt], "lr": 1.5e-2},
        ])
        tgt_rgb = torch.as_tensor(rgb, dtype=torch.float32, device=dev).clamp(0.0, 1.0)
        tgt_dep = torch.as_tensor(depth, dtype=torch.float32, device=dev)
        wt = torch.as_tensor(w_map, dtype=torch.float32, device=dev).clamp(0.0, 1.0)
        valid_d = (tgt_dep > 0.05) & (tgt_dep < 12.0) & (wt > 0.1)
        lo_s, hi_s = float(np.log(0.002)), float(np.log(0.080))

        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            pkg = self.rasterizer.render(
                m_opt, q_opt, s_opt, c_opt.clamp(0.0, 1.0), o_opt, K, T_wc, depth.shape,
            )
            l1 = ((pkg["rgb"] - tgt_rgb).abs().mean(-1) * wt).sum() / wt.sum().clamp_min(1.0)
            vd = valid_d & (pkg["alpha"] > 0.1)
            dl = ((pkg["depth"] - tgt_dep).abs()[vd] * wt[vd]).sum() / wt[vd].sum().clamp_min(1.0) if bool(vd.any()) else l1 * 0.0
            dist_reg = (pkg["dist"] * wt).mean()
            loss = 0.85 * l1 + 0.5 * dl + 0.1 * dist_reg
            loss.backward()
            opt.step()
            with torch.no_grad():
                q_opt.copy_(F.normalize(q_opt, dim=-1))
                s_opt.clamp_(lo_s, hi_s)
                c_opt.clamp_(0.0, 1.0)
                o_opt.clamp_(-6.0, 6.0)

        vis_global = act_idx[vis_local.detach().cpu().numpy()]
        with torch.no_grad():
            vis_gpu = vis_local if self._tensor_indices is None else self._tensor_indices[vis_local]
            updated = {
                "means": m_opt, "normals": quat_to_rot(q_opt)[..., :, 2], "quats": q_opt,
                "log_scales": s_opt, "rgb": c_opt, "opacity_logit": o_opt,
            }
            for name, values in updated.items():
                getattr(self, self._TENSOR_FIELDS[name])[vis_global] = values.detach().cpu().numpy()
                if self._tensor_buffers is not None:
                    self._tensor_buffers[name].index_copy_(0, vis_gpu, values)
        self._invalidate(refresh_tensor_buffers=False)

    def prune_front_outliers(self, depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray,
                             w_map: np.ndarray, frame_idx: int, margin_m: float = 0.05,
                             stale_frames: int = 5) -> int:
        """Prune transparent or stale ghost surfels floating in front of confirmed static depth."""
        if len(self.pts) == 0:
            return 0
        # 1. Low-opacity active surfels
        low_op = self.active & (1.0 / (1.0 + np.exp(-np.clip(self.opacity_logit, -20, 20))) < 0.01)
        # 2. Stale surfels strictly in front of newly observed reliable static background
        stale = self.active & (self.last_seen <= frame_idx - stale_frames)
        stale_idx = np.flatnonzero(stale)
        ghost = np.zeros(len(self.pts), dtype=bool)
        if len(stale_idx) > 0:
            idx, pixels, z = self._project_map_points(K, T_wc, depth.shape, frame_idx, stale_idx)
            d_obs = depth.flat[pixels]
            is_ghost = (stale[idx] & (z > 0.1) & (w_map.flat[pixels] > 0.8)
                        & (d_obs > 0.1) & (z < d_obs - margin_m))
            ghost[idx[is_ghost]] = True
        bad = low_op | ghost
        if bad.any():
            self.remove(np.flatnonzero(bad))
        return int(bad.sum())

    # ----------------------------------------------------------------- render & overlap
    def render_full(self, K: np.ndarray, T_wc: np.ndarray, hw: tuple[int, int],
                    bg: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict[str, torch.Tensor]:
        if len(self) == 0:
            empty = torch.zeros((0, 3), dtype=torch.float32, device=self.device)
            return self.rasterizer.render(
                empty, torch.zeros((0, 4), device=self.device), torch.zeros((0, 2), device=self.device),
                empty, torch.zeros((0,), device=self.device), K, T_wc, hw, bg,
            )
        _, t = self._active_tensors()
        return self.rasterizer.render(
            t["means"], t["quats"], t["log_scales"], t["rgb"], t["opacity_logit"], K, T_wc, hw, bg,
        )

    def render(self, K: np.ndarray, T_wc: np.ndarray, hw: tuple[int, int]):
        """Render active static 2DGS -> numpy (rgb (H,W,3), depth (H,W), mask (H,W))."""
        with torch.no_grad():
            pkg = self.render_full(K, T_wc, hw)
            rgb = pkg["rgb"].detach().cpu().numpy()
            dep = pkg["depth"].detach().cpu().numpy()
            mask = (pkg["alpha"].detach().cpu().numpy() > 0.1) & (dep > 0)
            return rgb, dep, mask

    @torch.no_grad()
    def render_depth_mask(self, K: np.ndarray, T_wc: np.ndarray,
                          hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Render static depth and coverage without copying color to the host."""
        pkg = self.render_full(K, T_wc, hw)
        depth = pkg["depth"]
        mask = (pkg["alpha"] > 0.1) & (depth > 0)
        return depth.cpu().numpy(), mask.cpu().numpy()

    def keyframe_overlap(self, depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray,
                         w_static: np.ndarray | None = None, tol_m: float = 0.08, *,
                         rendered_depth_mask: tuple[np.ndarray, np.ndarray] | None = None) -> float:
        """Fraction of valid static pixels covered by active static 2DGS within tol_m."""
        overlap, _ = self.keyframe_overlap_with_render(depth, K, T_wc, w_static, tol_m,
                                                       rendered_depth_mask=rendered_depth_mask)
        return overlap

    def keyframe_overlap_with_render(self, depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray,
                                     w_static: np.ndarray | None = None, tol_m: float = 0.08, *,
                                     rendered_depth_mask: tuple[np.ndarray, np.ndarray] | None = None,
                                     ) -> tuple[float, tuple[np.ndarray, np.ndarray] | None]:
        """Return overlap and the depth/mask used, when the valid-pixel gate needs a render."""
        if len(self) == 0:
            return 0.0, None
        valid = np.isfinite(depth) & (depth > 0.05) & (depth < 10.0)
        if w_static is not None:
            valid &= w_static > 0.5
        valid_count = int(valid.sum())
        if valid_count < 50:
            return 1.0, None
        if rendered_depth_mask is None:
            rendered_depth_mask = self.render_depth_mask(K, T_wc, depth.shape)
        rdep, rmask = rendered_depth_mask
        covered = valid & rmask & (np.abs(rdep - depth) <= tol_m)
        return float(covered.sum() / valid_count), rendered_depth_mask

    # ----------------------------------------------------------------- tracking
    def _deform_by_kf_deltas(self, kf_fidxs: np.ndarray, delta_Ts: np.ndarray) -> None:
        """Rigidly update existing static surfels grouped by nearest VO keyframe after BA."""
        if len(self.pts) == 0 or len(kf_fidxs) == 0:
            return
        idx_r = np.searchsorted(kf_fidxs, self.keyframe_id)
        idx_l = np.clip(idx_r - 1, 0, len(kf_fidxs) - 1)
        idx_r = np.clip(idx_r, 0, len(kf_fidxs) - 1)
        choose_l = np.abs(kf_fidxs[idx_l] - self.keyframe_id) <= np.abs(kf_fidxs[idx_r] - self.keyframe_id)
        nearest_kf = np.where(choose_l, idx_l, idx_r)

        moved = False
        for k in np.unique(nearest_kf):
            dT = delta_Ts[int(k)]
            dt = float(np.linalg.norm(dT[:3, 3]))
            dr = float(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)))
            if dt <= 1e-4 and dr <= 1e-4:
                continue
            m = nearest_kf == k
            R = dT[:3, :3].astype(np.float32)
            t = dT[:3, 3].astype(np.float32)
            self.pts[m] = self.pts[m] @ R.T + t
            if dr > 0.002:
                n_new = (self.nrm[m] @ R.T).astype(np.float32)
                n_new /= np.linalg.norm(n_new, axis=1, keepdims=True) + 1e-12
                self.nrm[m] = n_new
                self.quats[m] = normal_to_quat(n_new)
            moved = True

        if moved:
            if self._tensor_buffers is not None:
                self._upload_rows(slice(0, len(self.pts)))
            self._invalidate(refresh_tensor_buffers=False)

    def commit_vo_frame(
        self,
        frame_idx: int,
        rgb: np.ndarray | None,
        depth: np.ndarray,
        K: np.ndarray,
        T_wc: np.ndarray,
        w_map: np.ndarray | None = None,
    ) -> bool:
        """Feed finalized camera pose and static mask into sparse visual odometry / Schur-BA."""
        if not self._uses_cuda or rgb is None or min(depth.shape) < 120:
            return False
        if self.vo is None:
            from .visual_odometry import SparseVisualOdometry

            self.vo = SparseVisualOdometry(device=self.device)
        added = self.vo.commit_frame(frame_idx, rgb, depth, K, T_wc, w_map)
        deltas = self.vo.pop_ba_deltas()
        if deltas is not None:
            self._deform_by_kf_deltas(*deltas)
        return added

    def track(self, depth: np.ndarray | torch.Tensor, K: np.ndarray, T_init: np.ndarray,
              w_trk: np.ndarray, cfg: PoseConfig, iters: int = 8,
              rgb: np.ndarray | None = None, *,
              normals_c: np.ndarray | torch.Tensor | None = None) -> np.ndarray:
        """Estimate the camera pose via sparse RootSIFT VO with projective 2DGS fallback."""
        if len(self) < 50 or iters <= 0 or not abs(cfg.gate_dist_m) > 0:
            return T_init.copy()
        vo_attempted = False
        if (
            self._uses_cuda
            and rgb is not None
            and min(depth.shape) >= 120
            and self.vo is not None
            and len(self.vo.kf_poses) > 0
        ):
            vo_attempted = True
            depth_cpu = depth.detach().cpu().numpy() if torch.is_tensor(depth) else depth
            T_vo, ninl = self.vo.track(rgb, depth_cpu, K, T_init, w_mask=w_trk)
            if T_vo is not None and ninl >= 15 and np.isfinite(T_vo).all():
                max_jump = 0.50 if ninl >= 20 else 0.25
                if float(np.linalg.norm(T_vo[:3, 3] - T_init[:3, 3])) <= max_jump:
                    return T_vo
        cos_gate = float(np.cos(np.deg2rad(cfg.gate_normal_deg)))
        if self._uses_cuda:
            fb_iters = min(iters, 5) if vo_attempted else iters
            T = self._track_projective(depth, K, T_init, w_trk, cfg, cos_gate, fb_iters, normals_c, rgb=rgb)
        else:
            depth_cpu = depth.detach().cpu().numpy() if torch.is_tensor(depth) else depth
            T = self._track_cpu(depth_cpu, K, T_init, w_trk, cfg, cos_gate, iters, normals_c)
        if not np.isfinite(T).all() or np.linalg.norm(T[:3, 3] - T_init[:3, 3]) > 0.15:
            return T_init.copy()
        return T

    def _depth_normals_tensor(self, depth, K) -> torch.Tensor:
        from .perception import depth_normals_cuda

        d = torch.as_tensor(depth, dtype=torch.float32, device=self.device)
        intrinsics = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        return depth_normals_cuda(d, intrinsics)

    def _track_cpu(self, depth, K, T_init, w_trk, cfg: PoseConfig, cos_gate: float, iters: int,
                   normals_c: np.ndarray | torch.Tensor | None) -> np.ndarray:
        # Stage 1: Subsampled (4x4) normal-gated weighted point-to-plane ICP
        d_sub = depth[::4, ::4]
        K_sub = K * np.array([[0.25], [0.25], [1.0]])
        if normals_c is None:
            n_sub_map = depth_normals(d_sub, K_sub)
        else:
            n_sub_map = normals_c[::4, ::4]
            if torch.is_tensor(n_sub_map):
                n_sub_map = n_sub_map.detach().cpu().numpy()
        pc, vu = backproject(d_sub, K_sub)
        if len(pc) < 40:
            return T_init.copy()
        nc = n_sub_map[vu[:, 0], vu[:, 1]]
        w = w_trk[::4, ::4][vu[:, 0], vu[:, 1]]
        good = (np.linalg.norm(nc, axis=1) > 0.5) & (pc[:, 2] > 0.05) & (pc[:, 2] < 10.0)
        keep = good & (w > 0.10)
        if int(keep.sum()) < 80:
            # Avoid singular ICP if dynamic masks temporarily cover most of the frame
            return T_init.copy()
        rdep, rmask = self.render_depth_mask(K_sub, T_init, d_sub.shape)
        margin = np.maximum(_STATIC_OCCLUSION_ABS_M, _STATIC_OCCLUSION_REL * rdep)
        foreground = rmask & (d_sub < rdep - margin)
        keep &= ~foreground[vu[:, 0], vu[:, 1]]
        if int(keep.sum()) < 80:
            return T_init.copy()
        pc, nc, w = pc[keep], nc[keep], w[keep]
        if len(pc) > 3000:
            step = max(len(pc) // 3000, 1)
            pc, nc, w = pc[::step], nc[::step], w[::step]
        return self._track_icp_cpu(pc, nc, w, T_init, cfg, cos_gate, iters)

    def _track_icp_cpu(self, pc, nc, w, T_init, cfg: PoseConfig, cos_gate: float, iters: int) -> np.ndarray:
        T = T_init.copy()
        act = np.flatnonzero(self.active)
        tree = self.tree

        for _ in range(iters):
            pw = transform(T, pc)
            nw = nc @ T[:3, :3].T
            d, j = tree.query(pw, distance_upper_bound=cfg.gate_dist_m)
            m = np.isfinite(d)
            if int(m.sum()) < 40:
                break
            idx_m = np.flatnonzero(m)
            q, n = tree.data[j[idx_m]], self.nrm[act[j[idx_m]]]
            p, np_w, wm = pw[idx_m], nw[idx_m], w[idx_m]
            ng = (np_w * n).sum(1) >= cos_gate
            if int(ng.sum()) < 40:
                break
            p, q, n, wm = p[ng], q[ng], n[ng], wm[ng]
            r = ((p - q) * n).sum(1)
            hub = np.where(np.abs(r) <= cfg.huber_m, 1.0, cfg.huber_m / np.maximum(np.abs(r), 1e-12)) * wm
            J = np.hstack([n, np.cross(p, n)])
            H_mat = (J * hub[:, None]).T @ J + 1e-4 * np.eye(6)
            g_vec = (J * hub[:, None]).T @ r
            dx = -np.linalg.solve(H_mat, g_vec)
            # Clamp per-step twist to prevent outlier spikes
            t_norm = float(np.linalg.norm(dx[:3]))
            if t_norm > 0.04:
                dx[:3] *= 0.04 / t_norm
            r_norm = float(np.linalg.norm(dx[3:]))
            if r_norm > 0.06:
                dx[3:] *= 0.06 / r_norm
            T = se3_exp(dx) @ T
            if np.linalg.norm(dx) < 1e-5:
                break

        return T

    @torch.no_grad()
    @torch.amp.autocast("cuda", enabled=False)
    def _track_projective(
        self, depth: np.ndarray | torch.Tensor, K: np.ndarray, T_init: np.ndarray, w_trk: np.ndarray, cfg: PoseConfig,
        cos_gate: float, iters: int, normals_c: np.ndarray | torch.Tensor | None,
        rgb: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        H, W = depth.shape[0] // 2, depth.shape[1] // 2
        if H < 3 or W < 3:
            return T_init.copy()

        device = self.device
        image_slice = np.s_[:2 * H:2, :2 * W:2]
        live_depth = torch.as_tensor(depth[image_slice], dtype=torch.float32, device=device)
        weight = torch.as_tensor(w_trk[image_slice], dtype=torch.float32, device=device)
        K_half = K * np.array([[0.5], [0.5], [1.0]])
        k = torch.as_tensor(K_half, dtype=torch.float32, device=device)
        if normals_c is None:
            live_normal = self._depth_normals_tensor(live_depth, k)
        else:
            live_normal = torch.as_tensor(normals_c[image_slice], dtype=torch.float32, device=device)
        live_normal = torch.nan_to_num(live_normal, nan=0.0, posinf=0.0, neginf=0.0)
        live_valid = ((live_depth > 0.05) & (live_depth < 10.0) & (weight > 0.10)
                      & torch.isfinite(weight) & (live_normal.square().sum(-1) > 0.25))

        model = self.render_full(K_half, T_init, (H, W))
        med_depth = model.get("median_depth")
        model_depth = torch.where(med_depth > 0.05, med_depth, model["depth"]) if med_depth is not None else model["depth"]
        model_alpha = model["alpha"]
        model_normal = model["normal"]
        alpha_thr = 0.5 if self.rasterizer.use_cuda_ext else 0.1
        covered = (model_alpha > alpha_thr) & (model_depth > 0.05) & (model_depth < 12.0)
        if self.rasterizer.use_cuda_ext and model_depth.shape[0] >= 3 and model_depth.shape[1] >= 3:
            invd = torch.where(model_depth > 0.05, 1.0 / model_depth.clamp_min(0.05), 0.0)
            invp = F.pad(invd[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            lap_u = (invp[1:-1, :-2] - 2.0 * invp[1:-1, 1:-1] + invp[1:-1, 2:]).abs()
            lap_v = (invp[:-2, 1:-1] - 2.0 * invp[1:-1, 1:-1] + invp[2:, 1:-1]).abs()
            smooth_model = (torch.maximum(lap_u, lap_v) * model_depth.clamp_min(0.2)) <= 0.03
        else:
            smooth_model = True
        reliable_model = (covered & smooth_model & torch.isfinite(model_normal).all(dim=-1)
                          & (model_normal.square().sum(-1) > (0.5 * model_alpha).square()))
        min_correspondences = max(40, cfg.min_matches)
        model_rgb = model.get("rgb")
        use_photo = (rgb is not None) and (model_rgb is not None) and (H >= 5) and (W >= 5)
        med_dz0 = 0.0
        if use_photo:
            ov0 = live_valid & reliable_model
            if int(ov0.sum()) >= min_correspondences:
                med_dz0 = float(torch.median((live_depth[ov0] - model_depth[ov0]).abs()))
        if use_photo and med_dz0 > 0.025:
            noise_ratio = min(med_dz0 / 0.020, 4.0)
            depth_wt = 1.0 / (noise_ratio * noise_ratio)
            damp_rot = 0.0
            sym_margin_m = min(cfg.gate_dist_m, 2.5 * med_dz0)
        else:
            depth_wt = 1.0
            damp_rot = 0.0
            sym_margin_m = _STATIC_OCCLUSION_ABS_M
        front_margin = (model_depth * _STATIC_OCCLUSION_REL).clamp_min(sym_margin_m)
        live_valid &= ~(covered & (live_depth < model_depth - front_margin))
        if int(torch.minimum(live_valid.sum(), reliable_model.sum())) < min_correspondences:
            return T_init.copy()

        # Keep a half-resolution model while limiting the number of normal-equation rows.
        stride = max(1, int(np.ceil(np.sqrt(H * W / _PROJECTIVE_POINT_BUDGET))))
        if stride > 1 and int(live_valid[::stride, ::stride].sum()) < min_correspondences:
            stride = 1
        sample = np.s_[::stride, ::stride]
        live_valid, live_depth = live_valid[sample], live_depth[sample]
        live_normal, weight = live_normal[sample], weight[sample]

        field_list = [
            model_depth.unsqueeze(-1), F.normalize(model_normal, dim=-1), reliable_model.unsqueeze(-1),
        ]
        if use_photo:
            def _smooth_luma(img_hw3: torch.Tensor) -> torch.Tensor:
                if img_hw3.dtype == torch.uint8:
                    img_hw3 = img_hw3.float() / 255.0
                else:
                    img_hw3 = img_hw3.float()
                y = 0.299 * img_hw3[..., 0] + 0.587 * img_hw3[..., 1] + 0.114 * img_hw3[..., 2]
                y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                k1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32, device=device)
                k2d = torch.outer(k1d, k1d).view(1, 1, 3, 3)
                yp = F.pad(y[None, None], (1, 1, 1, 1), mode="replicate")
                return F.conv2d(yp, k2d)[0, 0]

            live_rgb_t = torch.as_tensor(rgb[image_slice], device=device)
            luma_l = _smooth_luma(live_rgb_t)
            luma_m = _smooth_luma(model_rgb)
            luma_pad = F.pad(luma_m[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gu = 0.5 * (luma_pad[1:-1, 2:] - luma_pad[1:-1, :-2])
            gv = 0.5 * (luma_pad[2:, 1:-1] - luma_pad[:-2, 1:-1])
            # Erode by 2 px (3x3 smoothing + central difference support stays inside reliable_model)
            photo_valid_model = F.max_pool2d((~reliable_model).float()[None, None], kernel_size=5, stride=1, padding=2)[0, 0] < 0.5
            photo_valid_model[:2, :] = False
            photo_valid_model[-2:, :] = False
            photo_valid_model[:, :2] = False
            photo_valid_model[:, -2:] = False
            field_list.extend([
                torch.where(photo_valid_model, luma_m, 0.0).unsqueeze(-1),
                torch.where(photo_valid_model, gu, 0.0).unsqueeze(-1),
                torch.where(photo_valid_model, gv, 0.0).unsqueeze(-1),
                photo_valid_model.unsqueeze(-1),
            ])
            live_luma = luma_l[sample].reshape(-1)
        else:
            live_luma = None

        n_fields = 9 if use_photo else 5
        model_fields = torch.cat(field_list, dim=-1)
        model_fields = torch.where(reliable_model[..., None], model_fields, 0.0)
        model_fields = model_fields.permute(2, 0, 1).unsqueeze(0).contiguous()
        vv, uu = torch.meshgrid(torch.arange(0, H, stride, dtype=torch.float32, device=device),
                                torch.arange(0, W, stride, dtype=torch.float32, device=device), indexing="ij")
        rays = torch.stack([(uu - k[0, 2]) / k[0, 0], (vv - k[1, 2]) / k[1, 1], torch.ones_like(uu)], dim=-1)
        source = (rays * torch.where(live_valid, live_depth, 0.0)[..., None]).view(-1, 3)
        normal = F.normalize(live_normal, dim=-1).reshape(-1, 3)
        weight = torch.where(live_valid, weight, 0.0).reshape(-1)
        valid = live_valid.reshape(-1)

        # The model image stays in the initial camera's coordinates throughout the solve.
        T_ref_live = torch.eye(4, dtype=torch.float32, device=device)
        identity = torch.eye(6, dtype=torch.float32, device=device)
        step_limits = torch.tensor([0.04, 0.06], dtype=torch.float32, device=device)
        gate_d2 = cfg.gate_dist_m * cfg.gate_dist_m
        stop_d2 = max(1e-5, cfg.stop_increment) ** 2
        grid_scale = torch.tensor([2.0 / (W - 1), 2.0 / (H - 1)], dtype=torch.float32, device=device)
        grid_focal = k.diagonal()[:2] * grid_scale
        grid_center = k[:2, 2] * grid_scale - 1.0
        for _ in range(iters):
            R, t = T_ref_live[:3, :3], T_ref_live[:3, 3]
            point = source @ R.T + t
            z = point[:, 2]
            direction = point / z.clamp_min(0.05)[:, None]
            grid = direction[:, :2] * grid_focal + grid_center
            matched = F.grid_sample(model_fields, grid.view(1, *live_valid.shape, 2), mode="bilinear",
                                    padding_mode="zeros", align_corners=True).reshape(n_fields, -1).T
            matched_depth = matched[:, 0]
            target_normal = F.normalize(matched[:, 1:4], dim=-1)
            dz = z - matched_depth
            d2 = dz.square() * direction.square().sum(-1)
            margin = (matched_depth * _STATIC_OCCLUSION_REL).clamp_min(sym_margin_m)
            # Plane orientation is invariant to a normal flip, which may occur
            # between live depth normals and raster normals at grazing angles.
            normal_agrees = ((normal @ R.T) * target_normal).sum(-1).abs() >= cos_gate
            keep = (valid & (z > 0.05) & (matched[:, 4] > 0.999) & (z >= matched_depth - margin)
                    & (d2 < gate_d2) & normal_agrees)
            n = torch.where(keep[:, None], target_normal, 0.0)
            residual = (direction * n).sum(-1) * dz
            robust = (cfg.huber_m / residual.abs().clamp_min(1e-12)).clamp_max(1.0) * weight * depth_wt
            J = torch.cat([n, torch.linalg.cross(point, n)], dim=1)
            weighted_J = J * robust[:, None]
            H_mat = weighted_J.T @ J
            g_vec = weighted_J.T @ residual

            if use_photo and live_luma is not None:
                m_luma = matched[:, 5]
                m_gu = matched[:, 6]
                m_gv = matched[:, 7]
                m_pv = matched[:, 8] > 0.999
                r_p = m_luma - live_luma
                p_keep = keep & m_pv & (r_p.abs() < cfg.gate_rgb) & ((m_gu.square() + m_gv.square()) > 1.5e-4)
                if int(p_keep.sum()) >= 30:
                    w_p_base = torch.where(p_keep, weight, 0.0)
                    r_mean = (r_p * w_p_base).sum() / w_p_base.sum().clamp_min(1e-6)
                    r_p = torch.where(p_keep, r_p - r_mean, 0.0)
                    inv_z = 1.0 / z.clamp_min(0.05)
                    gx_p = m_gu * k[0, 0] * inv_z
                    gy_p = m_gv * k[1, 1] * inv_z
                    gz_p = -(gx_p * direction[:, 0] + gy_p * direction[:, 1])
                    gp = torch.where(p_keep[:, None], torch.stack([gx_p, gy_p, gz_p], dim=1), 0.0)
                    J_p = torch.cat([gp, torch.linalg.cross(point, gp)], dim=1)
                    huber_p = 0.05
                    alpha_photo = 0.04
                    robust_p = alpha_photo * (huber_p / r_p.abs().clamp_min(1e-12)).clamp_max(1.0) * w_p_base
                    weighted_Jp = J_p * robust_p[:, None]
                    H_mat = H_mat + weighted_Jp.T @ J_p
                    g_vec = g_vec + weighted_Jp.T @ r_p

            # Scale damping with support so weakly observed directions stay stable.
            damping = 1e-4 * H_mat.diagonal().mean().clamp_min(1.0)
            reg = damping * identity
            if damp_rot > 0.0:
                rot_scale = H_mat.diagonal()[:3].mean().clamp_min(1.0)
                reg = reg.clone()
                reg[3, 3] += damp_rot * rot_scale
                reg[4, 4] += damp_rot * rot_scale
                reg[5, 5] += damp_rot * rot_scale
            dx, info = torch.linalg.solve_ex(H_mat + reg, -g_vec)
            step = dx.view(2, 3)
            scale = (step_limits / torch.linalg.vector_norm(step, dim=1).clamp_min(1e-12)).clamp_max(1.0)
            dx = (step * scale[:, None]).reshape(6)
            stop = ((keep.sum() < min_correspondences) | (info != 0)
                    | (~torch.isfinite(dx).all()) | (dx.square().sum() < stop_d2))
            if bool(stop):
                break
            T_ref_live = se3_exp_torch(dx) @ T_ref_live
        return T_init @ T_ref_live.cpu().numpy()

    # ----------------------------------------------------------------- isolation & merging
    def indices_in_mask(self, mask: np.ndarray, K: np.ndarray, T_wc: np.ndarray,
                        depth: np.ndarray, tol: float = 0.05, *, frame_idx: int | None = None) -> np.ndarray:
        if len(self) == 0:
            return np.empty(0, dtype=np.intp)
        act_idx = np.flatnonzero(self.active) if frame_idx is None else None
        idx, pixels, z = self._project_map_points(K, T_wc, mask.shape, frame_idx, act_idx)
        if depth.shape == mask.shape:
            d_obs = depth.flat[pixels]
        else:
            v, u = np.divmod(pixels, mask.shape[1])
            d_obs = depth[v, u]
        sel = self.active[idx] & mask.flat[pixels] & (d_obs > 0) & (np.abs(d_obs - z) <= tol)
        return idx[sel.astype(bool, copy=False)]

    def isolate(self, idx: np.ndarray) -> None:
        """Suspend tracking/rendering/optimization while retaining parameters and keyframe ownership."""
        if len(idx):
            self.active[idx] = False
            self._invalidate(refresh_tensor_buffers=False, geometry_changed=False)

    def restore(self, idx: np.ndarray) -> None:
        if len(idx):
            valid = idx[idx < len(self.active)]
            self.active[valid] = True
            self._invalidate(refresh_tensor_buffers=False, geometry_changed=False)

    def remove(self, idx: np.ndarray) -> np.ndarray:
        keep = np.ones(len(self.pts), dtype=bool)
        valid = np.asarray(idx, dtype=np.int64)
        valid = valid[(valid >= 0) & (valid < len(self.pts))]
        keep[valid] = False
        if len(valid):
            new_size = int(keep.sum())
            for buffer in self._buffers.values():
                buffer[:new_size] = buffer[:len(keep)][keep]
            if self._tensor_buffers is not None:
                kept_gpu = torch.as_tensor(np.flatnonzero(keep), device=self.device)
                for buffer in self._tensor_buffers.values():
                    buffer[:new_size].copy_(buffer.index_select(0, kept_gpu))
            self._set_size(new_size)
            self._invalidate(refresh_tensor_buffers=False)
        for hook in self.remove_hooks:
            hook(keep)
        return keep

    def merge_points(self, pw: np.ndarray, nw: np.ndarray, col: np.ndarray,
                     log_scales: np.ndarray | None = None,
                     opacity_logit: np.ndarray | None = None,
                     frame_idx: int = 0) -> np.ndarray:
        """Merge staticized/retired object Gaussians into Static-2DGS; returns appended indices."""
        if len(pw) == 0:
            return np.zeros(0, dtype=np.int64)
        pw = np.asarray(pw, dtype=np.float32)
        nw = np.asarray(nw, dtype=np.float32)
        col = np.clip(np.asarray(col, dtype=np.float32), 0.0, 1.0)
        q = normal_to_quat(nw)
        if log_scales is None:
            ls = np.full((len(pw), 2), float(np.log(max(self.voxel, 0.01))), dtype=np.float32)
        else:
            ls = np.asarray(log_scales, dtype=np.float32)
        if opacity_logit is None:
            op = np.full(len(pw), float(np.log(0.85 / 0.15)), dtype=np.float32)
        else:
            op = np.asarray(opacity_logit, dtype=np.float32)
        return self._append_raw(pw, nw, q, ls, col, op, np.ones(len(pw), dtype=np.float32), frame_idx)
