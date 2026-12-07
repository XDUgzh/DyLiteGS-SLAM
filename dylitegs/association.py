"""Object association (Eq. association-cost) and Retired re-entry registration."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .config import AssociationConfig
from .geometry import mask_iou
from .state import ObjectRecord, Observation


def jsd(p: np.ndarray | None, q: np.ndarray | None, eps: float = 1e-8) -> float:
    """Jensen-Shannon divergence (base 2, in [0,1])."""
    if p is None or q is None:
        return 0.0
    p = np.clip(p, eps, None); p = p / p.sum()
    q = np.clip(q, eps, None); q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum())


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _centroid_distance(rec: ObjectRecord, obs: Observation) -> float:
    if rec.centroid_w is None or obs.centroid_w is None:
        return np.inf
    return np.linalg.norm(rec.centroid_w - obs.centroid_w)


def association_cost(rec: ObjectRecord, obs: Observation, warped_mask: np.ndarray | None,
                     cfg: AssociationConfig, *, centroid_distance: float | None = None) -> tuple[float, bool]:
    """Return (C_assoc, passes_gates)."""
    iou = mask_iou(warped_mask, obs.mask) if warped_mask is not None else 0.0
    dx = _centroid_distance(rec, obs) if centroid_distance is None else centroid_distance
    app = cosine(rec.prototype, obs.embedding)
    dd = abs(rec.median_depth - obs.median_depth)
    c = (cfg.w_iou * (1 - iou)
         + cfg.w_centroid * min(dx / cfg.centroid_scale_m, 1.0)
         + cfg.w_app * (1 - app)
         + cfg.w_depth * min(dd / cfg.depth_scale_m, 1.0)
         + cfg.w_sem * jsd(rec.semantic_dist, obs.semantic_dist))
    ok = iou >= cfg.gate_iou and dx <= cfg.gate_centroid_m and (rec.prototype is None or app >= cfg.gate_app)
    return float(c), bool(ok)


def hungarian_associate(records: list[ObjectRecord], observations: list[Observation],
                        warped: dict[int, np.ndarray], cfg: AssociationConfig):
    """Gated Hungarian assignment. Returns (matches[(rec_idx, obs_idx, cost)], unmatched_recs, unmatched_obs)."""
    BIG = 1e6
    if not records or not observations:
        return [], list(range(len(records))), list(range(len(observations)))
    C = np.full((len(records), len(observations)), BIG)
    for i, r in enumerate(records):
        for j, o in enumerate(observations):
            dx = _centroid_distance(r, o)
            if not dx <= cfg.gate_centroid_m:
                continue
            c, ok = association_cost(r, o, warped.get(r.oid), cfg, centroid_distance=dx)
            if ok:
                C[i, j] = c
    ri, cj = linear_sum_assignment(C)
    matches = [(i, j, C[i, j]) for i, j in zip(ri, cj) if C[i, j] < BIG]
    mr = {m[0] for m in matches}; mo = {m[1] for m in matches}
    return matches, [i for i in range(len(records)) if i not in mr], [j for j in range(len(observations)) if j not in mo]


def update_prototype(rec: ObjectRecord, obs: Observation, cost: float, cfg: AssociationConfig) -> None:
    """0.9/0.1 EMA of the normalized DINOv2 prototype after reliable association only."""
    from .state import Lifecycle
    if obs.embedding is None or rec.state == Lifecycle.FROZEN:
        return
    if cost >= cfg.reliable_cost or (1 - obs.invisible_frac) < cfg.reliable_visibility:
        return
    if rec.prototype is None:
        rec.prototype = obs.embedding.copy()
    else:
        p = cfg.proto_momentum * rec.prototype + (1 - cfg.proto_momentum) * obs.embedding
        rec.prototype = p / (np.linalg.norm(p) + 1e-12)


# ---------------------------------------------------------------- re-entry registration
def voxel_down(p: np.ndarray, n: np.ndarray | None, voxel: float):
    keys = np.floor(p / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return p[idx], (n[idx] if n is not None else None)


def _radius_blocks(p, tree, radius, block_size):
    for lo in range(0, len(p), block_size):
        neighborhoods = tree.query_ball_point(p[lo:lo + block_size], radius)
        counts = np.fromiter(map(len, neighborhoods), dtype=np.intp, count=len(neighborhoods))
        rows = np.repeat(np.arange(len(counts)), counts)
        neighbors = np.concatenate(neighborhoods).astype(np.intp, copy=False)
        keep = neighbors != lo + rows
        yield lo, counts - 1, rows[keep], neighbors[keep]


def _fpfh(p: np.ndarray, n: np.ndarray, radius: float, *, block_size=128) -> np.ndarray:
    """Vectorize 11-bin SPFH and FPFH aggregation over bounded radius-neighbor blocks."""
    tree = cKDTree(p)
    spfh = np.zeros((len(p), 33))
    for lo, counts, rows, neighbors in _radius_blocks(p, tree, radius, block_size):
        d = p[neighbors] - p[lo + rows]
        direction = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        u, nt = n[lo + rows], n[neighbors]
        v = np.cross(u, direction)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        w = np.cross(u, v)
        alpha = (v * nt).sum(1)
        phi = (direction[:, None, :] @ u[:, :, None]).ravel()
        theta = np.arctan2((w * nt).sum(1), (nt[:, None, :] @ u[:, :, None]).ravel())
        for k, (values, low, high) in enumerate(((alpha, -1, 1), (phi, -1, 1), (theta, -np.pi, np.pi))):
            edges = np.linspace(low, high, 12, dtype=values.dtype)
            inside = (values >= low) & (values <= high)
            bins = np.minimum(np.searchsorted(edges, values[inside], side="right") - 1, 10)
            hist = np.bincount(rows[inside] * 11 + bins, minlength=len(counts) * 11)
            spfh[lo:lo + len(counts), 11 * k:11 * (k + 1)] = hist.reshape(-1, 11) / counts.clip(1)[:, None]
    fpfh = spfh.copy()
    for lo, counts, rows, neighbors in _radius_blocks(p, tree, radius, block_size):
        if not len(neighbors):
            continue
        distance = np.linalg.norm(p[neighbors] - p[lo + rows], axis=1)
        weights = 1.0 / (distance + 1e-6)
        offsets = np.cumsum(counts) - counts
        occupied = counts > 0
        weighted = weights[:, None] * spfh[neighbors]
        aggregated = np.add.reduceat(weighted, offsets[occupied], axis=0)
        fpfh[lo + np.flatnonzero(occupied)] += aggregated / counts[occupied, None]
    return fpfh


def _draw_ransac_samples(size, iters, rng):
    return np.asarray([rng.choice(size, 3, replace=False) for _ in range(iters)], dtype=np.intp)


@lru_cache(maxsize=64)
def _default_ransac_samples(size, iters):
    return _draw_ransac_samples(size, iters, np.random.default_rng(0))


def _covariances(src_samples, dst_samples):
    src_mean = src_samples.mean(axis=1, keepdims=True)
    dst_mean = dst_samples.mean(axis=1, keepdims=True)
    return (dst_samples - dst_mean).swapaxes(1, 2) @ (src_samples - src_mean) / 3, src_mean, dst_mean


def _rigid_numpy(cov, src_mean, dst_mean):
    u, _, vh = np.linalg.svd(cov)
    orientation = np.linalg.det(u) * np.linalg.det(vh)
    fix = np.ones((len(cov), 3))
    fix[:, 2] = np.where(orientation < 0, -1, 1)
    rot = (u * fix[:, None, :]) @ vh
    return rot, dst_mean - src_mean @ rot.swapaxes(1, 2)


def _ransac_numpy(src, dst, corr, samples, threshold):
    cov, src_mean, dst_mean = _covariances(src[samples], dst[corr[samples]])
    rot, shift = _rigid_numpy(cov, src_mean, dst_mean)
    tree = cKDTree(dst)
    best, best_score = 0, -1
    batch_size = max(1, min(128, (1 << 17) // len(src)))
    for lo in range(0, len(samples), batch_size):
        end = lo + batch_size
        transformed = src @ rot[lo:end].swapaxes(1, 2) + shift[lo:end]
        distances, _ = tree.query(transformed, distance_upper_bound=threshold)
        scores = (distances < threshold).sum(axis=1)
        i = int(np.argmax(scores))
        if scores[i] > best_score:
            best, best_score = lo + i, scores[i]
        if best_score == len(src):
            break
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rot[best], shift[best, 0]
    return result


_REENTRY_GPU_LIMIT = 384
_RANSAC_DISTANCE_PAIRS = 1 << 21


def _capped_cloud(points, normals):
    if len(points) > _REENTRY_GPU_LIMIT:
        # Voxel representatives are ordered spatially. Select across the full
        # extent deterministically, rather than cutting off one end of a cloud.
        indices = np.linspace(0, len(points) - 1, _REENTRY_GPU_LIMIT, dtype=np.intp)
        return points[indices], normals[indices]
    return points, normals


def _fpfh_torch(points, normals, radius):
    """Dense, signed SPFH histograms and distance-weighted FPFH aggregation."""
    delta = points[None, :, :] - points[:, None, :]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    neighbors = distance <= radius
    neighbors.fill_diagonal_(False)
    direction = delta / (distance[..., None] + 1e-12)
    u, nt = normals[:, None, :], normals[None, :, :]
    v = torch.cross(u, direction, dim=-1)
    v = v / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-12)
    w = torch.cross(u, v, dim=-1)
    features = torch.stack(((v * nt).sum(-1), (direction * u).sum(-1),
                            torch.atan2((w * nt).sum(-1), (nt * u).sum(-1)) / np.pi), dim=1)
    edges = torch.linspace(-1, 1, 12, device=points.device, dtype=points.dtype)
    bins = torch.bucketize(features, edges, right=True).sub_(1).clamp_(0, 10)
    bins[:, 1] += 11
    bins[:, 2] += 22
    valid = neighbors[:, None, :] & (features >= -1) & (features <= 1)
    counts = neighbors.sum(1).clamp_min_(1).to(points.dtype)[:, None]
    spfh = points.new_zeros((len(points), 33))
    spfh.scatter_add_(1, bins.flatten(1), valid.flatten(1).to(points.dtype))
    spfh /= counts
    weights = neighbors.to(points.dtype) / (distance + 1e-6)
    return spfh + (weights @ spfh) / counts


def _triangle_bases(points):
    ab, ac = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    ab2, ac2 = ab.square().sum(1), ac.square().sum(1)
    first = torch.where((ab2 >= ac2)[:, None], ab, ac)
    identity = torch.eye(3, dtype=points.dtype, device=points.device)
    first = torch.where((torch.maximum(ab2, ac2) > 0)[:, None], first, identity[0])
    first = torch.nn.functional.normalize(first, dim=1)
    normal = torch.cross(ab, ac, dim=1)
    fallback = torch.cross(first, identity[first.abs().argmin(1)], dim=1)
    normal = torch.where((normal.square().sum(1) > 1e-24)[:, None], normal, fallback)
    normal = torch.nn.functional.normalize(normal, dim=1)
    return torch.stack((first, torch.cross(normal, first, dim=1), normal), dim=2)


def _rigid_triangles_torch(p, q):
    ps, qs = p.mean(dim=1, keepdim=True), q.mean(dim=1, keepdim=True)
    pa, qa = _triangle_bases(p), _triangle_bases(q)
    cov = (q - qs).transpose(1, 2) @ (p - ps)
    h = qa.transpose(1, 2) @ cov @ pa
    # Ordered triangle bases reduce a nondegenerate three-point Procrustes
    # solve to one planar rotation. Zero covariance has no preferred rotation.
    a = h[:, 0, 0] + h[:, 1, 1]
    b = h[:, 1, 0] - h[:, 0, 1]
    scale = torch.sqrt(a.square() + b.square())
    undetermined = scale <= 1e-20
    scale = scale.clamp_min_(1e-20)
    a, b = a / scale, b / scale
    planar = torch.zeros_like(h)
    planar[:, 0, 0] = planar[:, 1, 1] = a
    planar[:, 1, 0] = b
    planar[:, 0, 1] = -b
    planar[:, 2, 2] = 1
    r = qa @ planar @ pa.transpose(1, 2)
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    r = torch.where(undetermined[:, None, None], eye, r)
    return r, qs - ps @ r.transpose(1, 2)


def _threshold_matches(query, target, threshold):
    return torch.cdist(query, target, compute_mode="donot_use_mm_for_euclid_dist").amin(1) < threshold


def _ransac_inliers(queries, target, threshold_squared, target_norm):
    chunks = []
    rows_per_tile = max(1, _RANSAC_DISTANCE_PAIRS // len(target))
    for query in queries.split(rows_per_tile):
        norm_sum = query.square().sum(1, keepdim=True) + target_norm
        squared = torch.addmm(norm_sum, query, target.T, alpha=-2)
        chunks.append(squared.amin(1) < threshold_squared)
    return torch.cat(chunks)


def _ransac_scores(queries, target, threshold_squared, target_norm):
    """Threshold inliers over batched hypotheses with bounded pair storage."""
    batch, count, _ = queries.shape
    return _ransac_inliers(queries.reshape(-1, 3), target, threshold_squared, target_norm).reshape(batch, count).sum(1)


class _RansacRadiusLookup:
    """GPU-generated bounds on point-to-cloud inliers within small voxel cells."""

    @classmethod
    def build(cls, target, radius):
        step = radius / 3
        cells = (target / step).floor().to(torch.int64)
        lo = cells.amin(0) - 3
        dims = (cells.amax(0) - lo + 4).tolist()
        count = dims[0] * dims[1] * dims[2]
        if count > (1 << 17):
            return None
        sig = torch.tensor((dims[1] * dims[2], dims[2], 1), device=target.device)
        dims = torch.tensor(dims, device=target.device)

        offsets = torch.arange(-3, 4, device=target.device)
        candidate = cells[:, None, :] + torch.cartesian_prod(offsets, offsets, offsets)
        index = ((candidate - lo) * sig).sum(2).flatten()
        delta = (target[:, None, :] - (candidate + .5) * step).abs()
        half = step / 2
        tolerance = 1e-4 * radius**2
        # For each candidate voxel, bound distances from its closest and
        # farthest corners relative to each sphere center.
        possible = (delta - half).clamp_min_(0).square().sum(2) <= radius**2 + tolerance
        certain = (delta + half).square().sum(2) < radius**2 - tolerance
        flags = torch.zeros(count, dtype=torch.int32, device=target.device)
        flags.scatter_reduce_(0, index, (possible.int() + certain.int()).flatten(), reduce="amax")

        # A representative closest to the cell center provides additional
        # definite inliers. The key puts the quantized distance before the index.
        point_idx = torch.arange(len(target), device=target.device)[:, None]
        key_stride = len(target) + 1
        packed = (delta.square().sum(2) * (65536 / radius**2)).long() * key_stride + point_idx
        reps = torch.full((count,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=target.device)
        reps.scatter_reduce_(0, index, packed.flatten(), reduce="amin")
        return cls(lo, dims, sig, flags, reps.remainder_(key_stride).clamp_max_(len(target) - 1), step)

    def __init__(self, lo, dims, sig, flags, reps, step):
        self.lo, self.dims, self.sig = lo, dims, sig
        self.flags, self.reps, self.step = flags, reps, step

    def classify(self, queries, target, radius):
        cells = (queries / self.step).floor().long() - self.lo
        inside = ((cells >= 0) & (cells < self.dims)).all(1)
        idx = (cells * self.sig).sum(1).clamp_(0, len(self.flags) - 1)
        flags = self.flags[idx]
        possible = inside & (flags > 0)
        r2 = (queries - target[self.reps[idx]]).square().sum(1)
        certain = possible & ((flags == 2) | (r2 < radius**2 * (1 - 1e-4)))
        return certain, possible


def _ransac_bounded(src, dst, corr, samples, threshold, *, centroid_seed=False):
    target_norm = dst.square().sum(1)
    threshold_squared = threshold**2
    trial = min(16, len(samples))
    r, t = _rigid_triangles_torch(src[samples[:trial]], dst[corr[samples[:trial]]])
    if centroid_seed:
        # Capping can remove most shared feature neighborhoods. Include the
        # low-motion proposal in the same nearest-neighbor score competition.
        r = torch.cat((torch.eye(3, device=src.device, dtype=src.dtype)[None], r))
        t = torch.cat((src.new_zeros((1, 1, 3)), t))
    scores = _ransac_scores(src @ r.transpose(1, 2) + t, dst, threshold_squared, target_norm)
    score, index = scores.max(dim=0)
    best_score, best = torch.stack((score, index)).tolist()
    best_r, best_t = r[best], t[best]
    best -= int(centroid_seed)
    if best_score == len(src) or trial == len(samples):
        return best_r, best_t

    r, t = _rigid_triangles_torch(src[samples[trial:]], dst[corr[samples[trial:]]])
    proposals = src @ r.transpose(1, 2) + t
    lookup = _RansacRadiusLookup.build(dst, threshold)
    if lookup is None:
        # A known feature pair provides a lower bound when a large spatial
        # extent precludes a compact lookup.
        lower_bound = ((proposals - dst[corr]).square().sum(2) < threshold_squared).sum(1)
    else:
        certain, possible = lookup.classify(proposals.reshape(-1, 3), dst, threshold)
        certain, possible = certain.reshape(proposals.shape[:2]), possible.reshape(proposals.shape[:2])
        lower_bound = certain.sum(1)
    promising = lower_bound.argmax().reshape(1)
    score = int(_ransac_scores(proposals[promising], dst, threshold_squared, target_norm)[0])
    promising_index = int(promising[0])
    if score > best_score:
        best_score, best = score, promising_index + trial
        best_r, best_t = r[promising_index], t[promising_index]

    if lookup is None:
        # A fixed spatially distributed prefix gives an exact upper score bound.
        prefix = proposals[:, ::4, :]
        upper = _ransac_scores(prefix, dst, threshold_squared, target_norm) + len(src) - prefix.shape[1]
    else:
        upper = possible.sum(1)
    indices = torch.arange(trial, len(samples), device=src.device)
    could_win = ((upper > best_score) | ((upper == best_score) & (indices < best)))
    could_win &= indices != promising_index + trial
    if lookup is None:
        eligible = torch.nonzero(could_win).flatten()
        scores = lower_bound.new_full((len(r),), -1)
        if len(eligible):
            scores[eligible] = _ransac_scores(proposals[eligible], dst, threshold_squared, target_norm)
    else:
        scores = lower_bound.clone()
        uncertain = torch.nonzero(((possible & ~certain) & could_win[:, None]).flatten()).flatten()
        if len(uncertain):
            exact = _ransac_inliers(proposals.reshape(-1, 3)[uncertain], dst, threshold_squared, target_norm)
            scores.scatter_add_(0, uncertain // len(src), exact.to(scores.dtype))
        scores.masked_fill_(~could_win, -1)
    score, index = scores.max(dim=0)
    score, index = torch.stack((score, index)).tolist()
    if score > best_score or (score == best_score and index + trial < best):
        best_r, best_t = r[index], t[index]
    return best_r, best_t


@torch.no_grad()
def _ransac_torch(src, dst, corr, samples, threshold, device):
    src = torch.as_tensor(src, device=device)
    dst = torch.as_tensor(dst, device=device, dtype=src.dtype)
    corr = torch.as_tensor(corr, device=device)
    samples = torch.as_tensor(samples, device=device)
    rot, shift = _ransac_bounded(src, dst, corr, samples, threshold)
    result = torch.eye(4, dtype=src.dtype, device=device)
    result[:3, :3], result[:3, 3] = rot, shift[0]
    return result.cpu().numpy()


def _cuda_samples(length, iters, rng, device):
    if rng is not None:
        return torch.as_tensor(_draw_ransac_samples(length, iters, rng), device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    a = torch.randint(length, (iters,), generator=generator, device=device)
    b = torch.randint(length - 1, (iters,), generator=generator, device=device)
    b += b >= a
    c = torch.randint(length - 2, (iters,), generator=generator, device=device)
    c += c >= torch.minimum(a, b)
    c += c >= torch.maximum(a, b)
    return torch.stack((a, b, c), dim=1)


def _coarse_registration_torch(src, sn, dst, dn, voxel, iters=1000, rng=None):
    fs, fd = _fpfh_torch(src, sn, 5 * voxel), _fpfh_torch(dst, dn, 5 * voxel)
    correspondences = torch.cdist(fs, fd).argmin(1)
    samples = _cuda_samples(len(src), iters, rng, src.device)
    return _ransac_bounded(src, dst, correspondences, samples, 4.5 * voxel, centroid_seed=True)


def ransac_fpfh(src, sn, dst, dn, voxel, iters=2000, rng=None, *, device=None):
    if iters <= 0:
        return np.eye(4)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        src, sn = _capped_cloud(src, sn)
        dst, dn = _capped_cloud(dst, dn)
        s, ns, d, nd = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (src, sn, dst, dn))
        so, do = s.mean(0), d.mean(0)
        rot, shift = _coarse_registration_torch(s - so, ns, d - do, nd, voxel, iters, rng)
        result = torch.eye(4, dtype=s.dtype, device=dev)
        result[:3, :3] = rot
        result[:3, 3] = shift[0] + do - rot @ so
        return result.cpu().numpy()
    fs, fd = _fpfh(src, sn, 5 * voxel), _fpfh(dst, dn, 5 * voxel)
    _, corr = cKDTree(fd).query(fs)
    samples = (_default_ransac_samples(len(src), iters) if rng is None
               else _draw_ransac_samples(len(src), iters, rng))
    return _ransac_numpy(src, dst, corr, samples, 4.5 * voxel)


def icp_point_to_plane(src, dst, dn, T0, iters=30, max_dist=0.05):
    from .geometry import se3_exp
    tree = cKDTree(dst)
    T = T0.copy()
    for _ in range(iters):
        ps = src @ T[:3, :3].T + T[:3, 3]
        d, j = tree.query(ps)
        m = d < max_dist
        if m.sum() < 6:
            break
        p, q, n = ps[m], dst[j[m]], dn[j[m]]
        r = ((p - q) * n).sum(1)
        J = np.hstack([n, np.cross(p, n)])
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        T = se3_exp(dx) @ T
        if np.linalg.norm(dx) < 1e-6:
            break
    return T


def _exp_se3_torch(dx, identity):
    omega = dx[3:]
    x, y, z = omega.unbind()
    zero = torch.zeros_like(x)
    hat = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    skew2 = hat @ hat
    theta2 = omega.square().sum()
    theta = theta2.sqrt()
    a = torch.sinc(theta / np.pi)
    b = .5 * torch.sinc(theta / (2 * np.pi)).square()
    c = torch.where(theta2 < 1e-3, 1 / 6 - theta2 / 120, (1 - a) / theta2.clamp_min(1e-12))
    return identity + a * hat + b * skew2, (identity + b * hat + c * skew2) @ dx[:3]


def _icp_torch(src, dst, normals, rot, shift, *, max_dist, iters=30):
    eye3 = torch.eye(3, device=src.device, dtype=src.dtype)
    eye6 = torch.eye(6, device=src.device, dtype=src.dtype)
    active = torch.tensor(True, device=src.device)
    shift = shift[0]
    for i in range(iters):
        points = src @ rot.T + shift
        dist, indices = torch.cdist(points, dst).min(1)
        valid = dist < max_dist
        nearest, n = dst[indices], normals[indices]
        residual = ((points - nearest) * n).sum(1)
        jac = torch.cat((n, torch.cross(points, n, dim=1)), dim=1)
        jac = jac * valid[:, None]
        hessian = jac.T @ jac
        damping = 1e-6 * hessian.diagonal().amax().clamp_min(1)
        update, info = torch.linalg.solve_ex(hessian + damping * eye6, -(jac.T @ residual))
        active = active & (valid.sum() >= 6) & (info == 0) & update.isfinite().all()
        update = torch.where(active, update, torch.zeros_like(update))
        r_inc, t_inc = _exp_se3_torch(update, eye3)
        rot = r_inc @ rot
        shift = r_inc @ shift + t_inc
        active = active & (update.square().sum() >= 1e-10)
        if (i == 0 or (i + 1) % 3 == 0) and not bool(active):
            break
    return rot, shift


@torch.no_grad()
def _register_reentry_cuda(src, sn, dst, dn, cfg, device):
    src, sn = _capped_cloud(src, sn)
    dst, dn = _capped_cloud(dst, dn)
    if min(len(src), len(dst)) < cfg.reentry_min_inliers:
        return np.eye(4), False, {}
    s, ns, d, nd = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (src, sn, dst, dn))
    origin_s, origin_d = s.mean(0), d.mean(0)
    s, d = s - origin_s, d - origin_d
    voxel = cfg.reentry_voxel_m
    rot, shift = _coarse_registration_torch(s, ns, d, nd, voxel, iters=350)
    rot, shift = _icp_torch(s, d, nd, rot, shift, max_dist=3 * voxel, iters=10)
    distances = torch.cdist(s @ rot.T + shift, d)
    src_dist, dst_dist = distances.amin(1), distances.amin(0)
    inliers = (src_dist < 3 * voxel).sum()
    coverage = (dst_dist < 3 * voxel).to(s.dtype).mean()
    chamfer = .5 * (src_dist.mean() + dst_dist.mean())
    transform = torch.eye(4, dtype=s.dtype, device=device)
    transform[:3, :3], transform[:3, 3] = rot, shift + origin_d - rot @ origin_s
    results = torch.cat((transform.flatten(), inliers.to(s.dtype)[None], coverage[None], chamfer[None])).cpu().numpy()
    inliers, coverage, chamfer = int(results[16]), float(results[17]), float(results[18])
    ok = (inliers >= cfg.reentry_min_inliers and coverage >= cfg.reentry_min_coverage
          and chamfer <= cfg.reentry_max_chamfer_m)
    return results[:16].astype(np.float64).reshape(4, 4), ok, {
        "inliers": inliers, "coverage": coverage, "chamfer": chamfer,
    }


def register_reentry(canon_pts, canon_n, cur_pts, cur_n, cfg: AssociationConfig, *, device=None):
    """FPFH+RANSAC coarse alignment followed by point-to-plane ICP.
    Returns (T, ok, stats). T maps the stored canonical-in-world points onto the current observation."""
    v = cfg.reentry_voxel_m
    s, sn = voxel_down(canon_pts, canon_n, v)
    d, dn = voxel_down(cur_pts, cur_n, v)
    if len(s) < max(3, cfg.reentry_min_inliers) or len(d) < max(1, cfg.reentry_min_inliers):
        return np.eye(4), False, {}
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        return _register_reentry_cuda(s, sn, d, dn, cfg, dev)
    T = ransac_fpfh(s, sn, d, dn, v)
    T = icp_point_to_plane(s, d, dn, T, max_dist=3 * v)
    sa = s @ T[:3, :3].T + T[:3, 3]
    d_sd, _ = cKDTree(d).query(sa)
    d_ds, _ = cKDTree(sa).query(d)
    inliers = int((d_sd < 3 * v).sum())
    coverage = float((d_ds < 3 * v).mean())
    chamfer = float(0.5 * (d_sd.mean() + d_ds.mean()))
    ok = inliers >= cfg.reentry_min_inliers and coverage >= cfg.reentry_min_coverage and chamfer <= cfg.reentry_max_chamfer_m
    return T, ok, {"inliers": inliers, "coverage": coverage, "chamfer": chamfer}
