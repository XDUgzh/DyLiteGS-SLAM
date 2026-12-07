"""Object evidence recognition (Sec. 3.2): features, causal hit history, pseudo labels, loss."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import EvidenceConfig
from .models import ObjectEvidenceNet
from .state import ObjectRecord, Observation

S, U, D = 0, 1, 2
_MIN_EVIDENCE_STD = np.array([0.25, 0.50, 0.05, 0.05, 0.05, 0.05, 0.10, 0.25], dtype=np.float32)


def history_feature(rec: ObjectRecord) -> float:
    """Eq. causal-object-history: mean of discrete hits over <=5 previous valid observations."""
    return float(np.mean(rec.hist_hits)) if len(rec.hist_hits) else 0.0


def evidence_vector(obs: Observation, hist: float) -> np.ndarray:
    return np.array([
        obs.semantic_conf, obs.flow_res, obs.depth_res, obs.rgb_res,
        obs.warp_inconsistency, obs.invisible_frac, obs.motion_support_3d, hist,
    ], dtype=np.float32)


def dynamic_hit(p_d: float, geo_support: float, cfg: EvidenceConfig) -> int:
    """Eq. dynamic-hit."""
    return int(p_d >= cfg.hit_pd and geo_support >= cfg.hit_geo_support)


class EvidenceRecognizer:
    """Predict-then-write: history is read before prediction and updated afterwards.
    Invalid observations never accumulate evidence."""

    def __init__(self, net: ObjectEvidenceNet, cfg: EvidenceConfig, device: str = "cpu",
                 normalizer=None):
        self.net, self.cfg, self.device = net.eval().to(device), cfg, device
        self.mean = self.safe_std = self.degenerate = None
        if normalizer is not None:
            self.mean = np.asarray(normalizer.mean, dtype=np.float32)
            std = np.asarray(normalizer.std, dtype=np.float32)
            self.degenerate = std < 1e-3
            self.safe_std = np.maximum(std, _MIN_EVIDENCE_STD)

    @torch.no_grad()
    def predict(self, rec: ObjectRecord, obs: Observation) -> np.ndarray:
        vec = evidence_vector(obs, history_feature(rec))
        if self.mean is not None:
            vec = np.where(self.degenerate, self.mean, vec)
            vec = np.clip((vec - self.mean) / self.safe_std, -6.0, 6.0)
        x = torch.from_numpy(np.asarray(vec, dtype=np.float32))[None].to(self.device)
        return self.net(x)[0].cpu().numpy()

    def write(self, rec: ObjectRecord, obs: Observation, probs: np.ndarray) -> int:
        if not obs.valid:
            return 0
        hit = dynamic_hit(float(probs[D]), obs.motion_support_3d, self.cfg)
        rec.hist_hits.append(hit)          # stored without gradients, never recomputed
        rec.probs_prev = probs
        return hit

    def __call__(self, rec: ObjectRecord, obs: Observation):
        if not obs.valid:
            return None, 0
        p = self.predict(rec, obs)
        return p, self.write(rec, obs, p)


def pseudo_label(supports: list[float], residuals: list[float], warp_iou: float, cfg: EvidenceConfig) -> int:
    """Dynamic: >=20% support and median 3D residual >=5cm over 3 observations.
    Static: median residual <=1.5cm and warp IoU >=0.75. Otherwise Uncertain."""
    if len(supports) >= cfg.label_dyn_obs:
        s, r = supports[-cfg.label_dyn_obs:], residuals[-cfg.label_dyn_obs:]
        if min(s) >= cfg.label_dyn_support and np.median(r) >= cfg.label_dyn_residual_m:
            return D
    if residuals and np.median(residuals[-cfg.label_dyn_obs:]) <= cfg.label_static_residual_m and warp_iou >= cfg.label_static_warp_iou:
        return S
    return U


def symmetric_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p, q = p.clamp_min(eps), q.clamp_min(eps)
    return (p * (p.log() - q.log())).sum(-1) + (q * (q.log() - p.log())).sum(-1)


def object_loss(logits: torch.Tensor, labels: torch.Tensor, class_w: torch.Tensor,
                prev_probs: torch.Tensor | None, prev_valid: torch.Tensor | None, skl_w: float = 0.1):
    """Eq. object-loss: weighted CE + 0.1 * SKL(p_t, p_{t-1}) over successive valid observations."""
    p = F.softmax(logits, -1)
    ce = F.cross_entropy(logits, labels, weight=class_w, reduction="none")
    loss = ce
    if prev_probs is not None:
        loss = loss + skl_w * symmetric_kl(p, prev_probs) * prev_valid.float()
    return loss.mean(), p
