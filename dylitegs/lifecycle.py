"""Object lifecycle state machine (Sec. 3.2).

Candidate -> Dynamic (3 hits among 5 valid obs)
Candidate -> Retired-Staticized (12/15 static hits, no dynamic hit in last 5, 3 static KFs)
Candidate -> Retired-Rejected (10 consecutive unmatched/invalid frames)
Dynamic   -> Frozen (5 invisible frames or 5 valid obs with p_D < 0.35)
Frozen    -> Dynamic (cost < 0.45 and 2 obs with p_D >= 0.55)
Frozen    -> Retired-Merged into static map (30 consecutive static hits, no dyn hit, 3 static KFs)
Frozen    -> Retired-Lost (90 frames without recovery)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import LifecycleConfig
from .evidence import D, S
from .state import Lifecycle, ObjectRecord, Observation


@dataclass
class Transition:
    oid: int
    src: Lifecycle
    dst: Lifecycle
    frame: int
    reason: str = ""


@dataclass
class LifecycleManager:
    cfg: LifecycleConfig
    events: list = field(default_factory=list)

    def _go(self, rec: ObjectRecord, dst: Lifecycle, frame: int, reason: str) -> Transition:
        t = Transition(rec.oid, rec.state, dst, frame, reason)
        rec.state = dst
        self.events.append(t)
        return t

    # ------------------------------------------------------------------ observed
    def on_observation(self, rec: ObjectRecord, obs: Observation, probs, hit: int, cost: float,
                       frame: int, is_static_kf: bool, *, defer_candidate_admission: bool = False) -> Transition | None:
        c = self.cfg
        if probs is None or not obs.valid:
            return self.on_unmatched(rec, frame)
        rec.unmatched = 0
        rec.invisible = 0
        rec.last_seen = frame
        p_s, p_d = float(probs[S]), float(probs[D])
        static_hit = p_s >= c.static_hit_ps and not hit

        if rec.state == Lifecycle.CANDIDATE:
            rec.buffer.append(obs)
            rec.buffer_hits.append((hit, static_hit))
            if is_static_kf and static_hit:
                rec.static_keyframes += 1
            last5 = list(rec.buffer_hits)[-c.admit_window:]
            if not defer_candidate_admission and sum(h for h, _ in last5) >= c.admit_hits:
                return self._go(rec, Lifecycle.DYNAMIC, frame, "admitted")
            if (c.level >= 5 and len(rec.buffer_hits) >= c.candidate_buffer
                    and sum(s for _, s in rec.buffer_hits) >= c.cand_static_hits
                    and not any(h for h, _ in last5)
                    and rec.static_keyframes >= c.min_static_keyframes):
                return self._go(rec, Lifecycle.RETIRED_STATICIZED, frame, "candidate static confirmation")
            return None

        if rec.state == Lifecycle.DYNAMIC:
            rec.low_pd_obs = rec.low_pd_obs + 1 if p_d < c.freeze_pd else 0
            if c.level >= 3 and rec.low_pd_obs >= c.freeze_low_pd_obs:
                rec.frozen_since = frame
                rec.static_streak = 0
                rec.static_keyframes = 0
                return self._go(rec, Lifecycle.FROZEN, frame, "low dynamic evidence")
            return None

        if rec.state == Lifecycle.FROZEN:
            if cost < c.recover_cost and p_d >= c.recover_pd:
                rec.recover_obs += 1
            else:
                rec.recover_obs = 0
            if rec.recover_obs >= c.recover_obs:
                rec.recover_obs = rec.low_pd_obs = 0
                return self._go(rec, Lifecycle.DYNAMIC, frame, "recovered")
            if hit:
                rec.static_streak = 0
            elif static_hit:
                rec.static_streak += 1
                if is_static_kf:
                    rec.static_keyframes += 1
            if c.level >= 5 and rec.static_streak >= c.frozen_merge_hits and rec.static_keyframes >= c.min_static_keyframes:
                return self._go(rec, Lifecycle.RETIRED_MERGED, frame, "merged into static map")
            return self._check_lost(rec, frame)
        return None

    # ---------------------------------------------------------------- unobserved
    def on_unmatched(self, rec: ObjectRecord, frame: int) -> Transition | None:
        c = self.cfg
        rec.unmatched += 1
        rec.invisible += 1
        if rec.state == Lifecycle.CANDIDATE and rec.unmatched >= c.cand_reject_frames:
            return self._go(rec, Lifecycle.RETIRED_REJECTED, frame, "candidate unmatched")
        if rec.state == Lifecycle.DYNAMIC and c.level < 3:
            return self._go(rec, Lifecycle.RETIRED_LOST, frame, "unmatched without Frozen holding")
        if rec.state == Lifecycle.DYNAMIC and rec.invisible >= c.freeze_invisible:
            rec.frozen_since = frame
            rec.static_streak = rec.static_keyframes = 0
            return self._go(rec, Lifecycle.FROZEN, frame, "invisible")
        if rec.state == Lifecycle.FROZEN:
            return self._check_lost(rec, frame)
        return None

    def _check_lost(self, rec: ObjectRecord, frame: int) -> Transition | None:
        if rec.frozen_since >= 0 and frame - rec.frozen_since >= self.cfg.lost_frames:
            return self._go(rec, Lifecycle.RETIRED_LOST, frame, "lost")
        return None

    def reenter(self, rec: ObjectRecord, frame: int) -> Transition:
        rec.reset_dynamics()
        rec.unmatched = rec.invisible = rec.low_pd_obs = rec.recover_obs = 0
        rec.frozen_since = -1
        return self._go(rec, Lifecycle.DYNAMIC, frame, "retired re-entry")


def isolation_vote(static_mask_render: np.ndarray, static_depth_render: np.ndarray,
                   obs: Observation, depth: np.ndarray, cfg: LifecycleConfig) -> bool:
    """Whether a Candidate overlaps already-fused static surfaces in this frame:
    mask IoU >= 0.50 and depth agreement within 5 cm on >= 80% of valid intersection pixels."""
    from .geometry import mask_iou
    if mask_iou(static_mask_render, obs.mask) < cfg.iso_mask_iou:
        return False
    inter = static_mask_render & obs.mask & (depth > 0) & (static_depth_render > 0)
    if inter.sum() == 0:
        return False
    agree = np.abs(static_depth_render[inter] - depth[inter]) <= cfg.iso_depth_m
    return float(agree.mean()) >= cfg.iso_depth_ratio
