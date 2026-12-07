"""Tile features, counterfactual teacher, controller loss, cost-feedback decoding,
and non-neural baseline selectors (Secs. 3.4-3.5, Eqs. 12-20)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import BudgetConfig, ControllerConfig
from .models import RuleSelectorStub
from .state import Action, BudgetState, TileState

FEATURE_NAMES = (
    "rgb_res", "depth_res", "flow_res", "du", "dv", "visibility", "occlusion", "age", "stale",
    "prev_reuse", "prev_geometry", "prev_full", "rot_mag", "trans_mag", "dt",
)
DT_INDEX = FEATURE_NAMES.index("dt")


def tile_features(rgb_res: float, depth_res: float, flow_res: float, duv: np.ndarray,
                  visibility: float, occlusion: float, tile: TileState, rot_mag: float,
                  trans_mag: float, dt: float) -> np.ndarray:
    """The 15 pre-action tile features. ``dt`` is the actual interval in seconds."""
    onehot = np.eye(3)[int(tile.prev_action)]
    return np.array([rgb_res, depth_res, flow_res, duv[0], duv[1], visibility, occlusion,
                     tile.age, tile.stale, *onehot, rot_mag, trans_mag, dt], dtype=np.float32)


class FeatureNormalizer:
    """Training-set statistics. The temporal gate receives the unnormalized dt separately."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean = np.zeros(len(FEATURE_NAMES), np.float32) if mean is None else np.asarray(mean, np.float32)
        self.std = np.ones(len(FEATURE_NAMES), np.float32) if std is None else np.asarray(std, np.float32)

    @classmethod
    def fit(cls, X: np.ndarray):
        return cls(X.mean(0), X.std(0) + 1e-6)

    def __call__(self, x):
        if torch.is_tensor(x):
            return (x - torch.as_tensor(self.mean, device=x.device)) / torch.as_tensor(self.std, device=x.device)
        return (x - self.mean) / self.std

    def state_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


# --------------------------------------------------------------------------- teacher
def teacher_action(losses: np.ndarray, cfg: ControllerConfig) -> int:
    """Eq. 13: cheapest action within eps_i = max(1e-3, 0.02 L^F) of Full.
    ``losses`` = [L^R, L^G, L^F]. Ties favor Reuse, then Geometry, then Full."""
    lf = float(losses[Action.FULL])
    eps = max(cfg.teacher_abs_tol, cfg.teacher_rel_tol * lf)
    ok = [a for a in (Action.REUSE, Action.GEOMETRY, Action.FULL) if losses[a] <= lf + eps]
    return int(min(ok, key=lambda a: (cfg.costs[a], int(a))))


def controller_loss(logits: torch.Tensor, labels: torch.Tensor, branch_losses: torch.Tensor,
                    cfg: ControllerConfig, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Eq. 16: weighted CE + lambda_q * sum_a p_a * L^a / (L^F + 1e-6)."""
    w = torch.as_tensor(cfg.class_weights, device=logits.device, dtype=logits.dtype)
    lg = logits.reshape(-1, 3)
    y = labels.reshape(-1)
    L = branch_losses.reshape(-1, 3)
    ce = F.cross_entropy(lg, y, weight=None, reduction="none") * w[y]
    p = F.softmax(lg, -1)
    q = (p * L / (L[:, Action.FULL:Action.FULL + 1] + 1e-6)).sum(-1)
    loss = ce + cfg.lambda_q * q
    if mask is not None:
        m = mask.reshape(-1).float()
        return (loss * m).sum() / m.sum().clamp_min(1)
    return loss.mean()


# --------------------------------------------------------------------- cost feedback
class CostFeedbackDecoder:
    """a_i = argmax_a log(p_a + 1e-8) - lambda_{t-1} n_i c_a (Eqs. 17-20)."""

    def __init__(self, ctrl: ControllerConfig, cfg: BudgetConfig):
        self.costs = np.asarray(ctrl.costs, np.float64)
        self.cfg = cfg
        self.state = BudgetState(lam=0.0, c_bar=cfg.target)

    def decode(self, probs: np.ndarray, n: np.ndarray) -> np.ndarray:
        """probs (M,3), n (M,) pre-action Gaussian counts. Uses lambda_{t-1}."""
        if len(n) == 0:
            return np.zeros(0, dtype=int)
        n_rel = n / max(float(np.mean(n)), 1.0)
        score = np.log(probs + 1e-8) - self.state.lam * n_rel[:, None] * self.costs[None]
        return score.argmax(1)

    def update(self, actions: np.ndarray, n: np.ndarray) -> float | None:
        """Update the feedback state after committing actions. Empty sets keep the state."""
        if len(actions) == 0 or n.sum() <= 0:
            return None
        C = float((n / n.sum() * self.costs[actions]).sum())
        s, c = self.state, self.cfg
        s.c_bar = c.ema * s.c_bar + (1 - c.ema) * C
        s.lam = min(c.lambda_max, max(0.0, s.lam + c.step * (s.c_bar - c.target)))
        return C


def tcsr_metric(realized_costs_weighted: float, total_gaussians_weighted: float, c_full: float = 1.0) -> float:
    """Temporal Computation Saving Rate (TCSR) in [0, 1]:
    TCSR = 1 - sum_t sum_{i in V_t} n_i^t c_{a_i^t} / sum_t sum_{i in V_t} n_i^t c_F.
    """
    denom = total_gaussians_weighted * c_full
    if denom <= 0:
        return 0.0
    return float(1.0 - realized_costs_weighted / denom)


# --------------------------------------------------------------------------- policy
class TilePolicy:
    """Runs the (frozen) controller or deterministic rule baseline on eligible tiles."""

    def __init__(self, net: torch.nn.Module, norm: FeatureNormalizer, decoder: CostFeedbackDecoder,
                 device: str = "cpu", seed: int = 0):
        self.net = net if isinstance(net, RuleSelectorStub) else net.eval().to(device)
        self.norm = norm
        self.decoder = decoder
        self.device = device
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, feats: np.ndarray, tiles: list[TileState], n: np.ndarray):
        if len(tiles) == 0:
            return np.zeros(0, int), np.zeros((0, 3))
        if isinstance(self.net, RuleSelectorStub):
            return self._act_rule(self.net.mode, feats, tiles, n)

        x = torch.as_tensor(np.clip(self.norm(feats), -6.0, 6.0), dtype=torch.float32, device=self.device)
        dt = torch.as_tensor(feats[:, DT_INDEX], dtype=torch.float32, device=self.device)
        H = self.net.hidden
        h = torch.stack([
            torch.as_tensor(t.hidden, dtype=torch.float32) if t.hidden is not None else torch.zeros(H)
            for t in tiles
        ]).to(self.device)
        logits, h = self.net.step(x, h, dt)
        probs = F.softmax(logits, -1).cpu().numpy()
        acts = self.decoder.decode(probs, n)
        hn = h.cpu().numpy()
        for t, hi in zip(tiles, hn):
            t.hidden = hi
        return acts, probs

    def _act_rule(self, mode: str, feats: np.ndarray, tiles: list[TileState], n: np.ndarray):
        M = len(tiles)
        probs = np.zeros((M, 3), dtype=np.float32)
        if mode == "forced_full":
            probs[:, Action.FULL] = 1.0
            return np.full(M, int(Action.FULL), dtype=int), probs
        if mode == "random":
            # Match target budget B using mixture (1 - 1.3*B) Reuse, 0.5*B Geometry, 0.8*B Full
            b = np.clip(self.decoder.cfg.target, 0.02, 0.95)
            p_f = min(0.6 * b, 0.6)
            p_g = min((b - p_f) / 0.56, 1.0 - p_f)
            p_r = max(0.0, 1.0 - p_g - p_f)
            p = np.array([p_r, p_g, p_f], dtype=np.float64)
            p /= p.sum()
            acts = self.rng.choice(3, size=M, p=p)
            probs[:] = p
            return acts, probs
        if mode == "residual_ranking":
            # Composite normalized residual score -> allocate Full then Geometry up to budget B
            score = feats[:, 0] / 0.15 + feats[:, 1] / 0.05 + 0.1 * feats[:, 2]
            order = np.argsort(-score)
            acts = np.full(M, int(Action.REUSE), dtype=int)
            tot_n = max(float(n.sum()), 1.0)
            budget = self.decoder.cfg.target * tot_n
            used = 0.0
            for idx in order:
                if score[idx] > 1.2 and used + n[idx] * 1.0 <= budget:
                    acts[idx] = int(Action.FULL)
                    used += n[idx] * 1.0
                elif score[idx] > 0.4 and used + n[idx] * 0.56 <= budget:
                    acts[idx] = int(Action.GEOMETRY)
                    used += n[idx] * 0.56
            probs[np.arange(M), acts] = 1.0
            return acts, probs
        # hysteresis_rule (A6a)
        acts = np.full(M, int(Action.REUSE), dtype=int)
        for i, t in enumerate(tiles):
            rgb_r, dep_r, stale = feats[i, 0], feats[i, 1], feats[i, 8]
            hi_rgb = 0.10 if t.prev_action == Action.REUSE else 0.07
            hi_dep = 0.04 if t.prev_action == Action.REUSE else 0.025
            if rgb_r > hi_rgb or dep_r > hi_dep or stale >= 12:
                acts[i] = int(Action.FULL)
            elif dep_r > 0.015 or rgb_r > 0.04 or stale >= 6:
                acts[i] = int(Action.GEOMETRY)
        probs[np.arange(M), acts] = 1.0
        return acts, probs
