"""Learned networks and baseline architectures (Sec. 3.2 & Sec. 3.4).

* ObjectEvidenceNet: LayerNorm(8) -> 8-32-32-3, ReLU x2, softmax   (1459 params)
* CfCController    : closed-form continuous-time cell (H=55) + 55-32-3 head (17511 params)
* GRUController    : matched 64-state GRU baseline                   (17539 params)
* GRUDController   : time-decay GRU baseline with explicit exp(-rate * dt) gate
* MLPController    : memoryless MLP baseline
"""
from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ObjectEvidenceNet(nn.Module):
    """Predicts (Static, Uncertain, Dynamic) evidence probabilities from 8 scalars:
    semantic conf, flow/depth/RGB residuals, warp-mask inconsistency, invisible
    fraction, 3D motion support, historical dynamic-hit ratio."""

    IN_DIM = 8

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(self.IN_DIM, elementwise_affine=True)
        self.fc1 = nn.Linear(8, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 3)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.logits(x), dim=-1)


class CfCCell(nn.Module):
    """h_t = (1-alpha) * f + alpha * g,  alpha = sigmoid(a * dt + b)   (Eqs. 14-15).

    f, g are tanh projections of [x_t, h_{t-1}]; a, b are separate affine projections.
    dt is the *unnormalized* observation interval in seconds.
    """

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        d = in_dim + hidden
        self.hidden = hidden
        self.f = nn.Linear(d, hidden)
        self.g = nn.Linear(d, hidden)
        self.a = nn.Linear(d, hidden)
        self.b = nn.Linear(d, hidden)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, h], -1)
        alpha = torch.sigmoid(self.a(z) * dt.unsqueeze(-1) + self.b(z))
        return (1 - alpha) * torch.tanh(self.f(z)) + alpha * torch.tanh(self.g(z))


class _Head(nn.Module):
    def __init__(self, d: int, hid: int = 32):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, hid), nn.Linear(hid, 3)

    def forward(self, h):
        return self.l2(F.relu(self.l1(h)))


class CfCController(nn.Module):
    recurrent = True

    def __init__(self, in_dim: int = 15, hidden: int = 55, head_hidden: int = 32):
        super().__init__()
        self.hidden = hidden
        self.cell = CfCCell(in_dim, hidden)
        self.head = _Head(hidden, head_hidden)

    def init_hidden(self, n: int, device=None) -> torch.Tensor:
        return torch.zeros(n, self.hidden, device=device)

    def step(self, x, h, dt):
        h = self.cell(x, h, dt)
        return self.head(h), h

    def forward(self, xs: torch.Tensor, dts: torch.Tensor, h0: torch.Tensor | None = None):
        """xs (B,T,15), dts (B,T) -> logits (B,T,3), h_T."""
        h = self.init_hidden(xs.shape[0], xs.device) if h0 is None else h0
        out = []
        for t in range(xs.shape[1]):
            lg, h = self.step(xs[:, t], h, dts[:, t])
            out.append(lg)
        return torch.stack(out, 1), h


class GRUController(nn.Module):
    """Matched 64-state GRU baseline (17539 params).

    GRUCell(15, 64) has 15552 params; the head reads the first 58 hidden units
    (58-32-3, 1987 params) so that the total matches the paper's count (17539).
    The interval dt only enters through the input features.
    """
    recurrent = True

    def __init__(self, in_dim: int = 15, hidden: int = 64, head_hidden: int = 32):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.GRUCell(in_dim, hidden)
        self.head_dim = 58
        self.head = _Head(self.head_dim, head_hidden)

    def init_hidden(self, n: int, device=None):
        return torch.zeros(n, self.hidden, device=device)

    def step(self, x, h, dt):
        h = self.cell(x, h)
        return self.head(h[:, : self.head_dim]), h

    def forward(self, xs, dts, h0=None):
        h = self.init_hidden(xs.shape[0], xs.device) if h0 is None else h0
        out = []
        for t in range(xs.shape[1]):
            lg, h = self.step(xs[:, t], h, dts[:, t])
            out.append(lg)
        return torch.stack(out, 1), h


class GRUDController(nn.Module):
    """Time-decay GRU baseline (GRU-D style): hidden state decays exponentially with elapsed dt."""
    recurrent = True

    def __init__(self, in_dim: int = 15, hidden: int = 63, head_hidden: int = 32):
        super().__init__()
        self.hidden = hidden
        self.decay = nn.Linear(1, hidden)
        self.cell = nn.GRUCell(in_dim, hidden)
        self.head = _Head(hidden, head_hidden)

    def init_hidden(self, n: int, device=None):
        return torch.zeros(n, self.hidden, device=device)

    def step(self, x, h, dt):
        gamma = torch.exp(-F.relu(self.decay(dt.unsqueeze(-1))))
        h = self.cell(x, h * gamma)
        return self.head(h), h

    def forward(self, xs, dts, h0=None):
        h = self.init_hidden(xs.shape[0], xs.device) if h0 is None else h0
        out = []
        for t in range(xs.shape[1]):
            lg, h = self.step(xs[:, t], h, dts[:, t])
            out.append(lg)
        return torch.stack(out, 1), h


class MLPController(nn.Module):
    recurrent = False

    def __init__(self, in_dim: int = 15, hidden: int = 128, head_hidden: int = 32):
        super().__init__()
        self.hidden = 1
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 55), nn.ReLU())
        self.head = _Head(55, head_hidden)

    def init_hidden(self, n, device=None):
        return torch.zeros(n, 1, device=device)

    def step(self, x, h, dt):
        return self.head(self.body(x)), h

    def forward(self, xs, dts, h0=None):
        return self.head(self.body(xs)), None


class RuleSelectorStub(nn.Module):
    """Placeholder module when using deterministic non-learned policies."""
    recurrent = False

    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.hidden = 1


def build_controller(kind: str, in_dim: int = 15, hidden: int = 55, gru_hidden: int = 64, head_hidden: int = 32):
    kind = kind.lower()
    if kind == "cfc":
        return CfCController(in_dim, hidden, head_hidden)
    if kind == "gru":
        return GRUController(in_dim, gru_hidden, head_hidden)
    if kind in ("grud", "gru_d"):
        return GRUDController(in_dim, 63, head_hidden)
    if kind == "mlp":
        return MLPController(in_dim, head_hidden=head_hidden)
    if kind in ("forced_full", "residual_ranking", "hysteresis_rule", "random"):
        return RuleSelectorStub(kind)
    raise ValueError(f"unknown controller {kind}")


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def load_checkpoint(model: nn.Module, path: str | None, name: str) -> dict:
    """Load weights (+ optional feature statistics). Returns extra checkpoint entries."""
    if isinstance(model, RuleSelectorStub):
        return {}
    if not path:
        warnings.warn(
            f"[DyLiteGS] No checkpoint for {name}: using UNTRAINED weights. "
            f"Train with scripts/train_*.py or put the paper checkpoint in checkpoints/."
        )
        return {}
    p = Path(path)
    if not p.is_absolute() and not p.is_file():
        repo_candidate = Path(__file__).resolve().parents[1] / p
        if repo_candidate.is_file():
            p = repo_candidate
    if not p.is_file():
        warnings.warn(
            f"[DyLiteGS] Checkpoint not found at {p} for {name}: falling back to UNTRAINED weights."
        )
        return {}
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    return {k: v for k, v in ck.items() if k != "state_dict"} if isinstance(ck, dict) else {}
