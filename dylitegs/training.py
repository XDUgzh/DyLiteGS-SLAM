"""Training utilities (Sec. 3.4): counterfactual teacher rollouts and network training loops.

Datasets are stored as .npz shards produced by ``scripts/build_dytile_syn.py``:
  tiles  : feats (N,T,15), dt (N,T), losses (N,T,3), labels (N,T), mask (N,T)
  objects: feats (N,T,8), labels (N,T), mask (N,T)
Windows never cross object IDs or Retired re-entry.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import ControllerConfig, DyLiteGSConfig, TrainConfig
from .controller import DT_INDEX, FeatureNormalizer, controller_loss, teacher_action
from .evidence import symmetric_kl
from .gaussians import ObjectGaussians
from .state import Action
from .tile_opt import TileOptimizer, TileTarget


# ------------------------------------------------------------- counterfactual teacher
def counterfactual_branches(
    opt: TileOptimizer,
    g: ObjectGaussians,
    idx: torch.Tensor,
    T_oc: torch.Tensor,
    K: torch.Tensor,
    tgt: TileTarget,
    ctx=None,
    insert_pts=None,
    seed: int = 0,
    future_tgt: TileTarget | None = None,
    future_T_oc: torch.Tensor | None = None,
    future_weight: float = 0.0,
):
    """Run Reuse/Geometry/Full independently from the same saved pre-action state.

    Every branch restores pose, Gaussians, random and initial Adam state; topology
    changes are isolated. Losses are evaluated on the same fixed valid pixel set
    (plus an optional held-out future frame when ``future_tgt`` is supplied).
    Returns (losses[3], branch_maps[3]).
    """
    losses, maps = np.zeros(3, dtype=np.float64), []
    n_orig = len(g)
    idx_set = set(idx.detach().cpu().numpy().tolist())
    for a in (Action.REUSE, Action.GEOMETRY, Action.FULL):
        torch.manual_seed(seed)
        gb = g.clone()
        res = opt.execute(a, gb, idx.clone(), T_oc, K, tgt, ctx, insert_pts, defer_topology=True)
        # Apply deferred topology isolated to this tile so evaluation uses exact local tile + 1-ring context
        del_idx = res["delete_indices"]
        if del_idx is not None and del_idx.numel() > 0:
            del_set = set(del_idx.detach().cpu().numpy().tolist())
            surv = sorted(idx_set - del_set)
        else:
            surv = sorted(idx_set)
        eval_idx = torch.as_tensor(surv, dtype=torch.long, device=gb.means.device)
        new_g = res["new_gaussians"]
        if new_g is not None and len(new_g) > 0:
            start_new = len(gb)
            gb.append(new_g)
            new_idx = torch.arange(start_new, len(gb), dtype=torch.long, device=gb.means.device)
            eval_idx = torch.cat([eval_idx, new_idx], dim=0)
        l_cur = opt.evaluate(gb, eval_idx, T_oc, K, tgt, ctx=ctx) if eval_idx.numel() > 0 else 1e3
        if future_tgt is not None and future_T_oc is not None and future_weight > 0.0:
            l_fut = opt.evaluate(gb, eval_idx, future_T_oc, K, future_tgt, ctx=ctx) if eval_idx.numel() > 0 else 1e3
            losses[a] = (1.0 - future_weight) * l_cur + future_weight * l_fut
        else:
            losses[a] = l_cur
        if del_idx is not None and del_idx.numel() > 0:
            keep = torch.ones(len(gb), dtype=torch.bool, device=gb.means.device)
            keep[del_idx] = False
            gb.remove(keep)
        maps.append(gb)
    return losses, maps


def rollout_teacher(opt: TileOptimizer, g, idx, T_oc, K, tgt, cfg: ControllerConfig, **kw):
    """Commit only the selected teacher action to the rollout."""
    losses, maps = counterfactual_branches(opt, g, idx, T_oc, K, tgt, **kw)
    y = teacher_action(losses, cfg)
    return y, losses, maps[y]


# --------------------------------------------------------------------------- schedule
def warmup_cosine(opt, epoch: int, warmup: int, total: int, lr: float, lr_min: float):
    if epoch < warmup:
        v = lr * (epoch + 1) / max(warmup, 1)
    else:
        p = (epoch - warmup) / max(total - warmup, 1)
        v = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))
    for g in opt.param_groups:
        g["lr"] = v
    return v


def _load(path: str | Path) -> dict:
    d = np.load(path)
    return {k: torch.as_tensor(d[k]) for k in d.files}


def _batches(data: dict, bs: int, shuffle: bool, rng):
    n = len(next(iter(data.values())))
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        j = torch.as_tensor(order[i:i + bs], dtype=torch.long)
        yield {k: v[j] for k, v in data.items()}


# ------------------------------------------------------------------- controller
def train_controller(model, train_path, val_path, cfg: DyLiteGSConfig, out: str | Path, device="cpu"):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    tc: TrainConfig = cfg.train
    torch.manual_seed(cfg.seed)
    tr, va = _load(train_path), _load(val_path)
    m = tr["mask"].bool()
    norm = FeatureNormalizer.fit(tr["feats"][m].numpy())        # training-only statistics
    n_tr = len(tr["feats"])
    eff_bs = min(tc.batch_size, max(32, n_tr // 16)) if n_tr > 32 else max(1, n_tr)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    best, bad, hist = float("inf"), 0, []

    def run(data, train: bool):
        model.train(train)
        tot, cnt = 0.0, 0
        for b in _batches(data, eff_bs, train, rng):
            x = norm(b["feats"].float().to(device))
            dt = b["feats"][..., DT_INDEX].float().to(device)     # unnormalized seconds
            with torch.set_grad_enabled(train):
                logits, _ = model(x, dt)
                loss = controller_loss(
                    logits, b["labels"].long().to(device), b["losses"].float().to(device),
                    cfg.controller, b["mask"].to(device),
                )
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                    opt.step()
            tot += float(loss.detach()) * len(x)
            cnt += len(x)
        return tot / max(cnt, 1)

    for ep in range(tc.ctrl_epochs):
        warmup_cosine(opt, ep, tc.ctrl_warmup, tc.ctrl_epochs, tc.lr, tc.lr_min)
        lt, lv = run(tr, True), run(va, False)
        hist.append((ep, lt, lv))
        if lv < best:
            best, bad = lv, 0
            save(out, model, {"feature_stats": norm.state_dict(), "kind": cfg.controller.kind, "val_loss": lv})
        else:
            bad += 1
            if bad >= tc.ctrl_patience:
                break
    return hist


# ---------------------------------------------------------------- object network
def train_evidence(model, train_path, val_path, cfg: DyLiteGSConfig, out, device="cpu"):
    """Tracklets are processed in order; masked steps are excluded cleanly; SKL couples valid steps."""
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    tc = cfg.train
    torch.manual_seed(cfg.seed)
    tr, va = _load(train_path), _load(val_path)
    tr_mask = tr["mask"].bool()
    norm = FeatureNormalizer.fit(tr["feats"][tr_mask].numpy())
    lab = tr["labels"][tr_mask].long()
    freq = torch.bincount(lab, minlength=3).float().clamp_min(1)
    w = (freq.sum() / (3.0 * freq)).sqrt().clamp(0.6, 1.8).to(device)
    n_tr = len(tr["feats"])
    eff_bs = min(tc.batch_size, max(16, n_tr // 16)) if n_tr > 16 else max(1, n_tr)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr * 2.0, weight_decay=tc.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    best, bad, hist = float("inf"), 0, []

    def run(data, train: bool):
        model.train(train)
        tot_loss, tot_valid = 0.0, 0
        for b in _batches(data, eff_bs, train, rng):
            x = norm(b["feats"].float()).to(device)
            y = b["labels"].long().clamp(0, 2).to(device)
            m = b["mask"].bool().to(device)
            with torch.set_grad_enabled(train):
                step_sum = torch.zeros((), dtype=torch.float32, device=device)
                n_valid = int(m.sum())
                if n_valid == 0:
                    continue
                prev, has_prev = None, torch.zeros(x.shape[0], dtype=torch.bool, device=device)
                for t in range(x.shape[1]):
                    mt = m[:, t]
                    lg = model.logits(x[:, t])
                    p = F.softmax(lg, dim=-1)
                    ce = F.cross_entropy(lg, y[:, t], weight=w, reduction="none")
                    elem = ce
                    if prev is not None:
                        skl_mask = (mt & has_prev).float()
                        elem = elem + cfg.evidence.skl_weight * symmetric_kl(p, prev) * skl_mask
                    step_sum = step_sum + (elem * mt.float()).sum()
                    prev = p if prev is None else torch.where(mt[:, None], p, prev)
                    has_prev = has_prev | mt
                loss = step_sum / max(n_valid, 1)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                    opt.step()
            tot_loss += float(step_sum.detach())
            tot_valid += n_valid
        return tot_loss / max(tot_valid, 1)

    for ep in range(tc.obj_epochs):
        warmup_cosine(opt, ep, tc.obj_warmup, tc.obj_epochs, tc.lr, tc.lr_min)
        lt, lv = run(tr, True), run(va, False)
        hist.append((ep, lt, lv))
        if lv < best:
            best, bad = lv, 0
            save(out, model, {"class_weights": w.cpu().tolist(), "feature_stats": norm.state_dict(), "val_loss": lv})
        else:
            bad += 1
            if bad >= tc.obj_patience:
                break
    return hist


def save(path, model, extra: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **extra}, path)
