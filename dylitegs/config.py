"""All hyperparameters of DyLiteGS-SLAM, with defaults taken from the paper (Sec. 3)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PerceptionConfig:
    gdino_box_threshold: float = 0.35
    gdino_text_threshold: float = 0.25
    prompts: tuple = ("person", "chair", "bag", "box", "monitor", "bottle", "movable object", "balloon", "ball")
    sam_min_confidence: float = 0.70
    sam_min_area_px: int = 400
    sam_min_valid_depth_ratio: float = 0.30
    detection_interval: int = 5
    refresh_unmatched_frames: int = 2
    refresh_motion_area_ratio: float = 0.05
    raft_iters: int = 12
    fb_consistency_px: float = 1.5
    depth_agreement_m: float = 0.05
    motion_flow_residual_px: float = 2.0
    motion_3d_residual_m: float = 0.025
    motion_min_area_px: int = 400
    motion_min_support: float = 0.15
    motion_depth_jump_m: float = 0.10
    motion_semantic_overlap: float = 0.50
    dino_dim: int = 384


@dataclass
class EvidenceConfig:
    history_len: int = 5
    hit_pd: float = 0.65
    hit_geo_support: float = 0.20
    skl_weight: float = 0.1
    # pseudo labels
    label_dyn_support: float = 0.20
    label_dyn_residual_m: float = 0.05
    label_dyn_obs: int = 3
    label_static_residual_m: float = 0.015
    label_static_warp_iou: float = 0.75


@dataclass
class LifecycleConfig:
    candidate_buffer: int = 15
    admit_hits: int = 3
    admit_window: int = 5
    freeze_invisible: int = 5
    freeze_low_pd_obs: int = 5
    freeze_pd: float = 0.35
    recover_cost: float = 0.45
    recover_pd: float = 0.55
    recover_obs: int = 2
    static_hit_ps: float = 0.80
    frozen_merge_hits: int = 30
    min_static_keyframes: int = 3
    lost_frames: int = 90
    cand_static_hits: int = 12
    cand_reject_frames: int = 10
    # rollback-capable isolation of already fused static Gaussians
    iso_mask_iou: float = 0.50
    iso_depth_m: float = 0.05
    iso_depth_ratio: float = 0.80
    iso_frames: int = 2
    level: int = 5


@dataclass
class AssociationConfig:
    w_iou: float = 0.35
    w_centroid: float = 0.25
    w_app: float = 0.15
    w_depth: float = 0.15
    w_sem: float = 0.10
    centroid_scale_m: float = 0.15
    depth_scale_m: float = 0.10
    gate_iou: float = 0.10
    gate_centroid_m: float = 0.30
    gate_app: float = 0.65
    proto_momentum: float = 0.9
    reliable_cost: float = 0.45
    reliable_visibility: float = 0.5
    # Retired re-entry
    reentry_app: float = 0.85
    reentry_voxel_m: float = 0.01
    reentry_min_inliers: int = 30
    reentry_min_coverage: float = 0.30
    reentry_max_chamfer_m: float = 0.05
    reentry_consecutive: int = 2


@dataclass
class PoseConfig:
    min_matches: int = 8
    gate_dist_m: float = 0.10
    gate_normal_deg: float = 60.0
    gate_depth_m: float = 0.08
    gate_rgb: float = 0.30
    occlusion_margin_m: float = 0.03
    huber_m: float = 0.03
    max_iters: int = 6
    stop_increment: float = 1e-4
    kf_check_interval: int = 5
    kf_trans_m: float = 0.05
    kf_rot_deg: float = 5.0
    kf_overlap: float = 0.96
    track_uncertain_weight: float = 0.25


@dataclass
class LocalOptConfig:
    tile_size_m: float = 0.08
    steps: int = 4
    w_rgb_l1: float = 0.8
    w_ssim: float = 0.2
    depth_huber_scale_m: float = 0.10
    w_normal: float = 0.01
    w_scale: float = 0.005
    w_opacity: float = 0.001
    insert_conf: float = 0.70
    insert_sep_m: float = 0.02
    insert_support_frames: int = 2
    delete_opacity: float = 0.01
    delete_unmatched: int = 30
    betas: tuple = (0.9, 0.99)
    eps: float = 1e-8
    grad_clip: float = 1.0
    lr_center: float = 2e-3
    lr_rotation: float = 1e-3
    lr_log_scale: float = 5e-4
    lr_rgb: float = 2.5e-3
    lr_opacity: float = 1e-3
    scale_min_m: float = 0.002
    scale_max_m: float = 0.080


@dataclass
class ControllerConfig:
    kind: str = "cfc"            # cfc | gru | mlp
    in_dim: int = 15
    hidden: int = 55             # CfC: 17511 params; GRU(64): 17539 params
    gru_hidden: int = 64
    head_hidden: int = 32
    costs: tuple = (0.0, 0.56, 1.0)   # Reuse, Geometry, Full
    teacher_rel_tol: float = 0.02
    teacher_abs_tol: float = 1e-3
    lambda_q: float = 0.20
    class_weights: tuple = (0.47, 1.71, 3.33)
    fixed_dt: bool = False


@dataclass
class BudgetConfig:
    target: float = 0.206
    ema: float = 0.9
    step: float = 0.05
    lambda_max: float = 8.0


@dataclass
class TrainConfig:
    batch_size: int = 256
    seq_len: int = 8
    lr: float = 1e-3
    lr_min: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ctrl_warmup: int = 5
    ctrl_epochs: int = 80
    ctrl_patience: int = 10
    obj_warmup: int = 3
    obj_epochs: int = 50
    obj_patience: int = 8


@dataclass
class DyLiteGSConfig:
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    association: AssociationConfig = field(default_factory=AssociationConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    local_opt: LocalOptConfig = field(default_factory=LocalOptConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # paths to trained weights; intentionally empty (models are not shipped)
    evidence_ckpt: str = ""
    controller_ckpt: str = ""
    device: str = "cuda"
    seed: int = 0


def _merge(dc: Any, data: dict) -> Any:
    for f in fields(dc):
        if f.name not in data:
            continue
        cur, val = getattr(dc, f.name), data[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            _merge(cur, val)
        elif isinstance(cur, tuple) and isinstance(val, list):
            setattr(dc, f.name, tuple(val))
        else:
            setattr(dc, f.name, val)
    return dc


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> DyLiteGSConfig:
    cfg = DyLiteGSConfig()
    if path:
        with Path(path).open("r", encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        _merge(cfg, overrides)
    return cfg
