"""Map / object state containers (Eqs. map-state ... object-map-state)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Lifecycle(str, Enum):
    CANDIDATE = "Candidate"
    DYNAMIC = "Dynamic"
    FROZEN = "Frozen"
    RETIRED_LOST = "Retired-Lost"
    RETIRED_STATICIZED = "Retired-Staticized"
    RETIRED_REJECTED = "Retired-Rejected"
    RETIRED_MERGED = "Retired-Merged"

    @property
    def retired(self) -> bool:
        return self.value.startswith("Retired")


class Action(int, Enum):
    REUSE = 0
    GEOMETRY = 1
    FULL = 2


@dataclass
class Frame:
    """One standardized RGB-D observation. rgb is linear RGB in [0,1], depth in meters."""
    index: int
    timestamp: float
    rgb: np.ndarray            # (H,W,3) float32
    depth: np.ndarray          # (H,W) float32, 0 = invalid
    K: np.ndarray              # (3,3)
    gt_pose: np.ndarray | None = None
    gt_instances: list[dict] | None = None   # optional ground-truth/precomputed instances
    source_index: int | None = None         # unstrided, undropped sequence position


@dataclass
class Observation:
    """One per-frame object observation produced by the perception front-end."""
    mask: np.ndarray                         # (H,W) bool
    semantic_conf: float = 0.0
    semantic_dist: np.ndarray | None = None  # distribution over prompts
    embedding: np.ndarray | None = None      # L2-normalized DINOv2 (384,)
    points_w: np.ndarray | None = None       # (N,3) world points
    normals_w: np.ndarray | None = None      # (N,3) unit world normals
    colors: np.ndarray | None = None         # (N,3) linear RGB
    centroid_w: np.ndarray | None = None
    median_depth: float = 0.0
    # camera-compensated evidence
    flow_res: float = 0.0
    depth_res: float = 0.0
    rgb_res: float = 0.0
    warp_inconsistency: float = 0.0
    invisible_frac: float = 0.0
    motion_support_3d: float = 0.0
    median_res3d: float = 0.0
    warp_iou: float = 0.0
    warped_prev_mask: np.ndarray | None = None
    valid: bool = True
    motion_only: bool = False


@dataclass
class TileState:
    hidden: np.ndarray | None = None   # recurrent controller state (H_o^t)
    age: int = 0
    stale: int = 0
    prev_action: int = Action.FULL
    last_center_px: np.ndarray | None = None


@dataclass
class ObjectRecord:
    """O_o^t = (G_o^t, {T_o^k}, H_o^t, s_o^t, eta_o^t) plus Candidate/Retired buffers."""
    oid: int
    state: Lifecycle
    gaussians: Any = None                         # ObjectGaussians (canonical)
    poses: dict = field(default_factory=dict)     # keyframe/frame index -> 4x4 object-to-world
    pose: np.ndarray = field(default_factory=lambda: np.eye(4))
    twist: np.ndarray = field(default_factory=lambda: np.zeros(6))
    pose_reliable: bool = False
    tiles: dict = field(default_factory=dict)     # tile key -> TileState
    # eta: identity / visibility / association metadata
    prototype: np.ndarray | None = None
    semantic_dist: np.ndarray | None = None
    centroid_w: np.ndarray | None = None
    median_depth: float = 0.0
    last_mask: np.ndarray | None = None
    last_seen: int = -1
    invisible: int = 0
    unmatched: int = 0
    low_pd_obs: int = 0
    recover_obs: int = 0
    static_streak: int = 0
    static_keyframes: int = 0
    frozen_since: int = -1
    hist_hits: deque = field(default_factory=lambda: deque(maxlen=5))
    probs_prev: np.ndarray | None = None
    buffer: deque = field(default_factory=lambda: deque(maxlen=15))   # Candidate obs
    buffer_hits: deque = field(default_factory=lambda: deque(maxlen=15))
    isolated_static: np.ndarray | None = None      # indices into static map
    merged_static: np.ndarray | None = None        # indices merged into static map (for renewed-motion rollback)
    iso_votes: int = 0
    reentry_votes: int = 0
    reentry_T: np.ndarray | None = None
    checkpoint: Any = None                         # Retired compact checkpoint
    insert_candidates: dict = field(default_factory=dict)  # canonical voxel -> multi-frame support record

    def reset_dynamics(self) -> None:
        """Retired re-entry: keep canonical frame and ID, reset velocity/tiles/hits."""
        self.twist = np.zeros(6)
        self.tiles.clear()
        self.hist_hits.clear()
        self.probs_prev = None
        self.insert_candidates.clear()


@dataclass
class BudgetState:
    lam: float = 0.0
    c_bar: float = 0.206
