"""Single-frame online update (Algorithm 1 of the paper).

Implements:
  - Disjoint camera / static-2DGS / object-centric dynamic-2DGS optimization
  - Causal object evidence recognition & rollback-capable static isolation
  - Retired re-entry AND renewed-motion recovery after static merging
  - Occlusion-aware unmatched counting, normal supervision, 1-ring neighboring-tile context,
    and multi-frame candidate surface insertion in Full updates
  - Independent CUDA-synchronized stage-wise wall-clock timing (with controller/evidence
    overhead skipped when running ``forced_full``)
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .association import cosine, hungarian_associate, register_reentry, update_prototype
from .config import DyLiteGSConfig
from .controller import CostFeedbackDecoder, FeatureNormalizer, TilePolicy, tcsr_metric, tile_features
from .evidence import D, S, U, EvidenceRecognizer
from .gaussians import ObjectGaussians, group_tiles, normal_to_quat, quat_to_rot
from .geometry import project, rot_angle, transform
from .lifecycle import LifecycleManager, isolation_vote
from .models import ObjectEvidenceNet, build_controller, load_checkpoint
from .object_pose import fixed_correspondences, keyframe_needed, nearest_distances, predict_pose, refine_pose, update_twist
from .perception import PerceptionFrontEnd, forward_warp_mask
from .state import Action, Frame, Lifecycle, ObjectRecord, Observation, TileState
from .static_map import StaticSurfelMap
from .tile_opt import TileOptimizer, TileTarget, _rot_to_quat

ACTIVE = (Lifecycle.DYNAMIC, Lifecycle.FROZEN)
REENTRY_STATES = (Lifecycle.RETIRED_LOST, Lifecycle.RETIRED_MERGED, Lifecycle.RETIRED_STATICIZED)
REENTRY_INTERVAL = 4


class DyLiteGSSLAM:
    def __init__(self, cfg: DyLiteGSConfig, segmenter=None, flow=None, encoder=None,
                 evidence_net: ObjectEvidenceNet | None = None, controller=None,
                 normalizer: FeatureNormalizer | None = None,
                 enable_lifecycle: bool = True):
        self.cfg = cfg
        dev = cfg.device if (cfg.device != "cuda" and not str(cfg.device).startswith("cuda")) or torch.cuda.is_available() else "cpu"
        self.device = dev
        self.enable_lifecycle = bool(enable_lifecycle)
        self.lifecycle_level = cfg.lifecycle.level
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        # ----------------------------------------------------- learned models
        ev_norm = None
        if evidence_net is None:
            evidence_net = ObjectEvidenceNet()
            ev_extra = load_checkpoint(evidence_net, cfg.evidence_ckpt, "object evidence network")
            if "feature_stats" in ev_extra:
                ev_norm = FeatureNormalizer(**ev_extra["feature_stats"])
        if controller is None:
            c = cfg.controller
            controller = build_controller(c.kind, c.in_dim, c.hidden, c.gru_hidden, c.head_hidden)
            extra = load_checkpoint(controller, cfg.controller_ckpt, f"{c.kind.upper()} tile controller")
            if normalizer is None and "feature_stats" in extra:
                normalizer = FeatureNormalizer(**extra["feature_stats"])
        self.evidence = EvidenceRecognizer(evidence_net, cfg.evidence, dev, normalizer=ev_norm)
        self.decoder = CostFeedbackDecoder(cfg.controller, cfg.budget)
        self.policy = TilePolicy(controller, normalizer or FeatureNormalizer(), self.decoder, dev, seed=cfg.seed)

        # ----------------------------------------------------- non-learned modules
        self.front = PerceptionFrontEnd(cfg.perception, segmenter, flow, encoder, device=dev)
        self.lifecycle = LifecycleManager(cfg.lifecycle)
        self.static = StaticSurfelMap(device=dev)
        self.static.remove_hooks.append(self._remap_static_indices)
        self.tile_opt = TileOptimizer(cfg.local_opt)
        self.records: dict[int, ObjectRecord] = {}
        self._last_reentry_attempt_frame = -REENTRY_INTERVAL
        self._pending_reentry: dict[int, tuple[int, int]] = {}
        self._reentry_registration_ms = 0.0
        self._reentry_registrations = 0
        self._next_id = 1
        self.T_wc = np.eye(4)
        self.T_prev = np.eye(4)
        self.T_kf = None
        self.t_prev = None
        self.frame_idx = -1
        self.log = defaultdict(list)
        self._cost_num = 0.0
        self._cost_den = 0.0

    def _sync(self) -> None:
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    # ================================================================= public API
    def step(self, frame: Frame, render_output: bool = False) -> dict:
        self._sync()
        t_e2e = time.perf_counter()
        self.frame_idx = frame.index
        dt = 1.0 / 30.0 if self.t_prev is None else max(frame.timestamp - self.t_prev, 1e-3)
        H, W = frame.depth.shape
        forced_full = self.cfg.controller.kind.lower() == "forced_full"
        framewise = self.enable_lifecycle and self.lifecycle_level == 0
        if framewise:
            self.records.clear()
            self.front.request_refresh()

        active = [r for r in self.records.values() if r.state in ACTIVE or r.state == Lifecycle.CANDIDATE]
        masked = [r for r in active if r.last_mask is not None]

        t_stage = time.perf_counter()
        T_pred = self.T_wc.copy()
        prepared = self.front.prepare_frame(frame)
        normals = prepared.normals_tensor if prepared.normals_tensor is not None else prepared.normals_c
        projections = self.front.propagate_previous_masks([r.last_mask for r in masked], prepared)
        warped = {r.oid: mask for r, mask in zip(masked, projections, strict=True)}
        if framewise:
            hard_excl = projections
            soft_excl = []
        else:
            hard_excl = [
                mask for r, mask in zip(masked, projections, strict=True)
                if self._is_dynamic_record(r) and (r.state == Lifecycle.DYNAMIC or self.frame_idx - r.last_seen <= 1)
            ]
            soft_excl = [
                mask for r, mask in zip(masked, projections, strict=True)
                if not self._is_dynamic_record(r) and (
                    (r.probs_prev is not None and float(r.probs_prev[D]) >= 0.25)
                    or (len(r.buffer) > 0 and float(r.buffer[-1].flow_res) >= 2.0)
                )
            ]
        hard_mask = self._exclusion_mask(hard_excl, frame.depth.shape, iterations=3)
        soft_mask = self._exclusion_mask(soft_excl, frame.depth.shape, iterations=1)
        res_pred = self.front.camera_flow_residual(prepared, T_pred)
        bg_valid = (~hard_mask) & (frame.depth > 0.05)
        if bg_valid.any():
            bg_res = res_pred[bg_valid]
            med_r = float(np.median(bg_res))
            mad_r = float(np.median(np.abs(bg_res - med_r)))
            scale_r = max(2.5, 2.5 * mad_r, 0.5 * med_r)
            excess = np.maximum(res_pred - med_r, 0.0)
        else:
            scale_r = 2.5
            excess = res_pred
        w0 = np.maximum(0.25, np.exp(-0.5 * np.square(excess / scale_r))).astype(np.float32)
        w0[soft_mask] *= 0.5
        w0[hard_mask] = 0.0
        self._sync()
        perception_ms = 1000.0 * (time.perf_counter() - t_stage)

        # (1) Initial camera pose from trustworthy unoccluded pixels.
        t_stage = time.perf_counter()
        T_init = self.static.track(frame.depth, frame.K, T_pred, w0, self.cfg.pose,
                                   iters=self.cfg.pose.max_iters, rgb=frame.rgb, normals_c=normals)
        self._sync()
        tracking_ms = 1000.0 * (time.perf_counter() - t_stage)

        # (2) Bidirectional flow, instance masks, camera-compensated evidence
        t_stage = time.perf_counter()
        observations, aux = self.front.observe(frame, T_init, prepared=prepared)
        normals_c = aux["normals_c"]
        self._sync()
        perception_ms += 1000.0 * (time.perf_counter() - t_stage)

        # (3)-(4) Association, causal evidence prediction, lifecycle transitions & isolation
        t_stage = time.perf_counter()
        prob_maps = np.zeros((H, W, 3), dtype=np.float32)
        prob_maps[..., S] = 1.0
        if framewise:
            assigned = self._single_frame_assignments(observations)
            awaiting_reentry = set()
            un_rec = []
        else:
            matches, un_rec, un_obs = hungarian_associate(active, observations, warped, self.cfg.association)
            matches, un_rec, un_obs = self._recover_active_matches(
                active, observations, matches, un_rec, un_obs, frame.index,
            )
            self.front.note_association(
                {active[i].oid for i, _, cost in matches if cost > self.cfg.association.reliable_cost},
                {active[i].oid for i in un_rec},
            )
            associations: list[tuple[ObjectRecord | None, Observation, float]] = [
                (active[i], observations[j], cost) for i, j, cost in matches
            ]
            associations.extend((None, observations[j], 0.0) for j in un_obs)
            assigned, awaiting_reentry = self._associate_reentry(associations, frame.index)

        # Preliminary static keyframe check using T_init
        is_kf_prelim = (self.T_kf is None) or (frame.index % self.cfg.pose.kf_check_interval == 0)
        sdep_iso = smask_iso = None
        if (self.enable_lifecycle and self.lifecycle_level >= 2 and len(self.static) > 0
                and any(r.state == Lifecycle.CANDIDATE for r, _, _ in assigned)):
            sdep_iso, smask_iso = self.static.render_depth_mask(frame.K, T_init, frame.depth.shape)

        for rec, obs, cost in assigned:
            probs, hit = (rec.probs_prev, 1) if framewise else self.evidence(rec, obs)
            if probs is not None:
                prob_maps[obs.mask] = probs
                update_prototype(rec, obs, cost, self.cfg.association)
                rec.last_mask, rec.centroid_w, rec.median_depth = obs.mask, obs.centroid_w, obs.median_depth
                rec.last_seen = frame.index
                if obs.semantic_dist is not None:
                    rec.semantic_dist = obs.semantic_dist
            if self.enable_lifecycle and not framewise:
                tr = self.lifecycle.on_observation(
                    rec, obs, probs, hit, cost, frame.index, is_kf_prelim,
                    defer_candidate_admission=rec.oid in awaiting_reentry,
                )
                if self.lifecycle_level >= 2:
                    self._isolation(rec, obs, frame, T_init, smask_iso, sdep_iso)
                if tr is not None:
                    self._on_transition(rec, tr, frame, T_init)
            else:
                # Frame-wise ablation (Without Lifecycle): admit immediately when dynamic hit, drop when unmatched
                if rec.state == Lifecycle.CANDIDATE and hit:
                    rec.buffer.append(obs)
                    rec.state = Lifecycle.DYNAMIC
                    self._init_object_map(rec, K=frame.K if frame is not None else None)
            self.log["evidence"].append((frame.index, rec.oid, rec.state.value, *(probs if probs is not None else (np.nan,) * 3)))

        for i in un_rec:
            rec = active[i]
            if self.enable_lifecycle:
                tr = self.lifecycle.on_unmatched(rec, frame.index)
                if tr is not None:
                    self._on_transition(rec, tr, frame, T_init)
            else:
                rec.state = Lifecycle.RETIRED_LOST
                rec.gaussians = None
        self._sync()
        object_proc_ms = 1000.0 * (time.perf_counter() - t_stage)

        # (5) Refine camera pose with w_trk = p_S + 0.25 p_U
        t_stage = time.perf_counter()
        dyn_masks = [
            m for rec in self.records.values()
            if (
                rec.state == Lifecycle.DYNAMIC
                or (rec.state == Lifecycle.FROZEN and frame.index - rec.last_seen <= 2)
                or (rec.state == Lifecycle.CANDIDATE and rec.last_seen == frame.index)
            )
            and self._is_dynamic_record(rec)
            and (m := (rec.last_mask if rec.last_seen == frame.index else warped.get(rec.oid))) is not None
        ]
        dyn_excl = self._exclusion_mask(dyn_masks, frame.depth.shape, iterations=3)
        residual = aux["camera_flow_residual"]
        bg_v2 = (~dyn_excl) & (frame.depth > 0.05)
        if bg_v2.any():
            bg_res2 = residual[bg_v2]
            med_r2 = float(np.median(bg_res2))
            mad_r2 = float(np.median(np.abs(bg_res2 - med_r2)))
            scale_r2 = max(2.5, 2.5 * mad_r2, 0.5 * med_r2)
        else:
            med_r2 = 0.0
            scale_r2 = 2.5
        excess2 = np.maximum(residual - min(med_r2, 2.0), 0.0)
        w_trk = np.ones((H, W), dtype=np.float32)
        for rec, obs, _ in assigned:
            p = rec.probs_prev
            if rec.state in ACTIVE or self._is_dynamic_record(rec) or (p is not None and float(p[D]) >= 0.25):
                w_trk[obs.mask] = float(p[S] + self.cfg.pose.track_uncertain_weight * p[U]) if p is not None else 0.0
        w_trk *= np.maximum(0.25, np.exp(-0.5 * np.square(excess2 / scale_r2))).astype(np.float32)
        w_trk[dyn_excl] = 0.0
        new_dyn_frac = float((dyn_excl & ~hard_mask).mean())
        need_refine = bool(dyn_excl.any()) and (
            new_dyn_frac > 0.015 or float((dyn_excl ^ hard_mask).mean()) > 0.03
        )
        if need_refine:
            T_cam = self.static.track(frame.depth, frame.K, T_pred, w_trk, self.cfg.pose,
                                      iters=self.cfg.pose.max_iters, rgb=frame.rgb, normals_c=normals)
            delta_T = T_cam @ np.linalg.inv(T_init)
            if float(np.linalg.norm(delta_T[:3, 3])) > 1e-4 or rot_angle(delta_T) > 1e-4:
                R_d = delta_T[:3, :3].astype(np.float32)
                for rec, obs, _ in assigned:
                    if obs.valid and obs.points_w is not None and len(obs.points_w) > 0:
                        obs.points_w = transform(delta_T, obs.points_w).astype(np.float32)
                        obs.normals_w = (obs.normals_w @ R_d.T).astype(np.float32)
                        obs.centroid_w = obs.points_w.mean(0)
                        if rec.last_seen == frame.index:
                            rec.centroid_w = obs.centroid_w
        else:
            T_cam = T_init
        self._sync()
        tracking_ms += 1000.0 * (time.perf_counter() - t_stage)

        # (6)-(7) Dynamic-object pose refinement & eligible visible tile construction
        obs_of = {rec.oid: obs for rec, obs, _ in assigned if rec.oid in self.records}
        t_stage = time.perf_counter()
        eligible_objects: list[tuple[ObjectRecord, Observation]] = []
        for rec in self.records.values():
            if rec.state not in ACTIVE or rec.gaussians is None:
                continue
            obs = obs_of.get(rec.oid)
            if obs is None or not obs.valid:
                rec.pose_reliable = False
                continue
            ok = self._object_pose(rec, obs, frame, T_cam, dt)
            need_reanchor = not ok
            if (not need_reanchor and obs.points_w is not None and len(obs.points_w) >= 32
                    and len(rec.gaussians) > 0):
                step_c = max(len(obs.points_w) // 512, 1)
                pts_sub = obs.points_w[::step_c]
                T_ow = np.linalg.inv(rec.pose)
                pts_o = transform(T_ow, pts_sub)
                sep = nearest_distances(pts_o, rec.gaussians.means.detach(), device=self.device)
                if float((sep > 0.040).mean()) > 0.10:
                    need_reanchor = True
                else:
                    T_oc = np.linalg.inv(T_cam) @ rec.pose
                    mu_np = rec.gaussians.means.detach().cpu().numpy()
                    pc_m = transform(T_oc, mu_np)
                    uv_m, z_m = project(pc_m, frame.K)
                    u_m = np.round(uv_m[:, 0]).astype(int)
                    v_m = np.round(uv_m[:, 1]).astype(int)
                    in_img = (z_m > 0.05) & (u_m >= 0) & (u_m < W) & (v_m >= 0) & (v_m < H)
                    if in_img.any():
                        uu, vv, zz = u_m[in_img], v_m[in_img], z_m[in_img]
                        d_obs = frame.depth[vv, uu]
                        on_mask = obs.mask[vv, uu]
                        # Only flag front-ghosts (z < d_obs - 0.050) or unoccluded out-of-mask surfels;
                        # occluded back faces (on_mask & z > d_obs + 0.050) are NOT flagged.
                        in_front_bad = (d_obs > 0.05) & (zz < d_obs - 0.050)
                        out_of_mask_vis = (~on_mask) & ((d_obs <= 0.05) | (zz <= d_obs + 0.050))
                        if float((in_front_bad | out_of_mask_vis).mean()) > 0.10:
                            need_reanchor = True
                        else:
                            vis_surf = on_mask & (d_obs > 0.05) & (np.abs(zz - d_obs) <= 0.05)
                            if int(vis_surf.sum()) >= 32:
                                g_rgb = rec.gaussians.rgb.detach().cpu().numpy()[in_img][vis_surf]
                                if float(np.abs(frame.rgb[vv[vis_surf], uu[vis_surf]] - g_rgb).mean()) > 0.10:
                                    need_reanchor = True
            did_reanchor = False
            if need_reanchor and obs.points_w is not None and len(obs.points_w) >= 32:
                self._init_object_map(rec, observations=(obs,), K=frame.K, T_wc=T_cam, keep_pose=ok)
                rec.insert_candidates.clear()
                if not ok:
                    rec.tiles.clear()
                ok = True
                did_reanchor = True
            if rec.state == Lifecycle.DYNAMIC and ok and not did_reanchor:
                self._update_insert_candidates(rec, obs)
                eligible_objects.append((rec, obs))
        self._sync()
        object_proc_ms += 1000.0 * (time.perf_counter() - t_stage)

        # (8)-(9) Pre-action tile evidence & controller action decoding
        # IMPORTANT: Skipped completely for forced_full so Forced Full has zero controller/evidence overhead!
        all_feats, all_tiles, all_n, jobs = [], [], [], []
        pre_action_ms = 0.0
        controller_ms = 0.0
        if eligible_objects:
            if forced_full:
                for rec, obs in eligible_objects:
                    tiles_map = group_tiles(rec.gaussians.means, self.cfg.local_opt.tile_size_m)
                    for key, idx, ts, n in self._visible_tiles_only(rec, obs, frame, T_cam, tiles_map):
                        all_tiles.append(ts)
                        all_n.append(n)
                        jobs.append((rec, key, idx, tiles_map))
                actions = np.full(len(jobs), int(Action.FULL), dtype=int)
            else:
                t_stage = time.perf_counter()
                dt_ctrl = (1.0 / 30.0) if self.cfg.controller.fixed_dt else dt
                for rec, obs in eligible_objects:
                    tiles_map = group_tiles(rec.gaussians.means, self.cfg.local_opt.tile_size_m)
                    for key, idx, feat, ts, n in self._eligible_tiles(rec, obs, frame, T_cam, dt_ctrl, aux, tiles_map):
                        all_feats.append(feat)
                        all_tiles.append(ts)
                        all_n.append(n)
                        jobs.append((rec, key, idx, tiles_map))
                self._sync()
                pre_action_ms = 1000.0 * (time.perf_counter() - t_stage)

                if jobs:
                    t_stage = time.perf_counter()
                    actions, _ = self.policy.act(np.stack(all_feats), all_tiles, np.asarray(all_n, float))
                    self._sync()
                    controller_ms = 1000.0 * (time.perf_counter() - t_stage)
                else:
                    actions = np.zeros(0, dtype=int)
        else:
            actions = np.zeros(0, dtype=int)

        # (10) Sparse tile execution (parameter updates first, then deferred topology per object)
        dyn_ms = 0.0
        if jobs:
            self._sync()
            t_dyn = time.perf_counter()
            by_obj: dict[int, list] = defaultdict(list)
            for (rec, key, idx, tiles_map), a, ts in zip(jobs, actions, all_tiles):
                by_obj[rec.oid].append((rec, key, idx, tiles_map, int(a), ts))
                ts.prev_action = int(a)
                ts.stale = 0 if a != Action.REUSE else ts.stale + 1
                ts.age += 1
            for oid, obj_jobs in by_obj.items():
                self._execute_object_tiles(obj_jobs, frame, T_cam, normals_c)
            self._sync()
            dyn_ms = 1000.0 * (time.perf_counter() - t_dyn)

        n_arr = np.asarray(all_n, dtype=float)
        if jobs and not forced_full:
            C_t = self.decoder.update(actions, n_arr)
        elif jobs and forced_full:
            C_t = 1.0
        else:
            C_t = None
        if jobs and n_arr.sum() > 0:
            costs_cfg = np.asarray(self.cfg.controller.costs, dtype=np.float64)
            self._cost_num += float((n_arr * costs_cfg[actions]).sum())
            self._cost_den += float(n_arr.sum() * costs_cfg[Action.FULL])

        # (12) Update Static-2DGS (allow unconfirmed stationary Candidates; exclude Active/Dynamic/p_D>=0.25)
        t_stage = time.perf_counter()
        w_map = np.ones((H, W), dtype=np.float32)
        for rec, obs, _ in assigned:
            p = rec.probs_prev
            if rec.state in ACTIVE or self._is_dynamic_record(rec):
                w_map[obs.mask] = 0.0
            elif p is not None and float(p[D]) >= 0.25:
                w_map[obs.mask] = float(p[S])
        w_vo = w_map.copy()
        dyn_ex_map = self._exclusion_mask(dyn_masks, frame.depth.shape, iterations=2) if dyn_masks else None
        if dyn_ex_map is not None:
            w_vo[dyn_ex_map] = 0.0
        if len(self.static) > 0:
            if dyn_ex_map is not None:
                w_map[dyn_ex_map | (excess2 > 2.5)] = 0.0
            else:
                w_map[excess2 > 2.5] = 0.0
        is_kf, static_render = self._static_keyframe(T_cam, frame, w_map)
        if is_kf or len(self.static) == 0:
            self._integrate_static_with_index_tracking(frame, T_cam, w_map, static_render, normals)
        self.static.commit_vo_frame(frame.index, frame.rgb, frame.depth, frame.K, T_cam, w_vo)
        self._sync()
        static_map_ms = 1000.0 * (time.perf_counter() - t_stage)

        # (13) Optional composite output rendering
        compose_ms = 0.0
        rendered_rgb = rendered_depth = None
        if render_output:
            t_stage = time.perf_counter()
            rendered_rgb, rendered_depth = self.compose(frame.K, T_cam, (H, W))
            self._sync()
            compose_ms = 1000.0 * (time.perf_counter() - t_stage)

        self.T_prev, self.T_wc, self.t_prev = self.T_wc, T_cam, frame.timestamp
        self._sync()
        e2e_ms = 1000.0 * (time.perf_counter() - t_e2e)
        peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if str(self.device).startswith("cuda") and torch.cuda.is_available() else 0.0

        out = {
            "frame": frame.index,
            "timestamp": frame.timestamp,
            "pose": T_cam.copy(),
            "n_active": sum(r.state in ACTIVE for r in self.records.values()),
            "n_dynamic": sum(r.state == Lifecycle.DYNAMIC for r in self.records.values()),
            "n_candidates": sum(r.state == Lifecycle.CANDIDATE for r in self.records.values()),
            "actions": np.bincount(actions, minlength=3).tolist(),
            "action_cost": C_t,
            "tcsr": tcsr_metric(self._cost_num, self._cost_den, float(self.cfg.controller.costs[Action.FULL])),
            "lambda": self.decoder.state.lam,
            "c_bar": self.decoder.state.c_bar,
            "object_bytes": self.object_state_bytes(),
            "storage_bytes": self.total_storage_bytes(),
            "static_gaussians": len(self.static),
            "dynamic_gaussians": sum(len(r.gaussians) for r in self.records.values() if r.state in ACTIVE and r.gaussians is not None),
            "tracking_ms": tracking_ms,
            "perception_ms": perception_ms,
            "detection_refresh": bool(self.front.last_detection_refresh),
            "detection_refresh_reason": self.front.last_detection_reason,
            "object_proc_ms": object_proc_ms,
            "reentry_registration_ms": self._reentry_registration_ms,
            "reentry_registrations": self._reentry_registrations,
            "pre_action_ms": pre_action_ms,
            "controller_ms": controller_ms,
            "dynamic_ms": dyn_ms,
            "static_map_ms": static_map_ms,
            "compose_ms": compose_ms,
            "e2e_ms": e2e_ms,
            "peak_gpu_mb": peak_gpu_mb,
        }
        if render_output:
            out["rendered_rgb"] = rendered_rgb
            out["rendered_depth"] = rendered_depth
        frame_log = {k: v for k, v in out.items() if k not in ("rendered_rgb", "rendered_depth", "pose")}
        frame_log["pose"] = T_cam.tolist()
        self.log["frames"].append(frame_log)
        return out

    def compose(self, K: np.ndarray, T_wc: np.ndarray, hw: tuple[int, int]):
        """(13) Composite Static-2DGS + Dynamic objects + Candidate transient states + visible Frozen objects."""
        dev = self.static.device
        means_list, quats_list, scales_list, rgb_list, op_list = [], [], [], [], []

        if len(self.static) > 0:
            _, st = self.static._active_tensors()
            means_list.append(st["means"])
            quats_list.append(st["quats"])
            scales_list.append(st["log_scales"])
            rgb_list.append(st["rgb"])
            op_list.append(st["opacity_logit"])

        for rec in self.records.values():
            if rec.state in ACTIVE and rec.gaussians is not None and len(rec.gaussians) > 0:
                # Only render ACTIVE objects observed on the current frame to prevent vanished ghosts
                if rec.last_seen < self.frame_idx:
                    continue
                g = rec.gaussians
                R = torch.as_tensor(rec.pose[:3, :3], dtype=torch.float32, device=dev)
                t = torch.as_tensor(rec.pose[:3, 3], dtype=torch.float32, device=dev)
                gm = g.means.to(dev) @ R.T + t
                gq = _rot_to_quat(R @ quat_to_rot(g.quats.to(dev)))
                means_list.append(gm)
                quats_list.append(gq)
                scales_list.append(g.log_scales.to(dev))
                rgb_list.append(g.rgb.to(dev))
                op_list.append(g.opacity_logit.to(dev))
            elif (rec.state == Lifecycle.CANDIDATE and rec.last_seen == self.frame_idx and len(rec.buffer) > 0
                  and (self._is_dynamic_record(rec)
                       or (rec.probs_prev is not None and float(rec.probs_prev[D]) >= 0.25)
                       or any(rec.hist_hits)
                       or rec.isolated_static is not None
                       or any(float(o.flow_res) >= 1.5 for o in rec.buffer)
                       or len(self.static) == 0)):
                last = rec.buffer[-1]
                if last.valid and last.points_w is not None and len(last.points_w) > 0:
                    vkeys = np.floor(last.points_w / 0.010).astype(np.int64)
                    _, first = np.unique(vkeys, axis=0, return_index=True)
                    if len(first) > 1:
                        first = first[np.random.default_rng(int(self.frame_idx) & 0xFFFFFFFF).permutation(len(first))]
                    pts = last.points_w[first]
                    nrm = last.normals_w[first]
                    col = last.colors[first]
                    if len(pts) > 0:
                        z_c = transform(np.linalg.inv(T_wc), pts)[:, 2]
                        mask_px = max(int(last.mask.sum()), len(pts))
                        px_step = max(1.0, float(np.sqrt(mask_px / max(len(pts), 1))))
                        rad = np.clip(
                            np.maximum(0.95 * px_step * np.maximum(z_c, 0.2) / float(K[0, 0]), 0.010),
                            0.003, 0.035,
                        ).astype(np.float32)
                        means_list.append(torch.as_tensor(pts, dtype=torch.float32, device=dev))
                        quats_list.append(torch.as_tensor(normal_to_quat(nrm), dtype=torch.float32, device=dev))
                        scales_list.append(torch.as_tensor(np.log(np.stack([rad, rad], axis=1)), dtype=torch.float32, device=dev))
                        rgb_list.append(torch.as_tensor(np.clip(col, 0, 1), dtype=torch.float32, device=dev))
                        op_list.append(torch.full((len(pts),), float(np.log(0.90 / 0.10)), dtype=torch.float32, device=dev))

        if not means_list:
            return np.zeros((*hw, 3), dtype=np.float32), np.zeros(hw, dtype=np.float32)

        with torch.no_grad():
            pkg = self.static.rasterizer.render(
                torch.cat(means_list, 0),
                torch.cat(quats_list, 0),
                torch.cat(scales_list, 0),
                torch.cat(rgb_list, 0),
                torch.cat(op_list, 0),
                K, T_wc, hw,
            )
            return pkg["rgb"].detach().cpu().numpy(), pkg["depth"].detach().cpu().numpy()

    def object_state_bytes(self) -> int:
        """Persistent object-side bytes: active maps, Candidate buffers, Retired checkpoints."""
        b = 0
        for r in self.records.values():
            if r.gaussians is not None:
                b += r.gaussians.nbytes()
            if r.checkpoint is not None and r.checkpoint.get("gaussians") is not None:
                b += r.checkpoint["gaussians"].nbytes()
            b += sum(t.hidden.nbytes for t in r.tiles.values() if t.hidden is not None)
            b += sum(o.points_w.nbytes for o in r.buffer if o.points_w is not None)
            b += 16 * 8 * len(r.poses)
            if r.prototype is not None:
                b += r.prototype.nbytes
        return int(b)

    def total_storage_bytes(self) -> int:
        """Sequence-end persistent storage = Static-2DGS + object-side persistent state."""
        return int(self.static.nbytes() + self.object_state_bytes())

    # ============================================================ internals
    @staticmethod
    def _is_dynamic_record(rec: ObjectRecord) -> bool:
        if rec.state in ACTIVE:
            return True
        if rec.state == Lifecycle.CANDIDATE:
            if len(rec.hist_hits) > 0 and rec.hist_hits[-1] == 1:
                return True
            if rec.probs_prev is not None and float(rec.probs_prev[D]) >= 0.50:
                return True
        return False

    @staticmethod
    def _flow_weights(residual: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * np.square(residual / 2.5))

    def _exclusion_mask(self, masks, shape, *, iterations: int) -> np.ndarray:
        excluded = np.zeros(shape, dtype=bool)
        for mask in masks:
            np.logical_or(excluded, mask, out=excluded)
        return self.front.dilate_mask(excluded, iterations) if excluded.any() else excluded

    def _single_frame_assignments(self, observations):
        assigned = []
        for obs in observations:
            if not obs.valid or obs.motion_support_3d < 0.20:
                continue
            record = ObjectRecord(self._next_id, Lifecycle.DYNAMIC)
            probs = self.evidence.predict(record, obs)
            if probs[D] < 0.65:
                continue
            record.probs_prev, record.last_seen = probs, self.frame_idx
            self._init_object_map(record, observations=(obs,))
            self.records[record.oid] = record
            self._next_id += 1
            assigned.append((record, obs, 0.0))
        return assigned

    def _static_keyframe(self, T: np.ndarray, frame: Frame, w_static: np.ndarray):
        if self.T_kf is None:
            self.T_kf = T.copy()
            return True, None
        if frame.index % self.cfg.pose.kf_check_interval != 0:
            return False, None
        overlap, rendered = self.static.keyframe_overlap_with_render(frame.depth, frame.K, T, w_static)
        if keyframe_needed(self.T_kf, T, overlap, self.cfg.pose):
            self.T_kf = T.copy()
            return True, rendered
        return False, None

    def _remap_static_indices(self, keep_mask: np.ndarray) -> None:
        """Keep isolated_static and merged_static index arrays valid whenever static.remove() compacts arrays."""
        remap = np.full(len(keep_mask), -1, dtype=np.int64)
        remap[keep_mask] = np.arange(int(keep_mask.sum()), dtype=np.int64)
        for r in self.records.values():
            if r.isolated_static is not None and len(r.isolated_static):
                valid = r.isolated_static[r.isolated_static < len(keep_mask)]
                mapped = remap[valid]
                r.isolated_static = mapped[mapped >= 0] if np.any(mapped >= 0) else None
            if r.merged_static is not None and len(r.merged_static):
                valid = r.merged_static[r.merged_static < len(keep_mask)]
                mapped = remap[valid]
                r.merged_static = mapped[mapped >= 0] if np.any(mapped >= 0) else None

    def _remove_from_static(self, idx: np.ndarray) -> None:
        if idx is None or len(idx) == 0:
            return
        self.static.remove(idx)

    def _integrate_static_with_index_tracking(self, frame: Frame, T_cam: np.ndarray, w_map: np.ndarray,
                                              rendered_depth_mask=None, normals_c=None) -> None:
        # Insert & refine without pruning first, then prune through _remove_from_static so index maps stay valid
        self.static.integrate(frame.depth, frame.rgb, frame.K, T_cam, w_map, frame_idx=frame.index,
                              refine_iters=4, rendered_depth_mask=rendered_depth_mask, normals_c=normals_c)

    def _new_candidate(self, obs: Observation) -> ObjectRecord:
        rec = ObjectRecord(self._next_id, Lifecycle.CANDIDATE)
        rec.buffer = type(rec.buffer)(maxlen=self.cfg.lifecycle.candidate_buffer)
        rec.buffer_hits = type(rec.buffer_hits)(maxlen=self.cfg.lifecycle.candidate_buffer)
        rec.hist_hits = type(rec.hist_hits)(maxlen=self.cfg.evidence.history_len)
        rec.prototype = None if obs.embedding is None else obs.embedding.copy()
        self.records[rec.oid] = rec
        self._next_id += 1
        return rec

    def _isolation(self, rec: ObjectRecord, obs: Observation, frame: Frame, T_wc: np.ndarray,
                   smask: np.ndarray | None = None, sdep: np.ndarray | None = None) -> None:
        """Rollback-capable isolation of already fused static Gaussians inside a Candidate mask."""
        if rec.state != Lifecycle.CANDIDATE or not obs.valid or len(self.static) == 0:
            return
        if smask is None or sdep is None:
            _, sdep, smask = self.static.render(frame.K, T_wc, frame.depth.shape)
        rec.iso_votes = rec.iso_votes + 1 if isolation_vote(smask, sdep, obs, frame.depth, self.cfg.lifecycle) else 0
        if rec.iso_votes >= self.cfg.lifecycle.iso_frames:
            idx = self.static.indices_in_mask(
                obs.mask, frame.K, T_wc, frame.depth, self.cfg.lifecycle.iso_depth_m, frame_idx=frame.index
            )
            if len(idx):
                self.static.isolate(idx)
                rec.isolated_static = idx if rec.isolated_static is None else np.union1d(rec.isolated_static, idx)

    def _on_transition(self, rec: ObjectRecord, tr, frame: Frame | None, T_wc: np.ndarray | None) -> None:
        if tr.dst == Lifecycle.DYNAMIC and tr.src == Lifecycle.CANDIDATE:
            if rec.isolated_static is not None:
                self._remove_from_static(rec.isolated_static)
                rec.isolated_static = None
            if frame is not None and T_wc is not None and rec.last_mask is not None and len(self.static) > 0:
                ov_idx = self.static.indices_in_mask(rec.last_mask, frame.K, T_wc, frame.depth, 0.08, frame_idx=frame.index)
                if len(ov_idx):
                    self._remove_from_static(ov_idx)
            self._init_object_map(rec, K=(frame.K if frame is not None else None), T_wc=T_wc)
        elif tr.dst == Lifecycle.RETIRED_STATICIZED:
            if rec.isolated_static is not None:
                self.static.restore(rec.isolated_static)
                rec.isolated_static = None
            merged = []
            for o in rec.buffer:
                if o.points_w is not None and len(o.points_w):
                    idx = self.static.merge_points(o.points_w, o.normals_w, o.colors, frame_idx=tr.frame)
                    merged.append(idx)
            if merged:
                rec.merged_static = np.concatenate(merged)
            # Save a compact checkpoint from buffered observations for potential renewed motion
            valid_obs = [o for o in rec.buffer if o.valid and o.points_w is not None and len(o.points_w) >= 8]
            if valid_obs:
                last = valid_obs[-1]
                c = last.points_w.mean(0)
                pose0 = np.eye(4); pose0[:3, 3] = c
                pts = last.points_w - c
                keys = np.floor(pts / 0.015).astype(np.int64)
                _, first = np.unique(keys, axis=0, return_index=True)
                g_ck = ObjectGaussians.from_points(pts[first], last.normals_w[first], last.colors[first], spacing=0.015, device="cpu")
                rec.checkpoint = {"gaussians": g_ck, "pose": pose0, "prototype": rec.prototype}
            rec.buffer.clear()
        elif tr.dst == Lifecycle.RETIRED_REJECTED:
            if rec.isolated_static is not None:
                self.static.restore(rec.isolated_static)
                rec.isolated_static = None
            rec.buffer.clear()
        elif tr.dst == Lifecycle.RETIRED_MERGED and rec.gaussians is not None:
            g = rec.gaussians
            pw = transform(rec.pose, g.means.detach().cpu().numpy())
            nw = g.normals.detach().cpu().numpy() @ rec.pose[:3, :3].T
            col = g.rgb.detach().cpu().numpy()
            ls = g.log_scales.detach().cpu().numpy()
            op = g.opacity_logit.detach().cpu().numpy()
            rec.merged_static = self.static.merge_points(pw, nw, col, log_scales=ls, opacity_logit=op, frame_idx=tr.frame)
            # Keep compact CPU checkpoint so renewed motion after static merging can restore ID & map!
            rec.checkpoint = {"gaussians": g.to("cpu").clone(), "pose": rec.pose.copy(), "prototype": rec.prototype}
            rec.gaussians = None
        elif tr.dst == Lifecycle.RETIRED_LOST:
            if rec.gaussians is not None:
                if self.lifecycle_level >= 4:
                    rec.checkpoint = {"gaussians": rec.gaussians.to("cpu").clone(), "pose": rec.pose.copy(), "prototype": rec.prototype}
                rec.gaussians = None
        self.log["transitions"].append((tr.frame, tr.oid, tr.src.value, tr.dst.value, tr.reason))

    def _init_object_map(self, rec: ObjectRecord, observations=None, K: np.ndarray | None = None,
                         T_wc: np.ndarray | None = None, keep_pose: bool = False) -> None:
        source = rec.buffer if observations is None else observations
        valid_obs = [o for o in source if o.valid and o.points_w is not None and len(o.points_w) > 0]
        if not valid_obs:
            return
        last = valid_obs[-1]
        c_last = last.points_w.mean(0)
        if keep_pose and rec.pose is not None:
            rec.pose = rec.pose.copy()
            rec.pose[:3, 3] = c_last
            R_ow = rec.pose[:3, :3].T
            pts = ((last.points_w - c_last) @ R_ow.T).astype(np.float32)
            nrm = (last.normals_w @ R_ow.T).astype(np.float32)
        else:
            pts = last.points_w - c_last
            nrm = last.normals_w
            rec.pose = np.eye(4)
            rec.pose[:3, 3] = c_last
        col = last.colors
        keys = np.floor(pts / 0.012).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        if len(first) > 1:
            first = first[np.random.default_rng(int(self.frame_idx) & 0xFFFFFFFF).permutation(len(first))]
        if len(first) > 2400:
            first = first[:2400]

        mask_px = max(int(last.mask.sum()), len(first))
        px_step = max(1.0, float(np.sqrt(mask_px / max(len(first), 1))))
        fx = float(K[0, 0]) if K is not None else 542.0
        rad = float(np.clip(max(0.95 * px_step * max(float(last.median_depth), 0.3) / fx, 0.012), 0.008, 0.032))

        g_new = ObjectGaussians.from_points(
            pts[first], nrm[first], col[first], spacing=rad, opacity=0.90, device=self.device,
        )
        if K is not None and T_wc is not None and len(first) > 0:
            z_c = transform(np.linalg.inv(T_wc), last.points_w[first])[:, 2]
            rad_arr = np.clip(
                np.maximum(0.95 * px_step * np.maximum(z_c, 0.2) / fx, 0.012),
                0.006, 0.035,
            ).astype(np.float32)
            with torch.no_grad():
                g_new.log_scales.copy_(
                    torch.as_tensor(np.log(np.stack([rad_arr, rad_arr], axis=1)), dtype=torch.float32, device=self.device)
                )
        rec.gaussians = g_new
        rec.poses[self.frame_idx] = rec.pose.copy()
        rec.pose_reliable = True
        rec.buffer.clear()

    def _recover_active_matches(
        self,
        active: list[ObjectRecord],
        observations: list[Observation],
        matches: list[tuple[int, int, float]],
        un_rec: list[int],
        un_obs: list[int],
        frame_idx: int,
    ) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
        """Re-attach fast-moving ACTIVE tracks that momentarily break 1-frame IoU/centroid gates."""
        if not un_rec or not un_obs:
            return matches, un_rec, un_obs
        proposals: list[tuple[float, int, int]] = []
        for i in un_rec:
            rec = active[i]
            if rec.state not in ACTIVE or rec.centroid_w is None:
                continue
            missed = max(1, frame_idx - rec.last_seen)
            max_dx = min(1.50, 0.35 + 0.10 * missed)
            for j in un_obs:
                obs = observations[j]
                if not obs.valid or obs.centroid_w is None:
                    continue
                dx = float(np.linalg.norm(rec.centroid_w - obs.centroid_w))
                if dx > max_dx or abs(float(rec.median_depth) - float(obs.median_depth)) > 0.60:
                    continue
                cos = None
                if rec.prototype is not None and obs.embedding is not None:
                    cos = cosine(rec.prototype, obs.embedding)
                    same_sem = (
                        rec.semantic_dist is not None
                        and obs.semantic_dist is not None
                        and float(rec.semantic_dist.max()) > 0.25
                        and float(obs.semantic_dist.max()) > 0.25
                        and int(rec.semantic_dist.argmax()) == int(obs.semantic_dist.argmax())
                    )
                    if not (cos >= 0.65 or (same_sem and cos >= 0.55)):
                        continue
                elif obs.motion_only and (
                    (rec.state == Lifecycle.DYNAMIC and missed <= 3 and dx <= 0.45)
                    or (rec.state == Lifecycle.FROZEN and missed <= 12
                        and dx <= min(1.0, 0.35 + 0.08 * missed)
                        and abs(float(rec.median_depth) - float(obs.median_depth)) <= 0.50)
                ):
                    cos = 0.60
                else:
                    continue
                score = dx / max_dx + 0.5 * (1.0 - float(cos))
                proposals.append((score, i, j))
        if not proposals:
            return matches, un_rec, un_obs
        proposals.sort()
        matched_i, matched_j = set(), set()
        new_matches = list(matches)
        for _, i, j in proposals:
            if i in matched_i or j in matched_j:
                continue
            matched_i.add(i)
            matched_j.add(j)
            new_matches.append((i, j, 0.35))
        return (
            new_matches,
            [i for i in un_rec if i not in matched_i],
            [j for j in un_obs if j not in matched_j],
        )

    def _associate_reentry(
        self, associations: list[tuple[ObjectRecord | None, Observation, float]], frame_idx: int,
    ) -> tuple[list[tuple[ObjectRecord, Observation, float]], set[int]]:
        """Try Candidate and unmatched observations on a re-entry frame at most every four frames."""
        self._reentry_registration_ms = 0.0
        self._reentry_registrations = 0
        retired = []
        if (self.enable_lifecycle and self.lifecycle_level >= 4
                and frame_idx - self._last_reentry_attempt_frame >= REENTRY_INTERVAL):
            retired = [r for r in self.records.values() if r.state in REENTRY_STATES and r.checkpoint is not None]
        # Aggregate failed trials across distinct observations so a competing observation
        # cannot erase a confirmed match from the same frame.
        failed: set[int] = set()
        assigned = []
        for rec, obs, cost in associations:
            pending = None
            if retired and (rec is None or rec.state == Lifecycle.CANDIDATE):
                reentered, pending = self._try_reentry(obs, frame_idx, retired, failed, temp_cand=rec)
                rec = reentered or rec
            if rec is None:
                rec = self._new_candidate(obs)
            if pending is not None:
                self._pending_reentry[rec.oid] = (pending.oid, frame_idx + REENTRY_INTERVAL)
            assigned.append((rec, obs, cost))
        for oid in failed:
            self.records[oid].reentry_votes = 0

        # A partial geometric match keeps its temporary Candidate pending through the
        # next eligible frame. Unrelated candidates follow the usual admission rule.
        awaiting = set()
        for rec, obs, _ in assigned:
            prior = self._pending_reentry.get(rec.oid)
            if prior is None:
                continue
            oid, deadline = prior
            target = self.records.get(oid)
            if (rec.state == Lifecycle.CANDIDATE and frame_idx < deadline and target is not None
                    and target.reentry_votes and self._reentry_gates(target, obs)):
                awaiting.add(rec.oid)
        self._pending_reentry = {oid: self._pending_reentry[oid] for oid in awaiting}
        return assigned, awaiting

    def _reentry_gates(self, rec: ObjectRecord, obs: Observation) -> bool:
        if rec.state not in REENTRY_STATES or rec.checkpoint is None:
            return False
        if not obs.valid or obs.points_w is None or obs.normals_w is None:
            return False
        if rec.state in (Lifecycle.RETIRED_MERGED, Lifecycle.RETIRED_STATICIZED):
            if obs.motion_support_3d < self.cfg.evidence.hit_geo_support:
                return False
        if rec.prototype is not None and obs.embedding is not None:
            return float(rec.prototype @ obs.embedding) >= self.cfg.association.reentry_app
        return rec.prototype is None and obs.embedding is None

    def _try_reentry(self, obs: Observation, frame_idx: int, retired: list[ObjectRecord], failed: set[int],
                     temp_cand: ObjectRecord | None = None) -> tuple[ObjectRecord | None, ObjectRecord | None]:
        """Return the confirmed record or a record with a successful partial registration."""
        cfg = self.cfg.association
        pending = None
        eligible = [r for r in retired if self._reentry_gates(r, obs)]
        if len(eligible) > 2:
            def _reentry_rank(r: ObjectRecord):
                sim = float(r.prototype @ obs.embedding) if (r.prototype is not None and obs.embedding is not None) else 0.0
                dist = (
                    float(np.linalg.norm(r.centroid_w - obs.centroid_w))
                    if (r.centroid_w is not None and obs.centroid_w is not None) else 0.0
                )
                return (-sim, dist)
            eligible.sort(key=_reentry_rank)
            eligible = eligible[:2]
        for rec in eligible:
            g_ck = rec.checkpoint["gaussians"]
            canon_w = transform(rec.checkpoint["pose"], g_ck.means.detach().cpu().numpy())
            n_w = g_ck.normals.detach().cpu().numpy() @ rec.checkpoint["pose"][:3, :3].T
            self._last_reentry_attempt_frame = frame_idx
            self._sync()
            registration_start = time.perf_counter()
            T, ok, _ = register_reentry(canon_w, n_w, obs.points_w, obs.normals_w, cfg, device=self.device)
            self._sync()
            self._reentry_registration_ms += (time.perf_counter() - registration_start) * 1000.0
            self._reentry_registrations += 1
            already_voted = getattr(rec, "_last_reentry_vote_frame", -1) == frame_idx
            if not ok:
                if not already_voted:
                    failed.add(rec.oid)
                continue
            failed.discard(rec.oid)
            if not already_voted:
                rec.reentry_votes += 1
                rec._last_reentry_vote_frame = frame_idx
            pending = pending or rec
            if rec.reentry_votes >= cfg.reentry_consecutive:
                if temp_cand is not None and temp_cand.oid != rec.oid:
                    if temp_cand.isolated_static is not None:
                        self._remove_from_static(temp_cand.isolated_static)
                    self.records.pop(temp_cand.oid, None)
                if rec.merged_static is not None:
                    self._remove_from_static(rec.merged_static)
                    rec.merged_static = None
                rec.pose = T @ rec.checkpoint["pose"]
                rec.gaussians = g_ck.to(self.device)
                rec.poses[frame_idx] = rec.pose.copy()
                rec.pose_reliable = True
                rec.last_seen = frame_idx
                rec.last_mask = obs.mask
                rec.checkpoint = None
                rec.reentry_votes = 0
                self._on_transition(rec, self.lifecycle.reenter(rec, frame_idx), None, None)
                return rec, None
        return None, pending

    def _object_pose(self, rec: ObjectRecord, obs: Observation, frame: Frame, T_cam: np.ndarray, dt: float) -> bool:
        c = self.cfg.pose
        T0 = predict_pose(rec.pose, rec.twist, dt)
        g = rec.gaussians
        mu = g.means.detach().cpu().numpy().astype(np.float64)
        n_mu_canon = g.normals.detach().cpu().numpy()
        n_mu = n_mu_canon @ T0[:3, :3].T
        mu_w = transform(T0, mu)
        Tcw = np.linalg.inv(T_cam)
        mu_cam = transform(Tcw, mu_w)
        obs_cam = transform(Tcw, obs.points_w)
        g_rgb_np = g.rgb.detach().cpu().numpy()
        j, k = fixed_correspondences(
            mu_w, n_mu, g_rgb_np,
            obs.points_w, obs.normals_w, obs.colors, c,
            mu_cam[:, 2], obs_cam[:, 2], device=self.device,
        )
        if len(j) < c.min_matches and len(mu) > 0 and obs.points_w is not None and len(obs.points_w) >= c.min_matches:
            T0_fb = rec.pose.copy()
            T0_fb[:3, 3] = obs.points_w.mean(0) - T0_fb[:3, :3] @ mu.mean(0)
            mu_w_fb = transform(T0_fb, mu)
            n_mu_fb = n_mu_canon @ T0_fb[:3, :3].T
            mu_cam_fb = transform(Tcw, mu_w_fb)
            j_fb, k_fb = fixed_correspondences(
                mu_w_fb, n_mu_fb, g_rgb_np,
                obs.points_w, obs.normals_w, obs.colors, c,
                mu_cam_fb[:, 2], obs_cam[:, 2], device=self.device,
            )
            if len(j_fb) >= c.min_matches:
                T0, mu_w, n_mu, mu_cam, j, k = T0_fb, mu_w_fb, n_mu_fb, mu_cam_fb, j_fb, k_fb

        # Occlusion-aware unmatched counters (Sec. 3.3: surfaces occluded by foreground > 3 cm nearer do not count)
        H, W = frame.depth.shape
        uv, z_c = project(mu_cam, frame.K)
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        in_img = (z_c > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        n_cam = n_mu @ Tcw[:3, :3].T
        rays = mu_cam / np.maximum(np.linalg.norm(mu_cam, axis=1, keepdims=True), 1e-6)
        front_facing = (n_cam * rays).sum(1) < 0.1
        expected_vis = np.zeros(len(mu), dtype=bool)
        if np.any(in_img & front_facing):
            cand_vis = np.flatnonzero(in_img & front_facing)
            d_fg = frame.depth[v[cand_vis], u[cand_vis]]
            not_occluded = (d_fg <= 0) | (d_fg >= z_c[cand_vis] - c.occlusion_margin_m)
            expected_vis[cand_vis[not_occluded]] = True

        matched = np.zeros(len(mu), dtype=bool)
        matched[j] = True
        dev = g.unmatched.device
        g.unmatched[torch.as_tensor(matched, device=dev)] = 0
        inc_mask = (~matched) & expected_vis
        if np.any(inc_mask):
            g.unmatched[torch.as_tensor(inc_mask, device=dev)] += 1

        if len(j) < c.min_matches:
            if len(mu) > 0 and obs.points_w is not None and len(obs.points_w) >= 8:
                rec.pose[:3, 3] = obs.points_w.mean(0) - rec.pose[:3, :3] @ mu.mean(0)
                rec.poses[self.frame_idx] = rec.pose.copy()
            rec.pose_reliable = False
            return False
        T, _ = refine_pose(T0, mu[j], obs.points_w[k], obs.normals_w[k], c)
        rec.twist = update_twist(rec.pose, T, dt)
        rec.pose = T
        rec.poses[self.frame_idx] = T.copy()
        rec.pose_reliable = True
        return True

    def _update_insert_candidates(self, rec: ObjectRecord, obs: Observation) -> None:
        """Track newly observed object surface points separated > 2 cm across >= 2 frames for Full insertion."""
        if rec.gaussians is None or obs.points_w is None or len(obs.points_w) == 0:
            return
        conf = max(obs.semantic_conf, 0.75 if not obs.motion_only else 0.70)
        if conf < self.cfg.local_opt.insert_conf:
            return
        T_ow = np.linalg.inv(rec.pose)
        pts_o = transform(T_ow, obs.points_w)
        nrm_o = obs.normals_w @ T_ow[:3, :3].T
        # Voxel downsample observed points at 1.5 cm
        vkeys = np.floor(pts_o / 0.015).astype(np.int64)
        _, first = np.unique(vkeys, axis=0, return_index=True)
        pts_o, nrm_o, col_o, vkeys = pts_o[first], nrm_o[first], obs.colors[first], vkeys[first]

        mu = rec.gaussians.means.detach()
        if len(mu) == 0:
            return
        sep = nearest_distances(pts_o, mu, device=self.device)
        novel = sep > self.cfg.local_opt.insert_sep_m
        for p, n, col, s, vk in zip(pts_o[novel], nrm_o[novel], col_o[novel], sep[novel], vkeys[novel]):
            key = (int(vk[0]), int(vk[1]), int(vk[2]))
            prev = rec.insert_candidates.get(key)
            if prev is not None and self.frame_idx - prev["last_frame"] <= 3:
                prev["pt"] = 0.5 * (prev["pt"] + p)
                prev["nrm"] = n
                prev["rgb"] = 0.5 * (prev["rgb"] + col)
                prev["sep"] = float(s)
                prev["conf"] = max(prev["conf"], float(conf))
                prev["support"] += 1
                prev["last_frame"] = self.frame_idx
            else:
                rec.insert_candidates[key] = {
                    "pt": p.astype(np.float32), "nrm": n.astype(np.float32),
                    "rgb": col.astype(np.float32), "sep": float(s),
                    "conf": float(conf), "support": 1, "last_frame": self.frame_idx,
                }
        # Prune stale candidates older than 5 frames
        stale_keys = [k for k, v in rec.insert_candidates.items() if self.frame_idx - v["last_frame"] > 5]
        for k in stale_keys:
            del rec.insert_candidates[k]

    def _visible_tiles_only(self, rec: ObjectRecord, obs: Observation, frame: Frame,
                            T_cam: np.ndarray, tiles_map: dict):
        """Lightweight visibility check for forced_full (no 15-feature computation)."""
        g = rec.gaussians
        T_oc = np.linalg.inv(T_cam) @ rec.pose
        pc = transform(T_oc, g.means.detach().cpu().numpy())
        uv, z = project(pc, frame.K)
        H, W = frame.depth.shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inimg = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        out = []
        for key, idx in tiles_map.items():
            vis = inimg[idx]
            if not vis.any():
                continue
            uu, vv = u[idx][vis], v[idx][vis]
            if float(vis.mean() * obs.mask[vv, uu].mean()) <= 0.0:
                continue
            ts = rec.tiles.setdefault(key, TileState())
            out.append((key, idx, ts, float(len(idx))))
        return out

    def _eligible_tiles(self, rec: ObjectRecord, obs: Observation, frame: Frame,
                        T_cam: np.ndarray, dt: float, aux: dict, tiles_map: dict):
        """Visible Dynamic tiles with reliable poses -> (key, idx, features, TileState, n_i)."""
        g = rec.gaussians
        means_np = g.means.detach().cpu().numpy()
        rgb_np = g.rgb.detach().cpu().numpy()
        T_oc = np.linalg.inv(T_cam) @ rec.pose
        pc = transform(T_oc, means_np)
        uv, z = project(pc, frame.K)
        H, W = frame.depth.shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inimg = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        prev_k = max([k for k in rec.poses if k < self.frame_idx], default=self.frame_idx)
        rel = np.linalg.inv(rec.poses.get(prev_k, rec.pose)) @ rec.pose
        rot, trans = rot_angle(rel), float(np.linalg.norm(rel[:3, 3]))
        out = []
        for key, idx in tiles_map.items():
            vis = inimg[idx]
            if not vis.any():
                continue
            uu, vv, zz = u[idx][vis], v[idx][vis], z[idx][vis]
            d_obs = frame.depth[vv, uu]
            occl = float(((d_obs > 0) & (d_obs < zz - self.cfg.pose.occlusion_margin_m)).mean())
            on_obj = obs.mask[vv, uu]
            visibility = float(vis.mean() * on_obj.mean())
            if visibility <= 0:
                continue
            col = rgb_np[idx][vis]
            rgb_res = float(np.abs(frame.rgb[vv, uu] - col).mean())
            depth_res = float(np.abs(np.where(d_obs > 0, d_obs - zz, 0)).mean())
            flow_res = float(aux["res_px"][vv, uu].mean())
            ts = rec.tiles.setdefault(key, TileState())
            center = np.array([uu.mean(), vv.mean()])
            duv = center - ts.last_center_px if ts.last_center_px is not None else np.zeros(2)
            ts.last_center_px = center
            feat = tile_features(rgb_res, depth_res, flow_res, duv, visibility, occl, ts, rot, trans, dt)
            out.append((key, idx, feat, ts, float(len(idx))))
        return out

    def _execute_object_tiles(self, obj_jobs: list, frame: Frame, T_cam: np.ndarray, normals_c: np.ndarray) -> None:
        """Execute all tile actions for one object, deferring topology edits until parameter updates finish."""
        rec = obj_jobs[0][0]
        g = rec.gaussians
        if g is None or len(g) == 0:
            return

        # Fast CUDA-rasterized action-partitioned execution when CUDA 2DGS backend is active
        if self.static.rasterizer.use_cuda_ext and str(g.means.device).startswith("cuda"):
            self._execute_object_tiles_cuda(rec, obj_jobs, frame, T_cam, normals_c)
            return

        T_oc_np = np.linalg.inv(T_cam) @ rec.pose
        T_oc = torch.as_tensor(T_oc_np, dtype=torch.float32, device=g.means.device)
        K = torch.as_tensor(frame.K, dtype=torch.float32, device=g.means.device)
        tsize = self.cfg.local_opt.tile_size_m

        new_chunks: list[ObjectGaussians] = []
        del_chunks: list[torch.Tensor] = []

        for _, key, idx, tiles_map, action, _ in obj_jobs:
            if action == Action.REUSE:
                continue
            tgt = self._tile_target(rec, idx, frame, T_oc_np, normals_c)
            if tgt is None:
                continue
            # 1-ring neighboring canonical tiles as frozen occlusion context
            nbr_indices = [
                tiles_map[nk]
                for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                if (dx or dy or dz) and (nk := (key[0] + dx, key[1] + dy, key[2] + dz)) in tiles_map
            ]
            ctx_idx = np.concatenate(nbr_indices) if nbr_indices else np.zeros(0, dtype=np.int64)
            ctx = self.tile_opt.prepare_context(g, ctx_idx, T_oc)

            cand = None
            if action == Action.FULL and rec.insert_candidates:
                in_tile = []
                consumed_keys = []
                for vk, entry in rec.insert_candidates.items():
                    tk = tuple(int(x) for x in np.floor(entry["pt"] / tsize).astype(np.int64))
                    if tk == key and entry["support"] >= self.cfg.local_opt.insert_support_frames:
                        in_tile.append(entry)
                        consumed_keys.append(vk)
                if in_tile:
                    cand = {
                        "pts": np.stack([e["pt"] for e in in_tile]),
                        "normals": np.stack([e["nrm"] for e in in_tile]),
                        "rgb": np.stack([e["rgb"] for e in in_tile]),
                        "sep": np.array([e["sep"] for e in in_tile]),
                        "conf": np.array([e["conf"] for e in in_tile]),
                        "support": np.array([e["support"] for e in in_tile]),
                    }
                    for vk in consumed_keys:
                        del rec.insert_candidates[vk]

            res = self.tile_opt.execute(
                action, g, torch.as_tensor(idx, dtype=torch.long, device=g.means.device),
                T_oc, K, tgt, ctx=ctx, insert_pts=cand, defer_topology=True,
            )
            if res["new_gaussians"] is not None:
                new_chunks.append(res["new_gaussians"])
            if res["delete_indices"] is not None and res["delete_indices"].numel() > 0:
                del_chunks.append(res["delete_indices"])

        # Apply deferred deletions first (on original indices), then append newly inserted Gaussians
        if del_chunks:
            del_idx = torch.unique(torch.cat(del_chunks, 0))
            keep = torch.ones(len(g), dtype=torch.bool, device=g.means.device)
            keep[del_idx] = False
            if bool(keep.any()):
                g.remove(keep)
        for ng in new_chunks:
            if len(ng) > 0:
                g.append(ng)

    def _execute_object_tiles_cuda(self, rec: ObjectRecord, obj_jobs: list, frame: Frame,
                                   T_cam: np.ndarray, normals_c: np.ndarray) -> None:
        """Partition object Gaussians by tile action (Reuse=frozen, Geometry=pose/shape only,
        Full=all params + topology) and run 4 steps on the tight active-tile camera crop via CUDA 2DGS."""
        g = rec.gaussians
        dev = g.means.device
        c = self.cfg.local_opt
        tsize = c.tile_size_m

        geo_lists, full_lists = [], []
        full_keys = set()
        for _, key, idx, _, action, _ in obj_jobs:
            if action == Action.GEOMETRY and len(idx):
                geo_lists.append(idx)
            elif action == Action.FULL and len(idx):
                full_lists.append(idx)
                full_keys.add(key)

        if not geo_lists and not full_lists:
            # Pure Reuse across all visible tiles -> zero backprop, zero Adam state, 0 ms!
            return

        geo_np = np.concatenate(geo_lists) if geo_lists else np.zeros(0, dtype=np.int64)
        full_np = np.concatenate(full_lists) if full_lists else np.zeros(0, dtype=np.int64)
        active_np = np.concatenate([geo_np, full_np])

        # Tight bounding box around ONLY the active (Geometry U Full) tiles expanded by 8 px
        T_oc_np = np.linalg.inv(T_cam) @ rec.pose
        means_act_np = g.means.detach().cpu().numpy()[active_np]
        uv, z_act = project(transform(T_oc_np, means_act_np), frame.K)
        in_front = z_act > 0.05
        if not np.any(in_front):
            return
        uv = uv[in_front]
        H, W = frame.depth.shape
        u0 = max(int(np.floor(uv[:, 0].min())) - 8, 0)
        v0 = max(int(np.floor(uv[:, 1].min())) - 8, 0)
        u1 = min(int(np.ceil(uv[:, 0].max())) + 8, W - 1)
        v1 = min(int(np.ceil(uv[:, 1].max())) + 8, H - 1)
        Hc, Wc = v1 - v0 + 1, u1 - u0 + 1
        if Hc < 8 or Wc < 8:
            return

        K_crop = frame.K.copy()
        K_crop[0, 2] -= float(u0)
        K_crop[1, 2] -= float(v0)
        # Render in object canonical frame directly by passing T_co = inv(T_oc) as camera-to-object pose!
        T_co_np = np.linalg.inv(T_oc_np)

        frozen_mask = np.ones(len(g), dtype=bool)
        frozen_mask[active_np] = False
        frz_idx = torch.as_tensor(np.flatnonzero(frozen_mask), dtype=torch.long, device=dev)
        geo_idx = torch.as_tensor(geo_np, dtype=torch.long, device=dev)
        full_idx = torch.as_tensor(full_np, dtype=torch.long, device=dev)

        groups = []
        if geo_idx.numel() > 0:
            m_g = g.means[geo_idx].detach().clone().requires_grad_(True)
            q_g = g.quats[geo_idx].detach().clone().requires_grad_(True)
            s_g = g.log_scales[geo_idx].detach().clone().requires_grad_(True)
            c_g = g.rgb[geo_idx].detach()
            o_g = g.opacity_logit[geo_idx].detach()
            groups += [
                {"params": [m_g], "lr": c.lr_center},
                {"params": [q_g], "lr": c.lr_rotation},
                {"params": [s_g], "lr": c.lr_log_scale},
            ]
        if full_idx.numel() > 0:
            m_f = g.means[full_idx].detach().clone().requires_grad_(True)
            q_f = g.quats[full_idx].detach().clone().requires_grad_(True)
            s_f = g.log_scales[full_idx].detach().clone().requires_grad_(True)
            c_f = g.rgb[full_idx].detach().clone().requires_grad_(True)
            o_f = g.opacity_logit[full_idx].detach().clone().requires_grad_(True)
            groups += [
                {"params": [m_f], "lr": c.lr_center},
                {"params": [q_f], "lr": c.lr_rotation},
                {"params": [s_f], "lr": c.lr_log_scale},
                {"params": [c_f], "lr": c.lr_rgb},
                {"params": [o_f], "lr": c.lr_opacity},
            ]

        m_frz = g.means[frz_idx].detach()
        q_frz = g.quats[frz_idx].detach()
        s_frz = g.log_scales[frz_idx].detach()
        c_frz = g.rgb[frz_idx].detach()
        o_frz = g.opacity_logit[frz_idx].detach()

        tgt_rgb = torch.as_tensor(frame.rgb[v0:v1 + 1, u0:u1 + 1], dtype=torch.float32, device=dev).clamp(0.0, 1.0)
        tgt_dep = torch.as_tensor(frame.depth[v0:v1 + 1, u0:u1 + 1], dtype=torch.float32, device=dev)
        tgt_mask = torch.as_tensor(
            (rec.last_mask[v0:v1 + 1, u0:u1 + 1] if rec.last_mask is not None else np.ones((Hc, Wc), bool)),
            dtype=torch.bool, device=dev,
        )
        tgt_nrm = torch.as_tensor(normals_c[v0:v1 + 1, u0:u1 + 1], dtype=torch.float32, device=dev)
        valid_d = tgt_mask & (tgt_dep > 0.05)
        valid_n = valid_d & (tgt_nrm.norm(dim=-1) > 0.5)

        opt = torch.optim.Adam(groups, betas=c.betas, eps=c.eps)
        lo, hi = float(np.log(c.scale_min_m)), float(np.log(c.scale_max_m))
        all_params = [p_t for gr in groups for p_t in gr["params"]]

        for _ in range(c.steps):
            opt.zero_grad(set_to_none=True)
            m_parts, q_parts, s_parts, c_parts, o_parts = [m_frz], [q_frz], [s_frz], [c_frz], [o_frz]
            scale_reg_parts = []
            if geo_idx.numel() > 0:
                m_parts.append(m_g); q_parts.append(q_g); s_parts.append(s_g); c_parts.append(c_g); o_parts.append(o_g)
                scale_reg_parts.append(torch.exp(s_g).mean())
            if full_idx.numel() > 0:
                m_parts.append(m_f); q_parts.append(q_f); s_parts.append(s_f); c_parts.append(c_f); o_parts.append(o_f)
                scale_reg_parts.append(torch.exp(s_f).mean())

            pkg = self.static.rasterizer.render(
                torch.cat(m_parts, 0), torch.cat(q_parts, 0), torch.cat(s_parts, 0),
                torch.cat(c_parts, 0), torch.cat(o_parts, 0), K_crop, T_co_np, (Hc, Wc),
            )
            m_f32 = tgt_mask.float()
            denom = m_f32.sum().clamp_min(1.0)
            l1 = ((pkg["rgb"] - tgt_rgb).abs().mean(-1) * m_f32).sum() / denom
            # Masked crop SSIM
            rgb_m = pkg["rgb"] * m_f32.unsqueeze(-1)
            tgt_m = tgt_rgb * m_f32.unsqueeze(-1)
            from .tile_opt import ssim_vec
            ss = ssim_vec(rgb_m.reshape(-1, 3), tgt_m.reshape(-1, 3), (Hc, Wc))
            if bool(valid_d.any()):
                dz = ((pkg["depth"] - tgt_dep) / c.depth_huber_scale_m)[valid_d]
                dl = F.huber_loss(dz, torch.zeros_like(dz), delta=1.0)
            else:
                dl = l1 * 0.0
            loss = c.w_rgb_l1 * l1 + c.w_ssim * (1.0 - ss) + dl
            if bool(valid_n.any()):
                vn = valid_n & (pkg["alpha"] > 0.5)
                if bool(vn.any()):
                    loss = loss + c.w_normal * (1.0 - (pkg["normal"][vn] * tgt_nrm[vn]).sum(-1).abs()).mean()
            if scale_reg_parts:
                loss = loss + c.w_scale * sum(scale_reg_parts) / len(scale_reg_parts)
            if full_idx.numel() > 0:
                op_f = torch.sigmoid(o_f)
                loss = loss + c.w_opacity * (op_f * (1.0 - op_f)).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, c.grad_clip)
            opt.step()
            with torch.no_grad():
                if geo_idx.numel() > 0:
                    q_g.copy_(F.normalize(q_g, dim=-1))
                    s_g.clamp_(lo, hi)
                if full_idx.numel() > 0:
                    q_f.copy_(F.normalize(q_f, dim=-1))
                    s_f.clamp_(lo, hi)
                    c_f.clamp_(0.0, 1.0)

        if geo_idx.numel() > 0:
            g.assign(geo_idx, means=m_g, quats=q_g, log_scales=s_g)
        if full_idx.numel() > 0:
            g.assign(full_idx, means=m_f, quats=q_f, log_scales=s_f, rgb=c_f, opacity_logit=o_f)

        # Qualified insertion & deletion ONLY on Full tiles
        if full_idx.numel() > 0:
            new_g = None
            if rec.insert_candidates:
                in_full, consumed = [], []
                for vk, entry in rec.insert_candidates.items():
                    tk = tuple(int(x) for x in np.floor(entry["pt"] / tsize).astype(np.int64))
                    if tk in full_keys and entry["support"] >= c.insert_support_frames:
                        in_full.append(entry)
                        consumed.append(vk)
                if in_full:
                    cand = {
                        "pts": np.stack([e["pt"] for e in in_full]),
                        "normals": np.stack([e["nrm"] for e in in_full]),
                        "rgb": np.stack([e["rgb"] for e in in_full]),
                        "sep": np.array([e["sep"] for e in in_full]),
                        "conf": np.array([e["conf"] for e in in_full]),
                        "support": np.array([e["support"] for e in in_full]),
                    }
                    new_g = self.tile_opt._build_inserted(cand, dev)
                    for vk in consumed:
                        del rec.insert_candidates[vk]
            del_idx = self.tile_opt._find_deleted(g, full_idx)
            if del_idx.numel() > 0:
                keep = torch.ones(len(g), dtype=torch.bool, device=dev)
                keep[del_idx] = False
                if bool(keep.any()):
                    g.remove(keep)
            if new_g is not None and len(new_g) > 0:
                g.append(new_g)

    def _tile_target(self, rec: ObjectRecord, idx: np.ndarray, frame: Frame,
                     T_oc: np.ndarray, normals_c: np.ndarray | None = None,
                     expand: int = 1) -> TileTarget | None:
        """Valid pre-action tile projection expanded by one cell (fixed before execution)."""
        means_np = rec.gaussians.means.detach().cpu().numpy()[idx]
        pc = transform(T_oc, means_np)
        uv, _ = project(pc, frame.K)
        H, W = frame.depth.shape
        u0, v0 = np.floor(uv.min(0)).astype(int) - expand * 8
        u1, v1 = np.ceil(uv.max(0)).astype(int) + expand * 8
        u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, W - 1), min(v1, H - 1)
        if u1 <= u0 or v1 <= v0:
            return None
        vv, uu = np.mgrid[v0:v1 + 1, u0:u1 + 1]
        pix = torch.as_tensor(np.stack([uu.ravel(), vv.ravel()], 1), dtype=torch.float32)
        rgb = torch.as_tensor(frame.rgb[vv, uu].reshape(-1, 3), dtype=torch.float32)
        dep = torch.as_tensor(frame.depth[vv, uu].ravel(), dtype=torch.float32)
        nrm = None
        if normals_c is not None:
            nrm = torch.as_tensor(normals_c[vv, uu].reshape(-1, 3), dtype=torch.float32)
        return TileTarget(pix, rgb, dep, nrm, (vv.shape[0], vv.shape[1]))
