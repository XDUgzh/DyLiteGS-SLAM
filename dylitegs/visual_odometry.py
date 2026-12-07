"""Sparse GPU-accelerated RootSIFT visual odometry and Schur-complement BA."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .geometry import se3_exp


class SparseVisualOdometry:
    """Hybrid RGB-D sparse feature tracker with local/global GPU Schur-complement BA."""

    def __init__(
        self,
        device: str | torch.device = "cuda",
        *,
        scale: float = 0.50,
        nfeatures: int = 750,
        contrast_threshold: float = 0.02,
        edge_threshold: int = 12,
        baseline: float = 0.12,
        z_wt: float = 2.0,
        local_win: int = 20,
        global_every: int = 15,
        max_ba_landmarks: int = 4000,
    ):
        self.device = torch.device(device)
        self.scale = float(scale)
        self.sift = cv2.SIFT_create(
            nfeatures=int(nfeatures),
            contrastThreshold=float(contrast_threshold),
            edgeThreshold=int(edge_threshold),
        )
        self.baseline = float(baseline)
        self.z_wt = float(z_wt)
        self.local_win = int(local_win)
        self.global_every = int(global_every)
        self.max_ba_landmarks = int(max_ba_landmarks)
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.reset()

    def reset(self) -> None:
        self.kf_poses: list[np.ndarray] = []
        self.kf_fidxs: list[int] = []
        self._pending_ba_deltas: tuple[np.ndarray, np.ndarray] | None = None
        self.lm_pos = np.zeros((0, 3), dtype=np.float64)
        self.lm_desc = torch.zeros((0, 128), dtype=torch.float32, device=self.device)
        self.lm_obs: list[list[tuple[int, float, float, float]]] = []
        self.last_kf_pose: np.ndarray | None = None
        self.last_kf_fidx = -999
        self._use_clahe_hint = False

        # Hold object references so Python cannot recycle ids between frames
        self._cached_rgb: np.ndarray | None = None
        self._cached_depth: np.ndarray | None = None
        self._cached_feat = None

        self._last_tracked_rgb: np.ndarray | None = None
        self._last_tracked_ok = False
        self._last_matches: dict[int, int] = {}

    def pop_ba_deltas(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return and clear pending (kf_fidxs, delta_Ts) map deformation from the latest BA."""
        deltas = self._pending_ba_deltas
        self._pending_ba_deltas = None
        return deltas


    def _extract_cached(
        self, rgb: np.ndarray, depth: np.ndarray
    ) -> tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray]:
        if self._cached_rgb is rgb and self._cached_depth is depth and self._cached_feat is not None:
            return self._cached_feat

        rgb_arr = np.asarray(rgb)
        if rgb_arr.dtype == np.uint8:
            rgb_f = rgb_arr.astype(np.float32) / 255.0
        else:
            rgb_f = rgb_arr.astype(np.float32, copy=False)
        gray_f = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
        gray8 = np.clip(np.sqrt(np.clip(gray_f, 0.0, 1.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
        H, W = gray8.shape
        sc = self.scale
        if sc < 0.999:
            small = cv2.resize(
                gray8,
                (max(8, int(round(W * sc))), max(8, int(round(H * sc)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray8
        if float(small.std()) < 18.0:
            kps, desc = (), None
        elif self._use_clahe_hint:
            kps, desc = self.sift.detectAndCompute(self._clahe.apply(small), None)
        else:
            kps, desc = self.sift.detectAndCompute(small, None)
            if not kps or len(kps) < 60:
                kps_c, desc_c = self.sift.detectAndCompute(self._clahe.apply(small), None)
                if kps_c and len(kps_c) > (len(kps) if kps else 0):
                    kps, desc = kps_c, desc_c
                    self._use_clahe_hint = True

        if not kps or desc is None or len(kps) == 0:
            feat = (
                np.zeros((0, 2), dtype=np.float64),
                torch.zeros((0, 128), dtype=torch.float32, device=self.device),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0, 2), dtype=np.int64),
            )
        else:
            pts = np.array([[kp.pt[0] / sc, kp.pt[1] / sc] for kp in kps], dtype=np.float64)
            dt = torch.as_tensor(desc, dtype=torch.float32, device=self.device)
            dt = dt / dt.sum(dim=1, keepdim=True).clamp_min(1e-7)
            dt = F.normalize(torch.sqrt(dt), dim=1)
            u = np.clip(np.round(pts[:, 0]).astype(np.int64), 0, W - 1)
            v = np.clip(np.round(pts[:, 1]).astype(np.int64), 0, H - 1)
            d = depth[v, u].astype(np.float64)
            u0, u1 = np.clip(u - 2, 0, W - 1), np.clip(u + 2, 0, W - 1)
            v0, v1 = np.clip(v - 2, 0, H - 1), np.clip(v + 2, 0, H - 1)
            d_nb = np.stack([depth[v, u0], depth[v, u1], depth[v0, u], depth[v1, u]], axis=1)
            valid_d = (
                np.isfinite(d)
                & (d > 0.15)
                & (d < 7.0)
                & np.all(np.isfinite(d_nb) & (d_nb > 0.15), axis=1)
                & (np.max(np.abs(d_nb - d[:, None]), axis=1) < 0.15)
            )
            d = np.where(valid_d, d, 0.0)
            vu = np.stack([v, u], axis=1)
            feat = (pts, dt, d, vu)

        self._cached_rgb = rgb
        self._cached_depth = depth
        self._cached_feat = feat
        return feat

    @staticmethod
    def _filter_indices(vu: np.ndarray, w_mask: np.ndarray | None) -> np.ndarray:
        n = len(vu)
        if w_mask is None or n == 0:
            return np.arange(n, dtype=np.int64)
        w_vals = w_mask[vu[:, 0], vu[:, 1]]
        keep = w_vals > 0.24
        if int(keep.sum()) < 30:
            keep = w_vals > 0.0
        return np.flatnonzero(keep)

    def _refine_pose_virtual_stereo(
        self,
        T_init: np.ndarray,
        Xw: np.ndarray,
        uv: np.ndarray,
        d: np.ndarray,
        K: np.ndarray,
        iters: int = 6,
        huber: float = 2.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        T_cw = np.linalg.inv(T_init)
        has_d = d > 0.15
        fb = fx * self.baseline
        u_r_obs = uv[:, 0] - np.where(has_d, fb / np.maximum(d, 0.15), 0.0)

        for _ in range(iters):
            R, t = T_cw[:3, :3], T_cw[:3, 3]
            Pc = Xw @ R.T + t
            z = Pc[:, 2]
            ok = z > 0.15
            if int(ok.sum()) < 8:
                break
            x, y, z_ok = Pc[ok, 0], Pc[ok, 1], z[ok]
            iz = 1.0 / z_ok
            iz2 = iz * iz
            eu = fx * x * iz + cx - uv[ok, 0]
            ev = fy * y * iz + cy - uv[ok, 1]

            N = len(x)
            Ju = np.empty((N, 6), dtype=np.float64)
            Jv = np.empty((N, 6), dtype=np.float64)
            Ju[:, 0] = fx * iz
            Ju[:, 1] = 0.0
            Ju[:, 2] = -fx * x * iz2
            Ju[:, 3] = -fx * x * y * iz2
            Ju[:, 4] = fx * (1.0 + x * x * iz2)
            Ju[:, 5] = -fx * y * iz
            Jv[:, 0] = 0.0
            Jv[:, 1] = fy * iz
            Jv[:, 2] = -fy * y * iz2
            Jv[:, 3] = -fy * (1.0 + y * y * iz2)
            Jv[:, 4] = fy * x * y * iz2
            Jv[:, 5] = fy * x * iz

            e_norm = np.sqrt(eu * eu + ev * ev + 1e-12)
            w2d = np.where(e_norm <= huber, 1.0, huber / e_norm)
            H = (Ju.T * w2d) @ Ju + (Jv.T * w2d) @ Jv
            g = Ju.T @ (w2d * eu) + Jv.T @ (w2d * ev)

            hd = has_d[ok]
            if hd.any():
                xh, yh, zh = x[hd], y[hd], z_ok[hd]
                izh = 1.0 / zh
                iz2h = izh * izh
                er = fx * xh * izh + cx - fb * izh - u_r_obs[ok][hd]
                Jur = Ju[hd].copy()
                f_iz2 = fb * iz2h
                Jur[:, 2] += f_iz2
                Jur[:, 3] += f_iz2 * yh
                Jur[:, 4] -= f_iz2 * xh
                wr = np.where(np.abs(er) <= huber, 1.0, huber / np.maximum(np.abs(er), 1e-12)) * self.z_wt
                H += (Jur.T * wr) @ Jur
                g += Jur.T @ (wr * er)

            H[np.diag_indices(6)] += 1e-4 * max(1.0, float(np.mean(np.diag(H))))
            try:
                dx = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(dx).all():
                break
            T_cw = se3_exp(dx) @ T_cw
            if float(np.linalg.norm(dx)) < 1e-5:
                break

        R, t = T_cw[:3, :3], T_cw[:3, 3]
        Pc = Xw @ R.T + t
        z = np.maximum(Pc[:, 2], 1e-6)
        err = np.hypot(fx * Pc[:, 0] / z + cx - uv[:, 0], fy * Pc[:, 1] / z + cy - uv[:, 1])
        return np.linalg.inv(T_cw), err, Pc[:, 2] > 0.15

    @torch.no_grad()
    def track(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        T_pred: np.ndarray,
        w_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, int]:
        self._last_tracked_rgb = rgb
        self._last_tracked_ok = False
        self._last_matches = {}

        pts, desc, d, vu = self._extract_cached(rgb, depth)
        if len(self.kf_poses) == 0 or len(self.lm_pos) < 15 or len(pts) < 15:
            return None, 0

        sel = self._filter_indices(vu, w_mask)
        if len(sel) < 15:
            return None, 0

        pts_s = pts[sel]
        d_s = d[sel]
        desc_s = desc[torch.as_tensor(sel, dtype=torch.long, device=self.device)]

        H_img, W_img = depth.shape
        T_cw = np.linalg.inv(T_pred)
        Pc = self.lm_pos @ T_cw[:3, :3].T + T_cw[:3, 3]
        z = Pc[:, 2]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        u_p = fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx
        v_p = fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy
        vis = np.flatnonzero(
            (z > 0.15) & (z < 8.0)
            & (u_p > -80.0) & (u_p < W_img + 80.0)
            & (v_p > -80.0) & (v_p < H_img + 80.0)
        )
        if len(vis) < 15:
            return None, 0

        vis_t = torch.as_tensor(vis, dtype=torch.long, device=self.device)
        sim = desc_s @ self.lm_desc[vis_t].T
        top2_val, top2_idx = torch.topk(sim, k=min(2, sim.shape[1]), dim=1)
        best_s = top2_val[:, 0]
        second_s = top2_val[:, 1] if sim.shape[1] >= 2 else torch.zeros_like(best_s)
        best_j = top2_idx[:, 0]
        cur_ids = torch.arange(len(sel), device=self.device)
        rev_best = sim.argmax(dim=0)
        good1 = (
            (best_s > 0.72)
            & ((1.0 - best_s) < 0.68 * (1.0 - second_s).clamp_min(1e-6))
            & (rev_best[best_j] == cur_ids)
        )
        ci = cur_ids[good1].cpu().numpy()
        li = vis[best_j[good1].cpu().numpy()]
        if len(ci) < 12:
            return None, 0

        cv2.setRNGSeed(0)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            self.lm_pos[li].astype(np.float64),
            pts_s[ci].astype(np.float64),
            K.astype(np.float64),
            None,
            iterationsCount=200,
            reprojectionError=3.5,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inl is None or len(inl) < 12:
            return None, 0
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(
            self.lm_pos[li[inl]].astype(np.float64),
            pts_s[ci[inl]].astype(np.float64),
            K.astype(np.float64),
            None,
            rvec,
            tvec,
        )
        R_cw, _ = cv2.Rodrigues(rvec)
        T_cw_est = np.eye(4, dtype=np.float64)
        T_cw_est[:3, :3] = R_cw
        T_cw_est[:3, 3] = tvec.ravel()
        T_est = np.linalg.inv(T_cw_est)

        # Pass 2: GPU SearchByProjection within 10px radius
        Pc2 = self.lm_pos[vis] @ R_cw.T + tvec.ravel()
        z2 = Pc2[:, 2]
        u2 = fx * Pc2[:, 0] / np.maximum(z2, 1e-6) + cx
        v2 = fy * Pc2[:, 1] / np.maximum(z2, 1e-6) + cy
        uv_proj = torch.as_tensor(np.stack([u2, v2], axis=1), dtype=torch.float32, device=self.device)
        uv_cur = torch.as_tensor(pts_s, dtype=torch.float32, device=self.device)
        dist2 = torch.cdist(uv_cur, uv_proj)
        valid_proj = (dist2 < 10.0) & (torch.as_tensor(z2 > 0.15, device=self.device)[None, :])
        sim_masked = torch.where(valid_proj, sim, torch.full_like(sim, -1.0))
        bval, bidx = sim_masked.max(dim=1)
        _, bidx_lm = sim_masked.max(dim=0)
        good2 = (bval > 0.72) & (bidx_lm[bidx] == cur_ids)
        ci2 = cur_ids[good2].cpu().numpy()
        li2 = vis[bidx[good2].cpu().numpy()]

        final_T: np.ndarray | None = None
        final_ci = np.empty(0, dtype=np.int64)
        final_li = np.empty(0, dtype=np.int64)

        if len(ci2) >= 15:
            T_ref, err, pos_z = self._refine_pose_virtual_stereo(
                T_est, self.lm_pos[li2], pts_s[ci2], d_s[ci2], K, iters=6, huber=2.5,
            )
            keep = pos_z & (err < 3.5)
            if int(keep.sum()) >= 15:
                T_ref2, err2, pos_z2 = self._refine_pose_virtual_stereo(
                    T_ref, self.lm_pos[li2[keep]], pts_s[ci2[keep]], d_s[ci2[keep]], K, iters=6, huber=2.0,
                )
                keep2 = pos_z2 & (err2 < 3.0)
                if int(keep2.sum()) >= 15 and np.isfinite(T_ref2).all():
                    final_T = T_ref2
                    final_ci = ci2[keep][keep2]
                    final_li = li2[keep][keep2]

        if final_T is None:
            T_ref, err, pos_z = self._refine_pose_virtual_stereo(
                T_est, self.lm_pos[li[inl]], pts_s[ci[inl]], d_s[ci[inl]], K, iters=6, huber=2.5,
            )
            keep = pos_z & (err < 3.5)
            if int(keep.sum()) >= 15 and np.isfinite(T_ref).all():
                final_T = T_ref
                final_ci = ci[inl][keep]
                final_li = li[inl][keep]

        if final_T is None or not np.isfinite(final_T).all():
            return None, 0

        full_ci = sel[final_ci]
        self._last_tracked_ok = True
        self._last_matches = dict(zip(full_ci.tolist(), final_li.tolist()))
        return final_T, len(full_ci)

    @torch.no_grad()
    def commit_frame(
        self,
        frame_idx: int,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        T_wc: np.ndarray,
        w_map: np.ndarray | None = None,
    ) -> bool:
        pts, desc, d, vu = self._extract_cached(rgb, depth)
        sel = self._filter_indices(vu, w_map)
        sel_set = set(sel.tolist())

        tracked_ok = (self._last_tracked_rgb is rgb) and self._last_tracked_ok
        raw_matches = self._last_matches if tracked_ok else {}
        matches = {ci: li for ci, li in raw_matches.items() if ci in sel_set}

        if self.last_kf_pose is not None:
            gap = int(frame_idx) - self.last_kf_fidx
            if len(self.lm_pos) < 15:
                if int((d[sel] > 0.15).sum()) < 20:
                    return False
            elif gap < 4:
                return False
            elif not tracked_ok:
                if gap < 10 or int((d[sel] > 0.15).sum()) < 20:
                    return False
            else:
                dT = np.linalg.inv(self.last_kf_pose) @ T_wc
                trans = float(np.linalg.norm(dT[:3, 3]))
                ang = float(np.rad2deg(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
                if len(matches) >= 90 and trans < 0.09 and ang < 6.0 and gap < 15:
                    return False
                if len(matches) >= 50 and trans < 0.04 and ang < 3.0 and gap < 10:
                    return False
        else:
            if len(sel) == 0:
                return False

        kf_id = len(self.kf_poses)
        self.kf_poses.append(T_wc.copy())
        self.kf_fidxs.append(int(frame_idx))
        self.last_kf_pose = T_wc.copy()
        self.last_kf_fidx = int(frame_idx)

        for ci, li in matches.items():
            self.lm_obs[li].append((kf_id, float(pts[ci, 0]), float(pts[ci, 1]), float(d[ci])))

        matched_c = set(matches.keys())
        new_c = [i for i in sel.tolist() if i not in matched_c and d[i] > 0.15]
        if new_c:
            idx_arr = np.array(new_c, dtype=np.int64)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            z = d[idx_arr]
            Pc = np.stack([(pts[idx_arr, 0] - cx) * z / fx, (pts[idx_arr, 1] - cy) * z / fy, z], axis=1)
            Pw = Pc @ T_wc[:3, :3].T + T_wc[:3, 3]
            self.lm_pos = np.vstack([self.lm_pos, Pw]) if len(self.lm_pos) else Pw
            new_d = desc[torch.as_tensor(idx_arr, dtype=torch.long, device=self.device)]
            self.lm_desc = torch.cat([self.lm_desc, new_d], dim=0) if len(self.lm_desc) else new_d
            for k in idx_arr:
                self.lm_obs.append([(kf_id, float(pts[k, 0]), float(pts[k, 1]), float(d[k]))])

        if kf_id >= 2 and tracked_ok:
            self._run_ba(K, global_ba=(kf_id % self.global_every == 0), iters=6)
        return True

    @torch.no_grad()
    def _run_ba(self, K: np.ndarray, global_ba: bool = False, iters: int = 6) -> None:
        n_kf = len(self.kf_poses)
        if global_ba or n_kf <= self.local_win:
            opt_kfs = list(range(1, n_kf))
        else:
            opt_kfs = list(range(n_kf - self.local_win, n_kf))
        n_opt = len(opt_kfs)
        if n_opt == 0:
            return
        opt_set = set(opt_kfs)
        kf_to_slot = {k: i for i, k in enumerate(opt_kfs)}

        cand_lms = [
            (len(olist), li)
            for li, olist in enumerate(self.lm_obs)
            if len(olist) >= 2 and any(k in opt_set for k, _, _, _ in olist)
        ]
        if len(cand_lms) > self.max_ba_landmarks:
            cand_lms.sort(key=lambda x: (-x[0], x[1]))
            cand_lms = cand_lms[: self.max_ba_landmarks]
        lm_ids = [li for _, li in cand_lms]
        n_lm = len(lm_ids)
        if n_lm < 10:
            return

        obs_kf, obs_lm, obs_u, obs_v, obs_d = [], [], [], [], []
        for slot_l, li in enumerate(lm_ids):
            for k, u, v, dd in self.lm_obs[li]:
                obs_kf.append(k)
                obs_lm.append(slot_l)
                obs_u.append(u)
                obs_v.append(v)
                obs_d.append(dd)

        dev = self.device
        old_poses = [T.copy() for T in self.kf_poses]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        fb = fx * self.baseline
        T_cw_all = torch.as_tensor(
            np.stack([np.linalg.inv(T) for T in self.kf_poses], axis=0),
            dtype=torch.float64,
            device=dev,
        )
        X_lm = torch.as_tensor(self.lm_pos[lm_ids], dtype=torch.float64, device=dev)
        okf_t = torch.as_tensor(obs_kf, dtype=torch.long, device=dev)
        oslot_t = torch.as_tensor([kf_to_slot.get(k, -1) for k in obs_kf], dtype=torch.long, device=dev)
        olm_t = torch.as_tensor(obs_lm, dtype=torch.long, device=dev)
        ou_t = torch.as_tensor(obs_u, dtype=torch.float64, device=dev)
        ov_t = torch.as_tensor(obs_v, dtype=torch.float64, device=dev)
        od_t = torch.as_tensor(obs_d, dtype=torch.float64, device=dev)
        has_d = od_t > 0.15
        our_t = ou_t - torch.where(has_d, fb / od_t.clamp_min(0.15), torch.zeros_like(od_t))

        huber = 2.5
        lam = 1e-3
        opt_idx_obs = torch.nonzero(oslot_t >= 0, as_tuple=False).squeeze(1)
        if len(opt_idx_obs) == 0:
            return
        sl = oslot_t[opt_idx_obs]
        lm_opt = olm_t[opt_idx_obs]
        eye3 = torch.eye(3, dtype=torch.float64, device=dev)

        for _ in range(iters):
            R = T_cw_all[okf_t, :3, :3]
            t = T_cw_all[okf_t, :3, 3]
            P = torch.bmm(R, X_lm[olm_t].unsqueeze(-1)).squeeze(-1) + t
            x, y, z = P[:, 0], P[:, 1], P[:, 2]
            ok = z > 0.15
            iz = torch.where(ok, 1.0 / z.clamp_min(0.15), torch.zeros_like(z))
            iz2 = iz * iz
            eu = fx * x * iz + cx - ou_t
            ev = fy * y * iz + cy - ov_t
            e_n = torch.sqrt(eu * eu + ev * ev + 1e-12)
            w2 = torch.where(ok, torch.where(e_n <= huber, torch.ones_like(e_n), huber / e_n), torch.zeros_like(e_n))

            zero = torch.zeros_like(x)
            Ju = torch.stack(
                [fx * iz, zero, -fx * x * iz2, -fx * x * y * iz2, fx * (1.0 + x * x * iz2), -fx * y * iz], dim=1
            )
            Jv = torch.stack(
                [zero, fy * iz, -fy * y * iz2, -fy * (1.0 + y * y * iz2), fy * x * y * iz2, fy * x * iz], dim=1
            )
            Jpu = torch.bmm(torch.stack([fx * iz, zero, -fx * x * iz2], dim=1).unsqueeze(1), R).squeeze(1)
            Jpv = torch.bmm(torch.stack([zero, fy * iz, -fy * y * iz2], dim=1).unsqueeze(1), R).squeeze(1)

            er = fx * x * iz + cx - fb * iz - our_t
            wr = torch.where(
                ok & has_d,
                torch.where(er.abs() <= huber, torch.ones_like(er), huber / er.abs().clamp_min(1e-12)) * self.z_wt,
                torch.zeros_like(er),
            )
            f_iz2 = fb * iz2
            Jur = Ju.clone()
            Jur[:, 2] += f_iz2
            Jur[:, 3] += f_iz2 * y
            Jur[:, 4] -= f_iz2 * x
            Jpur = torch.bmm(torch.stack([fx * iz, zero, (-fx * x + fb) * iz2], dim=1).unsqueeze(1), R).squeeze(1)

            H_pp = torch.zeros((n_opt, 6, 6), dtype=torch.float64, device=dev)
            g_p = torch.zeros((n_opt, 6), dtype=torch.float64, device=dev)
            Jo_u, Jo_v, Jo_r = Ju[opt_idx_obs], Jv[opt_idx_obs], Jur[opt_idx_obs]
            w2o, wro = w2[opt_idx_obs], wr[opt_idx_obs]
            H_pp.index_add_(
                0,
                sl,
                Jo_u.unsqueeze(2) * (Jo_u * w2o[:, None]).unsqueeze(1)
                + Jo_v.unsqueeze(2) * (Jo_v * w2o[:, None]).unsqueeze(1)
                + Jo_r.unsqueeze(2) * (Jo_r * wro[:, None]).unsqueeze(1),
            )
            g_p.index_add_(
                0,
                sl,
                Jo_u * (w2o * eu[opt_idx_obs])[:, None]
                + Jo_v * (w2o * ev[opt_idx_obs])[:, None]
                + Jo_r * (wro * er[opt_idx_obs])[:, None],
            )

            H_ll = torch.zeros((n_lm, 3, 3), dtype=torch.float64, device=dev)
            g_l = torch.zeros((n_lm, 3), dtype=torch.float64, device=dev)
            H_ll.index_add_(
                0,
                olm_t,
                Jpu.unsqueeze(2) * (Jpu * w2[:, None]).unsqueeze(1)
                + Jpv.unsqueeze(2) * (Jpv * w2[:, None]).unsqueeze(1)
                + Jpur.unsqueeze(2) * (Jpur * wr[:, None]).unsqueeze(1),
            )
            g_l.index_add_(
                0,
                olm_t,
                Jpu * (w2 * eu)[:, None] + Jpv * (w2 * ev)[:, None] + Jpur * (wr * er)[:, None],
            )
            H_ll = H_ll + (lam * H_ll.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1.0))[:, None, None] * eye3
            H_ll_inv = torch.linalg.inv(H_ll)

            H_pl_o = (
                Jo_u.unsqueeze(2) * (Jpu[opt_idx_obs] * w2o[:, None]).unsqueeze(1)
                + Jo_v.unsqueeze(2) * (Jpv[opt_idx_obs] * w2o[:, None]).unsqueeze(1)
                + Jo_r.unsqueeze(2) * (Jpur[opt_idx_obs] * wro[:, None]).unsqueeze(1)
            )
            Y_o = torch.bmm(H_pl_o, H_ll_inv[lm_opt])
            B = torch.zeros((n_opt, n_lm, 6, 3), dtype=torch.float64, device=dev)
            B[sl, lm_opt] += H_pl_o
            B_mat = B.permute(0, 2, 1, 3).reshape(n_opt * 6, n_lm * 3)
            Y = torch.zeros((n_opt, n_lm, 6, 3), dtype=torch.float64, device=dev)
            Y[sl, lm_opt] += Y_o
            Y_mat = Y.permute(0, 2, 1, 3).reshape(n_opt * 6, n_lm * 3)

            S = torch.zeros((n_opt * 6, n_opt * 6), dtype=torch.float64, device=dev)
            for i_opt in range(n_opt):
                S[6 * i_opt : 6 * i_opt + 6, 6 * i_opt : 6 * i_opt + 6] = H_pp[i_opt]
            S = S - Y_mat @ B_mat.T
            S = S + torch.diag(lam * S.diagonal().clamp_min(1.0))
            rhs = -g_p.reshape(-1) + Y_mat @ g_l.reshape(-1)
            dx_p, info = torch.linalg.solve_ex(S, rhs)
            if int(info) != 0 or not torch.isfinite(dx_p).all():
                break
            dx_l = -torch.bmm(H_ll_inv, (g_l.reshape(-1) + B_mat.T @ dx_p).reshape(n_lm, 3, 1)).squeeze(-1)
            dx_p_np = dx_p.reshape(n_opt, 6).cpu().numpy()
            for slot_i, k_id in enumerate(opt_kfs):
                T_cw_all[k_id] = torch.as_tensor(se3_exp(dx_p_np[slot_i]), dtype=torch.float64, device=dev) @ T_cw_all[k_id]
            X_lm = X_lm + dx_l
            if float(dx_p.norm().item()) < 1e-4:
                break

        T_cw_np = T_cw_all.cpu().numpy()
        for k_id in opt_kfs:
            self.kf_poses[k_id] = np.linalg.inv(T_cw_np[k_id])
        self.lm_pos[lm_ids] = X_lm.cpu().numpy()
        self.last_kf_pose = self.kf_poses[-1].copy()

        delta_Ts = np.stack([self.kf_poses[k] @ np.linalg.inv(old_poses[k]) for k in range(n_kf)], axis=0)
        max_dt = max(float(np.linalg.norm(delta_Ts[k, :3, 3])) for k in opt_kfs)
        max_dr = max(
            float(np.arccos(np.clip((np.trace(delta_Ts[k, :3, :3]) - 1.0) * 0.5, -1.0, 1.0)))
            for k in opt_kfs
        )
        if max_dt > 0.005 or max_dr > 0.005:
            self._pending_ba_deltas = (np.asarray(self.kf_fidxs, dtype=np.int64), delta_Ts)
