"""PCP-S0 low-level controller for the spray task (interpretable, non-neural).

Skills seen in the play data: reach -> grasp -> carry (lift) -> press (thumb/finger presses the actuator) ->
carry/press (spray sweep with the actuator held down). The bottle is an upright, axisymmetric spray can.

Per call (every 10 control steps, 40-step chunk returned):
  1. propagate the object estimate (feature state) with our own previous command chunk (the measured
     wrist at this call ~= command index `lag` of the previous chunk, fitted from data);
  2. while the object is not yet in hand, detect the bottle in depth (hand-template subtraction,
     top-of-bottle point, bottle axis) and fuse it with the propagated estimate (gated);
  3. perceived contact pose T* = object pose (top point o, axis u) composed with the demonstrated
     contact pose relative to the object (o_c, u_c); progress (contact clock) by matching the current
     wrist pose against the demonstrated approach path expressed in the contact frame;
  4. wrist chunk = blend(upstream, demonstration approach re-anchored at T*), weight w ramps without
     jumps; w=1 during grasp with a valid estimate, ramps in during the last ~2 s of reach, 0 in
     free motion / carry / press (upstream is reliable there);
  5. finger chunk from the demonstrated finger program indexed by the contact clock (pre-shape,
     closure, squeeze), press program (press joints only), release ramp.

Feedback round 2 (press): the press no longer stops at the first sign of contact. The press finger keeps pushing
along the demonstrated press-down direction (joint 1 up, joint 16 down, joint 11 to its limit) until the measured
press effort (command-minus-measured on the effort joints) reaches the level seen with the actuator fully down in
the demonstrations AND the finger has stopped moving (end stop), with a larger travel budget; it never retracts.

Feedback round 1 (press): the press target of the press finger (joints 1, 6, 11, 16) is retrieved from the
demonstration whose hold finger angles (joints blocked by the can = how the can sits in the hand) are most similar
(medoid of the 3 nearest), instead of the demo-median press. After the press motion the controller checks the load
signature seen in every demonstration (press finger lags its command: the actuator is pushed down and held); if it is
missing it presses further along the demonstrated press direction in bounded steps, and it holds the press until
release.
"""
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.signal import savgol_filter

from features import DepthFeatures

CHUNK, EXEC = 40, 10


def _rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-9:
        return R.identity()
    return R.from_rotvec(v / s * np.arctan2(s, c))


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class SprayS0Policy:
    def __init__(self, bundle_dir):
        b = str(bundle_dir)
        p = np.load(os.path.join(b, 'params.npz'))
        self.cfg = json.load(open(os.path.join(b, 'config.json')))
        calib = json.load(open(os.path.join(b, 'calibration.json')))
        self.u_prior = p['u_prior']; self.u_c = p['u_c']; self.o_c = p['o_c']
        self.toffs = p['tmpl_offsets'].astype(np.float64); self.tpos = p['tmpl_pos']; self.trv = p['tmpl_rotvec']
        self.F_open = p['F_open']; self.coffs = p['F_contact_offsets'].astype(np.float64); self.F_contact = p['F_contact']
        self.poffs = p['press_offsets'].astype(np.float64); self.press_delta = p['press_delta']
        self.lag = float(p['lag']); self.grasp_to_close = float(p['grasp_to_close'])
        self.fmin = p['finger_min']; self.fmax = p['finger_max']
        self.q_bias = p['q_bias']
        self.press_joints = np.asarray(p['press_joints'], int)
        self.blocked_joints = np.asarray(p['blocked_joints'], int)
        self.lib_feat = np.asarray(p['press_lib_feat'], np.float64)
        self.lib_target = np.asarray(p['press_lib_target'], np.float64)
        self.lib_ids = np.asarray(p['press_lib_ids'])
        self.lib_sd = self.lib_feat.std(0) + 1e-6
        self.press_rate = float(p['press_rate'])
        self.gap_thr = np.asarray(p['press_gap_thr'], np.float64)
        # joints whose loaded gap separates from the free gap (discriminative load signature)
        self.load_mask = (np.asarray(p['press_gap_load_p5']) - np.asarray(p['press_gap_free'])) >= 0.01
        self.eff_idx = np.array([int(np.where(self.press_joints == j)[0][0]) for j in p['press_effort_joints']], int)
        self.effort_free = float(p['press_effort_free'])
        self.effort_bottom = np.asarray(p['press_effort_bottom'], np.float64)   # p5, p50, p95 with actuator down
        self.down_dir = np.asarray(p['press_down_dir'], np.float64)
        self.lib_median_target = np.median(self.lib_target, 0)
        self.block_joints = np.asarray(self.cfg['block_joints'], int)
        self.feat = DepthFeatures(calib, p['hand_template'], self.u_prior)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.prev = None            # previous output chunk
        self.obj = None             # feature state: o, u (wrist frame), age (frames), n_obs, strikes
        self.clock = None           # contact clock at this call (frames rel. closure onset), None = unknown
        self.closed = False         # closure committed
        self.pressed = False
        self.press_clock = None
        self.press_target = None      # retrieved absolute press-joint targets
        self.press_cmd = None         # press-joint command at the end of the executed part of the last chunk
        self.press_dir = None
        self.press_extra = 0.0
        self.press_loaded = None      # None = unknown, True = load signature present, False = missing
        self.press_source = None
        self.press_state = None       # 'pushing' / 'down' / 'limit'
        self.press_q_last = None
        self.release_from = None
        self.grasp_clock = None     # frames since the grasp label was first seen
        self.open_offset = None     # per-episode open-hand offset (from the first measured finger angles)
        self.w_prev = 0.0
        self.w_contact = 1.0
        self.R_contact = None
        self.calls = 0
        self.last_skill = None
        self.motion_override = None   # only set by offline evaluation harnesses
        self.diag = {}

    # ------------------------------------------------------------------ helpers
    def _tmpl(self, o):
        o = np.clip(np.asarray(o, np.float64), self.toffs[0], self.toffs[-1])
        pos = np.stack([np.interp(o, self.toffs, self.tpos[:, i]) for i in range(3)], -1)
        rv = np.stack([np.interp(o, self.toffs, self.trv[:, i]) for i in range(3)], -1)
        return pos, rv

    def _fingers_contact(self, c):
        c = np.clip(np.asarray(c, np.float64), self.coffs[0], self.coffs[-1])
        return np.stack([np.interp(c, self.coffs, self.F_contact[:, i]) for i in range(self.F_contact.shape[1])], -1)

    def _press(self, k):
        k = np.clip(np.asarray(k, np.float64), self.poffs[0], self.poffs[-1])
        return np.stack([np.interp(k, self.poffs, self.press_delta[:, i]) for i in range(self.press_delta.shape[1])], -1)

    def _prev_pose_at(self, idx):
        t = self.prev['translation']; r = self.prev['rotvec']
        i0 = int(np.floor(idx)); f = idx - i0; i1 = min(i0 + 1, CHUNK - 1)
        pos = (1 - f) * t[i0] + f * t[i1]
        rot = R.from_rotvec(r[i0]) if f < 1e-6 else \
            R.from_rotvec((1 - f) * r[i0] + f * r[i1])
        return pos, rot

    def _clean_upstream(self, ut, ur, skill='carry'):
        ut = np.array(ut, np.float64); ur = np.array(ur, np.float64)
        bad = ~(np.isfinite(ut).all(1) & np.isfinite(ur).all(1))
        if bad.all():
            ut[:] = 0.0; ur[:] = 0.0
        elif bad.any():
            good = np.where(~bad)[0]
            for a in (ut, ur):
                for i in range(3):
                    a[:, i] = np.interp(np.arange(CHUNK), good, a[good, i])
        # smooth only if the plan is noisy (clean plans pass through unchanged)
        sm_t = savgol_filter(ut, 9, 2, axis=0, mode='interp')
        sm_r = savgol_filter(ur, 9, 2, axis=0, mode='interp')
        noise = float(np.sqrt(np.mean(np.sum((ut - sm_t) ** 2, 1))))
        nrot = float(np.sqrt(np.mean(np.sum((ur - sm_r) ** 2, 1))))
        self.diag['upstream_noise_m'] = noise
        thr_p = self.cfg['noise_pos_m'].get(skill, 0.004); thr_r = self.cfg['noise_rot_rad'].get(skill, 0.02)
        if noise > thr_p or nrot > thr_r:
            return sm_t, sm_r, True
        return ut, ur, False

    # ------------------------------------------------------------------ perception / feature state
    def _update_object(self, depth, allow_detect):
        cfg = self.cfg
        if self.obj is not None and self.prev is not None:
            mp, mr = self._prev_pose_at(self.lag)
            if self.motion_override is not None:   # offline evaluation only
                mp, mr = self.motion_override
            inv = mr.inv()
            self.obj['o'] = inv.apply(self.obj['o'] - mp)
            self.obj['u'] = inv.apply(self.obj['u'])
            self.obj['age'] += EXEC
            if self.R_contact is not None:
                self.R_contact = inv * self.R_contact
        det = None
        if allow_detect:
            f = self.feat(depth, u_hint=None if self.obj is None else self.obj['u'])
            self.diag['det_px'] = f.get('n_px', 0)
            if f['ok']:
                det = f
        self.diag['detected'] = det is not None
        if det is None:
            return
        o_d = det['top']; u_d = det.get('u')
        if u_d is not None:
            a_prior = np.degrees(np.arccos(np.clip(u_d @ self.u_prior, -1, 1)))
            a_prop = 180.0 if (self.obj is None or self.obj['n_u'] == 0) else \
                np.degrees(np.arccos(np.clip(u_d @ self.obj['u'], -1, 1)))
            if a_prop > cfg['u_gate_deg'] and a_prior > cfg['u_gate_init_deg']:
                u_d = None                 # implausible axis (dome / finger normals): keep the estimate
            elif a_prop > cfg['u_gate_deg'] and self.obj is not None:
                self.obj['n_u'] = 0        # propagated axis drifted, detection agrees with the demos: re-anchor
        self.diag['u_used'] = u_d is not None
        if self.obj is None:
            self.obj = dict(o=o_d.copy(), u=(u_d if u_d is not None else self.u_prior.copy()), age=0, n_obs=1,
                            n_u=int(u_d is not None), strikes=0)
            return
        innov = float(np.linalg.norm(o_d - self.obj['o']))
        self.diag['innovation_m'] = innov
        near = self.clock is not None and self.clock > -8
        strong = det['n_px'] >= cfg['strong_px'] and det['n_top'] >= 50
        if near and self.obj['n_obs'] >= 3:
            accept = innov < cfg['gate_near_m']
        else:
            accept = innov < cfg['gate_m'] or strong or self.obj['age'] > cfg['stale_frames']
        if accept:
            a = cfg['alpha_pos']
            self.obj['o'] = self.obj['o'] + a * (o_d - self.obj['o'])
            self.obj['age'] = 0; self.obj['n_obs'] += 1; self.obj['strikes'] = 0
            if u_d is not None:
                au = cfg['alpha_u'] if self.obj['n_u'] > 0 else 1.0
                u = self.obj['u'] + au * (u_d - self.obj['u'])
                self.obj['u'] = u / np.linalg.norm(u); self.obj['n_u'] += 1
        else:
            self.obj['strikes'] += 1

    def _target(self, R_star=None):
        """Perceived contact pose relative to the current wrist + measured progress.
        Default orientation: minimal rotation that puts the perceived bottle axis where the demos had it."""
        o, u = self.obj['o'], self.obj['u']
        Rs = _rot_between(self.u_c, u) if R_star is None else R_star
        ps = o - Rs.apply(self.o_c)
        x_cur = Rs.inv().apply(-ps)
        sel = self.toffs <= 0
        d = np.linalg.norm(self.tpos[sel] - x_cur, axis=1)
        i = int(np.argmin(d))
        o_now = float(self.toffs[sel][i])
        return Rs, ps, x_cur, o_now, float(d[i])

    def _arbitrate_orientation(self, ur, clock):
        """Contact orientation. 'tilt' mode: keep the upstream orientation at the expected contact step, but if the
        bottle-axis direction it implies disagrees with the perceived axis beyond a deadband, rotate it minimally so
        the perceived axis sits where the demos had it (rotation about the bottle axis is free: the can is
        axisymmetric). 'full' mode: blend between upstream and the perception-only orientation (minimal rotation
        from the current wrist) by the full rotation disagreement."""
        cfg = self.cfg
        jc = int(np.clip(-clock, 0, CHUNK - 1))
        R_up = R.from_rotvec(ur[jc])
        if cfg.get('orient_mode', 'tilt') == 'tilt':
            tilt_up = R_up.apply(self.u_c)
            u = self.obj['u']
            delta = float(np.degrees(np.arccos(np.clip(tilt_up @ u, -1, 1))))
            k = float(_smoothstep((delta - cfg['tilt_agree_deg']) / (cfg['tilt_disagree_deg'] - cfg['tilt_agree_deg'])))
            Q = _rot_between(tilt_up, u)
            self.diag.update(orientation_disagreement_deg=delta, orientation_correction=k)
            return R.from_rotvec(k * Q.as_rotvec()) * R_up
        R_pc = _rot_between(self.u_c, self.obj['u'])
        delta = float(np.degrees((R_up.inv() * R_pc).magnitude()))
        k = float(_smoothstep((delta - cfg['tilt_agree_deg']) / (cfg['tilt_disagree_deg'] - cfg['tilt_agree_deg'])))
        self.diag.update(orientation_disagreement_deg=delta, orientation_correction=k)
        return R_up * R.from_rotvec(k * (R_up.inv() * R_pc).as_rotvec())

    def _start_press(self, fq):
        """Retrieve the press target from the demonstrations with the most similar hold (blocked-joint angles)."""
        cfg = self.cfg
        pj = self.press_joints
        f = fq[self.blocked_joints]
        d = np.linalg.norm((self.lib_feat - f[None]) / self.lib_sd[None], axis=1)
        nn = np.argsort(d)[:int(cfg['press_knn'])]
        T = self.lib_target[nn]
        # medoid: an actually demonstrated press configuration, not an average of incompatible ones
        med = int(nn[np.argmin(np.abs(T[:, None, :] - T[None, :, :]).sum(axis=(1, 2)))])
        self.press_target = self.lib_target[med].copy()
        self.press_source = int(self.lib_ids[med])
        if self.prev is not None:
            start = self.prev['finger_q'][EXEC - 1][pj].copy()
        else:
            start = self._fingers_contact(np.array([self.clock if self.clock is not None else 60.0]))[0][pj]
        self.press_cmd = start
        self.press_dir = self.down_dir.copy()
        # never start shallower (along the press-down direction) than the median demonstrated press; lateral
        # placement (joint 6 etc.) stays the retrieved one
        dn = self.down_dir / max(np.linalg.norm(self.down_dir), 1e-9)
        deficit = float((self.lib_median_target - self.press_target) @ dn)
        if deficit > 0:
            self.press_target = np.clip(self.press_target + deficit * dn, self.fmin[pj], self.fmax[pj])
        self.diag['press_depth_deficit_vs_median'] = deficit
        self.press_extra = float(cfg['press_initial_extra'])     # start slightly deeper than the retrieved demo
        self.press_state = 'pushing'
        self.press_q_last = None
        self.press_loaded = None
        self.pressed = True
        self.press_clock = 0.0
        self.diag['press_nn_dist'] = float(d[med])

    # ------------------------------------------------------------------ main
    def predict(self, obs):
        cfg = self.cfg
        self.diag = {}
        skill = str(obs.get('skill', 'carry'))
        ut, ur, noisy = self._clean_upstream(obs['upstream_translation'], obs['upstream_rotvec'], skill)
        depth = np.nan_to_num(np.asarray(obs['depth'], np.float32), nan=0.30, posinf=0.30, neginf=0.30)
        fq = np.nan_to_num(np.asarray(obs['finger_q'], np.float64))
        if self.open_offset is None:
            self.open_offset = np.clip(fq + self.q_bias - self.F_open, -self.cfg['open_offset_max'], self.cfg['open_offset_max'])

        if skill == 'grasp':
            self.grasp_clock = 0 if self.grasp_clock is None else self.grasp_clock + EXEC
        if self.clock is not None:
            self.clock += EXEC

        # ---- perception (only while the object is not in hand)
        perceive = (not self.closed) and skill in ('reach', 'grasp', 'carry')
        self._update_object(depth, allow_detect=perceive)
        obj_ok = self.obj is not None and self.obj['age'] <= cfg['stale_frames']

        # ---- contact clock / perceived target
        Rs = ps = None
        w_target = 0.0
        if obj_ok and not self.closed and skill in ('reach', 'grasp'):
            Rs, ps, x_cur, o_now, dev = self._target()
            meas = o_now + (EXEC - self.lag)
            # upstream timing hint: where does the plan pass closest to the perceived contact pose?
            dist_u = np.linalg.norm(ut - ps[None], axis=1)
            ju = int(np.argmin(dist_u)); dmin = float(dist_u[ju])
            ang_u = float(np.degrees((R.from_rotvec(ur[ju]).inv() * Rs).magnitude()))
            hint_ok = dmin < cfg['hint_max_m'] and 0 < ju < CHUNK - 1 and abs(-ju - meas) < cfg['hint_max_frames']
            hint_rel = False
            if not hint_ok:
                # constant plan offsets do not change the plan's relative motion: time the contact by where the
                # planned displacement (from the plan's first pose) reaches the perceived contact position
                dist_r = np.linalg.norm((ut - ut[:1]) - ps[None], axis=1)
                jr = int(np.argmin(dist_r))
                hint_rel = dist_r[jr] < cfg['hint_max_m'] and 0 < jr < CHUNK - 1 and abs(-jr - meas) < cfg['hint_max_frames']
                if hint_rel:
                    meas = (1 - cfg['hint_weight']) * meas + cfg['hint_weight'] * (-float(jr))
                self.diag['hint_rel'] = hint_rel
            if hint_ok:
                meas = (1 - cfg['hint_weight']) * meas + cfg['hint_weight'] * (-float(ju))
            if self.clock is None or self.clock < -55:
                self.clock = meas
            else:
                self.clock = 0.5 * self.clock + 0.5 * meas
            # second pass: orientation arbitration, then the contact pose used for control
            Rs, ps, x_cur, o_now2, dev = self._target(self._arbitrate_orientation(ur, self.clock))
            dist_u = np.linalg.norm(ut - ps[None], axis=1)
            ju = int(np.argmin(dist_u)); dmin = float(dist_u[ju])
            ang_u = float(np.degrees((R.from_rotvec(ur[ju]).inv() * Rs).magnitude()))
            self.diag.update(o_now=o_now, path_dev_m=dev, target_pos=ps.tolist(), hint=hint_ok,
                             upstream_closest_m=dmin, upstream_closest_deg=ang_u, upstream_closest_j=ju)
            # plausibility gate against the upstream (identity errors of the detector)
            jc = int(np.clip(-self.clock, 0, CHUNK - 1))
            dpos = float(np.linalg.norm(ut[jc] - ps))
            dang = float(np.degrees((R.from_rotvec(ur[jc]).inv() * Rs).magnitude()))
            self.diag.update(upstream_disagreement_m=dpos, upstream_disagreement_deg=dang)
            plausible = min(dpos, dmin) < cfg['max_disagree_m'] and min(dang, ang_u) < cfg['max_disagree_deg']
            if plausible:
                # arbitration: follow the upstream where perception confirms it, override where it disagrees
                dis = max(float(np.clip((dmin - cfg['agree_m']) / (cfg['disagree_m'] - cfg['agree_m']), 0, 1)),
                          float(np.clip((ang_u - cfg['agree_deg']) / (cfg['disagree_deg'] - cfg['agree_deg']), 0, 1)),
                          # the plan must also be at the contact pose at the expected contact time (time-varying offsets)
                          float(np.clip((dpos - cfg['agree_jc_m']) / (cfg['disagree_jc_m'] - cfg['agree_jc_m']), 0, 1)))
                if not hint_ok:
                    dis = 1.0
                dis = float(_smoothstep(dis))
                if skill == 'grasp':
                    w_target = dis
                else:   # reach: ramp in during the last ~2 s before contact
                    w_target = dis * float(np.clip((cfg['reach_w0'] + self.clock) / (cfg['reach_w0'] - cfg['reach_w1']), 0, 1))
                self.w_contact = w_target
            self.R_contact = Rs
        elif self.closed and self.obj is not None and skill == 'grasp':
            Rs = self.R_contact if self.R_contact is not None else _rot_between(self.u_c, self.obj['u'])
            ps = self.obj['o'] - Rs.apply(self.o_c)
            w_target = self.w_contact
        if skill == 'grasp' and self.clock is None and self.grasp_clock is not None:
            # no perception: fall back on the demonstrated grasp timing (unknown, not failure)
            self.clock = self.grasp_clock - self.grasp_to_close
        if skill in ('carry', 'press') and not self.closed:
            self.closed = True; self.clock = 0.0
        # progress verification from the finger angles: blocked fingers (command ahead of the measured angle on
        # the wrapping joints) = contact made / object held; fingers reaching their closed targets = empty grasp
        held = None
        if self.closed and self.clock is not None and self.clock >= cfg['verify_after_frames'] and self.prev is not None:
            gap = float(np.mean(self.prev['finger_q'][0][self.block_joints] - fq[self.block_joints]))
            held = gap > cfg['held_gap_rad']
            self.diag['grip_gap_rad'] = gap
        self.diag['held'] = 'unknown' if held is None else bool(held)
        lift_delay = 0
        if skill == 'carry' and self.clock is not None and self.clock < cfg['closure_frames']:
            lift_delay = int(np.ceil(cfg['closure_frames'] - self.clock))   # do not lift before the fingers closed
        self.diag['lift_delay'] = lift_delay
        if lift_delay > 0:
            idx = np.clip(np.arange(CHUNK) - lift_delay, 0, CHUNK - 1)
            ut = ut[idx]; ur = ur[idx]
        if skill == 'press' and not self.pressed:
            self._start_press(fq)
        if self.pressed and self.prev is not None and self.press_clock is not None and \
                self.press_clock >= cfg['press_settle_frames']:
            pj = self.press_joints
            gap = self.prev['finger_q'][EXEC - 1][pj] - fq[pj]
            loaded = bool(np.any((gap > self.gap_thr) & self.load_mask))
            effort = float(gap[self.eff_idx].sum())
            moving = None
            if self.press_q_last is not None:
                moving = float((fq[pj] - self.press_q_last) @ (self.down_dir / max(np.linalg.norm(self.down_dir), 1e-9)))
            self.press_q_last = fq[pj].copy()
            at_limit = bool(np.all((self.press_cmd >= self.fmax[pj] - 1e-3) | (self.press_cmd <= self.fmin[pj] + 1e-3)
                                   | (np.abs(self.down_dir) < 1e-9)))
            target = self.effort_free + cfg['press_effort_target_frac'] * (self.effort_bottom[1] - self.effort_free)
            if effort > cfg['press_effort_max_frac'] * self.effort_bottom[2] or at_limit or \
                    self.press_extra >= cfg['press_extra_max'] - 1e-9:
                self.press_state = 'limit'
            elif effort < target or (moving is not None and moving > cfg['press_stall_tol']):
                # not yet fully down (effort below the demonstrated bottom level, or still sinking): push further
                self.press_extra = min(cfg['press_extra_max'], self.press_extra + cfg['press_extra_step'])
                self.press_state = 'pushing'
            else:
                self.press_state = 'down'
            self.press_loaded = loaded
            self.diag.update(press_gap_rad=gap.tolist(), press_effort=effort, press_effort_target=target,
                             press_moving=moving)
        self.diag.update(press_loaded='unknown' if self.press_loaded is None else self.press_loaded,
                         press_extra=self.press_extra, press_source=self.press_source,
                         press_state='unknown' if self.press_state is None else self.press_state)
        self.diag['w_target'] = w_target

        # ---- wrist chunk
        j = np.arange(CHUNK, dtype=np.float64)
        w = self.w_prev + (w_target - self.w_prev) * _smoothstep((j + 1) / EXEC)
        out_t = ut.copy(); out_r = ur.copy()
        if Rs is not None and (w > 1e-3).any():
            c_j = self.clock + j
            if skill == 'reach' or not self.closed and skill != 'grasp':
                c_j = np.minimum(c_j, 0.0)
            c_j = np.minimum(c_j, cfg['post_contact_hold'])
            pos_j, rv_j = self._tmpl(c_j)
            x_cur = Rs.inv().apply(-ps)
            o_match = float(np.clip(self.clock - (EXEC - self.lag), self.toffs[0], 0)) if not self.closed else float(c_j[0])
            p0, r0 = self._tmpl(np.array([o_match]))
            e_pos = x_cur - p0[0]
            R_cur_c = Rs.inv()
            e_rot = R_cur_c * R.from_rotvec(r0[0]).inv()
            horizon = max(cfg['funnel_min'], -self.clock if self.clock < 0 else cfg['funnel_min'])
            s = _smoothstep((j + 1) / horizon)
            pos_c = pos_j + (1 - s)[:, None] * e_pos[None]
            rots_c = R.from_rotvec((1 - s)[:, None] * e_rot.as_rotvec()[None]) * R.from_rotvec(rv_j)
            P_t = Rs.apply(pos_c) + ps
            P_r = (Rs * rots_c).as_rotvec()
            # blend with the upstream
            out_t = (1 - w)[:, None] * ut + w[:, None] * P_t
            Ru = R.from_rotvec(ur); Rp = R.from_rotvec(P_r)
            delta = (Ru.inv() * Rp).as_rotvec()
            out_r = (Ru * R.from_rotvec(w[:, None] * delta)).as_rotvec()
        elif self.w_prev > 1e-3 and self.prev is not None:
            # fade out a residual correction (e.g. after the grasp, upstream takes over smoothly)
            mp, mr = self._prev_pose_at(self.lag)
            pt = self.prev['translation']; pr = self.prev['rotvec']
            idx = np.minimum(np.arange(CHUNK) + EXEC, CHUNK - 1)
            prev_t = mr.inv().apply(pt[idx] - mp)
            prev_r = (mr.inv() * R.from_rotvec(pr[idx])).as_rotvec()
            a = (1 - _smoothstep((j + 1) / cfg['fade_steps']))
            out_t = a[:, None] * prev_t + (1 - a)[:, None] * ut
            Ru = R.from_rotvec(ur); Rp = R.from_rotvec(prev_r)
            delta = (Ru.inv() * Rp).as_rotvec()
            out_r = (Ru * R.from_rotvec(a[:, None] * delta)).as_rotvec()
            w = np.zeros(CHUNK); w_target = 0.0
        self.w_prev = float(w[EXEC]) if w_target > 0 else 0.0

        # ---- finger chunk
        fing = self._finger_chunk(skill, j)
        fing = np.clip(fing, self.fmin, self.fmax)

        # ---- commit progress events that happen inside the executed part
        if not self.closed and skill == 'grasp' and self.clock is not None and self.clock + EXEC > 0:
            self.closed = True
        if self.pressed and self.press_clock is not None:
            self.press_clock += EXEC
        self.diag.update(skill=skill, clock=self.clock, closed=self.closed, pressed=self.pressed,
                         obj_age=None if self.obj is None else self.obj['age'], noisy_upstream=noisy)
        out = dict(translation=out_t.astype(np.float64), rotvec=out_r.astype(np.float64),
                   finger_q=fing.astype(np.float64))
        for k, v in out.items():
            if not np.isfinite(v).all():
                out[k] = np.nan_to_num(v)
        self.prev = out
        self.calls += 1
        self.last_skill = skill
        return out

    def _finger_chunk(self, skill, j):
        if skill == 'release':
            start = self.prev['finger_q'][EXEC] if self.prev is not None else self.F_open
            step = self.cfg['release_rate']
            dlt = self.F_open - start
            n = np.ceil(np.abs(dlt).max() / step) if np.abs(dlt).max() > 0 else 1
            a = np.clip((j + 1) / max(n, 1), 0, 1)
            self.pressed = False; self.press_target = None; self.press_cmd = None; self.press_extra = 0.0
            self.press_loaded = None; self.press_state = None; self.press_q_last = None
            return start[None] + a[:, None] * dlt[None]
        off = self.open_offset if self.open_offset is not None else 0.0
        if self.clock is None:
            if skill == 'insert' and self.prev is not None:
                return np.repeat(self.prev['finger_q'][EXEC][None], CHUNK, 0)
            return np.repeat((self.F_open + off)[None], CHUNK, 0)
        c_j = self.clock + j
        if not self.closed and skill != 'grasp':
            c_j = np.minimum(c_j, 0.0)      # pre-shape only; closure is committed during grasp/carry
        F = self._fingers_contact(c_j)
        decay = np.clip((-10.0 - c_j) / 50.0, 0.0, 1.0)      # offset fades out between clock -60 and -10
        F = F + decay[:, None] * np.asarray(off)[None] if np.ndim(off) else F
        if self.pressed and self.press_target is not None:
            pj = self.press_joints
            goal = np.clip(self.press_target + self.press_extra * self.press_dir, self.fmin[pj], self.fmax[pj])
            # never retract along the press-down direction once pressing (do not stop short)
            ahead = (self.press_cmd - goal) * np.sign(self.press_dir)
            goal = np.where((np.abs(self.press_dir) > 1e-9) & (ahead > 0), self.press_cmd, goal)
            step = self.press_rate * (j + 1)[:, None]
            traj = self.press_cmd[None] + np.clip(goal[None] - self.press_cmd[None], -step, step)
            F = F.copy(); F[:, pj] = traj
            self.press_cmd = traj[EXEC - 1].copy()
        return F


def load_policy(bundle_dir):
    return SprayS0Policy(bundle_dir)
