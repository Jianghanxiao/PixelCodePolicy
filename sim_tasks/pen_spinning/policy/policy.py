"""task_h pixel policy: in-hand rod twirling with a 20-joint palm-up hand.

Structure (see README.md):
  * Feature State  - classical rod geometry from the head and side cameras
    (saturation segmentation, mask moments, principal-axis extent), normalised by
    the rod length measured on the common initial frame, with confidence,
    occlusion memory, a calibrated Mahalanobis confidence gate and source/age bookkeeping.

Revision fb1 (after closed-loop rollout feedback): saturating instead of fading
confidence gate, rod-loss declared only when the rod is invisible, hold-skill
leaky visual integral.  Revision fb2: short leaky visual integral over the dynamic
twirl phase.  Revision fb3 (250 demonstrations): eigen-mask features from 20x15 rod
masks, prediction of the expert's pre-smoothing output and the expert's own command
smoothing anchored on the issued history (see README.md).
  * Skills         - a linear, time-locked chain (settle grasp -> 6 twirl flips ->
    final align -> final hold) taken from the demonstrations; each skill executes
    the demonstrated nominal command segment.
  * Controller     - nominal expert policy output (Uref) + gain-scheduled linear visual
    feedback (ridge-fitted to the expert's pre-smoothing output residuals), bounded by a
    saturating confidence gate and clipped to the demonstrated envelope, then smoothed
    exactly like the expert's commands (a_t = 0.5 u_t + 0.5 a_{t-1}).
  * Verification   - rod rotation progress (head-view axial angle relative to the
    demonstrated reference) at every skill boundary, rod presence, final goal.

Only NumPy and OpenCV are used at run time.  No neural network is involved.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:  # loaded as a package module by the platform loader
    from . import rodvision as rv  # type: ignore
except Exception:  # pragma: no cover - plain import (offline tools)
    try:
        import rodvision as rv  # type: ignore
    except Exception:  # last resort: load the helper next to this file
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("task_h_rodvision", str(Path(__file__).with_name("rodvision.py")))
        rv = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(rv)

EXECUTE = 4
VEL_LAG = 4
OCCLUSION_MEMORY_STEPS = 8      # reuse a view's last reliable geometry for <= 2 decisions
PRESENCE_MARGIN_PX = 25.0       # tolerance around the demonstrated rod centroid region
LOST_DECISIONS = 3              # consecutive decisions before declaring the rod lost
RECOVER_DECISIONS = 2


def load_policy(bundle_dir):
    return Policy(bundle_dir)


class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        p = np.load(self.bundle_dir / "params.npz")
        self.p = {k: p[k] for k in p.files}
        self.structure = json.loads((self.bundle_dir / "skills.json").read_text())
        self.skills = self.structure["skills"]
        self.Aref = self.p["Aref"].astype(np.float64)
        self.T = self.Aref.shape[0]
        self.low = self.p["low"].astype(np.float64)
        self.high = self.p["high"].astype(np.float64)
        self.W = self.p["W"]
        self.horizon_fit = self.W.shape[2] // 20
        self.Uref = self.p["Uref"].astype(np.float64)
        self.alpha = float(self.p["smooth_alpha"])
        self.nz = int(self.p["nz"])
        self.MB = self.p["MB"].astype(np.float32)
        tr = self.p["theta_ref"]
        self.rot_sign = 1.0 if float(tr[-1] - tr[0]) >= 0 else -1.0  # direction of the demonstrated twirl
        self.hold_iv = [tuple(int(x) for x in iv) for iv in np.atleast_2d(self.p["hold_iv"])]
        self.int_tau = [float(x) for x in np.atleast_1d(self.p["ema_tau"])]
        if len(self.int_tau) == 1:
            self.int_tau = self.int_tau * len(self.hold_iv)
        self.dyn_iv = [tuple(int(x) for x in iv) for iv in np.atleast_2d(self.p.get("dyn_iv", np.zeros((0, 2))))
                       if len(iv) == 2]
        self.gate_sat = float(self.p["gate_sat"])
        self.reset()

    # ------------------------------------------------------------------ episode state
    def reset(self):
        self.n_issued = 0
        self.issued = []                 # actually issued commands only
        self.last_plan = None            # (t0, clipped chunk, unclipped smoothed chunk) of the latest prediction
        self.a_int = None                # unclipped smoothing state after the last issued row
        self.L0 = None
        self.L0_source = None
        self.view_mem = [None, None]     # per view: dict(raw, time) of last reliable geometry
        self.prev_view = [None, None]    # per view: (time, 7 control features) of last fresh measurement
        self.ema = None                  # leaky visual integral (hold skills only)
        self.ema_iv = None
        self.lost_count = 0
        self.recover_count = 0
        self.object_lost = False
        self.skill_idx = -1
        self.skill_log = []
        self.goal = dict(status="unknown")
        self.rot = None
        self.skill_entry = None
        self.dbg = {}
        self.decisions = 0

    # --------------------------------------------------------------- feature state
    def _measure_L0(self, raw, t):
        """Rod scale from the head view on the common initial configuration."""
        r = raw[0]
        lo, hi = float(self.p["L0_min"]), float(self.p["L0_max"])
        if r[0] > 0.5 and 0.85 * lo <= r[7] <= 1.15 * hi and t <= 100:
            return float(r[7]), "measured_head_initial"
        return None, None

    def _update_features(self, views, t):
        raw_now = np.zeros((2, rv.NRAW))
        mask_now = [None, None]
        for v, name in enumerate(("head", "side")):
            if views.get(name) is not None:
                raw_now[v], mask_now[v] = rv.view_features_and_mask(views[name])
        self.mask_now = mask_now
        if self.L0 is None or (self.L0_source == "prior" and t <= 100):
            L0, src = self._measure_L0(raw_now, t)
            if L0 is not None:
                self.L0, self.L0_source = L0, src
            elif self.L0 is None:
                self.L0, self.L0_source = float(self.p["L0_median"]), "prior"
        # per-view source/age bookkeeping with short occlusion memory
        used = np.zeros((2, rv.NRAW))
        src = ["missing", "missing"]
        age = [None, None]
        for v in range(2):
            if raw_now[v, 0] > 0.5:
                used[v] = raw_now[v]
                src[v] = "fresh"
                age[v] = 0
                self.view_mem[v] = dict(raw=raw_now[v].copy(), mask=mask_now[v].copy(), time=t)
            elif self.view_mem[v] is not None and t - self.view_mem[v]["time"] <= OCCLUSION_MEMORY_STEPS:
                used[v] = self.view_mem[v]["raw"]
                src[v] = "memory"
                age[v] = t - self.view_mem[v]["time"]
        ctrl = rv.control_features(used, self.L0)  # NaN for missing views
        # low-resolution masks used for the eigen-mask scores (memory for short occlusions;
        # a missing view contributes no information: its deviation is set to zero)
        self.mask_used = []
        for v in range(2):
            if src[v] == "fresh":
                self.mask_used.append(mask_now[v].reshape(-1))
            elif src[v] == "memory":
                self.mask_used.append(self.view_mem[v]["mask"].reshape(-1))
            else:
                self.mask_used.append(None)
        return raw_now, used, ctrl, src, age

    def _deviation(self, t, ctrl, src):
        """42-dim causal deviation vector z = [geometry - mean, velocity - mean,
        leaky visual integral - mean] (NaN = unknown).

        A view's 4-step velocity is only formed from two fresh measurements of that view
        taken 1..8 steps apart (rescaled to 4 steps); remembered (stale) geometry never
        produces a velocity.  The leaky integral is updated once per decision inside its
        interval (hold skills: long memory; the dynamic twirl/align phase: short memory),
        reset at each interval start, exactly as in fit.hold_ema."""
        ti = min(t, self.T - 1)
        g = ctrl - self.p["Fm"][ti]
        vel = np.full_like(ctrl, np.nan)
        n = rv.NCTRL_VIEW
        for v in range(2):
            sl = slice(v * n, (v + 1) * n)
            prev = self.prev_view[v]
            if src[v] == "fresh" and prev is not None and 0 < t - prev[0] <= 2 * VEL_LAG:
                vel[sl] = (ctrl[sl] - prev[1]) * (VEL_LAG / float(t - prev[0])) - self.p["Vm"][ti][sl]
        for v in range(2):
            if src[v] == "fresh":
                self.prev_view[v] = (t, ctrl[v * n:(v + 1) * n].copy())
        # leaky visual integral inside hold skills (reset at each hold-skill entry)
        iv = None
        tau = None
        for (s0, e0), tv in zip(self.hold_iv, self.int_tau):
            if s0 <= t < e0:
                iv = (int(s0), int(e0))
                tau = tv
                break
        integ = np.zeros_like(ctrl)
        if iv is None:
            self.ema_iv = None
            self.ema = np.zeros_like(ctrl)
        else:
            if self.ema_iv != iv:
                self.ema_iv = iv
                self.ema = np.zeros_like(ctrl)
            a = EXECUTE / tau
            upd = self.ema + a * (np.where(np.isfinite(g), g, self.ema) - self.ema)
            self.ema = upd
            integ = upd - self.p["Im"][ti]
        return np.concatenate([g, vel, integ])

    def _mask_scores(self, i, t):
        """Eigen-mask scores: (low-res rod mask - demonstrated mean at this time) projected on
        the decision's principal components; a missing view has zero deviation."""
        mean = self.p["MMEAN_T"][min(t, self.T - 1)].astype(np.float32)
        half = mean.size // 2
        dev = np.zeros_like(mean)
        for v in range(2):
            if self.mask_used[v] is not None:
                dev[v * half:(v + 1) * half] = self.mask_used[v] - mean[v * half:(v + 1) * half]
        return (dev @ self.MB[i]).astype(np.float64)

    def _distances(self, i, z, t=None):
        t = int(self.p["dec"][i]) if t is None else t
        mu = self.p["MU"][i].astype(np.float64)
        sd = self.p["SD"][i].astype(np.float64)
        z = np.concatenate([z, self._mask_scores(i, t)])
        xs = (np.where(np.isfinite(z), z, mu) - mu) / sd
        n = 2 * rv.NCTRL_VIEW
        prec = self.p["PREC"][i].astype(np.float64)
        d_all = float(np.sqrt(max(float(xs @ prec @ xs), 0.0) / len(xs)))  # Mahalanobis (gate)
        d_geo = float(np.sqrt((xs[:n] ** 2).mean()))
        d_vel = float(np.sqrt((xs[n:2 * n] ** 2).mean()))
        return xs, d_all, d_geo, d_vel

    def _outside_presence_region(self, raw, margin):
        """True if a detected rod lies outside the region where the demonstrations ever
        showed it (centroid box per view, mask area range), i.e. it left the hand."""
        pr = self.p["presence"]
        for v in range(2):
            r = raw[v]
            if r[0] < 0.5:
                continue
            cx0, cx1, cy0, cy1, a0, a1 = [float(x) for x in pr[v]]
            if not (cx0 - margin <= r[2] <= cx1 + margin and cy0 - margin <= r[3] <= cy1 + margin):
                return True
            if margin > 0 and not (0.5 * a0 <= r[1] <= 1.5 * a1):
                return True
        return False

    # ------------------------------------------------------------------ controller
    def _feedback(self, t, xs, d_all, i):
        r99 = max(float(self.p["RAD"][i, 2]), 1e-3)
        g = _gate(d_all, r99, self.gate_sat)
        corr = (xs * g) @ self.W[i].astype(np.float64) + self.p["YM"][i].astype(np.float64) * min(1.0, g)
        return corr.reshape(self.horizon_fit, 20), g

    def _track_rotation(self, t, raw):
        """Causal rod-rotation progress tracker (task-progress feature).

        The head-view axial angle is only known modulo pi.  The unwrapped rotation is
        propagated with the demonstrated reference increment and re-anchored on every
        reliable measurement to the nearest branch, which is unambiguous while the
        rotation error per decision stays below 90 deg (demonstrations: <= 38 deg
        reference rotation per decision).  Foreshortened views (extent < 0.5 L0) are
        not used; the estimate is then reported as 'predicted' with its age."""
        ref = self.p["theta_ref"]
        ti = min(t, self.T - 1)
        r = raw[0]
        reliable = bool(r[0] > 0.5 and self.L0 is not None and r[7] / self.L0 > 0.5)
        if self.rot is None:
            if reliable:
                th = float(ref[ti]) + float(rv.axial_diff(r[8], float(ref[ti])))
                self.rot = dict(theta=th, t=ti, source="measured", last_measured=ti)
            else:
                self.rot = dict(theta=float(ref[ti]), t=ti, source="prior", last_measured=None)
        else:
            pred = self.rot["theta"] + float(ref[ti] - ref[self.rot["t"]])
            if reliable:
                th = pred + float(rv.axial_diff(r[8], pred))
                self.rot = dict(theta=th, t=ti, source="measured", last_measured=ti)
            else:
                self.rot = dict(theta=pred, t=ti, source="predicted", last_measured=self.rot["last_measured"])
        dev = float(np.degrees(self.rot["theta"] - float(ref[ti])))
        age = None if self.rot["last_measured"] is None else int(ti - self.rot["last_measured"])
        return dev, self.rot["source"], age

    def _skill_bookkeeping(self, t, raw_now, conf):
        idx = len(self.skills) - 1
        for k, s in enumerate(self.skills):
            if s["start"] <= t < s["end"]:
                idx = k
                break
        dev, source, age = self._track_rotation(t, raw_now)
        measured = source == "measured" or (age is not None and age <= 2 * EXECUTE)
        if idx != self.skill_idx:
            if self.skill_idx >= 0:
                prev = self.skills[self.skill_idx]
                tol = float(prev.get("rod_angle_tolerance_deg", 20.0))
                progress = dev * self.rot_sign  # > 0: rod ahead of the choreography
                if not measured:
                    outcome = "unknown"
                elif abs(dev) <= tol:
                    outcome = "achieved"
                elif progress > 90.0:
                    outcome = "rod_ahead_of_choreography"
                elif progress < -90.0:
                    outcome = "flip_missed_rod_behind"
                else:
                    outcome = "deviated"
                self.skill_log.append(dict(skill=prev["name"], verified_at=int(t), outcome=outcome,
                                           rod_rotation_dev_deg=round(dev, 2), tolerance_deg=round(tol, 2),
                                           angle_source=source, feature_confidence=round(conf, 3)))
            self.skill_idx = idx
            self.skill_entry = dict(skill=self.skills[idx]["name"], t=int(t), rod_rotation_dev_deg=round(dev, 2),
                                    angle_source=source, feature_confidence=round(conf, 3))
        s = self.skills[idx]
        if s["name"] == "final_hold":
            gtol = float(self.structure["goal"]["head_theta_dev_deg_q99"]) * 1.5 + 3.0
            if not measured:
                self.goal = dict(status="unknown", t=int(t))
            else:
                self.goal = dict(status="satisfied" if abs(dev) <= gtol else "not_satisfied",
                                 rod_rotation_dev_deg=round(dev, 2), tolerance_deg=round(gtol, 2), t=int(t))
        return dev, source, age

    def predict(self, observation, horizon=16):
        t = observation.get("action_index") if hasattr(observation, "get") else None
        t = int(self.n_issued if t is None else t)
        views = dict(observation.get("rgb_views") or {})
        if views.get("head") is None:
            views["head"] = observation.get("rgb")
        state = observation.get("robot_state")
        if state is None:
            state = observation.get("initial_state")
        # gain schedule: nearest fitted decision time (decisions normally fall on multiples of 4)
        i = min(int(np.floor(t / EXECUTE + 0.5)), len(self.p["dec"]) - 1)

        # 1. Feature State update (causal, confidence-aware)
        raw_now, used, ctrl, src, age = self._update_features(views, t)
        z = self._deviation(t, ctrl, src)
        xs, d_all, d_geo, d_vel = self._distances(i, z, t)
        r99 = max(float(self.p["RAD"][i, 2]), 1e-3)
        rg999 = max(float(self.p["RADG"][i, 1]), 1e-3)
        rv999 = max(float(self.p["RADV"][i, 1]), 1e-3)
        raw_ratios = (d_geo / rg999, d_vel / rv999)
        n_missing = sum(s == "missing" for s in src)
        # diagnostic only: a displaced rod is still in the hand and still needs correction
        outside = self._outside_presence_region(raw_now, margin=PRESENCE_MARGIN_PX)
        if n_missing == 2:
            self.lost_count += 1
            self.recover_count = 0
        else:
            self.lost_count = 0
            if self.object_lost:
                self.recover_count += 1
                if self.recover_count >= RECOVER_DECISIONS:
                    self.object_lost = False
        if self.lost_count >= LOST_DECISIONS:
            self.object_lost = True

        # 2. skill bookkeeping and verification at skill boundaries
        conf = _gate(d_all, r99, self.gate_sat) * (0.5 if n_missing == 1 else 1.0) * (0.0 if n_missing == 2 else 1.0)
        dev, angle_source, angle_age = self._skill_bookkeeping(t, raw_now, conf)

        # 3. planned segment: expert-style policy output u = Uref + gated visual correction,
        #    turned into commands by the expert's own first-order smoothing
        #    a_t = alpha u_t + (1 - alpha) a_{t-1}, anchored on the actually issued history
        k = np.arange(horizon)
        tq = np.minimum(t + k, self.T - 1)
        u = self.Uref[tq].copy()
        gate = 0.0
        if not self.object_lost and n_missing < 2:
            corr, gate = self._feedback(t, xs, d_all, i)
            if n_missing == 1:
                corr *= 0.5
                gate *= 0.5
            # row r of the fitted chunk predicts time dec[i] + r; align it with the reference
            # time of each output row.  Rows beyond the fitted horizon (or beyond the end of
            # the reference, where the plan is a hold) keep the last applicable correction.
            rows = np.clip(tq - int(self.p["dec"][i]), 0, self.horizon_fit - 1)
            corr = np.clip(corr[rows], self.p["env_lo"][tq], self.p["env_hi"][tq])
            u = u + corr
        if self.a_int is not None and 0 <= t - self.n_issued <= EXECUTE:
            a_prev = self.a_int.copy()
        elif self.issued:
            a_prev = self.issued[-1].copy()
        else:
            # no issued history: start from the nominal command of the previous step
            # (t = 0: the common first command, u_0 = a_0 in the fit)
            a_prev = self.Aref[max(min(t, self.T) - 1, 0)].copy()
        smooth = np.zeros((horizon, 20))
        for kb in range(horizon):
            a_prev = self.alpha * u[kb] + (1.0 - self.alpha) * a_prev
            smooth[kb] = a_prev
        chunk = np.clip(smooth, self.low, self.high)
        self.last_plan = (t, chunk.copy(), smooth.copy())
        self.decisions += 1

        # 4. diagnostics (JSON-safe)
        meas = None if state is None else np.asarray(state, np.float64)
        track = None
        if meas is not None:
            track = dict(state_vs_nominal_rms=float(np.sqrt(np.mean((meas - self.p["Sref"][min(t, self.T - 1)]) ** 2))),
                         state_vs_last_issued_rms=None if not self.issued else
                         float(np.sqrt(np.mean((meas - self.issued[-1]) ** 2))))
        self.dbg = dict(
            t=t, skill=self.skills[self.skill_idx]["name"], skill_entry=self.skill_entry,
            feature_sources=src, feature_age=age, L0=round(float(self.L0), 2), L0_source=self.L0_source,
            dist_ratio=round(d_all / r99, 3), geo_ratio_q999=round(raw_ratios[0], 3),
            vel_ratio_q999=round(raw_ratios[1], 3),
            gate=round(float(gate), 3), object_lost=bool(self.object_lost),
            rod_outside_demonstrated_region=bool(outside),
            hold_integral_active=self.ema_iv is not None,
            rod_rotation_dev_deg=round(dev, 2), rod_angle_source=angle_source, rod_angle_age=angle_age,
            tracking=track, goal=self.goal, skill_log=self.skill_log[-12:], issued=self.n_issued,
            terminal=False)
        return chunk

    def on_action_issued(self, action):
        a = np.asarray(action, np.float64).reshape(-1)
        # internal (unclipped) smoothing state: the planned row that was actually issued; if
        # the issued command does not match the plan, the issued command itself
        row = None
        if self.last_plan is not None:
            t0, clipped, smooth = self.last_plan
            r = self.n_issued - t0
            if 0 <= r < len(clipped) and np.allclose(clipped[r], a, atol=1e-6):
                row = smooth[r]
        self.a_int = (row if row is not None else a).copy()
        self.issued.append(a.copy())
        self.n_issued += 1

    def get_debug_state(self):
        return self.dbg


def _gate(d, r99, sat=2.0):
    """Confidence shrink factor: 1 inside sat x the demonstrated 99 % radius, projection
    onto that radius beyond it (bounded authority that keeps the correction direction)."""
    if not np.isfinite(d):
        return 0.0
    lim = sat * r99
    return 1.0 if d <= lim else float(lim / d)
