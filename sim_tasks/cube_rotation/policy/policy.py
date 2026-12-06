"""Pixel Code Policy for task_g (revision fb2): counter-clockwise in-hand yaw rotation of a
lettered cube with a palm-up 16-joint four-finger hand (HAND16 joint-position targets, 20 Hz).

Revision history (details and evidence in README.md):
  * fb1: demonstrated command sequences are replayed instead of averaged (nearest demonstrated
    (measured state, cube position) sample + segment continuation); cube position in the query
    during `rotate`; a posture-reset `regrasp` retry.
  * fb2 (this file): the posture-reset `regrasp` is removed - in round-2 rollouts the cube fell
    off the hand only after it (2 scenes) and rotation did not recover in a third.  Instead, when
    the cube visibly stops turning, the remaining motion is re-planned with stronger cube-position
    conditioning (`stall coupling`): retrieval then selects the demonstrated moments, at the same
    gait phase, in which the expert faced a cube displaced the same way - the demonstrations
    restore such displacements within one gait cycle.  The hand stays in demonstrated gait
    postures throughout; no new motion primitive is introduced.
Only NumPy, SciPy and OpenCV are used; no neural networks or pretrained models.
"""
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from cube_tracker import CubeTracker

D = 16
TWO_PI = 2.0 * np.pi


def fourier_basis(phi, nh):
    phi = np.atleast_1d(np.asarray(phi, dtype=np.float64))
    cols = [np.ones_like(phi)]
    for h in range(1, nh + 1):
        cols += [np.cos(h * phi), np.sin(h * phi)]
    return np.stack(cols, -1)


class GaitModel:
    """Limit cycle of the rotation gait: mean measured state and mean commanded target as
    Fourier series of the gait phase, fitted on aligned demonstration cycles."""

    def __init__(self, P, cfg):
        self.nh = int(cfg["fourier_harmonics"])
        self.cs = np.asarray(P["tmpl_state_coef"], np.float64)
        self.ca = np.asarray(P["tmpl_action_coef"], np.float64)
        self.sd = np.asarray(P["tmpl_sd"], np.float64)
        self.omega = float(cfg["omega"])
        self.G = int(cfg["phase_grid"])
        self.grid = np.linspace(0.0, TWO_PI, self.G, endpoint=False)
        self.Sg = fourier_basis(self.grid, self.nh) @ self.cs
        self.lag_weights = [float(w) for w in cfg["phase_lag_weights"]]
        self.lag_steps = int(cfg["decision_period"])

    def estimate(self, hist):
        cost = np.zeros(self.G)
        wsum = 0.0
        step = TWO_PI / self.G
        for k, w in enumerate(self.lag_weights):
            s = hist[-1 - k] if len(hist) > k else hist[0]
            shift = int(round(k * self.lag_steps * self.omega / step))
            Sk = np.roll(self.Sg, shift, axis=0)
            cost += w * (((Sk - s) / self.sd) ** 2).sum(1)
            wsum += w
        i = int(np.argmin(cost))
        return float(self.grid[i]), float(np.sqrt(cost[i] / (D * wsum)))

    def action_plan(self, phi, horizon):
        return fourier_basis(phi + self.omega * np.arange(horizon), self.nh) @ self.ca


class SegmentRetrieval:
    """Nearest demonstrated sample in (standardised measured state [, weighted cube position])
    space; the previously used demonstration is continued while its next sample is within
    `margin` of the best match.  Returns the demonstrated command sequence that followed.
    One KD-tree per cube-position weight (joint only, nominal, stall coupling)."""

    def __init__(self, P, cfg):
        self.S = np.asarray(P["db_states"], np.float64)            # [E, T, 16]
        self.A = np.asarray(P["db_actions"], np.float64)           # [E, T, 16]
        self.valid = np.asarray(P["db_valid"], bool)                # [E, T]
        self.pos = np.asarray(P["db_cube_pos"], np.float64)         # [E, T, 2] (nan if not detected)
        self.sd = np.asarray(P["db_sd"], np.float64)
        R = cfg["retrieval"]
        self.p_ref = np.asarray(R["pos_ref"], np.float64)
        self.p_scale = float(R["pos_scale_px"])
        self.margin = float(R["continue_margin"])
        self.E, self.T = self.valid.shape
        ej, tj = np.nonzero(self.valid)
        self.trees = {0.0: (cKDTree(self.S[ej, tj] / self.sd), (ej, tj))}
        has = self.valid & np.isfinite(self.pos[..., 0])
        ef, tf = np.nonzero(has)
        weights = {float(R["pos_weight"])}
        if "stall_pos_weight" in R:
            weights.add(float(R["stall_pos_weight"]))
        for w in sorted(weights):
            if w > 0:
                self.trees[w] = (cKDTree(self._feat(self.S[ef, tf], self.pos[ef, tf], w)), (ef, tf))
        self.reset()

    def _feat(self, s, p, w):
        f = np.asarray(s, np.float64) / self.sd
        if p is None or w <= 0:
            return f
        return np.concatenate([f, w * (np.asarray(p, np.float64) - self.p_ref) / self.p_scale], -1)

    def reset(self):
        self.prev = None
        self.segment_len = 0

    def chunk(self, s, pos, horizon, steps_since_last, w_pos):
        w = float(w_pos) if (pos is not None and w_pos > 0 and float(w_pos) in self.trees) else 0.0
        q = self._feat(s, pos if w > 0 else None, w)
        tree, (ei, ti) = self.trees[w]
        d_best, i_best = tree.query(q, k=1)
        e, t = int(ei[i_best]), int(ti[i_best])
        mode = "match"
        if self.prev is not None and steps_since_last > 0:
            pe, pt = self.prev
            ct = pt + int(steps_since_last)
            if ct < self.T and self.valid[pe, ct] and (w == 0 or np.isfinite(self.pos[pe, ct, 0])):
                fc = self._feat(self.S[pe, ct], self.pos[pe, ct] if w > 0 else None, w)
                if float(np.linalg.norm(fc - q)) <= d_best + self.margin:
                    e, t, mode = pe, ct, "continue"
        self.segment_len = self.segment_len + 1 if mode == "continue" else 0
        self.prev = (e, t)
        tt = np.clip(t + np.arange(horizon), 0, self.T - 1)
        return self.A[e, tt], float(d_best), mode, (e, t), w


class Policy:
    def __init__(self, bundle_dir):
        bundle_dir = os.fspath(bundle_dir)
        with open(os.path.join(bundle_dir, "policy_params.json")) as f:
            self.cfg = json.load(f)
        with open(os.path.join(bundle_dir, "task_structure.json")) as f:
            self.structure = json.load(f)
        P = np.load(os.path.join(bundle_dir, "params.npz"))
        self.gait = GaitModel(P, self.cfg)
        self.ctrl = SegmentRetrieval(P, self.cfg)
        self.servo = np.asarray(P["servo"], np.float64)
        self.low = np.asarray(self.cfg["action_low"], np.float64)
        self.high = np.asarray(self.cfg["action_high"], np.float64)
        self.tracker = CubeTracker(self.cfg["tracker"])
        self.reset()

    # ------------------------------------------------------------------ interface
    def reset(self):
        self.tracker.reset()
        self.ctrl.reset()
        self.decision = 0
        self.action_index = 0
        self.state_hist = []
        self.state_idx = []
        self.issued = []
        self.skill = "acquire"
        self.skill_entry = {"decision": 0, "action_index": 0, "reason": "episode_start"}
        self.transitions = []
        self.phase = None
        self.progress = 0.0
        self.progress_hist = []
        self.dist_hist = []
        self.lock_count = 0
        self.lost_count = 0
        self.restart_left = 0
        self.restart_count = 0
        self.stall_block_until = 0
        self.coupling_active = False
        self.coupling_decisions = 0
        self.coupling_episodes = 0
        self.cycle_index = None
        self.cycle_start_yaw = None
        self.cycle_start_inc = 0
        self.cycle_checks = []
        self.attain_resid = None
        self.last_query_index = None
        self.terminal = False
        self.last = {}

    def on_action_issued(self, action):
        self.issued.append(np.asarray(action, np.float64).reshape(D).copy())

    def get_debug_state(self):
        d = dict(self.last)
        d["terminal"] = bool(self.terminal)
        return d

    # ------------------------------------------------------------------ helpers
    def _servo_predict(self, s0, v0, cmds):
        k, lo, hi, c = self.servo.T
        s = s0.copy()
        v = v0.copy()
        for a in cmds:
            v = np.clip(k * (a - s) + c * v, lo, hi)
            s = s + v
        return s

    def _attainment(self, s):
        if len(self.state_hist) < 2:
            return None
        i0, i1 = self.state_idx[-2], self.state_idx[-1]
        cmds = self.issued[i0:i1]
        if not cmds:
            return None
        v0 = np.zeros(D)
        if len(self.state_hist) >= 3 and self.state_idx[-2] - self.state_idx[-3] > 0:
            v0 = (self.state_hist[-2] - self.state_hist[-3]) / (self.state_idx[-2] - self.state_idx[-3])
        return s - self._servo_predict(self.state_hist[-2], v0, cmds)

    def _switch(self, skill, reason):
        if skill != self.skill:
            self.transitions.append({"decision": self.decision, "action_index": self.action_index,
                                     "from": self.skill, "to": skill, "reason": reason})
            self.skill = skill
            self.skill_entry = {"decision": self.decision, "action_index": self.action_index, "reason": reason}

    def _yaw_window(self, n):
        tot, cnt = 0.0, 0
        for d, inc in self.tracker.increments[-n:]:
            if d > self.tracker.decision - n:
                tot += inc
                cnt += 1
        return tot, cnt

    def _verify_cycle(self):
        cyc = int(np.floor(self.progress))
        yaw = self.tracker.yaw_total if self.tracker.n_increments > 0 else None
        if self.cycle_index is None:
            self.cycle_index, self.cycle_start_yaw = cyc, yaw
            self.cycle_start_inc = self.tracker.n_increments
            return None
        if cyc <= self.cycle_index:
            return None
        V = self.cfg["verification"]
        n_inc = self.tracker.n_increments - self.cycle_start_inc
        if yaw is None or self.cycle_start_yaw is None or n_inc < V["min_increments_per_cycle"]:
            verdict, dyaw = "unknown", None
        else:
            dyaw = (yaw - self.cycle_start_yaw) / max(cyc - self.cycle_index, 1)
            verdict = "rotated" if dyaw >= V["cycle_yaw_ok_deg"] else ("weak" if dyaw >= V["cycle_yaw_weak_deg"] else "no_rotation")
        if self.tracker.presence == "lost":
            verdict = "cube_lost"
        rec = {"cycle": cyc, "action_index": self.action_index, "yaw_per_cycle_deg": None if dyaw is None else round(dyaw, 1),
               "verdict": verdict, "skill": self.skill}
        self.cycle_checks.append(rec)
        self.cycle_checks = self.cycle_checks[-50:]
        self.cycle_index, self.cycle_start_yaw = cyc, yaw
        self.cycle_start_inc = self.tracker.n_increments
        return rec

    # ------------------------------------------------------------------ main decision
    def predict(self, observation, horizon=16):
        horizon = int(horizon)
        s = getattr(observation, "robot_state", None)
        if s is None:
            s = getattr(observation, "initial_state", None)
        if s is None:
            s = self.state_hist[-1] if self.state_hist else np.asarray(self.cfg["default_state"])
        s = np.asarray(s, np.float64).reshape(D)
        ai = getattr(observation, "action_index", None)
        prev_index = self.last_query_index
        self.action_index = int(ai) if ai is not None else len(self.issued)
        steps_since_last = 0 if prev_index is None else max(self.action_index - prev_index, 0)
        self.last_query_index = self.action_index
        if self.action_index >= int(self.cfg["budget"]):
            self.terminal = True

        # 1. Feature State update --------------------------------------------------
        views = getattr(observation, "rgb_views", None) or {}
        head = views.get("head", getattr(observation, "rgb", None))
        side = views.get("side")
        vision_error = None
        try:
            self.tracker.update(head, side)
        except Exception as exc:          # vision verifies and conditions retrieval; never blocks motion
            vision_error = "%s: %s" % (type(exc).__name__, str(exc)[:120])
        last = self.tracker.last or {}
        cube_pos = None
        if not vision_error and last.get("plausible") and last.get("cx") is not None:
            cube_pos = np.array([last["cx"], last["cy"]], np.float64)     # fresh detection only (never stale)
        self.state_hist.append(s.copy())
        self.state_idx.append(self.action_index)
        self.state_hist = self.state_hist[-64:]
        self.state_idx = self.state_idx[-64:]
        resid = self._attainment(s)
        self.attain_resid = None if resid is None else float(np.abs(resid).mean())
        phi, dist = self.gait.estimate(self.state_hist)
        if dist < self.cfg["gait"]["dist_track"]:
            if self.phase is not None:
                self.progress += ((phi - self.phase + np.pi) % TWO_PI - np.pi) / TWO_PI
            self.phase = phi
        else:
            self.phase = None
        self.progress_hist.append(self.progress)
        self.dist_hist.append(dist)
        self.progress_hist = self.progress_hist[-64:]
        self.dist_hist = self.dist_hist[-64:]
        G = self.cfg["gait"]
        adv = self.progress_hist[-1] - self.progress_hist[-2] if len(self.progress_hist) >= 2 else 0.0
        self.lock_count = self.lock_count + 1 if (dist < G["dist_lock"] and adv > 0.0) else 0
        self.lost_count = self.lost_count + 1 if dist > G["dist_lost"] else 0

        # 2. TAMP: transitions and task-effect verification ------------------------------
        check = None
        if self.skill == "acquire":
            if self.lock_count >= G["lock_decisions"]:
                self._switch("rotate", "gait_locked(dist<%.2f for %d decisions)" % (G["dist_lock"], G["lock_decisions"]))
                self.cycle_index = None
        elif self.skill == "rotate":
            check = self._verify_cycle()
            if self.lost_count >= G["lost_decisions"] and self.restart_left == 0:
                self._switch("acquire", "gait_lost(dist>%.2f for %d decisions)" % (G["dist_lost"], G["lost_decisions"]))
                self.lock_count = 0

        # stall coupling: the cube visibly stopped turning (or rocks with no net progress) while
        # the hand keeps moving -> re-plan the remaining motion with stronger cube-position
        # conditioning; ends as soon as the visual rotation recovers
        Sc = self.cfg["stall_coupling"]
        yaw_adv, n_valid = self._yaw_window(int(Sc["window_decisions"]))
        stalled_visual = (self.action_index >= Sc["min_action_index"] and n_valid >= Sc["min_valid_increments"]
                          and yaw_adv < Sc["max_yaw_advance_deg"] and self.tracker.presence != "lost")
        if stalled_visual and not self.coupling_active:
            self.coupling_episodes += 1
            self.transitions.append({"decision": self.decision, "action_index": self.action_index, "from": self.skill,
                                     "to": self.skill, "reason": "rotation_stalled(yaw %+.0f deg over %d decisions, %d valid)"
                                     " -> stall coupling on" % (yaw_adv, Sc["window_decisions"], n_valid)})
        elif self.coupling_active and not stalled_visual:
            self.transitions.append({"decision": self.decision, "action_index": self.action_index, "from": self.skill,
                                     "to": self.skill, "reason": "rotation_recovered_or_evidence_missing -> stall coupling off"})
        self.coupling_active = bool(stalled_visual)
        self.coupling_decisions += int(self.coupling_active)

        # joint stall without visual evidence: replan one nominal gait cycle
        St = self.cfg["stall"]
        W = int(St["window_decisions"])
        stalled_joints = False
        min_idx = St["min_action_index"] if self.skill == "rotate" else St["acquire_budget_actions"]
        since = self.action_index - (0 if self.skill == "rotate" else self.skill_entry["action_index"])
        if (self.restart_left == 0 and self.decision >= self.stall_block_until and len(self.progress_hist) > W
                and since >= min_idx):
            prog = self.progress_hist[-1] - self.progress_hist[-1 - W]
            motion = float(np.mean(np.abs(np.diff(np.asarray(self.state_hist[-(W + 1):]), axis=0))))
            yaw_change, span = self.tracker.rotation_over(W)
            if (prog < St["max_cycles"] and motion < St["max_joint_motion"] and yaw_change is None
                    and self.tracker.presence != "lost"):
                stalled_joints = True
                self.restart_left = int(St["restart_decisions"])
                self.restart_count += 1
                self.stall_block_until = self.decision + self.restart_left + W
                self.transitions.append({"decision": self.decision, "action_index": self.action_index,
                                         "from": self.skill, "to": self.skill, "reason": "joint_stall_retry(replan nominal gait cycle)"})

        # 3. Motion generation -------------------------------------------------------
        R = self.cfg["retrieval"]
        seg, nn_dist, w_used = None, None, 0.0
        if self.restart_left > 0:
            plan = self.gait.action_plan(phi, horizon)
            source = "gait_template_retry"
            self.restart_left -= 1
            self.ctrl.reset()
        else:
            if self.coupling_active:
                w_pos = float(R["stall_pos_weight"])
            elif self.skill in R["pos_skills"]:
                w_pos = float(R["pos_weight"])
            else:
                w_pos = 0.0
            plan, nn_dist, mode, seg, w_used = self.ctrl.chunk(s, cube_pos, horizon, steps_since_last, w_pos)
            source = "retrieval_" + mode + ("+cube(w=%.0f)" % w_used if w_used > 0 else "")
        plan = np.nan_to_num(np.clip(plan, self.low, self.high), nan=0.0)

        # 4. Bookkeeping ---------------------------------------------------------------
        T_ = self.tracker.summary()
        self.last = {
            "decision": self.decision, "action_index": self.action_index, "skill": self.skill,
            "skill_entry": self.skill_entry, "motion_source": source,
            "segment": None if seg is None else [int(seg[0]), int(seg[1])], "segment_len": self.ctrl.segment_len,
            "gait_phase": round(phi, 3), "gait_dist": round(dist, 3), "gait_cycles": round(self.progress, 2),
            "lock_count": self.lock_count, "lost_count": self.lost_count,
            "nn_dist": None if nn_dist is None else round(nn_dist, 3),
            "support": ("in_support" if (nn_dist is None or nn_dist <= self.cfg["support"]["nn_dist_ok"]) else "extrapolating"),
            "attainment_residual": None if self.attain_resid is None else round(self.attain_resid, 4),
            "yaw_window": {"advance_deg": round(yaw_adv, 1), "valid": n_valid},
            "stall_coupling": self.coupling_active, "stall_coupling_episodes": self.coupling_episodes,
            "stall_detected": stalled_joints, "stall_retries": self.restart_count,
            "cube": T_, "cube_pos_used": None if (cube_pos is None or w_used == 0) else [round(float(cube_pos[0]), 1), round(float(cube_pos[1]), 1)],
            "last_cycle_check": check if check is not None else (self.cycle_checks[-1] if self.cycle_checks else None),
            "transitions": self.transitions[-5:], "issued_total": len(self.issued), "vision_error": vision_error,
        }
        self.decision += 1
        return plan.astype(np.float64)


def load_policy(bundle_dir):
    return Policy(bundle_dir)
