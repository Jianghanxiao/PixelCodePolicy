"""Pixel policy for the planar T-pushing task (non-neural, fitted from demonstrations).

Decision loop (every predict call, i.e. every 8 issued commands):
  1. Feature State update: measured disc position; disc velocity propagated through the
     fitted PD model from the commands actually issued; block pose measured from the head
     image (warm-started at the model-predicted pose), accepted only when the template fit
     is good, otherwise the model prediction is kept and marked as such.
  2. Active skill (approach -> push -> settle) continues while the observed block pose stays
     consistent with the plan's predicted effect.
  3. At skill boundaries, or when the observed effect deviates, the next push is selected
     with the fitted push model (lightweight TAMP: verify, then re-plan).
  4. Near the goal the disc retreats and holds; if the episode keeps running (completion not
     detected by the platform) the alignment tolerance is tightened and refinement resumes.
"""
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import te_model  # noqa: E402
import te_planner  # noqa: E402
import te_vision  # noqa: E402


def load_policy(bundle_dir):
    return Policy(bundle_dir)


def _get(obs, name, default=None):
    if hasattr(obs, name):
        return getattr(obs, name)
    try:
        return obs[name]
    except Exception:
        return default


def _f(x):
    return None if x is None else float(x)


class Policy:
    def __init__(self, bundle_dir):
        bundle_dir = str(bundle_dir)
        with open(os.path.join(bundle_dir, "params.json")) as f:
            P = json.load(f)
        self.P = P
        bg = np.load(os.path.join(bundle_dir, "background.npz"))["luma"]
        v = P["vision"]
        self.vision = te_vision.TPoseEstimator(bg, v["y_fill"], v["delta"], v["soft"], v["agent_mask_r"],
                                               v["rms_ok"])
        m = P["model"]
        self.model = te_model.PushModel(m["kp"], m["kv"], m["nsub"], m["cog"], m["k"], m["r_eff"])
        self.goal = np.array(P["goal"]["pose"], float)
        self.planner = te_planner.PushPlanner(self.model, self.goal, P["planner"])
        self.ex = P["execution"]
        self.lo = float(P["interface"]["action_low"])
        self.hi = float(P["interface"]["action_high"])
        self.reset()

    # ------------------------------------------------------------------ interface ----
    def reset(self):
        self.n_issued = 0
        self.issued_tail = []           # last issued commands (for diagnostics)
        self.last_chunk = None          # last returned chunk (to recover missing callbacks)
        self.chunk_used = 0
        self.agent_x = None             # model-propagated disc position
        self.agent_v = np.zeros(2)      # model-propagated disc velocity
        self.prev_cmd = None
        self.block_pred = None          # model-propagated block pose since the last update
        self.block_touched = False      # model predicts contact since the last update
        # feature state
        self.fs = dict(block_pose=None, block_source=None, block_age=None, block_conf=0.0,
                       block_rms=None, block_visible=None, block_support=None, innovation_pos=None,
                       innovation_ang_deg=None,
                       n_static=0, agent_meas=None, agent_pred_err=None, E=None)
        self.plan = None
        self.plan_k = 0
        self.skill = "init"
        self.e_done = float(self.ex["e_done"])
        self.hold_decisions = 0
        self.n_decisions = 0
        self.n_replans = 0
        self.events = []
        self.terminal = False
        self.last_outcome = None
        self.no_progress = 0
        self.excluded = set()

    def on_action_issued(self, action):
        a = np.clip(np.asarray(action, float).reshape(-1)[:2], self.lo, self.hi)
        self._propagate(a)
        self.n_issued += 1
        self.chunk_used += 1
        self.issued_tail = (self.issued_tail + [a.tolist()])[-8:]
        if self.plan is not None:
            k = self.plan_k
            if k < len(self.plan["cmds"]) and np.linalg.norm(self.plan["cmds"][k] - a) < 1e-3:
                self.plan_k += 1
            elif k >= len(self.plan["cmds"]) and np.linalg.norm(self.plan["cmds"][-1] - a) < 1e-3:
                self.plan_k += 1
            else:
                self.plan["foreign_command"] = True

    def get_debug_state(self):
        fs = self.fs
        plan = self.plan
        return {
            "terminal": bool(self.terminal),
            "skill": self.skill,
            "decisions": self.n_decisions,
            "issued": self.n_issued,
            "replans": self.n_replans,
            "E": _f(fs["E"]),
            "e_done": self.e_done,
            "block_pose": None if fs["block_pose"] is None else [float(v) for v in fs["block_pose"]],
            "block_source": fs["block_source"],
            "block_age": fs["block_age"],
            "block_conf": _f(fs["block_conf"]),
            "block_rms": _f(fs["block_rms"]),
            "block_visible": _f(fs["block_visible"]),
            "block_support": _f(fs["block_support"]),
            "innovation_pos": _f(fs["innovation_pos"]),
            "innovation_ang_deg": _f(fs["innovation_ang_deg"]),
            "n_static": int(fs["n_static"]),
            "agent_pred_err": _f(fs["agent_pred_err"]),
            "plan": None if plan is None else {
                "kind": plan.get("skill"), "edge": plan.get("edge"), "travel": _f(plan.get("travel")),
                "len": int(len(plan["cmds"])), "k": int(self.plan_k), "E_pred": _f(plan.get("E_pred")),
                "mode": plan.get("mode")},
            "last_outcome": self.last_outcome,
            "no_progress": int(self.no_progress),
            "planner_last_fail": None if self.planner.last_fail is None else {
                k: (round(float(v), 3) if isinstance(v, (int, float)) and v is not None else None)
                for k, v in self.planner.last_fail.items() if k != "rejections"},
            "events": self.events[-6:],
        }

    def predict(self, observation, horizon=16):
        horizon = int(horizon)
        rgb = _get(observation, "rgb")
        views = _get(observation, "rgb_views")
        if rgb is None and views:
            rgb = views.get("head")
        state = _get(observation, "robot_state")
        if state is None:
            state = _get(observation, "initial_state")
        x_meas = np.asarray(state, float).reshape(-1)[:2]
        self._sync_issued(_get(observation, "action_index"))
        self.n_decisions += 1
        self._update_agent(x_meas)
        self._update_block(rgb, x_meas)
        cmds = self._decide(horizon)
        cmds = np.clip(np.asarray(cmds, float), self.lo, self.hi)
        if not np.all(np.isfinite(cmds)):
            cmds = np.repeat(np.clip(x_meas, self.lo, self.hi)[None], horizon, 0)
        self.last_chunk = cmds.copy()
        self.chunk_used = 0
        return cmds.astype(np.float32)

    # ------------------------------------------------------------- feature state ----
    def _sync_issued(self, action_index):
        """If the adapter issued commands without calling on_action_issued, replay them."""
        if action_index is None or self.last_chunk is None:
            return
        missing = int(action_index) - self.n_issued
        if 0 < missing <= len(self.last_chunk) - self.chunk_used:
            for a in self.last_chunk[self.chunk_used:self.chunk_used + missing]:
                self.on_action_issued(a)
            self.events.append({"t": self.n_issued, "event": "replayed_missing_callbacks", "n": missing})

    def _propagate(self, a):
        if self.agent_x is None:
            return
        x0 = self.agent_x[None].copy()
        v0 = self.agent_v[None].copy()
        if self.block_pred is not None:
            pose, x1, v1 = self.model.step(self.block_pred[None].copy(), x0, v0, a[None])
            if np.abs(pose[0] - self.block_pred).max() > 1e-6:
                self.block_touched = True
            self.block_pred = pose[0]
        else:
            x1, v1 = self.model.agent_step(x0, v0, a[None])
        self.agent_x, self.agent_v = x1[0], v1[0]
        self.prev_cmd = a

    def _update_agent(self, x_meas):
        fs = self.fs
        if self.agent_x is None:
            self.agent_x = x_meas.copy()
            self.agent_v = np.zeros(2)   # demonstrations start at rest (verified)
            fs["agent_pred_err"] = None
        else:
            err = float(np.linalg.norm(self.agent_x - x_meas))
            fs["agent_pred_err"] = err
            if err > self.ex["agent_resync"]:
                self.events.append({"t": self.n_issued, "event": "agent_resync", "err": round(err, 2)})
            self.agent_x = x_meas.copy()   # measured position always wins; velocity kept from the model
        fs["agent_meas"] = x_meas.copy()

    def _update_block(self, rgb, x_meas):
        fs = self.fs
        prior = self.block_pred if self.block_pred is not None else fs["block_pose"]
        meas, info = (None, {}) if rgb is None else self.vision.measure(np.asarray(rgb), x_meas, prior)
        if meas is None and rgb is not None and prior is not None:
            meas, info = self.vision.measure(np.asarray(rgb), x_meas, None, force_global=True)
        rms = info.get("rms")
        vis = info.get("visible", 0.0)
        ok = meas is not None and self.vision.accept(info, self.ex["min_visible"], self.ex["min_support"])
        fs["block_rms"], fs["block_visible"], fs["block_support"] = rms, vis, info.get("support")
        if ok:
            if prior is not None:
                dpos = float(np.hypot(*(meas[:2] - prior[:2])))
                dang = float(np.rad2deg(abs(te_model.wrap(meas[2] - prior[2]))))
            else:
                dpos = dang = None
            fs["innovation_pos"], fs["innovation_ang_deg"] = dpos, dang
            static = (fs["block_pose"] is not None and not self.block_touched and dpos is not None
                      and dpos < self.ex["static_merge_pos"] and dang < self.ex["static_merge_ang_deg"])
            if static:
                n = min(fs["n_static"], self.ex["static_merge_max"])
                old = fs["block_pose"]
                new = old.copy()
                new[:2] = (old[:2] * n + meas[:2]) / (n + 1)
                new[2] = old[2] + te_model.wrap(meas[2] - old[2]) / (n + 1)
                fs["block_pose"] = new
                fs["n_static"] = n + 1
                fs["block_source"] = "vision_static_mean"
            else:
                fs["block_pose"] = meas.copy()
                fs["n_static"] = 1
                fs["block_source"] = "vision"
            fs["block_age"] = 0
            fs["block_conf"] = float(np.clip(1.0 - (rms / self.vision.rms_ok) ** 2, 0.05, 1.0) * min(1.0, vis))
        else:
            if prior is not None:
                fs["block_pose"] = np.asarray(prior, float).copy()
                fs["block_source"] = "model_prediction"
                fs["block_age"] = (fs["block_age"] or 0) + 8
                fs["block_conf"] = float(fs["block_conf"] * 0.5)
                fs["n_static"] = 0
                self.events.append({"t": self.n_issued, "event": "vision_rejected",
                                    "rms": None if rms is None else round(rms, 3), "visible": round(vis, 2),
                                    "support": None if info.get("support") is None else round(info["support"], 3)})
            else:
                fs["block_pose"] = None
                fs["block_source"] = None
        self.block_pred = None if fs["block_pose"] is None else fs["block_pose"].copy()
        self.block_touched = False
        fs["E"] = None if fs["block_pose"] is None else float(te_planner.pose_error(fs["block_pose"][None], self.goal)[0])

    # ---------------------------------------------------------------- TAMP layer ----
    def _tolerance(self, E):
        ex = self.ex
        tp = float(np.clip(ex["tol_frac"] * E, ex["tol_pos_min"], ex["tol_pos_max"]))
        ta = float(np.clip(ex["tol_frac"] * E, ex["tol_ang_min_deg"], ex["tol_ang_max_deg"]))
        return tp, ta

    def _decide(self, horizon):
        fs = self.fs
        x = self.agent_x
        if fs["block_pose"] is None:
            self.skill = "search"
            self.plan = None
            return np.repeat(x[None], horizon, 0)
        pose, E = fs["block_pose"], fs["E"]
        reason = None
        plan = self.plan
        d_disc = float(te_model.t_distance(x[None], pose)[0])
        if d_disc < self.model.r - self.ex["overlap_margin"]:
            # disc overlaps the block (e.g. initial placement): leave along the shortest exit first
            self._escape(pose, E, d_disc)
            return self._chunk(horizon)
        if plan is None:
            reason = "init"
        elif plan.get("foreign_command"):
            reason = "foreign_command"
        elif plan["skill"] == "escape":
            reason = "escape_done"
        else:
            k = min(self.plan_k, len(plan["pred_pose"]))
            ref = plan["pred_pose"][k - 1] if k > 0 else plan["start_pose"]
            dpos = float(np.hypot(*(pose[:2] - ref[:2])))
            dang = float(np.rad2deg(abs(te_model.wrap(pose[2] - ref[2]))))
            tp, ta = self._tolerance(E)
            remaining = len(plan["cmds"]) - self.plan_k
            if plan["skill"] == "hold":
                if E > self.e_done * self.ex["hold_exit_factor"]:
                    reason = "hold_disturbed"
                else:
                    self.hold_decisions += 1
                    if self.hold_decisions >= self.ex["hold_patience"] and self.e_done > self.ex["e_floor"]:
                        # the platform has not ended the episode: completion not reached, refine further
                        self.e_done = max(self.ex["e_floor"], self.e_done * self.ex["e_tighten"])
                        self.events.append({"t": self.n_issued, "event": "tighten", "e_done": round(self.e_done, 3)})
                        self.hold_decisions = 0
                        if E > self.e_done:
                            reason = "refine"
            elif dpos > tp or dang > ta:
                reason = "deviation"
            elif remaining < self.ex["replan_remaining"] and self.plan_k >= plan.get("push_end_k", 0):
                # skill boundary only once every push command has been issued (short final pushes
                # live entirely in the last steps of a plan and must not be discarded)
                reason = "boundary"
            if reason in ("boundary", "deviation") and plan["skill"] == "push":
                self.last_outcome = {"t": self.n_issued, "E_start": round(float(plan["E_now"]), 3),
                                     "E_pred": round(float(plan["E_pred"]), 3),
                                     "E_obs": round(float(E), 3), "dev_pos": round(dpos, 2),
                                     "dev_ang_deg": round(dang, 2), "reason": reason}
                self._track_progress(plan, E, reason)
        if reason is not None:
            self._replan(pose, E, reason)
        return self._chunk(horizon)

    def _track_progress(self, plan, E, reason):
        """Effect verification at a skill boundary; exclude contacts that repeatedly achieve nothing."""
        ex = self.ex
        if reason != "boundary":
            return
        gained = plan["E_now"] - E
        if gained < max(ex["progress_abs"], ex["progress_rel"] * plan["E_now"]):
            self.no_progress += 1
            if plan.get("cand") is not None:
                self.excluded.add(int(plan["cand"]))
            self.events.append({"t": self.n_issued, "event": "no_progress", "count": self.no_progress,
                                "E_start": round(float(plan["E_now"]), 3), "E_obs": round(float(E), 3),
                                "excluded": sorted(self.excluded)[-8:]})
        else:
            self.no_progress = 0
            self.excluded.clear()

    def _chunk(self, horizon):
        k = self.plan_k
        cmds = self.plan["cmds"][k:k + horizon]
        if len(cmds) < horizon:
            last = self.plan["cmds"][-1] if len(self.plan["cmds"]) else self.agent_x
            cmds = np.vstack([cmds.reshape(-1, 2), np.repeat(np.asarray(last)[None], horizon - len(cmds), 0)])
        return cmds

    def _escape(self, pose, E, d_disc):
        x = self.agent_x
        tgt = self.planner.escape_target(pose, x, self.model.r + self.ex["escape_clearance"])
        n = 8
        cmds = np.array([x + (tgt - x) * min(1.0, (i + 1) / 3.0) for i in range(n)])
        self.plan = dict(cmds=cmds, pred_pose=np.repeat(np.asarray(pose, float)[None], n, 0), skill="escape",
                         push_dir=None, E_pred=float(E), edge=None, travel=None, mode="escape",
                         start_pose=np.asarray(pose, float).copy())
        self.plan_k = 0
        self.skill = "escape"
        self.n_replans += 1
        self.events.append({"t": self.n_issued, "event": "plan", "reason": "overlap", "skill": "escape",
                            "E": round(float(E), 3), "disc_block_dist": round(d_disc, 2)})

    def _replan(self, pose, E, reason):
        x, v = self.agent_x, self.agent_v
        self.n_replans += 1
        cont = None
        if self.plan is not None and self.plan.get("push_dir") is not None and self.plan["skill"] == "push":
            cont = self.plan["push_dir"]
        new = None
        if E > self.e_done and self.no_progress < self.ex["max_no_progress"]:
            new = self.planner.plan(pose, x, v, cont_dir=cont, exclude=sorted(self.excluded) or None)
            if new is not None:
                new["skill"] = "push"
                ph = np.asarray(new["phase"])
                new["push_end_k"] = int(np.flatnonzero(ph == 1)[-1] + 1) if (ph == 1).any() else 0
        elif self.no_progress >= self.ex["max_no_progress"]:
            # documented execution budget for unproductive repetition: hold, then retry after patience
            self.no_progress = 0
            self.excluded.clear()
            self.events.append({"t": self.n_issued, "event": "no_progress_hold"})
        if new is None:
            new = self._hold_plan(pose, x, v)
            if self.skill != "hold":
                self.hold_decisions = 0
        new["start_pose"] = np.asarray(pose, float).copy()
        self.plan = new
        self.plan_k = 0
        self.skill = new["skill"]
        self.events.append({"t": self.n_issued, "event": "plan", "reason": reason, "skill": new["skill"],
                            "E": round(float(E), 3), "E_pred": round(float(new.get("E_pred", E)), 3),
                            "edge": new.get("edge"), "travel": _f(new.get("travel"))})
        self.events = self.events[-40:]

    def _hold_plan(self, pose, x, v):
        """Retreat from the block along a collision-free path (if close) and hold still."""
        ex = self.ex
        r = self.planner.retreat(pose, x, ex["hold_clearance"])
        if r is None:
            cmds = np.repeat(x[None], 12, 0)
        else:
            target, waypoints, _ = r
            cmds, _ = self.planner.commands(x, waypoints, target, target)
            if len(cmds) < 12:
                cmds = np.vstack([cmds, np.repeat(cmds[-1][None], 12 - len(cmds), 0)])
        P_pred, X_pred, _ = self.model.rollout(pose, x, v, cmds)
        return dict(cmds=cmds, pred_pose=P_pred, pred_agent=X_pred, skill="hold", push_dir=None,
                    E_pred=float(te_planner.pose_error(P_pred[-1][None], self.goal)[0]), edge=None, travel=None,
                    mode="hold")
