"""Pixel Code Policy for task_i (paddle ball juggling), interpretable and non-neural.

Runtime pipeline per decision (every 2 control ticks):
  head + side RGB -> HSV blob detection of the orange ball -> two-view triangulation with
  calibrated pinhole cameras -> causal drag-aware flight tracker (bounce events, flight fits)
  -> tick-level controller that reproduces the demonstrated juggling law (ready / swing /
  clip / follow-through / return, energy-regulating hit velocity, PD paddle tilt) ->
  16 PADDLE7 targets.  All fitted constants live in params.json (see README.md / fit.py).
"""
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from jug_core import PolicyCore  # noqa: E402


class Policy:
    def __init__(self, bundle_dir):
        with open(os.path.join(bundle_dir, "params.json")) as f:
            self.params = json.load(f)
        self.core = PolicyCore(self.params)
        self.n_issued = 0
        self.last_tick = None
        self.errors = 0

    def reset(self):
        self.core.reset()
        self.n_issued = 0
        self.last_tick = None
        self.errors = 0

    def predict(self, observation, horizon=16):
        views = getattr(observation, "rgb_views", None) or {}
        views = dict(views)
        if "head" not in views and getattr(observation, "rgb", None) is not None:
            views["head"] = observation.rgb
        state = getattr(observation, "robot_state", None)
        if state is None:
            state = getattr(observation, "initial_state", None)
        state = np.asarray(state if state is not None else [0.55, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], np.float64)
        tick = getattr(observation, "action_index", None)
        tick = self.n_issued if tick is None else int(tick)
        self.last_tick = tick
        try:
            chunk = self.core.decide(views, state, tick, max(int(horizon), 2))
            chunk = np.asarray(chunk[: int(horizon)], dtype=np.float64)
            if chunk.shape[1] != 7 or not np.all(np.isfinite(chunk)):
                raise ValueError("non-finite chunk")
        except Exception as err:  # never crash the episode: hold the last issued (or a safe) pose
            self.errors += 1
            self.core.debug["error"] = f"{type(err).__name__}: {err}"[:200]
            hold = self.core._hold()
            chunk = np.repeat(hold[None], max(int(horizon), 1), axis=0)
        if chunk.shape[0] < horizon:  # horizon < 2 requested: pad with last row
            chunk = np.vstack([chunk, np.repeat(chunk[-1:], horizon - chunk.shape[0], axis=0)])
        return chunk

    def on_action_issued(self, action):
        self.core.issued_action(np.asarray(action, np.float64))
        self.n_issued += 1

    def get_debug_state(self):
        c = self.core
        d = {"terminal": False, "issued": int(self.n_issued), "decisions": int(c.n_dec),
             "phase": ["ready", "swing", "follow"][int(c.ctl.phase)], "errors": int(self.errors),
             "bounces_detected": int(c.trk.bid)}
        for k, v in c.debug.items():
            if k == "phase":
                continue
            if isinstance(v, (int, float, str, bool)) or v is None:
                d[k] = v
            elif isinstance(v, (list, tuple)):
                d[k] = [float(x) for x in v]
        fl = c.trk.flight
        if fl is not None:
            d["flight"] = {"apex_t": round(fl.ta, 4), "apex_z": round(fl.za, 4)}
        return d


def load_policy(bundle_dir):
    return Policy(bundle_dir)
