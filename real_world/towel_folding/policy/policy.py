"""Fitted non-neural skill trajectories with issued-prefix execution accounting."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np


def _sibling(name):
    spec = importlib.util.spec_from_file_location("towel_folding_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vision = _sibling("vision")
XYZ = [0, 1, 2, 8, 9, 10]


def normalize_actions(actions):
    values = np.asarray(actions, dtype=float).copy()
    for start in (3, 11):
        quaternion = values[..., start:start + 4]
        norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Fitted orientation has a zero norm")
        values[..., start:start + 4] = quaternion / norm
    values[..., [7, 15]] = np.clip(values[..., [7, 15]], 0., 1.)
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite fitted motion")
    return values


def resample(actions, length):
    actions = np.asarray(actions, dtype=float)
    source = np.linspace(0., 1., len(actions))
    target = np.linspace(0., 1., int(length))
    result = np.column_stack([np.interp(target, source, actions[:, column]) for column in range(16)])
    return normalize_actions(result)


class Policy:
    def __init__(self, bundle_dir, config=None, parameters=None):
        self.bundle_dir = Path(bundle_dir)
        self.config = config if config is not None else json.loads((self.bundle_dir / "parameters.json").read_text())
        self.parameters = parameters if parameters is not None else dict(np.load(self.bundle_dir / "parameters.npz", allow_pickle=False))
        self.reset()

    def reset(self):
        self.features = vision.FeatureMemory(self.config["memory"])
        self.skill = 0
        self.plan = None
        self.progress = 0
        self.issued_total = 0
        self.last_issued = None
        self.last_measured = None
        self.last_tracking_error = None
        self.terminal = False
        self.effect = "unknown"
        self.transitions = []
        self.model_debug = {}
        self.preview_count = 0

    def _model(self, skill, vector):
        prefix = f"s{skill}_"
        mean = self.parameters[prefix + "mean"]
        scale = self.parameters[prefix + "scale"]
        standardized = (vector - mean) / scale
        bank = self.parameters[prefix + "x"]
        distance = np.linalg.norm(bank - standardized, axis=1) / np.sqrt(len(vector))
        nearest = int(np.argmin(distance))
        support = float(self.parameters[prefix + "support"])
        model = self.config["controllers"][skill]
        outside = bool(distance[nearest] > support)
        if model["method"] == "ridge" and not outside:
            output = self.parameters[prefix + "intercept"] + standardized @ self.parameters[prefix + "coefficient"]
        else:
            count = 1 if outside else model.get("neighbors", 3)
            chosen = np.argsort(distance)[:count]
            weights = 1. / np.maximum(distance[chosen], .05) ** 2
            weights /= weights.sum()
            output = weights @ self.parameters[prefix + "y"][chosen]
        grid = self.config["grid"]
        trajectory = normalize_actions(output[:grid * 16].reshape(grid, 16))
        low, high = self.config["duration_support"][skill]
        duration = int(np.clip(np.rint(np.exp(output[grid * 16])), low, high))
        self.model_debug = {"method": "nearest_supported" if outside else model["method"], "nearest_distance": float(distance[nearest]), "support_radius": support, "outside_fitted_support": outside, "reference_episode": int(self.parameters[prefix + "episode"][nearest]), "planned_rows": duration, "entry_state_residual_m": float(np.max(np.linalg.norm((vector[-6:] - output[grid * 16 + 1:][XYZ]).reshape(2, 3), axis=1)))}
        return resample(trajectory, max(duration, 2))

    def _effect_status(self, skill):
        if self.features.geometry is None or not self.features.fresh:
            return "unknown"
        current = self.features.geometry
        initial = self.features.initial
        relation = np.r_[current[12] / max(initial[12], 1e-9), current[2:4] / np.maximum(initial[2:4], 1e-9)]
        low, high = np.asarray(self.config["effects"][skill])
        return "supported" if np.all((relation >= low) & (relation <= high)) else "contradicted"

    def _already_compact(self, measured):
        if not self.features.fresh:
            return False
        effect = self._effect_status(4)
        opened = np.asarray(self.config["open_gripper_min"])
        return effect == "supported" and bool(np.all(np.asarray(measured)[[7, 15]] >= opened))

    def _begin(self, measured):
        self.plan = self._model(self.skill, self.features.vector(measured))
        anchor = measured if self.last_issued is None else self.last_issued
        # Decaying entry bridge preserves actual issued command continuity.
        count = min(self.config["entry_bridge_rows"], len(self.plan))
        weight = .5 * (1. + np.cos(np.linspace(0., np.pi, count)))
        delta = np.asarray(anchor)[XYZ] - self.plan[0, XYZ]
        self.plan[:count, XYZ] += weight[:, None] * delta
        for start in (3, 11):
            target = self.plan[0, start:start + 4].copy()
            reference = np.asarray(anchor)[start:start + 4].copy()
            reference /= max(np.linalg.norm(reference), 1e-9)
            if np.dot(reference, target) < 0:
                reference *= -1
            self.plan[:count, start:start + 4] += weight[:, None] * (reference - target)
        self.plan = normalize_actions(self.plan)
        self.progress = 0

    def predict(self, observation, horizon=16):
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        measured = observation.get("robot_state") if hasattr(observation, "get") else observation.robot_state
        if measured is None:
            raise ValueError("Current measured RAW16 robot_state is required")
        measured = normalize_actions(np.asarray(measured).reshape(1, 16))[0]
        rgb = observation.get("rgb") if hasattr(observation, "get") else observation.rgb
        self.features.update(vision.extract(rgb, self.config["color"]))
        self.last_measured = measured.copy()
        if self.last_issued is not None:
            self.last_tracking_error = float(np.max(np.linalg.norm((measured - self.last_issued)[XYZ].reshape(2, 3), axis=1)))
        if self.features.geometry is None:
            self.effect = "unknown_initial_feature"
            return np.repeat(measured[None], horizon, axis=0).astype(np.float32)
        if self.plan is not None and self.progress >= len(self.plan) and not self.terminal:
            self.effect = self._effect_status(self.skill)
            previous = self.skill
            if self.skill == 4:
                self.terminal = True
            else:
                self.skill += 1
                # A compact, released object makes the second fold inapplicable.
                if self.skill == 2 and self._already_compact(measured):
                    self.skill = 4
                self.plan = None
            self.transitions.append({"from": previous, "to": "terminal" if self.terminal else self.skill, "effect": self.effect, "issued_total": self.issued_total})
        if self.plan is None:
            self._begin(measured)
        indices = np.minimum(self.progress + np.arange(horizon), len(self.plan) - 1)
        self.preview_count += 1
        return self.plan[indices].astype(np.float32)

    def on_action_issued(self, action):
        issued = normalize_actions(np.asarray(action).reshape(1, 16))[0]
        self.last_issued = issued.copy()
        self.issued_total += 1
        if self.plan is not None and not self.terminal:
            self.progress = min(self.progress + 1, len(self.plan))

    def get_debug_state(self):
        return {"skill": self.config["skill_names"][self.skill], "skill_index": self.skill, "skill_issued_rows": self.progress, "skill_planned_rows": 0 if self.plan is None else len(self.plan), "issued_total": self.issued_total, "terminal": self.terminal, "task_effect": self.effect, "feature_state": self.features.debug(), "model": self.model_debug, "measured_to_last_issued_max_m": self.last_tracking_error, "transitions": self.transitions[-10:]}


def load_policy(bundle_dir):
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    for relative, expected in manifest["artifacts"].items():
        path = bundle_dir / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact hash mismatch for {relative}")
    return Policy(bundle_dir)
