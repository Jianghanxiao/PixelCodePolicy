"""Interpretable current-RGB, measured-state nesting policy fitted from demonstrations."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

ROLES = ("small", "medium", "large")
XYZ = np.array([0, 1, 2, 8, 9, 10])


def normalized_actions(values):
    result = np.asarray(values, dtype=np.float64).copy()
    for start in (3, 11):
        quaternion = result[..., start:start + 4]
        norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
        result[..., start:start + 4] = quaternion / np.maximum(norm, 1e-12)
    result[..., [7, 15]] = np.clip(result[..., [7, 15]], 0.0, 1.0)
    return result


def masks(rgb, alternative="shape"):
    image = cv2.resize(np.asarray(rgb, dtype=np.uint8), (320, 240), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    green = ((hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 105) &
             (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] > 20))
    foreground = (hsv[:, :, 1] >= 85) | (hsv[:, :, 2] < 95)
    if alternative == "green":
        foreground = green.copy()
    foreground = foreground.astype(np.uint8)
    foreground[:60] = 0
    foreground[200:] = 0
    foreground[:, :75] = 0
    foreground[:, 230:] = 0
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return foreground, green.astype(np.uint8)


def components(rgb, alternative="shape"):
    foreground, green = masks(rgb, alternative)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(foreground)
    detections = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        green_count = int(green[labels == index].sum())
        if area < 40 or green_count < 8 or width < 4 or height < 5 or width > 42 or height > 80:
            continue
        detections.append({"point": np.array([x + (width - 1) / 2.0, y + height - 1.0]),
                           "box": np.array([x, y, width, height]), "area": int(area),
                           "green": green_count, "score": 0.0, "source": "component"})
    return detections


def shape_signature(detection):
    x, bottom = detection["point"]
    width, height = detection["box"][2:]
    scale = .5 + .005 * bottom
    return np.array([width / scale, height / scale, detection["area"] / (scale * scale)])


class Detector:
    """Saturation silhouettes, green identity support and learned perspective-scaled shapes."""
    def __init__(self, parameters):
        self.p = parameters

    def _template_candidates(self, rgb, role):
        foreground, green = masks(rgb)
        template = self.p["shape_templates"][role]
        shape = self.p["shape_size"][role]
        results = []
        # A learned expected width/height at each image row limits the search.
        for bottom in range(76, 188, 2):
            width, height = np.rint(np.array([1., bottom]) @ shape).astype(int)
            width, height = max(6, width), max(8, height)
            top = bottom - height + 1
            if top < 60:
                continue
            fg_template = cv2.resize(template[0], (width, height))
            green_template = cv2.resize(template[1], (width, height))
            fg_strip = foreground[top:bottom + 1, 75:230].astype(np.float32)
            gr_strip = green[top:bottom + 1, 75:230].astype(np.float32)
            error = cv2.matchTemplate(fg_strip, fg_template, cv2.TM_SQDIFF)[0] / (width * height)
            error += .35 * cv2.matchTemplate(gr_strip, green_template, cv2.TM_SQDIFF)[0] / (width * height)
            for offset in np.argsort(error)[:2]:
                x = int(offset) + 75
                patch = foreground[top:bottom + 1, x:x + width]
                greens = int(green[top:bottom + 1, x:x + width].sum())
                if greens < 8:
                    continue
                results.append({"point": np.array([x + (width - 1) / 2., float(bottom)]),
                                "box": np.array([x, top, width, height]),
                                "area": int(patch.sum()), "green": greens,
                                "score": float(error[offset]), "source": "shape_template"})
        return sorted(results, key=lambda item: item["score"])[:8]

    def detect(self, rgb, alternative="shape"):
        found = components(rgb, alternative)
        hsv = cv2.cvtColor(cv2.resize(np.asarray(rgb), (320, 240)), cv2.COLOR_RGB2HSV)
        orange = (hsv[:, :, 0] < 25) & (hsv[:, :, 1] > 180) & (hsv[:, :, 2] > 100)
        def unoccluded(candidate):
            x, y, width, height = candidate["box"].astype(int)
            return float(orange[y:y + height, x:x + width].mean()) <= float(self.p.get("orange_threshold", 1.))
        found = [value for value in found if unoccluded(value)]
        assigned = {}
        used = set()
        ambiguous = set()
        for role in (2, 1, 0):
            choices = []
            for index, detection in enumerate(found):
                if index in used:
                    continue
                signature = shape_signature(detection)
                residual = (signature - self.p["shape_mean"][role]) / self.p["shape_scale"][role]
                score = float(np.mean(residual * residual))
                choices.append((score, index, detection))
            if choices:
                choices.sort(key=lambda item: item[0])
                score, index, detection = choices[0]
                if len(choices) > 1 and choices[1][0] - score < float(self.p.get("ambiguity_margin", .1)):
                    ambiguous.add(role)
                    continue
                if score <= float(self.p["shape_threshold"][role]):
                    detection = dict(detection)
                    detection["score"] = score
                    detection["confidence"] = float(np.exp(-.5 * score))
                    assigned[role] = detection
                    used.add(index)
        if alternative == "green":
            return assigned
        # Overlapping silhouettes need a fitted shape match. Clean component evidence wins.
        for role in (2, 1, 0):
            if role in assigned or role in ambiguous:
                continue
            for candidate in self._template_candidates(rgb, role):
                if not unoccluded(candidate):
                    continue
                overlaps = any(np.linalg.norm(candidate["point"] - value["point"]) <
                               .32 * (candidate["box"][2] + value["box"][2]) for value in assigned.values())
                if not overlaps and candidate["score"] <= float(self.p["template_threshold"][role]):
                    candidate["confidence"] = float(np.exp(-candidate["score"] / .15))
                    assigned[role] = candidate
                    break
        return assigned


class FeatureState:
    """Causal geometry memory with explicit age, source, confidence and interaction validity."""
    def __init__(self, detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self.objects = {}
        self.target = None
        self.target_age = 0
        self.clock = 0
        self.last_update = {}
        self.effects = {}
        self.covering_started = False

    def update(self, rgb, stage, carrying=False, placement_complete=False):
        detections = self.detector.detect(rgb)
        self.last_update = {"detected": [ROLES[key] for key in detections], "accepted": [], "rejected": []}
        for entry in self.objects.values():
            entry["age"] += 1
        self.target_age += 1
        active_role = 1 if stage == 0 else 2
        if stage == 0 and carrying:
            self.covering_started = True
        for role, detection in detections.items():
            if role == active_role and carrying:
                self.last_update["rejected"].append(ROLES[role] + "_carried")
                continue
            if role == 0 and (stage > 0 or self.covering_started):
                continue
            previous = self.objects.get(role)
            point = detection["point"]
            # Once an interaction moved this role, source memory is invalidated separately.
            if previous is not None and previous["valid"]:
                displacement = np.linalg.norm(point - previous["point"])
                if displacement > float(self.detector.p["update_distance"]):
                    self.last_update["rejected"].append(ROLES[role] + "_contradiction")
                    if detection["source"] == "shape_template":
                        previous["contradiction"] = True
                        continue
                    pending = previous.get("pending_point")
                    if pending is None or np.linalg.norm(point - np.asarray(pending)) > float(self.detector.p["update_distance"]):
                        previous["pending_point"] = point.tolist()
                        previous["contradiction"] = True
                        continue
                    self.last_update["accepted"].append(ROLES[role] + "_consistent_correction")
            self.objects[role] = {"point": point.copy(), "age": 0, "confidence": detection["confidence"],
                                  "source": detection["source"], "valid": True, "contradiction": False}
            self.last_update["accepted"].append(ROLES[role])
        if self.target is None and 0 in self.objects and self.objects[0]["valid"]:
            self.target = self.objects[0]["point"].copy()
            self.target_age = self.objects[0]["age"]
        if stage == 0 and not self.covering_started and 0 in self.objects and self.objects[0]["age"] == 0:
            self.target = self.objects[0]["point"].copy()
            self.target_age = 0
        # The visible medium shell at the old base location supports a fresh base estimate.
        if stage > 0 and self.target is not None and 1 in detections:
            candidate = detections[1]["point"]
            if np.linalg.norm(candidate - self.target) <= float(self.detector.p["effect_distance"]):
                self.target = candidate.copy()
                self.target_age = 0
                self.effects["medium_at_base"] = "supported"
        if placement_complete:
            self.verify(stage, detections)
        self.clock += 1
        return detections

    def verify(self, stage, detections=None):
        role = 1 if stage == 0 else 2
        detections = {} if detections is None else detections
        status = "unknown"
        distance = None
        if self.target is not None and role in detections:
            distance = float(np.linalg.norm(detections[role]["point"] - self.target))
            status = "supported" if distance <= float(self.detector.p["effect_distance"]) else "contradicted"
        self.effects[f"placement_{stage + 1}"] = {"status": status, "base_distance_px": distance}
        return status

    def entry(self, stage):
        role = 1 if stage == 0 else 2
        source = self.objects.get(role)
        if self.target is None or source is None or not source["valid"]:
            return None
        return np.r_[source["point"], self.target]

    def invalidate_source(self, stage):
        role = 1 if stage == 0 else 2
        if role in self.objects:
            self.objects[role]["valid"] = False
            self.objects[role]["source"] = "interaction_invalidated"

    def debug(self):
        return {"objects": {ROLES[key]: {**value, "point": value["point"].tolist()}
                            for key, value in self.objects.items()},
                "target": None if self.target is None else self.target.tolist(),
                "target_age_decisions": self.target_age, "effects": self.effects,
                "last_update": self.last_update}


def design_vector(geometry, state, degree=1):
    source = (np.asarray(geometry[:2]) - [155., 120.]) / [50., 60.]
    target = (np.asarray(geometry[2:4]) - [155., 120.]) / [50., 60.]
    values = np.r_[source, target]
    if degree == 2:
        values = np.r_[values, source * source, target * target]
    return values


def resample(values, length):
    old = np.linspace(0., 1., len(values))
    new = np.linspace(0., 1., int(length))
    return np.stack([np.interp(new, old, values[:, dimension]) for dimension in range(values.shape[1])], axis=1)


class Policy:
    def __init__(self, parameters):
        self.p = parameters
        self.detector = Detector(parameters)
        self.features = FeatureState(self.detector)
        self.reset()

    def reset(self):
        self.features.reset()
        self.stage = 0
        self.plan = None
        self.progress = 0
        self.issued_count = 0
        self.issued_history = []
        self.last_issued = None
        self.measured = None
        self.stage_arm = None
        self.phase_knots = None
        self.pending_transition = False
        self.last_debug = {}
        self.visits = [0, 0]
        self.terminal = False
        self.retry_reason = None
        self.retry_geometry = None
        self.waiting_geometry = None

    def choose_arm(self, geometry):
        return 0 if geometry[0] >= float(self.p["arm_threshold"][self.stage]) else 1

    def make_plan(self, stage, arm, geometry, state):
        group = stage * 2 + arm
        degree = int(self.p["degree"])
        x = design_vector(geometry, state, degree)
        x = (x - self.p["input_mean"][group]) / self.p["input_scale"][group]
        curve = (np.r_[1., x] @ self.p["coefficients"][group]).reshape(-1, 16)
        mode = int(self.p.get("controller_mode", 0))
        if mode == 2:
            count = int(self.p["bank_counts"][group])
            bank_x = self.p["bank_inputs"][group, :count]
            state_delta = (self.p["bank_states"][group, :count][:, XYZ] - np.asarray(state)[XYZ]) / .06
            distances = np.mean((bank_x - x) ** 2, axis=1) + .15 * np.mean(state_delta * state_delta, axis=1)
            neighbors = np.argsort(distances)[:min(int(self.p["neighbors"]), count)]
            weights = 1. / np.maximum(distances[neighbors], .05)
            weights /= weights.sum()
            curve = np.sum(self.p["bank_curves"][group, neighbors] * weights[:, None, None], axis=0)
        # Gripper timing uses a fitted median event-aligned profile.
        curve[:, [7, 15]] = self.p["gripper_profiles"][group]
        if mode > 0:
            source_xy = (np.asarray(geometry[:2]) - [155., 120.]) / [50., 60.]
            target_xy = (np.asarray(geometry[2:4]) - [155., 120.]) / [50., 60.]
            source_basis = np.r_[1., source_xy, source_xy[0] * source_xy[1], source_xy[1] ** 2]
            target_basis = np.r_[1., target_xy, target_xy[0] * target_xy[1], target_xy[1] ** 2]
            source_anchor = source_basis @ self.p["source_anchor"][group]
            target_anchor = target_basis @ self.p["target_anchor"][group]
            start = arm * 8
            close, release = self.p["curve_knots"][1:3].astype(int)
            source_delta = source_anchor - curve[close, start:start + 3]
            target_delta = target_anchor - curve[release, start:start + 3]
            t = np.arange(len(curve))
            source_weight = np.interp(t, [0, close, release, len(curve) - 1], [0., 1., 0., 0.])
            target_weight = np.interp(t, [0, close, release, len(curve) - 1], [0., 0., 1., 0.])
            curve[:, start:start + 3] += source_weight[:, None] * source_delta + target_weight[:, None] * target_delta
        phase_lengths = self.p["phase_lengths"][group]
        knots = self.p["curve_knots"].astype(int)
        parts = [resample(curve[knots[index]:knots[index + 1] + 1], int(phase_lengths[index]) + 1)[:-1]
                 for index in range(3)]
        planned = np.concatenate(parts + [curve[-1:]], axis=0)
        planned = normalized_actions(planned)
        # Entry anchoring preserves continuity using current measurements and issued receipt.
        reference = np.asarray(state).copy() if self.last_issued is None else self.last_issued.copy()
        entry_delta = reference[XYZ] - planned[0, XYZ]
        fade_length = min(int(self.p["entry_blend"]), len(planned))
        fade = .5 * (1. + np.cos(np.linspace(0., np.pi, fade_length)))
        planned[:fade_length, XYZ] += fade[:, None] * entry_delta
        distance = float(np.sqrt(np.mean(x * x)))
        return planned, np.r_[0, np.cumsum(phase_lengths)].astype(int), distance

    def _enter(self, state):
        geometry = self.features.entry(self.stage)
        if geometry is None:
            return False
        self.stage_arm = self.choose_arm(geometry)
        self.plan, self.phase_knots, support = self.make_plan(self.stage, self.stage_arm, geometry, state)
        self.progress = 0
        self.visits[self.stage] += 1
        self.last_debug = {"entry_geometry": geometry.tolist(), "input_support_rms": support,
                           "arm": self.stage_arm, "plan_length": len(self.plan)}
        return True

    def predict(self, observation, horizon=16):
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        state = observation.get("robot_state")
        if state is None:
            raise ValueError("Current measured RAW16 state is required")
        self.measured = normalized_actions(np.asarray(state, dtype=float).reshape(1, 16))[0]
        rgb = observation.get("rgb")
        if rgb is None:
            raise ValueError("Current head RGB is required")
        carrying = self.plan is not None and self.phase_knots[1] <= self.progress < self.phase_knots[2]
        detections = self.features.update(rgb, min(self.stage, 1), carrying=carrying,
                                          placement_complete=self.pending_transition or self.terminal)
        if self.pending_transition:
            evidence = self.features.verify(self.stage, detections)
            # A visibly unchanged source supports a new invocation of this demonstrated skill.
            if evidence == "contradicted" and self._source_still_present(detections):
                geometry = self.features.entry(self.stage)
                if geometry is not None:
                    if self.retry_geometry is not None and np.linalg.norm(geometry - self.retry_geometry) <= float(self.p["update_distance"]):
                        self.waiting_geometry = geometry.copy()
                        self.retry_reason = "unchanged_geometry_after_complete_retry"
                    else:
                        self.retry_geometry = geometry.copy()
                        self.retry_reason = "visible_source_remains_at_entry_location"
                    self.plan = None
                    if self.stage == 0:
                        self.features.covering_started = False
            else:
                self.stage += 1
                self.plan = None
                self.retry_reason = None
                self.retry_geometry = None
                self.waiting_geometry = None
                if self.stage >= 2:
                    self.terminal = True
            self.pending_transition = False
        if self.terminal:
            hold = self.last_issued if self.last_issued is not None else self.measured
            return normalized_actions(np.repeat(hold[None], horizon, axis=0)).astype(np.float32)
        if self.waiting_geometry is not None:
            geometry = self.features.entry(self.stage)
            if geometry is None or np.linalg.norm(geometry - self.waiting_geometry) <= float(self.p["update_distance"]):
                return np.repeat(self.measured[None], horizon, axis=0).astype(np.float32)
            self.waiting_geometry = None
            self.retry_reason = "fresh_geometry_after_lack_of_progress"
        if self.plan is None and not self._enter(self.measured):
            self.last_debug = {"waiting_for_reliable_entry_geometry": True}
            return np.repeat(self.measured[None], horizon, axis=0).astype(np.float32)
        indices = np.minimum(np.arange(self.progress, self.progress + horizon), len(self.plan) - 1)
        return normalized_actions(self.plan[indices]).astype(np.float32)

    def _source_still_present(self, detections):
        role = 1 if self.stage == 0 else 2
        if role not in detections or self.features.target is None:
            return False
        entry = self.last_debug.get("entry_geometry")
        if entry is None:
            return False
        unchanged_source = np.linalg.norm(detections[role]["point"] - np.asarray(entry[:2])) <= float(self.p["update_distance"])
        source = self.features.objects.get(role)
        return source is not None and source["valid"] and unchanged_source and np.linalg.norm(
            detections[role]["point"] - self.features.target) > float(self.p["effect_distance"])

    def on_action_issued(self, action):
        value = np.asarray(action, dtype=float)
        if value.shape != (16,) or not np.isfinite(value).all():
            raise ValueError("Issued action must be finite RAW16")
        self.last_issued = value.copy()
        self.issued_history.append(value.copy())
        self.issued_count += 1
        if self.plan is not None and not self.terminal:
            previous = self.progress
            self.progress = min(self.progress + 1, len(self.plan))
            if previous < self.phase_knots[1] <= self.progress:
                self.features.invalidate_source(self.stage)
            if self.progress >= len(self.plan):
                self.pending_transition = True

    def get_debug_state(self):
        attainment = None
        if self.measured is not None and self.last_issued is not None:
            attainment = float(np.linalg.norm(self.measured[XYZ] - self.last_issued[XYZ]))
        return {"skill": "terminal" if self.terminal else ("cover_small_with_medium" if self.stage == 0 else "cover_pair_with_large"),
                "stage": self.stage, "progress": self.progress,
                "issued_count": self.issued_count, "visits": self.visits,
                "terminal": self.terminal, "retry_reason": self.retry_reason,
                "measured_to_last_issued_xyz_l2_m": attainment,
                "task_completion_evidence": self.features.effects,
                "feature_state": self.features.debug(), **self.last_debug}


def load_policy(bundle_dir):
    bundle = Path(bundle_dir)
    manifest = json.loads((bundle / "manifest.json").read_text())
    for relative, digest in manifest["artifacts"].items():
        if hashlib.sha256((bundle / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Artifact hash mismatch for {relative}")
    with np.load(bundle / "parameters.npz", allow_pickle=False) as archive:
        parameters = {key: archive[key] for key in archive.files}
    return Policy(parameters)
