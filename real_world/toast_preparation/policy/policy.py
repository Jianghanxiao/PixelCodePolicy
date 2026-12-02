"""Recorded contact paths conditioned on head-camera scene landmarks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np

STRIDE = 16
SKILLS = ("acquire", "insert", "lever", "extract", "place", "retreat")
LANDMARKS = ("bread", "appliance", "plate", "slot")
WIDTHS = (6, 2, 2, 3)
ARM_STARTS = (0, 8)


def _components(mask):
    count, labels, statistics, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(labels == idx, statistics[idx], centers[idx]) for idx in range(1, count)]


def _warm(image):
    red, green, blue = image.astype(np.int16).transpose(2, 0, 1)
    return ((red - blue > 22) & (green - blue > 6) & (red - green > 3)
            & (red - green < 68) & (red > 54))


def _bread(image):
    roi = image[30:157, 193:307]
    candidates = []
    for mask, (x, y, width, height, area), center in _components(_warm(roi)):
        if not (34 <= area <= 1500 and 4 <= width <= 47 and 10 <= height <= 69):
            continue
        yy, xx = np.nonzero(mask)
        points = np.column_stack((xx, yy))
        eigenvalues, axes = np.linalg.eigh(np.cov(points, rowvar=False))
        dx, dy = axes[:, -1]
        dark = np.max(roi, axis=2) < 65
        margin = dark[max(0, y - 6):y + height + 14, max(0, x - 15):x + width + 9]
        density = margin.mean()
        if density < .045:
            continue
        score = area * min(density / .17, 1) * min(height / 20, 1)
        feature = np.array([center[0] + 193, center[1] + 30, 2 * dx * dy,
                            (width / height), float(area), float(eigenvalues[0] / eigenvalues[1])])
        candidates.append((score, feature))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, data = candidates[0]
    if len(candidates) > 1 and candidates[1][0] > score * .76:
        return None
    return data, float(min(score / 160, 1))


def _appliance(image):
    roi = image[15:112, 109:197]
    dark = (np.max(roi, axis=2) < 88).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    candidates = []
    for _, (x, y, width, height, area), center in _components(dark):
        if (22 <= width <= 56 and 39 <= height <= 77 and 850 <= area <= 3300
                and 23 <= y + 15 <= 43 and x > 3 and x + width < roi.shape[1] - 3):
            if area / (width * height) >= .55:
                candidates.append((area, np.array([x + 109 + width / 2, y + 15 + height / 2])))
    if not candidates:
        return None
    area, location = max(candidates, key=lambda item: item[0])
    return location, float(min(area / 1500, 1))


def _floral(image):
    roi = image[57:174, 3:99]
    red, green, blue = roi.astype(np.int16).transpose(2, 0, 1)
    warm = (red - green > 20) & (red - blue > 20) & (red > 91)
    warm = cv2.morphologyEx(warm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    candidates = []
    for _, (_, _, width, height, area), center in _components(warm):
        if 20 <= area <= 850 and 5 <= width <= 44 and 6 <= height <= 42:
            candidates.append((area, center + [3, 57]))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    area, center = candidates[0]
    if len(candidates) > 1 and candidates[1][0] > .75 * area:
        return None
    return center, float(min(area / 95, 1))


def _circle(image):
    roi = image[51:186, :105]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, 1.2, 24,
                               param1=55, param2=22, minRadius=22, maxRadius=38)
    if circles is None:
        return None
    return circles[0, 0, :2].astype(float) + [0, 51], .72


def _slot(image, appliance):
    if appliance is None:
        return None
    x, y = np.rint(appliance).astype(int)
    region = image[y - 26:y + 26, x - 4:x + 23]
    warm = _warm(region)
    if not warm.size:
        return None
    yy, xx = np.nonzero(warm)
    if len(xx) < 25 or np.ptp(yy) < 7 or np.ptp(xx) > 24:
        return None
    return (np.array([x - 4 + np.median(xx), y - 26 + np.median(yy), len(xx)]),
            float(min(len(xx) / 105, 1)))


def detections(frame, previous_appliance=None):
    if frame is None:
        return {}, None
    image = np.asarray(frame)
    if image.shape != (240, 320, 3):
        return {}, None
    appliance = _appliance(image)
    slot_origin = appliance[0] if appliance is not None else previous_appliance
    flower = _floral(image)
    circle = _circle(image) if flower is not None else None
    plate = flower
    if circle is not None and np.linalg.norm(flower[0] - circle[0]) <= 16:
        plate = (circle[0], max(circle[1], flower[1]))
    elif flower is not None:
        plate = (flower[0] + [-4, 4], flower[1] * .82)
    return {"bread": _bread(image), "appliance": appliance, "plate": plate,
            "slot": _slot(image, slot_origin)}, image


@dataclass
class Landmark:
    value: np.ndarray
    confidence: float
    tick: int
    source: str = "head_rgb"


class Features:
    """Preserve static geometry across occlusion and expire moving-object estimates."""

    def __init__(self, confidence, radii, max_bread_age=48, max_slot_age=32):
        self.minimum = confidence
        self.radii = radii
        self.max_bread_age = max_bread_age
        self.max_slot_age = max_slot_age
        self.points = {}
        self.pending = {}
        self.image = None
        self.visible = set()
        self.tick = 0

    def update(self, frame, tick, skill):
        self.tick = tick
        appliance = self.points.get("appliance")
        found, self.image = detections(frame, None if appliance is None else appliance.value)
        self.visible = set()
        for i, key in enumerate(LANDMARKS):
            # These observations change identity or become occluded during interaction.
            relevant = (key != "bread" or skill == 0) and (key != "plate" or skill <= 4)
            value = found.get(key)
            if not relevant or value is None or value[1] < self.minimum[i]:
                continue
            coords, score = value
            prior = self.points.get(key)
            distance = 0 if prior is None else float(np.linalg.norm(prior.value[:2] - coords[:2]))
            if key != "slot" and distance > self.radii[i]:
                candidate = self.pending.get(key)
                if candidate is None or tick <= candidate.tick or np.linalg.norm(candidate.value[:2] - coords[:2]) > self.radii[i] / 2:
                    self.pending[key] = Landmark(coords, score, tick)
                    continue
                if tick - candidate.tick > 2 * STRIDE:
                    self.pending[key] = Landmark(coords, score, tick)
                    continue
            self.pending.pop(key, None)
            self.points[key] = Landmark(coords, score, tick)
            self.visible.add(key)

    def invalidate(self, key):
        self.points.pop(key, None)
        self.pending.pop(key, None)

    def value(self, key):
        point = self.points.get(key)
        if point is None:
            return np.full(WIDTHS[LANDMARKS.index(key)], np.nan)
        max_age = {"bread": self.max_bread_age, "slot": self.max_slot_age}.get(key)
        if max_age is not None and self.tick - point.tick > max_age:
            return np.full_like(point.value, np.nan)
        return point.value

    def debug(self):
        return {key: {"age_actions": self.tick - point.tick, "confidence": point.confidence,
                      "source": point.source, "xy": point.value[:2].tolist(),
                      "valid": bool(np.isfinite(self.value(key)).all()), "fresh": key in self.visible}
                for key, point in self.points.items()}


def descriptor(features, measured):
    arms = np.array(measured, copy=True).reshape(2, 8)
    arms[arms[:, 3] < 0, 3:7] *= -1
    return np.concatenate([*(features.value(name) for name in LANDMARKS),
                           arms[0, :7], arms[1, :7]])


def normalize_path(trajectory):
    output = np.array(trajectory, dtype=np.float64, copy=True)
    for arm in ARM_STARTS:
        quat = output[:, arm + 3:arm + 7]
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        output[:, arm + 7] = np.clip(output[:, arm + 7], 0, 1)
    return output


def _ease(p):
    return p * p * (3 - 2 * p)


def connect_entry(path, reference, n, cap=None):
    """Blend within the observed entry interval, ahead of the skill interaction."""
    if n < 2:
        return path
    result = path.copy()
    weight = (1 - _ease(np.linspace(0, 1, n)))[:, None]
    for arm in ARM_STARTS:
        delta = reference[arm:arm + 3] - path[0, arm:arm + 3]
        if cap is not None:
            norm = np.linalg.norm(delta)
            delta *= min(1.0, cap / max(norm, 1e-12))
        result[:n, arm:arm + 3] += weight * delta
        relative = reference[arm + 3:arm + 7]
        q = path[:n, arm + 3:arm + 7]
        sign = 1 if np.dot(relative, q[0]) >= 0 else -1
        result[:n, arm + 3:arm + 7] += weight * (sign * relative - q[0])
    return normalize_path(result)


def path_for(params, skill, values):
    center = params[f"center_{skill}"]
    scale = params[f"scale_{skill}"]
    values = np.where(np.isfinite(values), values, center)
    standard = np.clip((values - center) / scale, params[f"lower_{skill}"], params[f"upper_{skill}"])
    return normalize_path(params[f"mean_{skill}"] + np.tensordot(standard, params[f"coef_{skill}"], axes=1))


def wrist_component(image):
    if image is None:
        return 0
    frame = image[::3, ::3] if image.shape[:2] == (240, 320) else image
    crop = frame[18:75, 25:82]
    if crop.shape[:2] != (57, 57):
        return 0
    best = 0
    for _, (_, _, width, height, area), center in _components(_warm(crop)):
        if 8 <= width <= 47 and height >= 33 and np.linalg.norm(center - [28, 40]) <= 34:
            best = max(best, int(area))
    return best


def _effect(features, skill, start_bread, current_state, last_action, cfg, views):
    image = features.image
    attainment = None
    if last_action is not None:
        attainment = [float(np.linalg.norm(current_state[i:i + 3] - last_action[i:i + 3])) for i in ARM_STARTS]
    result = {"status": "unknown", "reason": "insufficient visual evidence",
              "measured_position_lag_m": attainment}
    wrist_name = "right_wrist" if skill == 0 else "left_wrist"
    if skill in (0, 3) and wrist_component(views.get(wrist_name)) >= cfg["wrist_bread_area"][int(skill == 3)]:
        result.update(status="observed", reason="elongated warm component close to the gripper")
    if image is None:
        return result
    if skill in (1, 2) and "slot" in features.visible:
        result.update(status="observed", reason="warm elongated appearance in the demonstrated slot")
    elif skill == 0 and start_bread is not None:
        rendered = _bread(image)
        # See both the original slice appearance and its holder to assert it stayed.
        if (rendered is not None and result["status"] != "observed"
                and np.linalg.norm(rendered[0][:2] - start_bread[:2]) <= cfg["stationary_bread_px"]):
            result.update(status="suspected", reason="slice appearance remains at source")
        elif rendered is None and result["status"] == "unknown":
            result.update(reason="source slice appearance missing following the grasp")
    elif skill in (4, 5):
        plate = features.value("plate")
        if np.isfinite(plate).all():
            x, y = np.rint(plate).astype(int)
            lower_x, lower_y = max(0, x - 24), max(0, y - 22)
            roi = image[lower_y:y + 23, lower_x:x + 25]
            warm = _warm(roi)
            for _, (_, _, width, height, area), center in _components(warm):
                if width >= 12 and height >= 12 and area >= cfg["plate_bread_area"]:
                    if np.linalg.norm(center + [lower_x, lower_y] - plate) <= 25:
                        result.update(status="observed", reason="bread-sized warm component over remembered dish")
                        break
    return result


class Policy:
    def __init__(self, params, cfg):
        self.params = params
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.features = Features(self.cfg["confidence"], self.cfg["update_radii_px"])
        self.skill = 0
        self.plan = None
        self.cursor = 0
        self.issued = 0
        self.last_action = None
        self.initial_bread = None
        self.effect = {}
        self.checked_effects = {}
        self.terminal = False
        self.wait_frames = 0
        self.entry = None
        self.retry_slot_observation = False

    def predict(self, observation, horizon=16):
        if self.terminal:
            return np.repeat(self.last_action[None], horizon, axis=0)
        measured = observation.robot_state
        if measured is None:
            measured = observation.initial_state
        if measured is None:
            if self.last_action is None:
                raise ValueError("Initial measured robot state is required")
            measured = self.last_action
        measured = normalize_path(np.asarray(measured)[None])[0]
        image = observation.rgb
        if image is None and observation.rgb_views:
            image = observation.rgb_views.get("head")
        if self.plan is not None and self.cursor == len(self.plan):
            feature_skill = min(self.skill + 1, len(SKILLS) - 1)
        else:
            feature_skill = self.skill
        self.features.update(image, self.issued, feature_skill)
        if self.initial_bread is None and self.skill == 0 and np.isfinite(self.features.value("bread")).all():
            self.initial_bread = self.features.value("bread").copy()
        if self.plan is not None and self.cursor == len(self.plan):
            self.effect = _effect(self.features, self.skill, self.initial_bread, measured,
                                  self.last_action, self.cfg, observation.rgb_views or {})
            self.checked_effects[SKILLS[self.skill]] = self.effect
            if self.skill == 2 and self._should_wait():
                self.retry_slot_observation = True
                self.wait_frames = self.cfg["lever_observation_wait_actions"]
                self.cursor = 0
                self.plan = np.repeat(self.last_action[None], self.wait_frames, axis=0)
            else:
                if self.skill == 0:
                    self.features.invalidate("bread")
                self.skill += 1
                self.plan = None
                self.cursor = 0
                if self.skill == len(SKILLS):
                    self.terminal = True
                    return np.repeat(self.last_action[None], horizon, axis=0)
        if self.plan is None:
            self.entry = descriptor(self.features, measured)
            path = path_for(self.params, self.skill, self.entry)
            reference = measured if self.last_action is None else self.last_action
            self.plan = connect_entry(path, reference, self.cfg["entry_blend_actions"][self.skill]).astype(np.float32)
        indexes = np.minimum(self.cursor + np.arange(horizon), len(self.plan) - 1)
        return np.ascontiguousarray(self.plan[indexes], dtype=np.float32)

    def _should_wait(self):
        # A visible aperture without exposed bread after the press admits a
        # demonstrated stationary observation interval before left-arm pickup.
        return (not self.retry_slot_observation and self.cfg["lever_observation_wait_actions"] > 0
                and "appliance" in self.features.visible and "slot" not in self.features.visible
                and self.features.image is not None)

    def on_action_issued(self, action):
        if self.plan is None and not self.terminal:
            raise RuntimeError("An action receipt requires a generated action plan")
        self.last_action = np.array(action, dtype=np.float32, copy=True)
        self.issued += 1
        if self.plan is not None:
            self.cursor = min(self.cursor + 1, len(self.plan))

    def get_debug_state(self):
        return {"skill": "terminal" if self.terminal else SKILLS[self.skill], "issued_actions": self.issued,
                "skill_actions": self.cursor, "features": self.features.debug(),
                "effects": self.checked_effects, "lever_observation_wait_actions": self.wait_frames}


def load_policy(bundle_dir):
    folder = Path(bundle_dir)
    with np.load(folder / "parameters.npz", allow_pickle=False) as file:
        params = {name: file[name] for name in file.files}
    cfg = json.loads((folder / "fit_config.json").read_text())
    return Policy(params, cfg)
