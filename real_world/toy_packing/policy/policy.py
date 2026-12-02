"""Interpretable, demonstration-fitted bimanual skill controller."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

cv2.setNumThreads(2)

FEATURE_NAMES = [
    'toy_x', 'toy_y', 'toy_area', 'toy_angle_cos2', 'toy_angle_sin2',
    'box_x', 'box_y', 'box_width', 'box_height', 'box_area',
    'wrist1_toy_x', 'wrist1_toy_y', 'wrist1_toy_area',
    'wrist2_toy_x', 'wrist2_toy_y', 'wrist2_toy_area',
]
SKILL_NAMES = ['acquire_toy', 'transfer_and_release', 'clear_and_prepare',
               'engage_lid', 'fold_and_press', 'withdraw']
POSITION_COLUMNS = [0, 1, 2, 8, 9, 10]
QUATERNION_SLICES = [slice(3, 7), slice(11, 15)]


def normalize_actions(actions):
    result = np.asarray(actions, dtype=np.float64).copy()
    for sl in QUATERNION_SLICES:
        q = result[..., sl]
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        fallback = np.zeros_like(q)
        fallback[..., 0] = 1.0
        result[..., sl] = np.where(norm > 1e-10, q / np.maximum(norm, 1e-10), fallback)
    result[..., [7, 15]] = np.clip(result[..., [7, 15]], 0, 1)
    return result.astype(np.float32)



def quaternion_multiply(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    w1, x1, y1, z1 = np.moveaxis(first, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(second, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def relative_trajectory(trajectory, entry_command):
    result = normalize_actions(trajectory).astype(float)
    entry = normalize_actions(np.asarray(entry_command)[None])[0]
    result[..., POSITION_COLUMNS] -= entry[POSITION_COLUMNS]
    for sl in QUATERNION_SLICES:
        inverse = entry[sl].copy()
        inverse[1:] *= -1
        result[..., sl] = quaternion_multiply(inverse, result[..., sl])
        negative = result[..., sl.start] < 0
        result[..., sl] = np.where(negative[..., None], -result[..., sl], result[..., sl])
    return result


def absolute_trajectory(trajectory, entry_command):
    result = np.asarray(trajectory, dtype=float).copy()
    entry = normalize_actions(np.asarray(entry_command)[None])[0]
    result[..., POSITION_COLUMNS] += entry[POSITION_COLUMNS]
    for sl in QUATERNION_SLICES:
        result[..., sl] = quaternion_multiply(entry[sl], result[..., sl])
    return normalize_actions(result)


def _component(mask, minimum_area, maximum_area, expected=None):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    choices = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if minimum_area <= area <= maximum_area and width >= 3 and height >= 3:
            score = float(area)
            if expected is not None:
                score /= 1 + np.sum((centers[label] - expected) ** 2) / 1600
            choices.append((score, label))
    if not choices:
        return None
    choices.sort(reverse=True)
    score, label = choices[0]
    x, y, width, height, area = stats[label]
    ys, xs = np.where(labels == label)
    covariance = np.cov(np.stack([xs, ys])) if area >= 3 else np.eye(2)
    _, axes = np.linalg.eigh(covariance)
    axis = axes[:, -1]
    ambiguity = choices[1][0] / max(score, 1) if len(choices) > 1 else 0.0
    return {'center': centers[label].astype(float), 'area': float(area),
            'bbox': [int(x), int(y), int(width), int(height)],
            'axis': axis, 'ambiguity': float(ambiguity)}


def extract_features(views, method='hsv'):
    """Classical color/shape measurements. Coordinates are normalized pixels."""
    values = np.full(16, np.nan, dtype=np.float64)
    confidence = np.zeros(4, dtype=np.float64)
    details = {}
    for view_index, name in enumerate(('head', 'wrist_1', 'wrist_2')):
        rgb = views.get(name)
        if rgb is None:
            continue
        rgb = np.asarray(rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        if method == 'hsv':
            blue = (h >= 80) & (h <= 119) & (s >= 34) & (v >= 35) & (v <= 225)
        else:
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            blue = (lab[..., 2] < 132) & (lab[..., 1] < 127) & (s >= 24) & (v >= 35) & (v <= 225)
        if name == 'head':
            blue[:int(height * .30)] = False
            blue[int(height * .88):] = False
            blue[:, int(width * .78):] = False
        else:
            blue[:int(height * .18)] = False
            blue[int(height * .84):] = False
        blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        component = _component(blue, 18 if name == 'head' else 100, 2400 if name == 'head' else 9000)
        if component is not None:
            x, y = component['center'] / np.array([width, height])
            area = component['area'] / (width * height)
            aspect = max(component['bbox'][2:]) / max(1, min(component['bbox'][2:]))
            reliability = max(0.0, 1 - component['ambiguity']) * min(1.0, component['area'] / 70)
            if aspect > 4:
                reliability *= .3
            if name == 'head':
                vx, vy = component['axis']
                values[:5] = [x, y, area, vx * vx - vy * vy, 2 * vx * vy]
                confidence[0] = reliability
            else:
                start = 10 if name == 'wrist_1' else 13
                values[start:start + 3] = [x, y, area]
                confidence[2 if name == 'wrist_1' else 3] = reliability
            details[name + '_toy'] = component
        if name == 'head':
            pink = ((h <= 12) | (h >= 174)) & (s >= 55) & (s <= 190) & (v >= 70)
            pink[:int(height * .27)] = False
            pink[int(height * .93):] = False
            pink[:, :int(width * .22)] = False
            pink[:, int(width * .80):] = False
            pink = cv2.morphologyEx(pink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            box = _component(pink, 500, width * height * .5, expected=np.array([width * .5, height * .57]))
            if box is not None:
                x, y = box['center'] / np.array([width, height])
                _, _, box_width, box_height = box['bbox']
                values[5:10] = [x, y, box_width / width, box_height / height, box['area'] / (width * height)]
                confidence[1] = max(0.0, 1 - box['ambiguity'])
                details['head_box'] = box
    return values, confidence, details


class FeatureState:
    """Confidence-aware causal memory. Fresh and historical sources stay explicit."""
    GROUPS = [slice(0, 5), slice(5, 10), slice(10, 13), slice(13, 16)]

    def __init__(self, threshold=.35, jump_limit=.20):
        self.threshold = float(threshold)
        self.jump_limit = float(jump_limit)
        self.values = np.full(16, np.nan)
        self.confidence = np.zeros(4)
        self.age = np.zeros(4, dtype=int)
        self.source = ['missing'] * 4
        self.pending = [None] * 4
        self.updates = 0

    def update(self, values, confidence):
        self.updates += 1
        for index, group in enumerate(self.GROUPS):
            self.age[index] += 1
            fresh = np.asarray(values[group])
            valid = np.all(np.isfinite(fresh)) and confidence[index] >= self.threshold
            if not valid:
                self.source[index] = 'historical' if np.all(np.isfinite(self.values[group])) else 'missing'
                continue
            old = self.values[group]
            jump = np.all(np.isfinite(old)) and np.linalg.norm(fresh[:2] - old[:2]) > self.jump_limit
            if jump:
                pending = self.pending[index]
                if pending is None or np.linalg.norm(fresh[:2] - pending[:2]) > .04:
                    self.pending[index] = fresh.copy()
                    self.source[index] = 'contradiction_pending'
                    continue
            self.values[group] = fresh
            self.confidence[index] = confidence[index]
            self.age[index] = 0
            self.source[index] = 'current'
            self.pending[index] = None

    def invalidate(self, group_index):
        self.values[self.GROUPS[group_index]] = np.nan
        self.confidence[group_index] = 0
        self.source[group_index] = 'interaction_invalidated'
        self.pending[group_index] = None

    def debug(self):
        return {'values': [None if not np.isfinite(v) else float(v) for v in self.values],
                'confidence': self.confidence.tolist(), 'age_observations': self.age.tolist(),
                'source': list(self.source), 'update_count': self.updates}


def controller_input(features, state, selection, entry_command=None):
    values = np.asarray(features, dtype=float)
    state = np.asarray(state, dtype=float)
    entry_command = state if entry_command is None else np.asarray(entry_command, dtype=float)
    entry_positions = entry_command[POSITION_COLUMNS]
    if selection == 'head':
        return np.concatenate([values[[0, 1, 5, 6, 7, 8]], entry_positions])
    if selection == 'head_state':
        return np.concatenate([values[[0, 1, 5, 6, 7, 8]], state[POSITION_COLUMNS], entry_positions])
    if selection == 'multiview_state':
        return np.concatenate([values[[0, 1, 5, 6, 7, 8, 10, 11, 13, 14]], state[POSITION_COLUMNS], entry_positions])
    raise ValueError(selection)


def predict_trajectory(model, skill, features, state, method=None, entry_command=None):
    entry_command = state if entry_command is None else np.asarray(entry_command, dtype=float)
    x = controller_input(features, state, str(model['selection'].item()), entry_command)
    median = model[f'median_{skill}']
    x = np.where(np.isfinite(x), x, median)
    z = (x - model[f'center_{skill}']) / model[f'scale_{skill}']
    kind = method or str(model['controller'].item())
    if kind == 'ridge':
        trajectory = np.concatenate([[1.0], z]) @ model[f'coef_{skill}']
        trajectory = trajectory.reshape(int(model['grid'].item()), 16)
    else:
        samples = model[f'inputs_{skill}']
        distance = np.mean((samples - z) ** 2, axis=1)
        nearest = int(np.argmin(distance))
        trajectory = model[f'trajectories_{skill}'][nearest].copy()
    return absolute_trajectory(trajectory, entry_command), float(np.sqrt(np.mean(z ** 2)))


def resample_trajectory(trajectory, length):
    grid = np.linspace(0, len(trajectory) - 1, int(length))
    values = np.stack([np.interp(grid, np.arange(len(trajectory)), trajectory[:, col]) for col in range(16)], axis=1)
    return normalize_actions(values)


class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((self.bundle_dir / 'manifest.json').read_text())
        for filename, expected in self.manifest['artifacts'].items():
            actual = hashlib.sha256((self.bundle_dir / filename).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Artifact hash mismatch for {filename}')
        self.model = dict(np.load(self.bundle_dir / 'parameters.npz', allow_pickle=False))
        self.structure = json.loads((self.bundle_dir / 'task_structure.json').read_text())
        self.reset()

    def reset(self):
        self.features = FeatureState(float(self.model['feature_threshold']), float(self.model['jump_limit']))
        self.active_skill = 0
        self.skill_progress = 0
        self.plan = None
        self.issued = []
        self.accepted_count = 0
        self.last_packet = None
        self.last_state = None
        self.terminal = False
        self.sequence_end = False
        self.effects = []
        self.last_effect = {'certainty': 'unknown', 'evidence': 'no skill boundary yet'}
        self.plan_generation = 0
        self.support_distance = None
        self.release_outside_positions = []
        self.last_retry_geometry = None
        self.transition_history = []
        self.terminal_reason = None
        self.skill_accepted = 0
        self.continuation = False
        self.continuation_cursor = 0
        self.entry_measured_state = None
        self.entry_features = None
        self.measured_motion_max_m = 0.0
        self.measured_progress_index = 0
        self.endpoint_attained = False
        self.acquisition_attained = False
        self.acquisition_evidence = None
        self.last_boundary_evaluation = None
        self.attainment = {}
        self.boundary_history = []

    @staticmethod
    def _get(observation, key, default=None):
        if isinstance(observation, dict):
            return observation.get(key, default)
        return getattr(observation, key, default)

    def _observe(self, observation):
        state = self._get(observation, 'robot_state')
        if state is None:
            state = self._get(observation, 'initial_state')
        if state is None or np.asarray(state).shape != (16,) or not np.all(np.isfinite(state)):
            raise ValueError('A finite measured RAW16 robot state is required')
        state = np.asarray(state, dtype=np.float64)
        views = dict(self._get(observation, 'rgb_views', {}) or {})
        head = self._get(observation, 'rgb')
        views['head'] = views.get('head') if head is None else head
        for name in self.manifest['observation_cameras']:
            if views.get(name) is None:
                raise ValueError(f'Missing required RGB camera {name}')
        views = {name: views[name] for name in self.manifest['observation_cameras']}
        signature = hashlib.blake2b(digest_size=16)
        signature.update(state.tobytes())
        for name in self.manifest['observation_cameras']:
            signature.update(np.ascontiguousarray(views[name]).tobytes())
        signature.update(repr((self._get(observation, 'timestamp'), self._get(observation, 'action_index'))).encode())
        packet = signature.digest()
        fresh = packet != self.last_packet
        if fresh:
            values, confidence, _ = extract_features(views, str(self.model['feature_method'].item()))
            self.features.update(values, confidence)
            self.last_state = state.copy()
            self.last_packet = packet
            if self.active_skill == 1 and self.plan is not None and self.skill_progress >= .8 * len(self.plan):
                effect = self._verify(1, state)
                if effect['certainty'] == 'contradicted':
                    self.release_outside_positions.append(self.features.values[:2].copy())
                    self.release_outside_positions = self.release_outside_positions[-2:]
                else:
                    self.release_outside_positions = []
        return state, fresh

    def _verify(self, skill, measured_state):
        current = self.features.values
        raw = self.features.source
        toy_current = raw[0] == 'current'
        box_current = raw[1] == 'current'
        attained = None
        if self.plan is not None:
            attained = float(np.max(np.linalg.norm((measured_state - self.plan[-1])[POSITION_COLUMNS].reshape(2, 3), axis=1)))
        evidence = {'skill': SKILL_NAMES[skill], 'measured_attainment': dict(self.attainment), 'measured_endpoint_error_m': attained,
                    'certainty': 'unknown', 'task_effect': 'unknown', 'feature_source': list(raw)}
        if skill == 0 and self.features.source[2] == 'current':
            local = current[10:13]
            evidence['wrist1_toy_visible'] = True
            if .30 < local[0] < .70 and .25 < local[1] < .83:
                evidence.update(certainty='supported', task_effect='toy_near_acquiring_gripper')
        if skill in (1, 2) and toy_current and box_current:
            delta = np.abs(current[:2] - current[5:7])
            evidence['toy_box_offset_normalized'] = delta.tolist()
            if delta[0] < current[7] * .5 and delta[1] < current[8] * .65:
                evidence.update(certainty='supported', task_effect='toy_projects_inside_box_region')
            else:
                evidence.update(certainty='contradicted', task_effect='toy_projects_outside_box_region')
        if skill >= 4 and box_current:
            ratio = current[8] / max(current[7], 1e-6)
            evidence['box_height_width_ratio'] = float(ratio)
            threshold = float(self.model['closed_ratio_threshold'])
            if ratio < threshold:
                evidence.update(certainty='supported', task_effect='lid_closed_appearance')
        return evidence

    def _update_attainment(self, measured_state):
        if self.plan is None:
            return
        measured = normalize_actions(np.asarray(measured_state)[None])[0]
        positions = np.linalg.norm((self.plan[:, POSITION_COLUMNS] - measured[POSITION_COLUMNS]).reshape(-1, 2, 3), axis=2)
        angles = []
        for sl in QUATERNION_SLICES:
            dot = np.abs(np.sum(self.plan[:, sl] * measured[sl], axis=1))
            angles.append(np.degrees(2 * np.arccos(np.clip(dot, 0, 1))))
        angles = np.stack(angles, axis=1)
        position_tolerance = self.model['attainment_position_tolerance_m'][self.active_skill]
        angle_tolerance = self.model['attainment_orientation_tolerance_deg'][self.active_skill]
        cost = np.max(positions / position_tolerance, axis=1) + np.max(angles / angle_tolerance, axis=1)
        self.measured_progress_index = int(np.argmin(cost))
        moved = np.linalg.norm((measured[POSITION_COLUMNS] - self.entry_measured_state[POSITION_COLUMNS]).reshape(2, 3), axis=1)
        self.measured_motion_max_m = max(self.measured_motion_max_m, float(np.max(moved)))
        endpoint_now = bool(np.all(positions[-1] <= position_tolerance) and np.all(angles[-1] <= angle_tolerance))
        self.endpoint_attained = self.endpoint_attained or endpoint_now
        arm = int(self.model['acquisition_arm'])
        grip_column = 7 + 8 * arm
        contact_pose = bool(positions[-1, arm] <= position_tolerance[arm] and angles[-1, arm] <= angle_tolerance[arm])
        grip_closed = bool(measured[grip_column] <= float(self.model['acquisition_contact_threshold']))
        grip_open = bool(measured[grip_column] >= float(self.model['acquisition_open_threshold']))
        if self.active_skill == 0:
            if contact_pose and grip_closed:
                self.acquisition_attained = True
                self.acquisition_evidence = {'accepted_count': int(self.accepted_count),
                                             'measured_gripper': float(measured[grip_column]),
                                             'position_error_m': float(positions[-1, arm]),
                                             'orientation_error_deg': float(angles[-1, arm])}
            if grip_open:
                self.acquisition_attained = False
        self.attainment = {'endpoint_position_error_by_arm_m': positions[-1].tolist(),
                           'endpoint_orientation_error_by_arm_deg': angles[-1].tolist(),
                           'endpoint_compatible_now': endpoint_now,
                           'endpoint_compatible_seen': bool(self.endpoint_attained),
                           'measured_path_index': int(self.measured_progress_index),
                           'maximum_measured_motion_m': float(self.measured_motion_max_m),
                           'acquisition_prerequisite_supported': bool(self.acquisition_attained),
                           'acquiring_gripper_open': grip_open,
                           'acquiring_gripper_closed': grip_closed,
                           'acquisition_contact_evidence': self.acquisition_evidence}

    def _continue_unattained(self, reason):
        budget = int(self.model['skill_execution_budgets'][self.active_skill])
        if self.skill_accepted >= budget:
            self.terminal = True
            self.terminal_reason = reason + '_at_demonstrated_execution_budget'
            self.transition_history.append({'from': self.active_skill, 'to': 'terminal',
                                            'reason': self.terminal_reason,
                                            'accepted_in_skill': int(self.skill_accepted),
                                            'execution_budget': budget})
            return
        if not self.continuation:
            self.continuation = True
            self.continuation_cursor = int(self.measured_progress_index)
        self.continuation_cursor = max(self.continuation_cursor, int(self.measured_progress_index))
        self.boundary_history.append({'skill': int(self.active_skill), 'accepted_in_skill': int(self.skill_accepted),
                                      'decision': 'continue_committed_unattained_motion', 'reason': reason,
                                      'continuation_cursor': int(self.continuation_cursor), 'execution_budget': budget})

    def _advance(self, effect, measured_state):
        previous = self.active_skill
        if previous == 0 and not self.acquisition_attained:
            self._continue_unattained('acquisition_contact_prerequisite_unattained')
            return
        stationary = self.measured_motion_max_m < float(self.model['minimum_supported_motion_m'][previous])
        if not self.endpoint_attained and stationary:
            self._continue_unattained('measured_motion_prerequisite_unattained')
            return
        stable_failure = (previous == 1 and effect['certainty'] == 'contradicted'
                          and len(self.release_outside_positions) == 2
                          and np.linalg.norm(self.release_outside_positions[0] - self.release_outside_positions[1]) < .025
                          and measured_state[15] >= float(self.model['release_open_threshold']))
        if stable_failure:
            geometry = self.features.values[[0, 1, 5, 6]].copy()
            entry_command = self.issued[-1] if self.issued else measured_state
            _, support = predict_trajectory(self.model, 0, self.features.values, measured_state, entry_command=entry_command)
            repeated = (self.last_retry_geometry is not None
                        and np.linalg.norm(geometry - self.last_retry_geometry) < .025)
            if repeated or support > float(self.model['support_threshold_0']):
                self.terminal = True
                self.terminal_reason = 'no_geometric_progress_after_retry' if repeated else 'placement_contradiction_outside_demonstrated_retry_entry_support'
                self.transition_history.append({'from': previous, 'to': 'terminal', 'reason': self.terminal_reason})
                return
            self.last_retry_geometry = geometry
            self.active_skill = 0
            self.transition_history.append({'from': previous, 'to': 0, 'reason': 'stable_outside_box_toy_and_supported_new_acquisition_entry'})
        else:
            self.active_skill += 1
            self.transition_history.append({'from': previous, 'to': self.active_skill,
                                            'reason': 'measured_prerequisite_supported_nominal_composition',
                                            'effect_certainty': effect['certainty']})
        self.plan = None
        self.skill_progress = 0
        self.continuation = False
        self.continuation_cursor = 0
        self.release_outside_positions = []
        self.last_boundary_evaluation = None
        if self.active_skill == 1:
            self.features.invalidate(0)
        if self.active_skill >= len(SKILL_NAMES):
            self.sequence_end = True
            self.terminal = True
            self.terminal_reason = 'demonstrated_skill_sequence_completed'

    def _start_plan(self, measured_state):
        entry_command = self.issued[-1] if self.issued else measured_state
        trajectory, support = predict_trajectory(self.model, self.active_skill, self.features.values, measured_state, entry_command=entry_command)
        duration = int(self.model['durations'][self.active_skill])
        self.plan = resample_trajectory(trajectory, duration)
        self.support_distance = support
        self.skill_progress = 0
        self.plan_generation += 1
        self.skill_accepted = 0
        self.continuation = False
        self.continuation_cursor = 0
        self.entry_measured_state = np.asarray(measured_state, dtype=float).copy()
        self.entry_features = self.features.values.copy()
        self.measured_motion_max_m = 0.0
        self.endpoint_attained = False
        self.measured_progress_index = 0
        self.last_boundary_evaluation = None
        if self.active_skill == 0:
            self.acquisition_attained = False
            self.acquisition_evidence = None
        self._update_attainment(measured_state)

    def predict(self, observation, horizon=16):
        if int(horizon) <= 0:
            raise ValueError('horizon must be positive')
        state, _ = self._observe(observation)
        if self.terminal:
            return np.repeat(normalize_actions(state[None]), int(horizon), axis=0)
        if self.plan is not None:
            self._update_attainment(state)
        if self.plan is not None and self.skill_progress >= len(self.plan):
            evaluation = (self.accepted_count, self.last_packet)
            if evaluation != self.last_boundary_evaluation:
                self.last_boundary_evaluation = evaluation
                effect = self._verify(self.active_skill, state)
                self.last_effect = effect
                previous = self.active_skill
                self._advance(effect, state)
                if self.active_skill != previous or self.terminal:
                    self.effects.append(effect)
            if self.terminal:
                return np.repeat(normalize_actions(state[None]), int(horizon), axis=0)
        if self.plan is None:
            self._start_plan(state)
        cursor = self.continuation_cursor if self.continuation else self.skill_progress
        indices = np.minimum(cursor + np.arange(int(horizon)), len(self.plan) - 1)
        return self.plan[indices].copy()

    def on_action_issued(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (16,) or not np.all(np.isfinite(action)):
            raise ValueError('Issued action must be finite RAW16')
        if self.terminal:
            raise RuntimeError('Cannot accept actions after terminal')
        self.issued.append(action.copy())
        self.accepted_count += 1
        self.skill_accepted += 1
        if self.plan is not None:
            if self.continuation:
                self.continuation_cursor = min(self.continuation_cursor + 1, len(self.plan))
            else:
                self.skill_progress = min(self.skill_progress + 1, len(self.plan))

    def get_debug_state(self):
        return {'terminal': bool(self.terminal), 'sequence_end': bool(self.sequence_end),
                'active_skill': SKILL_NAMES[self.active_skill] if self.active_skill < len(SKILL_NAMES) else 'sequence_end',
                'skill_index': int(self.active_skill), 'skill_progress': int(self.skill_progress),
                'planned_length': 0 if self.plan is None else len(self.plan),
                'plan_entry_feature_values': None if self.entry_features is None else [None if not np.isfinite(value) else float(value) for value in self.entry_features],
                'plan_entry_measured_state': None if self.entry_measured_state is None else self.entry_measured_state.tolist(),
                'accepted_in_skill': int(self.skill_accepted), 'continuation': bool(self.continuation),
                'continuation_cursor': int(self.continuation_cursor), 'measured_attainment': dict(self.attainment),
                'boundary_history': list(self.boundary_history),
                'accepted_commands': int(self.accepted_count), 'issued_history_length': len(self.issued),
                'plan_generation': int(self.plan_generation), 'support_distance': self.support_distance,
                'task_effect': dict(self.last_effect), 'effect_history': list(self.effects),
                'last_measured_robot_state': None if self.last_state is None else self.last_state.tolist(),
                'terminal_reason': self.terminal_reason, 'transition_history': list(self.transition_history),
                'feature_state': self.features.debug()}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
