"""Interpretable, demonstration-fitted battery-to-tray policy."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

cv2.setNumThreads(2)
SKILLS = ('approach', 'grasp', 'lift_transfer', 'insert', 'release', 'retreat')


def normalize_actions(actions):
    actions = np.asarray(actions, dtype=np.float64).copy()
    for start in (3, 11):
        quaternions = actions[..., start:start + 4]
        norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
        actions[..., start:start + 4] = quaternions / np.maximum(norms, 1e-12)
    actions[..., [7, 15]] = np.clip(actions[..., [7, 15]], 0, 1)
    return actions


def resample(values, count):
    values = np.asarray(values)
    points = np.linspace(0, len(values) - 1, count)
    result = np.stack([np.interp(points, np.arange(len(values)), values[:, j])
                       for j in range(values.shape[1])], axis=1)
    return result


class Vision:
    def __init__(self, background, centers, box, settings, source_templates=None):
        self.background = background.astype(np.uint8)
        self.centers = np.asarray(centers, dtype=float)
        self.box = np.asarray(box, dtype=int)
        self.settings = settings
        self.source_templates = source_templates
        self.gray_background = cv2.cvtColor(self.background, cv2.COLOR_RGB2GRAY)
        x, y, width, height = self.box
        self.template = self.gray_background[y:y + height, x:x + width]

    def extract(self, rgb):
        if rgb is None:
            return {'source': None, 'target': None, 'tray_valid': False,
                    'occupied': None, 'reason': 'missing_rgb'}
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.shape != self.background.shape:
            raise ValueError('Head RGB resolution differs from demonstrated 320x240 geometry')
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        x, y, width, height = self.box
        radius = 6
        region = gray[y - radius:y + height + radius, x - radius:x + width + radius]
        scores = cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED)
        _, correlation, _, location = cv2.minMaxLoc(scores)
        shift = np.array(location) - radius
        centers = self.centers + shift
        values = []
        for u, v in centers:
            u, v = int(round(u)), int(round(v))
            values.append(float(np.median(gray[v - 3:v + 4, u - 3:u + 4])))
        values = np.asarray(values)
        occupied = values > self.settings['occupied_threshold']
        missing = np.flatnonzero(~occupied)
        tray_valid = bool(correlation >= self.settings['tray_correlation_min']
                          and len(missing) <= 1
                          and np.median(values[occupied]) > self.settings['occupied_threshold'])
        target = None
        if tray_valid and len(missing) == 1:
            index = int(missing[0])
            margin = float(np.partition(values, 1)[1] - values[index])
            if margin >= self.settings['target_margin_min']:
                target = {'uv': centers[index].tolist(), 'cell': index,
                          'confidence': float(min(1, margin / self.settings['target_margin_reference']))}
        difference = np.max(np.abs(rgb.astype(np.int16) - self.background.astype(np.int16)), axis=2)
        foreground = (difference > self.settings['difference_threshold']).astype(np.uint8)
        foreground[:55] = 0
        foreground[220:] = 0
        foreground[:, :60] = 0
        foreground[:, 260:] = 0
        foreground[y:y + height, x:x + width] = 0
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
        candidates = []
        for index in range(1, count):
            left, top, bw, bh, area = stats[index]
            if not (35 <= area <= 850 and 6 <= bw <= 35 and 4 <= bh <= 40):
                continue
            component = labels[top:top + min(bh, 8), left:left + bw] == index
            rows, columns = np.where(component)
            if len(columns) < 8:
                continue
            u = float(left + np.median(columns))
            v = float(top + min(bw * .35, bh * .45))
            patch = cv2.resize(rgb[top:top + bh, left:left + bw], (12, 18)).astype(float) / 255
            appearance_error = 0.
            if self.source_templates is not None:
                appearance_error = float(np.min(np.sqrt(np.mean((self.source_templates - patch) ** 2, axis=(1,2,3)))))
                if appearance_error > self.settings['source_appearance_max_error']:
                    continue
            candidates.append((int(area), u, v, int(bw), int(bh), appearance_error, patch))
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        source = None
        if candidates:
            area, u, v, bw, bh, appearance_error, patch = candidates[0]
            unambiguous = len(candidates) == 1 or area > 2 * candidates[1][0]
            if unambiguous:
                source = {'uv': [u, v], 'confidence': 1.0 if len(candidates) == 1 else .8,
                          'area': area, 'width': bw, 'height': bh, 'appearance_error': appearance_error,
                          'identity_verified': self.source_templates is not None}
        return {'source': source, 'target': target, 'tray_valid': tray_valid,
                'occupied': occupied.astype(int).tolist() if tray_valid else None,
                'tray_correlation': float(correlation), 'cell_values': values.tolist(),
                'tray_shift': shift.tolist(), 'source_candidates': len(candidates)}


class FeatureMemory:
    def __init__(self, jump_limit):
        self.jump_limit = float(jump_limit)
        self.entries = {}
        self.pending = {}
        self.counter = 0

    def update(self, features, skill_index=0):
        self.counter += 1
        for name in ('source', 'target'):
            incoming = features.get(name)
            old = self.entries.get(name)
            if incoming is None:
                if old:
                    old['age'] += 1
                    old['fresh'] = False
                continue
            if name == 'source' and skill_index >= 1:
                if old:
                    old['age'] += 1
                    old['fresh'] = False
                    old['valid_for_table_control'] = False
                continue
            if old and np.linalg.norm(np.asarray(incoming['uv']) - old['uv']) > self.jump_limit:
                if name == 'source' and not incoming.get('identity_verified', False):
                    old['age'] += 1
                    old['fresh'] = False
                    continue
                pending = self.pending.get(name)
                if pending is None or np.linalg.norm(np.asarray(incoming['uv']) - pending['uv']) > 3:
                    self.pending[name] = dict(incoming)
                    old['age'] += 1
                    old['fresh'] = False
                    continue
            self.entries[name] = dict(incoming, age=0, fresh=True, valid_for_table_control=True,
                                      source='head_current_rgb', observed_decision=self.counter)
            self.pending.pop(name, None)
        return self.entries


class Controller:
    def __init__(self, parameters, settings):
        self.p = parameters
        self.settings = settings

    def mode(self, source):
        centers = self.p['mode_centers']
        return int(np.argmin(np.sum(((centers - source) / np.array([45, 55])) ** 2, axis=1)))

    def plan(self, skill, source, target, measured, mode, previous=None):
        source = np.asarray(source, dtype=float)
        target = np.asarray(target, dtype=float)
        arm = int(self.p['mode_arm'][mode])
        offset = arm * 8
        eligible = np.flatnonzero(self.p['modes'] == mode)
        spatial = (self.p['source_uv'][eligible] - source) / np.array([18., 18.])
        target_distance = (self.p['target_uv'][eligible] - target) / 8
        entry_distance = (self.p['entry_states'][eligible, skill, offset:offset + 3]
                          - measured[offset:offset + 3]) / .06
        distances = np.sum(spatial ** 2, axis=1) + .25 * np.sum(target_distance ** 2, axis=1)
        if skill:
            distances += .15 * np.sum(entry_distance ** 2, axis=1)
        nearest = np.argsort(distances)[:self.settings['neighbors']]
        selected = eligible[nearest]
        weights = np.exp(-(distances[nearest] - distances[nearest[0]]) / self.settings['bandwidth'])
        weights /= weights.sum()
        trajectories = self.p['trajectories'][selected, skill].copy()
        source_map = self.p['source_maps'][mode]
        target_map = self.p['target_maps'][arm]
        source_offsets = (source - self.p['source_uv'][selected]) @ source_map
        target_offsets = (target - self.p['target_uv'][selected]) @ target_map
        phase = np.linspace(0, 1, trajectories.shape[1])
        if skill == 0:
            source_weight, target_weight = phase, np.zeros_like(phase)
        elif skill == 1:
            source_weight, target_weight = np.ones_like(phase), np.zeros_like(phase)
        elif skill == 2:
            source_weight, target_weight = 1 - phase, phase
        elif skill in (3, 4):
            source_weight, target_weight = np.zeros_like(phase), np.ones_like(phase)
        else:
            source_weight, target_weight = np.zeros_like(phase), 1 - phase
        trajectories[:, :, offset:offset + 3] += (
            source_offsets[:, None, :] * source_weight[None, :, None]
            + target_offsets[:, None, :] * target_weight[None, :, None])
        for start in (3, 11):
            reference = trajectories[0, :, start:start + 4]
            for index in range(1, len(trajectories)):
                signs = np.sign(np.sum(reference * trajectories[index, :, start:start + 4], axis=1))
                trajectories[index, :, start:start + 4] *= np.where(signs == 0, 1, signs)[:, None]
        trajectory = np.einsum('i,ijk->jk', weights, trajectories)
        expected_entry = np.einsum('i,ij->j', weights, self.p['entry_states'][selected, skill])
        expected_entry[offset:offset + 3] += (np.einsum('i,ij->j', weights, source_offsets) * source_weight[0]
                                            + np.einsum('i,ij->j', weights, target_offsets) * target_weight[0])
        # Entry feedback preserves the learned command-versus-measurement offset.
        deviation = measured[offset:offset + 3] - expected_entry[offset:offset + 3]
        trajectory[:, offset:offset + 3] += deviation * ((1 - phase) ** 3)[:, None]
        if previous is not None:
            continuity = previous[offset:offset + 3] - trajectory[0, offset:offset + 3]
            trajectory[:, offset:offset + 3] += continuity * ((1 - phase) ** 8)[:, None]
            blend = ((1 - phase) ** 8)[:, None]
            for qstart in (3, 11):
                previous_q = previous[qstart:qstart + 4].copy()
                if np.dot(previous_q, trajectory[0, qstart:qstart + 4]) < 0:
                    previous_q *= -1
                trajectory[:, qstart:qstart + 4] = ((1 - blend) * trajectory[:, qstart:qstart + 4]
                                                   + blend * previous_q)
            trajectory[:, [7, 15]] = ((1 - blend) * trajectory[:, [7, 15]]
                                      + blend * previous[[7, 15]])
        duration = max(2, int(round(np.dot(weights, self.p['durations'][selected, skill]))))
        trajectory = normalize_actions(resample(trajectory, duration))
        return trajectory, {'neighbors': selected.tolist(), 'weights': weights.tolist(),
                            'duration': duration, 'arm': arm,
                            'entry_deviation_m': deviation.tolist(),
                            'nearest_distance': float(distances[nearest[0]])}


class Policy:
    def __init__(self, bundle_dir):
        self.root = Path(bundle_dir)
        manifest = json.loads((self.root / 'manifest.json').read_text())
        for name, expected in manifest['artifacts'].items():
            actual = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError('Artifact SHA256 mismatch for ' + name)
        data = np.load(self.root / 'parameters.npz', allow_pickle=False)
        self.parameters = {name: data[name] for name in data.files}
        self.settings = json.loads((self.root / 'learned_structure.json').read_text())
        self.vision = Vision(self.parameters['background'], self.parameters['cell_centers'],
                             self.parameters['tray_box'], self.settings['vision'],
                             self.parameters['source_templates'])
        self.controller = Controller(self.parameters, self.settings['controller'])
        self.reset()

    def reset(self):
        self.memory = FeatureMemory(self.settings['vision']['update_jump_px'])
        self.skill = 0
        self.mode_index = None
        self.plan = None
        self.plan_index = 0
        self.issued_count = 0
        self.issued_history = []
        self.terminal = False
        self.sequence_end = False
        self.task_effect = 'unknown'
        self.boundary_effects = []
        self.debug = {}
        self.latest_features = {}
        self.source_conflict_observations = 0
        self.source_conflict_latched = False
        self.goal = None
        self.goal_evidence = {}

    def predict(self, observation, horizon=16):
        if int(horizon) != horizon or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        measured = observation.get('robot_state')
        if measured is None:
            measured = observation.get('initial_state')
        measured = np.asarray(measured, dtype=float)
        if measured.shape != (16,) or not np.all(np.isfinite(measured)):
            raise ValueError('A finite current measured EE16 state is required')
        self.latest_features = self.vision.extract(observation.get('rgb'))
        self.memory.update(self.latest_features, self.skill)
        original = self.memory.entries.get('source')
        current = self.latest_features.get('source')
        source_conflict = bool(2 <= self.skill <= 5 and original and current
                               and current.get('identity_verified', False)
                               and np.linalg.norm(np.asarray(original['uv']) - current['uv']) < 5)
        self.source_conflict_observations = self.source_conflict_observations + 1 if source_conflict else 0
        if self.source_conflict_observations >= 2:
            self.source_conflict_latched = True
        if self.terminal:
            return normalize_actions(np.repeat(measured[None], horizon, axis=0))
        if self.plan is not None and self.plan_index >= len(self.plan):
            self._boundary(measured)
        if self.terminal:
            return normalize_actions(np.repeat(measured[None], horizon, axis=0))
        if self.sequence_end:
            self.task_effect = self._assess_task_effect()
            self.terminal = True
            return normalize_actions(np.repeat(measured[None], horizon, axis=0))
        if self.plan is None:
            source = self.memory.entries.get('source')
            target = self.memory.entries.get('target')
            if source is None or target is None:
                self.debug['waiting_for'] = 'reliable_source_and_empty_target'
                return normalize_actions(np.repeat(measured[None], horizon, axis=0))
            if self.goal is None:
                occupied = self.latest_features.get('occupied')
                if occupied is None or sum(occupied) != 11 or occupied[target['cell']]:
                    self.debug['waiting_for'] = 'reliable_initial_tray_occupancy'
                    return normalize_actions(np.repeat(measured[None], horizon, axis=0))
                self.goal = {'target_cell': int(target['cell']),
                             'preserved_cells': [index for index, value in enumerate(occupied) if value]}
            if self.mode_index is None:
                self.mode_index = self.controller.mode(np.asarray(source['uv']))
            selected = self.parameters['modes'] == self.mode_index
            support_distance = float(np.min(np.linalg.norm(self.parameters['source_uv'][selected]
                                                           - np.asarray(source['uv']), axis=1)))
            if support_distance > self.parameters['mode_support_radius'][self.mode_index]:
                self.terminal = True
                self.debug['stop_reason'] = 'source_geometry_outside_demonstrated_support'
                return normalize_actions(np.repeat(measured[None], horizon, axis=0))
            previous = self.issued_history[-1] if self.issued_history else None
            self.plan, self.debug = self.controller.plan(self.skill, source['uv'], target['uv'],
                                                       measured, self.mode_index, previous)
        indices = np.minimum(np.arange(self.plan_index, self.plan_index + horizon), len(self.plan) - 1)
        return self.plan[indices].astype(np.float32)

    def _boundary(self, measured):
        arm = int(self.parameters['mode_arm'][self.mode_index])
        offset = arm * 8
        attainment = float(np.linalg.norm(measured[offset:offset + 3] - self.plan[-1, offset:offset + 3]))
        evidence = 'unknown'
        if 2 <= self.skill <= 5 and (self.source_conflict_latched or self.source_conflict_observations >= 2):
            self.source_conflict_latched = True
            evidence = self._assess_task_effect()
        elif self.skill in (4, 5):
            evidence = self._assess_task_effect()
        elif self.skill == 1:
            original = self.memory.entries.get('source')
            current = self.latest_features.get('source')
            if original and current and np.linalg.norm(np.asarray(original['uv']) - current['uv']) < 5:
                evidence = 'battery_still_at_source'
        self.boundary_effects.append({'skill': SKILLS[self.skill], 'effect': evidence,
                                      'measured_endpoint_error_m': attainment,
                                      'issued_commands': self.issued_count})
        if 2 <= self.skill <= 5 and (self.source_conflict_latched or self.source_conflict_observations >= 2):
            self.source_conflict_latched = True
            self.task_effect = 'contradicted'
            self.terminal = True
            self.debug['stop_reason'] = 'source_cylinder_persisted_after_lift'
            return
        # Demonstrations support one traversal. Missing visual evidence remains unknown.
        self.skill += 1
        self.plan = None
        self.plan_index = 0
        if self.skill == len(SKILLS):
            self.sequence_end = True

    def _assess_task_effect(self):
        occupied = self.latest_features.get('occupied')
        if self.source_conflict_latched:
            self.goal_evidence = {'source_persistence': 'contradicted'}
            return 'contradicted'
        if occupied is None or self.goal is None:
            self.goal_evidence = {'tray_relationships': 'unknown'}
            return 'unknown'
        target_filled = bool(occupied[self.goal['target_cell']])
        missing_preserved = [index for index in self.goal['preserved_cells'] if not occupied[index]]
        self.goal_evidence = {'target_cell': self.goal['target_cell'],
                              'target_filled': target_filled,
                              'missing_preserved_cells': missing_preserved,
                              'occupied_count': int(sum(occupied)),
                              'source_persistence': 'unknown'}
        return 'verified' if target_filled and not missing_preserved and all(occupied) else 'contradicted'

    def on_action_issued(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (16,) or not np.all(np.isfinite(action)):
            raise ValueError('Issued command must be finite EE16')
        self.issued_history.append(action.copy())
        self.issued_history = self.issued_history[-64:]
        self.issued_count += 1
        if self.plan is not None and self.plan_index < len(self.plan):
            self.plan_index += 1

    def get_debug_state(self):
        return {'terminal': bool(self.terminal), 'sequence_end': bool(self.sequence_end),
                'task_effect': self.task_effect, 'goal': self.goal,
                'goal_evidence': self.goal_evidence,
                'source_conflict_observations': int(self.source_conflict_observations),
                'source_conflict_latched': bool(self.source_conflict_latched),
                'active_skill': SKILLS[self.skill] if self.skill < len(SKILLS) else 'sequence_end',
                'skill_index': int(self.skill), 'skill_progress': int(self.plan_index),
                'issued_count': int(self.issued_count), 'issued_history_size': len(self.issued_history),
                'feature_state': self.memory.entries, 'boundaries': self.boundary_effects,
                'controller': self.debug}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
