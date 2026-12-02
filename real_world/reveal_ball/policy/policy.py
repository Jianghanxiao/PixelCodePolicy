"""Interpretable causal cup tracking and skill-trajectory policy."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

cv2.setNumThreads(2)


def extract_features(rgb, method='hsv'):
    """Separate saturated cup bodies from the smaller pale-magenta ball."""
    if rgb is None:
        return {'cups': [], 'ball': None, 'ball_confidence': 0.0, 'hand_pixels': None}
    image = np.asarray(rgb, dtype=np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    red = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 167))
    if method == 'rgb':
        values = image.astype(float)
        cup_mask = ((values[:, :, 0] > 1.5 * values[:, :, 1]) &
                    (values[:, :, 0] > 1.35 * values[:, :, 2]) & (values[:, :, 0] > 60))
    else:
        cup_mask = red & (hsv[:, :, 1] > 150) & (hsv[:, :, 2] > 45)
    cup_mask[:45] = False
    cup_mask[170:] = False
    cup_mask[:, :78] = False
    cup_mask[:, 238:] = False
    binary = (cup_mask.astype(np.uint8) * 255)
    # Erosion removes thin hand/cup bridges while retaining the body interior.
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
    cups = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < 380 or height < 24 or width < 16:
            continue
        component = (labels == label).astype(np.uint8)
        number = max(1, int(round(width / 34.0)))
        if number > 1 and area > 1700:
            # Touching cups retain vertical body maxima. Fit ordered x clusters.
            yy, xx = np.nonzero(component)
            seeds = np.linspace(x + width / (2 * number), x + width - width / (2 * number), number)
            for _ in range(12):
                assignment = np.argmin(abs(xx[:, None] - seeds[None]), axis=1)
                updated = np.array([np.mean(xx[assignment == k]) if np.any(assignment == k) else seeds[k] for k in range(number)])
                if np.max(abs(updated - seeds)) < 0.05:
                    break
                seeds = updated
            pieces = [((xx[assignment == k]), (yy[assignment == k])) for k in range(number)]
        else:
            yy, xx = np.nonzero(component)
            pieces = [(xx, yy)]
        for xx, yy in pieces:
            if len(xx) < 380:
                continue
            # The lower body is visible when a hand hides the top rim.
            bottom = float(np.percentile(yy, 98))
            lower = yy >= bottom - 20
            cx = float(np.mean(xx[lower]))
            cy = bottom - 24.5
            w = float(np.percentile(xx, 98) - np.percentile(xx, 2) + 1)
            saturation = float(np.median(hsv[yy, xx, 1]))
            confidence = min(1.0, len(xx) / 1000) * min(1.0, w / 28)
            cups.append({'xy': [cx, cy], 'bottom': bottom, 'area': int(len(xx)),
                         'width': w, 'confidence': confidence, 'saturation': saturation,
                         'merged': bool(area > 1800 or height > 65 or width > 45)})
    cups.sort(key=lambda c: c['xy'][0])
    ball_mask = ((hsv[:, :, 0] > 166) & (hsv[:, :, 1] > 65) &
                 (hsv[:, :, 1] < 155) & (hsv[:, :, 2] > 65)).astype(np.uint8)
    ball_mask[:78] = 0
    ball_mask[150:] = 0
    ball_mask[:, :80] = 0
    ball_mask[:, 230:] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ball_mask)
    candidates = []
    for k in range(1, count):
        x, y, width, height, area = stats[k]
        if 35 <= area <= 220 and 6 <= width <= 18 and 6 <= height <= 20:
            confidence = float(min(area / 80, 1.0) * min(width, height) / max(width, height))
            candidates.append((confidence, centers[k]))
    candidates.sort(key=lambda item: -item[0])
    ball = candidates[0][1].tolist() if candidates else None
    skin = ((hsv[:, :, 0] > 0) & (hsv[:, :, 0] < 25) &
            (hsv[:, :, 1] > 65) & (hsv[:, :, 1] < 160) &
            (hsv[:, :, 2] > 65) & (hsv[:, :, 2] < 230))
    hand_pixels = int(np.sum(skin[45:110, 80:240]))
    return {'cups': cups, 'ball': ball, 'hand_pixels': hand_pixels,
            'ball_confidence': candidates[0][0] if candidates else 0.0}


class FeatureState:
    """Causal constant-velocity cup tracks through brief merged-mask occlusions."""
    def __init__(self):
        self.ball = None
        self.ball_age = 0
        self.tracks = []
        self.target_id = None
        self.target_confidence = 0.0
        self.identity_calibration = .9
        self.previous = None
        self.stable = 0
        self.time = 0
        self.last_event = 'empty'
        self.validity = 'unknown'
        self.previous_gray = None
        self.hand_threshold = 650
        self.hand_pixels = None
        self.hands_clear_actions = 0
        self.human_interaction_seen = False
        self.identity_invalidations = []

    def invalidate_identity(self, reason):
        self.target_id = None
        self.target_confidence = 0.0
        self.validity = 'invalidated'
        self.last_event = reason
        self.identity_invalidations.append({'time': self.time, 'reason': reason})

    def update(self, features, time, rgb=None):
        elapsed = max(0, int(time) - self.time)
        self.time = int(time)
        previous_ball_age = self.ball_age
        self.ball_age += elapsed
        self.hand_pixels = features.get('hand_pixels')
        if self.hand_pixels is not None:
            if self.hand_pixels > self.hand_threshold:
                self.human_interaction_seen = True
                self.hands_clear_actions = 0
            else:
                self.hands_clear_actions += elapsed
        if features['ball'] is not None and features['ball_confidence'] >= .65:
            if self.target_id is not None and previous_ball_age >= 8:
                self.invalidate_identity('previously_covered_ball_visible_again')
            self.ball = np.array(features['ball'], float)
            self.ball_age = 0
        gray = None if rgb is None else cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        flow_predictions = {}
        if gray is not None and self.previous_gray is not None:
            for index, track in enumerate(self.tracks):
                points = track.get('points')
                if points is None or len(points) < 3:
                    continue
                updated, good, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, points, None, winSize=(21, 21), maxLevel=2)
                reverse, back_good, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, updated, None, winSize=(21, 21), maxLevel=2)
                valid = (good[:, 0] > 0) & (back_good[:, 0] > 0) & (np.linalg.norm((reverse - points)[:, 0], axis=1) < 1.5)
                if np.sum(valid) >= 3:
                    displacement = np.median((updated - points)[valid, 0], axis=0)
                    flow_predictions[index] = displacement
                    track['points'] = updated[valid]
                else:
                    track['points'] = None
        cups = [c for c in features['cups'] if c['confidence'] >= .45 and not c.get('merged', False)]
        detected = np.array([c['xy'] for c in cups], float).reshape(-1, 2)
        predicted = []
        for index, track in enumerate(self.tracks):
            track['age'] += elapsed
            track['xy'] = track['xy'] + flow_predictions.get(index, track['velocity'] * elapsed)
            if track['age'] > 1:
                track['velocity'] *= .96 ** elapsed
            predicted.append(track['xy'].copy())
        assigned = set()
        if len(detected) and len(predicted):
            predicted = np.array(predicted)
            costs = np.linalg.norm(predicted[:, None] - detected[None], axis=2)
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns):
                track = self.tracks[int(row)]
                if costs[row, column] > 45 and len(detected) != 3:
                    continue
                delta = max(1, self.time - track['source_time'])
                velocity = (detected[column] - track['source_xy']) / delta
                track.update(xy=detected[column].copy(), velocity=.7 * velocity + .3 * track['velocity'],
                             source_xy=detected[column].copy(), source_time=self.time,
                             age=0, confidence=float(cups[column]['confidence']))
                assigned.add(int(column))
        for column in range(len(detected)):
            if column not in assigned and len(self.tracks) < 3:
                self.tracks.append({'xy': detected[column].copy(), 'velocity': np.zeros(2),
                                    'source_xy': detected[column].copy(), 'source_time': self.time,
                                    'age': 0, 'confidence': float(cups[column]['confidence'])})
        if self.target_id is None and self.ball is not None and self.tracks and features['ball'] is None:
            distances = np.linalg.norm(np.array([t['xy'] for t in self.tracks]) - self.ball, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] < 30 and self.tracks[nearest]['age'] == 0:
                self.target_id = nearest
                self.last_event = 'ball_cover_association'
        target = self.target()
        if target is not None:
            self.target_confidence = float(self.identity_calibration * target['confidence'] * np.exp(-target['age'] / 12.))
            self.validity = 'current_detection' if target['age'] == 0 else 'predicted_through_occlusion'
        if len(detected) == 3:
            ordered = detected[np.argsort(detected[:, 0])]
            if self.previous is not None and np.max(np.linalg.norm(ordered - self.previous, axis=1)) < 2.0:
                self.stable += elapsed
            else:
                self.stable = 0
            self.previous = ordered
        else:
            self.previous = None
            self.stable = 0
        if gray is not None:
            for track in self.tracks:
                if track['age'] == 0 or track.get('points') is None:
                    x, y = np.round(track['xy']).astype(int)
                    mask = np.zeros_like(gray)
                    mask[max(0, y - 26):min(gray.shape[0], y + 25), max(0, x - 19):min(gray.shape[1], x + 20)] = 1
                    track['points'] = cv2.goodFeaturesToTrack(gray, 36, .005, 3, mask=mask, blockSize=3)
            self.previous_gray = gray
        return self

    def target(self):
        return None if self.target_id is None else self.tracks[self.target_id]

    def debug(self):
        target = self.target()
        return {'ball_xy': None if self.ball is None else self.ball.tolist(),
                'ball_age_actions': int(self.ball_age), 'target_id': self.target_id,
                'target_xy': None if target is None else target['xy'].tolist(),
                'target_age_actions': None if target is None else int(target['age']),
                'target_confidence': float(self.target_confidence), 'validity': self.validity,
                'stable_actions': int(self.stable), 'event': self.last_event,
                'hand_pixels': self.hand_pixels, 'hands_clear_actions': self.hands_clear_actions,
                'human_interaction_seen': self.human_interaction_seen,
                'identity_invalidations': self.identity_invalidations}


def normalize_actions(actions):
    values = np.asarray(actions, dtype=float).copy()
    for start in (3, 11):
        norms = np.linalg.norm(values[..., start:start + 4], axis=-1, keepdims=True)
        quaternion = values[..., start:start + 4] / np.maximum(norms, 1e-12)
        fallback = np.zeros_like(quaternion)
        fallback[..., 0] = 1.0
        values[..., start:start + 4] = np.where(norms > 1e-12, quaternion, fallback)
    values[..., [7, 15]] = np.clip(values[..., [7, 15]], 0.0, 1.0)
    return values


def interpolate(values, length):
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, max(1, int(length)))
    return np.stack([np.interp(target, source, values[:, k]) for k in range(values.shape[1])], axis=1)


class Policy:
    skill_names = ['approach', 'close', 'lift_relocate', 'release', 'retreat']

    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        self.model = dict(np.load(self.bundle_dir / 'parameters.npz', allow_pickle=False))
        self.reset()

    def reset(self):
        self.features = FeatureState()
        self.features.identity_calibration = float(self.model.get('identity_calibration', .9))
        self.features.hand_threshold = int(self.model.get('hand_threshold', 650))
        self.issued = []
        self.skill = -1
        self.arm = None
        self.plan = None
        self.plan_issued_start = 0
        self.skill_entry_state = None
        self.last_command = None
        self.initial_state = None
        self.terminal = False
        self.sequence_end = False
        self.effect = 'unknown'
        self.effect_evidence = {}
        self.execution_evidence = {}
        self.transitions = []
        self.measured_error = None
        self.target_xy = None
        self.selected_reference = None
        self.unknown_count = 0
        self.observe_start_count = 0
        self.returning = False
        self.return_reason = None
        self.retry_requested = False
        self.previous_failed_target = None
        self.missed_lift_count = 0
        self.boundary_wait_start = None
        self.task_verdict = 'unknown'
        self.decisions = []

    def _feature_vector(self, target, state):
        offset = self.arm * 8
        return np.r_[np.asarray(target, float), np.asarray(state, float)[offset:offset + 3]]

    def make_skill_plan(self, skill, target, state):
        arm = self.arm
        raw = self._feature_vector(target, state)
        center = self.model['feature_center'][arm, skill]
        scale = self.model['feature_scale'][arm, skill]
        vector = np.r_[1.0, (raw - center) / scale]
        coefficients = self.model['coefficients'][arm, skill]
        active = (vector @ coefficients).reshape(64, 8)
        distances = np.sum(((self.model['reference_features'][:, skill] - raw) /
                            self.model['retrieval_scale']) ** 2, axis=1)
        distances[self.model['reference_arms'].astype(int) != arm] = np.inf
        reference = int(np.argmin(distances))
        self.selected_reference = int(self.model['reference_indices'][reference])
        duration = int(self.model['reference_durations'][reference, skill])
        active = interpolate(active, duration)
        plan = np.tile(np.asarray(state, float), (len(active), 1))
        offset = arm * 8
        plan[:, offset:offset + 8] = active
        # Entry correction decays through each committed segment. The measured
        # pose is used here and callbacks independently track issued progress.
        anchor = self.last_command if self.last_command is not None else state
        decay = np.maximum(0.0, 1.0 - np.linspace(0, 1, len(plan)) * 4.0)
        correction = np.asarray(anchor)[offset:offset + 3] - plan[0, offset:offset + 3]
        plan[:, offset:offset + 3] += decay[:, None] * correction
        anchor_quaternion = np.asarray(anchor)[offset + 3:offset + 7].copy()
        if np.dot(anchor_quaternion, plan[0, offset + 3:offset + 7]) < 0:
            anchor_quaternion *= -1
        plan[:, offset + 3:offset + 7] = ((1 - decay[:, None]) * plan[:, offset + 3:offset + 7] +
                                                decay[:, None] * anchor_quaternion)
        plan[:, offset + 7] += decay * (np.asarray(anchor)[offset + 7] - plan[0, offset + 7])
        plan = normalize_actions(plan)
        return plan

    def _begin_skill(self, skill, observation):
        state = np.asarray(observation.robot_state, float)
        target = self.features.target()
        # Refresh ungrasped geometry at entry. A grasp commits the carried
        # cup-to-gripper geometry through transfer and release.
        if skill == 0 and target is not None and target['age'] <= 32:
            self.target_xy = target['xy'].copy()
        self.skill = skill
        self.skill_entry_state = state.copy()
        self.plan = self.make_skill_plan(skill, self.target_xy, state)
        self.plan_issued_start = len(self.issued)
        self.transitions.append({'skill': self.skill_names[skill], 'issued': len(self.issued),
                                 'target_xy': self.target_xy.tolist(), 'effect': self.effect})

    def _verify(self, features, observation):
        ball = features['ball']
        if self.skill >= 0 and ball is not None and features['ball_confidence'] >= .65:
            distance = float(np.linalg.norm(np.asarray(ball) - self.target_xy))
            if distance < float(self.model['effect_radius']):
                self.effect = 'ball_revealed'
                self.task_verdict = 'visual_effect_supported'
                self.effect_evidence = {'source': 'current_rgb', 'ball_xy': ball,
                                        'distance_to_selected_cover_pixels': distance,
                                        'issued': len(self.issued)}
        if self.plan is not None:
            offset = self.arm * 8
            self.measured_error = float(np.linalg.norm(np.asarray(observation.robot_state)[offset:offset + 3] - self.plan[-1, offset:offset + 3]))
            progress = len(self.issued) - self.plan_issued_start
            near_lift_end = self.skill == 2 and progress >= .75 * len(self.plan)
            reliable = [cup for cup in features['cups'] if cup['confidence'] >= .8 and not cup.get('merged', False)]
            occupied = any(np.linalg.norm(np.asarray(cup['xy']) - self.target_xy) < float(self.model['target_change_pixels']) for cup in reliable)
            if near_lift_end and len(reliable) == 3 and occupied and ball is None:
                self.missed_lift_count += 1
            else:
                self.missed_lift_count = 0

    def _return_along_approach(self, reason):
        # The hand remains open and retraces the committed free approach.
        self.plan = self.plan[::-1].copy()
        self.plan_issued_start = len(self.issued)
        self.returning = True
        self.return_reason = reason
        self.boundary_wait_start = None
        self.decisions.append({'issued': len(self.issued), 'decision': 'return_clear', 'reason': reason})

    def _observe_again(self, reason):
        self.skill = -1
        self.plan = None
        self.returning = False
        self.target_xy = None
        self.observe_start_count = len(self.issued)
        self.plan_issued_start = len(self.issued)
        self.skill_entry_state = None
        self.measured_error = None
        self.missed_lift_count = 0
        self.boundary_wait_start = None
        self.retry_requested = False
        self.decisions.append({'issued': len(self.issued), 'decision': 'observe_again', 'reason': reason})

    def _boundary_decision(self, observation):
        tolerance = float(self.model['attainment_tolerance_m'][self.arm, self.skill])
        if self.measured_error is not None and self.measured_error > tolerance:
            if self.boundary_wait_start is None:
                self.boundary_wait_start = len(self.issued)
            waiting = len(self.issued) - self.boundary_wait_start
            if waiting < int(self.model['attainment_grace_actions']):
                self.decisions.append({'issued': len(self.issued), 'decision': 'retain_completed_endpoint', 'reason': 'measured_attainment_pending', 'error_m': self.measured_error})
                return
            self.terminal = True
            self.task_verdict = 'measured_attainment_failed'
            self.execution_evidence = {'reason': self.task_verdict, 'error_m': self.measured_error, 'tolerance_m': tolerance}
            return
        self.boundary_wait_start = None
        if self.returning:
            if self.effect == 'ball_revealed':
                self.sequence_end = True
                self.terminal = True
                self.task_verdict = 'visual_effect_supported'
            else:
                self._observe_again(self.return_reason)
            return
        if self.skill == 0:
            if self.effect == 'ball_revealed':
                self._return_along_approach('goal_visible_before_closure')
                return
            if self.features.hand_pixels is not None and self.features.hand_pixels > int(self.model['active_hand_threshold']):
                self.decisions.append({'issued': len(self.issued), 'decision': 'retain_approach_endpoint', 'reason': 'human_handoff_incomplete'})
                if len(self.issued) - self.plan_issued_start - len(self.plan) >= int(self.model['maximum_setup_actions']):
                    self.terminal = True
                    self.task_verdict = 'human_handoff_budget_exhausted'
                return
            target = self.features.target()
            reliable = target is not None and target['age'] == 0 and self.features.target_confidence >= float(self.model['minimum_identity_confidence'])
            if reliable and np.linalg.norm(target['xy'] - self.target_xy) > float(self.model['target_change_pixels']):
                self._return_along_approach('reliable_cover_motion_before_closure')
                return
        if self.skill == 2 and self.effect != 'ball_revealed' and self.missed_lift_count >= int(self.model['effect_confirmation_actions']):
            self.retry_requested = True
            self.task_verdict = 'cover_remains_at_original_site'
            self.decisions.append({'issued': len(self.issued), 'decision': 'cleanup_then_retry', 'reason': self.task_verdict})
        if self.skill < len(self.skill_names) - 1:
            self._begin_skill(self.skill + 1, observation)
            return
        if self.retry_requested:
            repeated = self.previous_failed_target is not None and np.linalg.norm(self.target_xy - self.previous_failed_target) < float(self.model['target_change_pixels'])
            if repeated:
                self.terminal = True
                self.sequence_end = True
                self.task_verdict = 'repeated_interaction_without_visual_progress'
            else:
                self.previous_failed_target = self.target_xy.copy()
                self._observe_again('measured_return_after_missed_lift')
            return
        self.sequence_end = True
        self.terminal = True

    def ready_for_manipulation(self):
        target = self.features.target()
        return (len(self.issued) >= int(self.model['minimum_setup_actions']) and
                self.features.stable >= int(self.model['stable_setup_actions']) and
                self.features.human_interaction_seen and
                self.features.hands_clear_actions >= int(self.model['handoff_quiet_actions']) and
                self.features.target_confidence >= float(self.model['minimum_identity_confidence']) and
                target is not None and target['age'] == 0)

    def predict(self, observation, horizon=16):
        if int(horizon) < 1:
            raise ValueError('horizon must be positive')
        state = np.asarray(observation.robot_state, float)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError('Current measured EE16 state is required')
        features = extract_features(observation.rgb)
        self.features.update(features, len(self.issued), observation.rgb)
        if self.initial_state is None:
            self.initial_state = state.copy()
        self._verify(features, observation)
        target = self.features.target()
        if self.skill < 0:
            ready = self.ready_for_manipulation()
            if ready:
                self.target_xy = target['xy'].copy()
                centers = self.model['arm_target_centers']
                self.arm = int(np.argmin(np.sum(((centers - self.target_xy) / np.array([30., 20.])) ** 2, axis=1)))
                self._begin_skill(0, observation)
            else:
                if len(self.issued) - self.observe_start_count >= int(self.model['maximum_setup_actions']):
                    self.terminal = True
                    self.execution_evidence = {'reason': 'unsupported_or_ambiguous_setup_budget', 'issued': len(self.issued)}
                if self.observe_start_count > 0:
                    return np.tile(normalize_actions(self.last_command), (int(horizon), 1)).astype(np.float32)
                hold = np.tile(normalize_actions(self.initial_state), (int(horizon), 1))
                indices = np.minimum(np.arange(len(self.issued), len(self.issued) + int(horizon)), len(self.model['settle_position_offsets']) - 1)
                hold[:, [0, 1, 2, 8, 9, 10]] += self.model['settle_position_offsets'][indices]
                return hold.astype(np.float32)
        progress = len(self.issued) - self.plan_issued_start
        if progress >= len(self.plan):
            self._boundary_decision(observation)
            if self.terminal:
                return np.tile(normalize_actions(state), (int(horizon), 1)).astype(np.float32)
            if self.plan is None:
                return np.tile(normalize_actions(self.last_command), (int(horizon), 1)).astype(np.float32)
            progress = len(self.issued) - self.plan_issued_start
        # A prediction stops at the skill boundary. Repeated final targets pad
        # the chunk, and callbacks preserve exact accepted-command progress.
        indices = np.minimum(np.arange(progress, progress + int(horizon)), len(self.plan) - 1)
        return self.plan[indices].astype(np.float32)

    def on_action_issued(self, action):
        value = np.asarray(action, float)
        if value.shape != (16,) or not np.isfinite(value).all():
            raise ValueError('Issued command must be finite EE16')
        self.issued.append(value.copy())
        self.last_command = value.copy()

    def get_debug_state(self):
        return {'execution_prefix': 1, 'prediction_horizon': 16, 'control_rate_hz': 15, 'terminal': bool(self.terminal), 'sequence_end': bool(self.sequence_end),
                'task_effect': self.effect, 'task_effect_evidence': self.effect_evidence,
                'execution_evidence': self.execution_evidence,
                'skill': 'return_clear' if self.returning else ('observe_shuffle' if self.skill < 0 else self.skill_names[self.skill]),
                'task_verdict': self.task_verdict, 'decisions': self.decisions,
                'issued_count': len(self.issued), 'skill_issued_count': len(self.issued) - self.plan_issued_start,
                'measured_endpoint_error_m': self.measured_error,
                'selected_arm': self.arm, 'selected_reference_episode_index': self.selected_reference,
                'feature_state': self.features.debug(), 'transitions': self.transitions}


def load_policy(bundle_dir):
    root = Path(bundle_dir)
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['artifacts'].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Artifact hash mismatch for {name}')
    return Policy(root)
