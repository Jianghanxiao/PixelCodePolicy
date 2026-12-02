"""Interpretable fitted skill trajectories with causal visual memory."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.signal import find_peaks


def unit(q):
    q = np.asarray(q, dtype=float)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def rot(q):
    q = unit(q)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def quat(r):
    return r.as_quat()[..., [3, 0, 1, 2]]


def angular(q, p):
    return 2 * np.arccos(np.clip(np.abs(np.sum(unit(q) * unit(p), axis=-1)), 0, 1))


def detect(rgb, background, config, method=None):
    """Return explicit components, including achromatic objects against learned table."""
    if rgb is None:
        return []
    image = np.asarray(rgb, dtype=np.uint8)
    if image.shape != background.shape:
        return []
    method = method or config['method']
    if method in ('edge_cap', 'edge_neck'):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), config['canny_low'], config['canny_high'])
        x0, y0, x1, y1 = config['roi']
        edges[:y0] = 0; edges[y1:] = 0; edges[:, :x0] = 0; edges[:, x1:] = 0
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        found = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not config['contour_area_bounds'][0] < area < config['contour_area_bounds'][1]:
                continue
            mask = np.zeros(gray.shape, np.uint8); cv2.drawContours(mask, [contour], -1, 1, -1)
            yy, xx = np.where(mask); points = np.c_[xx, yy].astype(float)
            eigenvalues, vectors = np.linalg.eigh(np.cov(points.T)); axis = vectors[:, -1]
            if axis[1] < 0: axis = -axis
            full_axis = axis.copy()
            boundary = contour[:, 0, :].astype(float); ymin = boundary[:, 1].min()
            top = boundary[boundary[:, 1] <= ymin+8]
            cap = np.array([np.median(top[:, 0]), ymin+4.])
            mid = []
            for row in range(int(ymin)+12, min(int(ymin)+31, image.shape[0])):
                col = np.flatnonzero(mask[row])
                if len(col): mid.append([.5*(col.min()+col.max()), row])
            neck = np.mean(mid, axis=0) if mid else cap.copy()
            if len(mid)>3:
                axis = np.array(mid)[-1]-np.array(mid)[0]; axis /= max(np.linalg.norm(axis),1e-9)
            pixels = image[mask.astype(bool)]
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[mask.astype(bool)]
            descriptor = np.r_[np.median(pixels,axis=0)/255., np.median(hsv[:,1])/255.]
            # Appearance support selects the arm; cap location alone crosses arm modes.
            rr, gg, bb = np.moveaxis(image.astype(float), -1, 0)
            support_mask = (((np.max(image,axis=2).astype(float)-np.min(image,axis=2))>16) | (gg-rr>3) | (bb-rr>3)).astype(np.uint8)
            support_mask[:y0]=0; support_mask[y1:]=0; support_mask[:,:x0]=0; support_mask[:,x1:]=0
            support_mask=cv2.morphologyEx(support_mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            nn,ll,ss,cc=cv2.connectedComponentsWithStats(support_mask,8)
            ids=[k for k in range(1,nn) if 35<=ss[k,4]<=8000]
            support_uv=cc[max(ids,key=lambda k:ss[k,4])] if ids else points.mean(0)
            x,y,w,h=cv2.boundingRect(contour)
            found.append({'uv':cap if method=='edge_cap' else neck, 'cap':cap,'neck':neck,
                          'support_uv':support_uv,'axis':axis,'full_axis':full_axis,'full_center':points.mean(0),
                          'area':float(len(points)),'ratio':float(np.sqrt(eigenvalues[-1]/max(eigenvalues[0],1.))),
                          'box':[int(x),int(y),int(w),int(h)],'descriptor':descriptor,'hue':None,
                          'touches_roi':bool(cap[0]<=x0+2 or cap[0]>=x1-2 or cap[1]<=y0+2 or cap[1]>=y1-2)})
        return sorted(found,key=lambda f:-f['area'])
    if method == 'background':
        distance = np.max(np.abs(image.astype(float) - background.astype(float)), axis=2)
        mask = (distance > config['difference_threshold']).astype(np.uint8)
    elif method == 'saturation':
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = ((hsv[:, :, 1] > config['saturation_threshold']) & (hsv[:, :, 2] > 40)).astype(np.uint8)
    elif method == 'chroma':
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(float)
        mask = ((np.linalg.norm(lab[:, :, 1:] - 128, axis=2) > config['chroma_threshold']) & (lab[:, :, 0] > 50)).astype(np.uint8)
    else:
        raise ValueError(method)
    x0, y0, x1, y1 = config['roi']
    mask[:y0] = 0; mask[y1:] = 0; mask[:, :x0] = 0; mask[:, x1:] = 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    found = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < config['minimum_component_area']:
            continue
        yy, xx = np.where(labels == k)
        points = np.c_[xx, yy].astype(float)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
        axis = eigenvectors[:, -1]
        if axis[1] < 0:
            axis = -axis
        pixels = image[labels == k]
        chroma = hsv[labels == k, 1]
        hue = hsv[labels == k, 0]
        colored = chroma > config['saturation_threshold']
        # Appearance identity uses robust channel means; hue is absent for gray objects.
        descriptor = np.r_[np.median(pixels, axis=0) / 255., np.median(chroma) / 255.]
        ratio = float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1.)))
        found.append({'uv': centers[k].astype(float), 'axis': axis,
                      'area': float(area), 'ratio': ratio, 'box': [int(x), int(y), int(w), int(h)],
                      'descriptor': descriptor, 'hue': float(np.median(hue[colored])) if colored.any() else None,
                      'touches_roi': bool(x <= x0 or y <= y0 or x+w >= x1 or y+h >= y1)})
    return sorted(found, key=lambda f: -f['area'])


def select_detection(found, config, previous=None, attached=False):
    valid = []
    for f in found:
        area_ok = config['area_bounds'][0] <= f['area'] <= config['area_bounds'][1]
        ratio_ok = config['ratio_bounds'][0] <= f['ratio'] <= config['ratio_bounds'][1]
        if not area_ok or not ratio_ok or f['touches_roi']:
            continue
        if previous is None:
            score = abs(np.log(f['area'] / config['typical_area']))
        else:
            delta = np.linalg.norm(f['uv'] - previous['uv'])
            axis_delta = np.linalg.norm(f['axis'] - previous['axis'])
            if not attached and axis_delta > config.get('axis_update_limit', 1.):
                continue
            identity = np.linalg.norm(f['descriptor'] - previous['descriptor'])
            if identity > config['identity_distance']:
                continue
            score = delta / config['association_distance'] + identity / config['identity_distance']
            if not attached and delta > config['association_distance']:
                continue
        valid.append((score, f))
    if not valid:
        return None, 'missing_or_unsupported'
    valid.sort(key=lambda item: item[0])
    if len(valid) > 1 and valid[1][0] - valid[0][0] < config['ambiguity_margin']:
        return None, 'ambiguous'
    f = dict(valid[0][1]); f['confidence'] = float(1. / (1. + valid[0][0]))
    return f, 'detected'


class FeatureState:
    """Identity and surface geometry have distinct validity after interaction."""
    def __init__(self, config):
        self.config = config
        self.object = None
        self.surface = None
        self.age = 0
        self.source = 'none'
        self.status = 'unknown'
        self.surface_valid = False
        self.observations = 0
        self.pending = None
        self.pending_count = 0
        self.motion_evidence = 'unknown'
        self.last_observed_issued = None
        self.attachment_pose = None
        self.attachment_status = 'none'

    def update(self, rgb, background, issued, attached=False):
        self.observations += 1
        self.age += 1
        found = detect(rgb, background, self.config)
        f, status = select_detection(found, self.config, self.object, attached)
        self.status = status
        if f is not None:
            old = self.object
            if old is not None:
                delta = float(np.linalg.norm(f['uv']-old['uv']))
                self.motion_evidence = ('moved' if delta > self.config['stationary_jitter'] else 'stationary')
            self.object = f; self.age = 0; self.source = 'current_head_rgb'; self.last_observed_issued = int(issued)
            if not attached:
                self.surface = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in f.items()}
                self.surface_valid = True
            self.pending = None; self.pending_count = 0
        elif not attached:
            # A stronger contradictory detection must be repeated before replacing memory.
            candidate, _ = select_detection(found, self.config)
            if candidate is not None and self.object is not None:
                contradiction = np.linalg.norm(candidate['uv']-self.object['uv']) > self.config['association_distance']
                identity = np.linalg.norm(candidate['descriptor']-self.object['descriptor']) < self.config['identity_distance']
                if contradiction and identity:
                    if self.pending is not None and np.linalg.norm(candidate['uv']-self.pending['uv']) < self.config['stationary_jitter']:
                        self.pending_count += 1
                    else:
                        self.pending_count = 1
                    self.pending = candidate
                    if self.pending_count >= self.config['contradiction_confirmations']:
                        self.object = candidate; self.surface = dict(candidate)
                        self.surface_valid = True; self.age = 0; self.source = 'confirmed_contradiction'
                        self.status = 'corrected'; self.last_observed_issued = int(issued); self.pending = None; self.pending_count = 0
        if f is None and self.age > 0 and self.source != 'confirmed_contradiction':
            self.source = 'historical_head_rgb'
        if attached:
            self.surface_valid = False
        if self.age > self.config['memory_max_age'] and not attached:
            self.surface_valid = False
        return self

    def geometry(self):
        return self.surface if self.surface is not None else self.object

    def debug(self):
        return {'status': self.status, 'age_decisions': int(self.age), 'source': self.source,
                'surface_geometry_valid': bool(self.surface_valid), 'identity_valid': self.object is not None,
                'uv': self.object['uv'].tolist() if self.object is not None else None,
                'confidence': self.object.get('confidence', 0.) if self.object is not None else 0.,
                'motion_evidence': self.motion_evidence, 'last_observed_issued': self.last_observed_issued,
                'attachment_status': self.attachment_status, 'attachment_measured_pose': self.attachment_pose.tolist() if self.attachment_pose is not None else None}


def input_features(skill, state, feature):
    """Each skill is conditioned on its own causal entry pose and feature memory."""
    if feature is None:
        raise ValueError('No supported object geometry')
    u, v = feature['uv']; ax, ay = feature['axis']
    if skill == 0:
        return np.r_[feature.get('cap',feature['uv'])/[320.,240.], feature.get('neck',feature['uv'])/[320.,240.], feature['axis'], feature.get('support_uv',feature['uv'])/[320.,240.], feature.get('full_center',feature['uv'])/[320.,240.], feature.get('full_axis',feature['axis'])]
    # Later phases use current measured position and orientation, plus remembered identity geometry.
    r = rot(state[3:7]).as_rotvec()
    return np.r_[state[:3], r, state[7]]


def encode_motion(states, entry):
    out = np.empty((len(states), 7), dtype=float)
    out[:, :3] = states[:, :3] - entry[:3]
    relative = rot(entry[3:7]).inv() * rot(states[:, 3:7])
    rv = relative.as_rotvec()
    # Choose a continuous rotation-vector branch along a demonstrated skill.
    for t in range(1, len(rv)):
        norm = np.linalg.norm(rv[t])
        if norm > 1e-7:
            alternatives = [rv[t], rv[t] + 2*np.pi*rv[t]/norm, rv[t] - 2*np.pi*rv[t]/norm]
            rv[t] = min(alternatives, key=lambda value: np.linalg.norm(value-rv[t-1]))
    out[:, 3:6] = rv
    out[:, 6] = states[:, 7]
    return out


def decode_motion(values, entry):
    active = np.empty((len(values), 8), dtype=float)
    active[:, :3] = values[:, :3] + entry[:3]
    active[:, 3:7] = quat(rot(entry[3:7]) * Rotation.from_rotvec(values[:, 3:6]))
    active[:, 7] = np.clip(values[:, 6], 0, 1)
    return active


def resample(values, length):
    source = np.linspace(0, 1, len(values)); target = np.linspace(0, 1, length)
    return np.stack([np.interp(target, source, values[:, k]) for k in range(values.shape[1])], axis=1)


def trajectory(model, x, entry, method=None):
    method = method or model['method']
    if model.get('input_indices') is not None:
        x = np.asarray(x)[model['input_indices']]
    z = (x-model['mean'])/model['scale']
    support = float(np.min(np.linalg.norm(model['x_bank']-z, axis=1)))
    if method == 'ridge':
        design = np.r_[1., z]
        values = (design @ model['beta']).reshape(model['shape'])
        duration = float(design @ model['duration_beta'])
    else:
        distances = np.linalg.norm(model['x_bank']-z, axis=1)
        k = 1 if method == 'nearest' else min(3, len(distances))
        ids = np.argsort(distances)[:k]
        weights = 1./np.maximum(distances[ids], 1e-5)**2
        weights /= weights.sum()
        values = np.tensordot(weights, model['y_bank'][ids], axes=1)
        duration = float(weights @ model['duration_bank'][ids])
    # Support is reported separately; a distant neighbor is not a justified replacement for geometry.
    duration = int(np.clip(np.round(duration/16)*16 if model.get('quantize_duration', True) else np.round(duration), model['duration_min'], model['duration_max']))
    if model.get('timing', 'normalized') == 'native':
        fitted_goal = values[-1].copy()
        values = np.r_[values, np.repeat(values[-1:], max(0, duration+1-len(values)), axis=0)][:duration+1].copy()
        # Preserve the fitted terminal relationship when duration differs from the bank length.
        values += np.linspace(0.,1.,len(values))[:,None] * (fitted_goal-values[-1])[None]
    else:
        values = resample(values, duration+1)
    if model.get('rotation_frame', 'relative') == 'world':
        active = decode_motion(values, entry)
        rotations = Rotation.from_rotvec(values[:,3:6])
        correction = rot(entry[3:7]) * rotations[0].inv()
        fade = 1.-np.linspace(0.,1.,len(values))
        active[:,3:7] = quat(Rotation.from_rotvec(fade[:,None]*correction.as_rotvec()) * rotations)
        return active, support
    return decode_motion(values, entry), support


def feature_snapshot(fs):
    """Full causal entry state, independent of the action feature vector."""
    def plain(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [plain(v) for v in value]
        if isinstance(value, np.generic): return value.item()
        return value
    fields = ('object', 'surface', 'age', 'source', 'status', 'surface_valid',
              'observations', 'pending', 'pending_count', 'motion_evidence',
              'last_observed_issued', 'attachment_pose', 'attachment_status')
    return {name: plain(getattr(fs, name)) for name in fields}


def update_interaction(fs, rgb, background, issued, active, phase):
    """Shared ordering: select causal phase, update image, then fit/enter its plan."""
    attached = phase is not None and phase >= 2
    fs.update(rgb, background, issued, attached=attached)
    if attached:
        fs.attachment_pose = np.asarray(active, dtype=float).copy()
        fs.attachment_status = 'current_measured_gripper_pose_under_unconfirmed_attachment_hypothesis'
    return fs


def motion_profile(plan):
    """Ordered, sign-invariant dominant rotational excursions of a fitted path."""
    vectors = (rot(plan[-1, 3:7]).inv() * rot(plan[:, 3:7])).as_rotvec()
    _, _, vt = np.linalg.svd(vectors-vectors.mean(0), full_matrices=False)
    axis = vt[0]
    values = vectors @ axis
    span = float(np.ptp(values))
    center = float((values.max()+values.min())*.5)
    if span < 1e-6:
        return {'axis': axis, 'reference': plan[-1,3:7], 'center': center, 'events': [], 'span': span}
    high, _ = find_peaks(values, prominence=span*.25, distance=8)
    low, _ = find_peaks(-values, prominence=span*.25, distance=8)
    events = [{'index': int(i), 'sign': 1 if values[i]>center else -1,
               'amplitude': float(abs(values[i]-center))} for i in sorted([*high,*low])]
    return {'axis': axis, 'reference': plan[-1,3:7].copy(), 'center': center, 'events': events, 'span': span}


class Policy:
    def __init__(self, bundle_dir):
        self.bundle = Path(bundle_dir)
        self.config = json.loads((self.bundle/'parameters.json').read_text())
        assets = np.load(self.bundle/'parameters.npz', allow_pickle=False)
        self.background = assets['background']
        self.models = {}
        for key, meta in self.config['models'].items():
            self.models[key] = dict(meta)
            for field in ('mean', 'scale', 'beta', 'duration_beta', 'x_bank', 'y_bank', 'duration_bank'):
                self.models[key][field] = assets[key+'_'+field]
            self.models[key]['shape'] = tuple(meta['shape'])
        self.reset()

    def reset(self):
        self.features = FeatureState(self.config['feature'])
        self.skill = None; self.arm = None; self.plan = None
        self.cursor = 0; self.total_issued = 0; self.history = []
        self.entry = None; self.last_measurement = None; self.attained = 0
        self.effect = 'unknown'; self.completed = []; self.reason = 'reset'
        self.support = None; self.replans = 0; self.last_prediction = None
        self.wait_commands = 0; self.entry_total = 0; self.terminal = False
        self.motion = None; self.motion_events_attained = 0; self.last_motion_issued = -1
        self.entry_feature_snapshot = None; self.best_endpoint_error = None
        self.last_progress_issued = 0; self.stalled_issued = 0; self.last_boundary_observed_issued = -1

    def _enter(self, skill, measured):
        self.skill = int(skill)
        self.entry = measured[self.arm*8:self.arm*8+8].copy()
        feature = self.features.geometry()
        x = input_features(skill, self.entry, feature)
        self.plan, self.support = trajectory(self.models[f'm{self.arm}s{skill}'], x, self.entry)
        # Keep the nonmoving arm at the latest actual measured pose.
        self.passive = measured[(1-self.arm)*8:(1-self.arm)*8+8].copy()
        self.cursor = 0; self.attained = 0; self.entry_total = self.total_issued
        self.wait_commands = 0; self.reason = 'skill_entry_from_current_feature_state'
        self.entry_feature_snapshot = feature_snapshot(self.features)
        self.motion = motion_profile(self.plan) if self.skill == 3 else None
        self.motion_events_attained = 0; self.last_motion_issued = self.total_issued-1
        self.best_endpoint_error = None; self.last_progress_issued = self.total_issued
        self.stalled_issued = 0; self.last_boundary_observed_issued = self.total_issued
        if self.skill == 3: self._observe_motion(self.entry)

    def _progress(self, active):
        lo = max(0, min(self.cursor, len(self.plan)-1)-16)
        hi = min(len(self.plan), self.cursor+17)
        candidates = self.plan[lo:hi]
        costs = np.linalg.norm(candidates[:, :3]-active[:3], axis=1)/self.config['position_tolerance']
        costs += angular(candidates[:, 3:7], active[3:7])/self.config['orientation_tolerance']
        costs += np.abs(candidates[:, 7]-active[7])/self.config['gripper_tolerance']
        self.attained = lo + int(np.argmin(costs))
        endpoint = self.plan[-1]
        attained = (np.linalg.norm(endpoint[:3]-active[:3]) <= self.config['position_tolerance']
                    and angular(endpoint[3:7], active[3:7]) <= self.config['orientation_tolerance']
                    and abs(endpoint[7]-active[7]) <= self.config['gripper_tolerance'])
        return bool(attained)

    def _observe_motion(self, active):
        if self.motion is None or self.last_motion_issued == self.total_issued:
            return
        self.last_motion_issued = self.total_issued
        if self.motion_events_attained >= len(self.motion['events']):
            return
        event = self.motion['events'][self.motion_events_attained]
        relative = (rot(self.motion['reference']).inv()*rot(active[3:7])).as_rotvec()
        value = float(relative @ self.motion['axis'])
        threshold = self.config.get('motion_evidence_fraction', .2)*event['amplitude']
        issued_phase = self.total_issued-self.entry_total
        if (issued_phase >= max(0,event['index']-16)
                and event['sign']*(value-self.motion['center']) >= threshold
                and active[7] <= self.config['closed_gripper_upper']):
            self.motion_events_attained += 1

    def _effect(self, active):
        feature = self.features
        if self.skill == 0:
            return 'supported' if feature.surface_valid else 'unknown'
        if self.skill == 1:
            if active[7] > self.config['closed_gripper_upper']:
                return 'incomplete_closure'
            # Closure alone is not a certified grasp. Visible association is separate evidence.
            return 'associated' if feature.object is not None and feature.age == 0 else 'unknown'
        if self.skill == 2:
            lifted = active[2]-self.entry[2] > self.config['minimum_lift']
            if active[7] > self.config['closed_gripper_upper']:
                return 'lost_closure'
            if lifted and feature.motion_evidence == 'moved' and feature.age == 0:
                return 'lift_kinematics_with_visual_change'
            return 'unknown' if lifted else 'incomplete_lift'
        # The recorded repeated manipulation can be verified kinematically; hidden task state is unknown.
        if active[7] > self.config['closed_gripper_upper']:
            return 'lost_closure'
        if self.motion is None or not self.motion['events'] or self.motion_events_attained < len(self.motion['events']):
            return 'measured_repeated_motion_incomplete_or_unknown'
        return 'measured_repeated_motion_observed_object_effect_unknown'

    def _select(self, measured):
        """Select the next phase before its image update; never spend unissued rows."""
        active = measured[self.arm*8:self.arm*8+8]
        self._observe_motion(active)
        attained = self._progress(active)
        self.effect = self._effect(active)
        if self.cursor < len(self.plan)-1:
            return None
        incomplete = self.effect in ('incomplete_closure', 'incomplete_lift', 'lost_closure',
                                     'measured_repeated_motion_incomplete_or_unknown')
        if not attained or incomplete:
            error = float(np.linalg.norm(self.plan[-1,:3]-active[:3]))
            if self.last_boundary_observed_issued != self.total_issued:
                if self.best_endpoint_error is None or error < self.best_endpoint_error-self.config['position_tolerance']*.25:
                    self.best_endpoint_error = error; self.last_progress_issued = self.total_issued
                self.stalled_issued = self.total_issued-self.last_progress_issued
                self.last_boundary_observed_issued = self.total_issued
            if self.effect == 'measured_repeated_motion_incomplete_or_unknown':
                self.reason = 'measured_motion_incomplete_or_unknown_keep_progress'
            elif error <= self.config.get('tracking_lag_radius', self.config['position_tolerance']*2):
                self.reason = 'continue_supported_endpoint_lag'
            else:
                self.reason = 'continue_existing_goal_configuration_or_progress_unknown'
            # A documented stall is diagnostic. It never erases a still outstanding goal.
            if self.stalled_issued > self.config['continuation_budget']:
                self.reason += '_no_measured_progress'
            return None
        if self.skill == 3:
            self.terminal = True; self.reason = 'measured_motion_complete_object_effect_uncertified'
            return None
        self.completed.append({'skill': int(self.skill), 'effect': self.effect, 'issued': int(self.total_issued)})
        return self.skill+1

    def predict(self, observation, horizon=16):
        if type(horizon) is not int or horizon < 1:
            raise ValueError('horizon must be positive integer')
        state = getattr(observation, 'robot_state', None)
        if state is None:
            state = getattr(observation, 'initial_state', None)
        if state is None:
            raise ValueError('Current measured robot state is required')
        measured = np.asarray(state, dtype=float).copy()
        if measured.shape != (16,) or not np.isfinite(measured).all():
            raise ValueError('Expected finite measured RAW16')
        measured[3:7] = unit(measured[3:7]); measured[11:15] = unit(measured[11:15]); measured[[7,15]] = np.clip(measured[[7,15]],0,1)
        if self.skill is None:
            update_interaction(self.features, observation.rgb, self.background, self.total_issued, measured[:8], 0)
            if not self.features.surface_valid:
                self.reason = 'no_supported_initial_object_geometry'
                return np.repeat(measured[None], horizon, axis=0).astype(np.float32)
            u = float(self.features.geometry().get('support_uv', self.features.geometry()['uv'])[0])
            self.arm = int(u >= self.config['arm_u_threshold'])
            self._enter(0, measured)
        else:
            next_skill = self._select(measured)
            phase = self.skill if next_skill is None else next_skill
            update_interaction(self.features, observation.rgb, self.background, self.total_issued,
                               measured[self.arm*8:self.arm*8+8], phase)
            if next_skill is not None:
                self._enter(next_skill, measured)
        active = measured[self.arm*8:self.arm*8+8]
        if self.terminal:
            rows = np.repeat(measured[None], horizon, axis=0)
        else:
            ids = np.minimum(np.arange(self.cursor+1,self.cursor+horizon+1),len(self.plan)-1)
            values = self.plan[ids]
            rows = np.empty((horizon, 16), dtype=float)
            rows[:, self.arm*8:self.arm*8+8] = values
            rows[:, (1-self.arm)*8:(1-self.arm)*8+8] = self.passive
        self.last_prediction = rows.copy(); self.last_measurement = measured
        return rows.astype(np.float32)

    def on_action_issued(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError('Expected accepted RAW16 action')
        self.history.append(action.copy())
        if len(self.history)>self.config['history_length']:
            self.history.pop(0)
        self.total_issued += 1
        if self.plan is not None and not self.terminal:
            if self.cursor >= len(self.plan)-1:
                self.wait_commands += 1
            self.cursor = min(self.cursor+1, len(self.plan)-1)

    def get_debug_state(self):
        return {'skill': self.config['skill_names'][self.skill] if self.skill is not None else None,
                'active_arm': self.arm, 'issued_in_skill': self.cursor, 'measured_progress': self.attained,
                'total_issued': self.total_issued, 'feature_state': self.features.debug(),
                'effect_evidence': self.effect, 'reason': self.reason, 'terminal': self.terminal,
                'support_distance': self.support, 'completed': self.completed, 'replans': self.replans,
                'issued_history_length': len(self.history), 'accepted_continuation_rows': self.wait_commands,
                'stalled_accepted_rows': self.stalled_issued, 'measured_motion_events_attained': self.motion_events_attained,
                'required_motion_events': len(self.motion['events']) if self.motion is not None else 0}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
