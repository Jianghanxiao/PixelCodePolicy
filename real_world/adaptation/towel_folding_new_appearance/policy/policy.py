"""Original policy 1 motion prior plus local non-neural one-episode residual."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np


def _sibling(name):
    spec = importlib.util.spec_from_file_location('towel_folding_new_appearance_' + name, Path(__file__).with_name(name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

vision = _sibling('vision')
XYZ = [0, 1, 2, 8, 9, 10]


def normalize_actions(actions):
    values = np.asarray(actions, dtype=float).copy()
    if not np.all(np.isfinite(values)):
        raise ValueError('Nonfinite motion')
    for start in (3, 11):
        q = values[..., start:start + 4]
        n = np.linalg.norm(q, axis=-1, keepdims=True)
        if np.any(n < 1e-8):
            raise ValueError('Zero orientation')
        values[..., start:start + 4] = q / n
    values[..., [7, 15]] = np.clip(values[..., [7, 15]], 0., 1.)
    return values


def resample(actions, length):
    actions = normalize_actions(actions)
    source = np.linspace(0., 1., len(actions))
    target = np.linspace(0., 1., int(length))
    return normalize_actions(np.column_stack([np.interp(target, source, actions[:, c]) for c in range(16)]))


def prior_output(parameters, config, skill, vector):
    prefix = f's{skill}_'
    standardized = (vector - parameters[prefix + 'mean']) / parameters[prefix + 'scale']
    distance = np.linalg.norm(parameters[prefix + 'x'] - standardized, axis=1) / np.sqrt(len(vector))
    nearest = int(np.argmin(distance))
    outside = bool(distance[nearest] > float(parameters[prefix + 'support']))
    model = config['controllers'][skill]
    if model['method'] == 'ridge' and not outside:
        output = parameters[prefix + 'intercept'] + standardized @ parameters[prefix + 'coefficient']
    else:
        count = 1 if outside else model.get('neighbors', 3)
        chosen = np.argsort(distance)[:count]
        weights = 1. / np.maximum(distance[chosen], .05) ** 2
        weights /= weights.sum()
        output = weights @ parameters[prefix + 'y'][chosen]
    return output.copy(), {'prior_outside_support': outside, 'prior_nearest_distance': float(distance[nearest]), 'prior_reference_episode': int(parameters[prefix + 'episode'][nearest]), 'prior_reference_index': nearest}


def contour_retarget(motion, reference_geometry, landmarks, mapping, skill):
    """Retarget the complete XY path with a current-contour bilinear field.

    The image-to-EE differential and arm/edge association come solely from the
    immutable prior's grasp endpoints. Full lift, quaternion, gripper and timing
    samples remain intact. This field uses actual current boundary points.
    """
    motion=normalize_actions(motion);reference=np.asarray(reference_geometry)[4:12].reshape(4,2)
    target=np.asarray(landmarks);matrix=np.asarray(mapping['matrix'])
    basis=np.column_stack([reference[1]-reference[0],reference[3]-reference[0]])
    if abs(np.linalg.det(basis))<1e-6:raise ValueError('Degenerate cloth geometry')
    inverse=np.linalg.inv(matrix);binverse=np.linalg.inv(basis);details=[]
    for arm,start in enumerate((0,8)):
        corner=int(mapping['arm_corner_indices'][arm])
        contact=motion[-1,start:start+2] if skill in (0,2) else motion[0,start:start+2]
        image=reference[corner]+(motion[:,start:start+2]-contact)@inverse
        uv=(image-reference[0])@binverse.T
        curvature=reference[2]-reference[1]-reference[3]+reference[0]
        # Invert the source bilinear map, including trapezoids. This makes
        # contour-to-same-contour retargeting exactly the identity at all points.
        for _ in range(8):
            u0,v0=uv[:,0],uv[:,1]
            estimate=reference[0]+u0[:,None]*(reference[1]-reference[0])+v0[:,None]*(reference[3]-reference[0])+(u0*v0)[:,None]*curvature
            jac=np.stack([reference[1]-reference[0]+v0[:,None]*curvature,reference[3]-reference[0]+u0[:,None]*curvature],axis=2)
            safe=abs(np.linalg.det(jac))>1e-7
            if not np.all(safe):break
            correction=np.linalg.solve(jac,(estimate-image)[...,None])[...,0]
            uv-=correction
            if np.max(abs(correction))<1e-10:break
        u=np.clip(uv[:,0],-.5,1.5);v=np.clip(uv[:,1],-.5,1.5)
        def bilinear(c):return (1-u[:,None])*(1-v[:,None])*c[0]+u[:,None]*(1-v[:,None])*c[1]+u[:,None]*v[:,None]*c[2]+(1-u[:,None])*v[:,None]*c[3]
        delta=(bilinear(target)-bilinear(reference))@matrix
        motion[:,start:start+2]+=delta
        details.append({'arm':arm,'contour_corner':corner,'max_xy_warp_m':float(np.linalg.norm(delta,axis=1).max())})
    return normalize_actions(motion),details


class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        self.config = json.loads((self.bundle_dir / 'parameters.json').read_text())
        self.prior_config = json.loads((self.bundle_dir / 'prior_config.json').read_text())
        self.parameters = dict(np.load(self.bundle_dir / 'prior.npz', allow_pickle=False))
        self.adaptation = dict(np.load(self.bundle_dir / 'adaptation.npz', allow_pickle=False))
        self.reset()

    def reset(self):
        self.features = vision.FeatureMemory(self.config['memory'])
        self.skill = 0
        self.plan = None
        self.progress = 0
        self.issued_total = 0
        self.last_issued = None
        self.last_measured = None
        self.last_tracking_error = None
        self.terminal = False
        self.effect = 'unknown'
        self.boundary = 'not_reached'
        self.sequence_end = False
        self.transitions = []
        self.model_debug = {}
        self.packet = None
        self.rgb_digest = None
        self.cached_detection = None
        self.boundary_observation_after = 0
        self.observation_updates = 0
        self.endpoint = {}
        self.compact_retreat = False
        self.boundary_effects = {}
        self.receipts_ignored = 0

    def _model(self, skill, vector):
        output, debug = prior_output(self.parameters, self.prior_config, skill, vector)
        prefix = f's{skill}_'
        standardized_delta = (vector - self.adaptation[prefix + 'entry']) / self.parameters[prefix + 'scale']
        distance = float(np.linalg.norm(standardized_delta) / np.sqrt(len(vector)))
        weight = float(np.exp(-.5 * (distance / self.config['residual_radius']) ** 2))
        # Anchor the residual before mixing so an inherited nearest-neighbor
        # switch cannot enter the high-confidence local correction at full scale.
        anchor, _ = prior_output(self.parameters, self.prior_config, skill, self.adaptation[prefix + 'entry'])
        adapted_anchor = anchor + self.adaptation[prefix + 'residual']
        grid = self.config['grid']
        reference_index=debug['prior_reference_index']
        reference=(self.parameters[prefix+'x'][reference_index]*self.parameters[prefix+'scale']+self.parameters[prefix+'mean'])[:15] if debug['prior_outside_support'] else vector[:15]
        landmarks=self.features.detection['landmarks'] if self.features.detection is not None and 'landmarks' in self.features.detection else vector[4:12].reshape(4,2)
        prior_motion,warp=contour_retarget(output[:grid*16].reshape(grid,16),reference,landmarks,self.config['geometry_mapping'],skill)
        anchor_geometry=self.adaptation[prefix+'entry'][:15].copy()
        anchor_geometry[4:12]=self.adaptation[prefix+'landmarks'].ravel()
        adapted_motion,anchor_warp=contour_retarget(adapted_anchor[:grid*16].reshape(grid,16),anchor_geometry,landmarks,self.config['geometry_mapping'],skill)
        for q in (3,11):
            opposite=np.sum(prior_motion[:,q:q+4]*adapted_motion[:,q:q+4],axis=1)<0
            adapted_motion[opposite,q:q+4]*=-1
        trajectory=normalize_actions(weight*adapted_motion+(1-weight)*prior_motion)
        output=weight*adapted_anchor+(1-weight)*output
        low, high = self.config['duration_support'][skill]
        duration = int(np.clip(np.rint(np.exp(output[grid * 16])), low, high))
        self.model_debug = dict(debug, residual_weight=weight, adaptation_entry_distance=distance, planned_rows=duration, contour_warp=warp, support_anchor_warp=anchor_warp, grasp_landmarks=np.asarray(landmarks).tolist(), consumer='complete prior/residual motion deformed by current contour; geometry, initial geometry and measured XYZ')
        return resample(trajectory, max(duration, 2))

    def _effect_status(self, skill):
        if self.features.geometry is None or not self.features.fresh or self.observation_updates < self.boundary_observation_after:
            return 'unknown'
        current, initial = self.features.geometry, self.features.initial
        relation = np.r_[current[12] / max(initial[12], 1e-9), current[2:4] / np.maximum(initial[2:4], 1e-9)]
        low, high = np.asarray(self.config['effects'][skill])
        return 'supported' if bool(np.all((relation >= low) & (relation <= high))) else 'contradicted'

    def _measured_endpoint(self, measured, released=False):
        end = self.plan[-1]
        xyz = np.linalg.norm((measured - end)[XYZ].reshape(2, 3), axis=1)
        rotations = []
        for q in (3, 11):
            rotations.append(float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(measured[q:q+4], end[q:q+4])), 0, 1)))))
        grip = abs(measured[[7,15]] - end[[7,15]])
        limits = self.config['endpoint_limits'][self.skill]
        pose_reached = bool(np.all(xyz <= limits['position_m']) and np.all(np.asarray(rotations) <= limits['rotation_deg']))
        # A released alternative checks current open grips directly, rather than
        # demanding closeness to the paired plan's pre-release final grip value.
        grip_reached = bool(np.all(measured[[7,15]] >= np.asarray(self.config['open_gripper_min'], dtype=np.float32))) if released else bool(np.all(grip <= limits['gripper']))
        reached = pose_reached and grip_reached
        self.endpoint = {'reached': reached, 'pose_reached': pose_reached, 'gripper_reached': grip_reached, 'gripper_check': 'measured_released' if released else 'plan_endpoint_distance', 'position_m': xyz.tolist(), 'rotation_deg': rotations, 'gripper_error': grip.tolist(), 'limits': limits, 'release_min': self.config['open_gripper_min'] if released else None}
        return reached

    def _begin(self, measured):
        self.plan = self._model(self.skill, self.features.vector(measured))
        anchor = measured if self.last_issued is None else self.last_issued
        count = min(self.config['entry_bridge_rows'], len(self.plan))
        weight = .5 * (1. + np.cos(np.linspace(0., np.pi, count)))
        delta = np.asarray(anchor)[XYZ] - self.plan[0, XYZ]
        self.plan[:count, XYZ] += weight[:, None] * delta
        for start in (3, 11):
            target = self.plan[0, start:start+4].copy()
            reference = np.asarray(anchor)[start:start+4].copy()
            if np.dot(reference, target) < 0:
                reference *= -1
            self.plan[:count, start:start+4] += weight[:, None] * (reference - target)
        if self.compact_retreat and self.skill == 4:
            # An observed released compact object must stay released throughout
            # the complete committed withdrawal, including its initial samples.
            self.plan[:, [7,15]] = np.maximum(self.plan[:, [7,15]], np.asarray(measured)[[7,15]])
        self.plan = normalize_actions(self.plan)
        self.progress = 0
        self.boundary = 'committed_motion'

    def predict(self, observation, horizon=16):
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError('Positive integer horizon required')
        measured = observation.get('robot_state')
        if measured is None:
            raise ValueError('Current measured EE16 required')
        measured = normalize_actions(np.asarray(measured).reshape(1, 16))[0]
        rgb = observation.get('rgb')
        if rgb is None:
            raise ValueError('Current head RGB required')
        # Packet content is consumed even with missing/unchanged optional metadata.
        digest = hashlib.sha256(np.asarray(rgb).tobytes() + measured.tobytes()).hexdigest()
        packet = (digest, observation.get('timestamp'), observation.get('action_index'))
        if packet != self.packet:
            rgb_digest=hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest()
            if rgb_digest != self.rgb_digest:
                self.cached_detection=vision.extract(rgb,self.config['color'])
                self.rgb_digest=rgb_digest
            self.features.update(self.cached_detection)
            self.packet = packet
            self.observation_updates += 1
        self.last_measured = measured.copy()
        if self.last_issued is not None:
            self.last_tracking_error = float(np.max(np.linalg.norm((measured - self.last_issued)[XYZ].reshape(2, 3), axis=1)))
        if self.terminal:
            return np.repeat(measured[None], horizon, axis=0).astype(np.float32)
        if self.features.geometry is None:
            self.effect = 'unknown'
            self.boundary = 'waiting_initial_feature'
            return np.repeat(measured[None], horizon, axis=0).astype(np.float32)
        if self.plan is not None and self.progress >= len(self.plan):
            ordinary_effect = self._effect_status(self.skill)
            compact_effect = self._effect_status(4) if self.skill == 1 else 'not_applicable'
            self.boundary_effects = {'ordinary': ordinary_effect, 'compact': compact_effect}
            # Both alternatives are evaluated only after every paired-plan row
            # was actually sent. Compact support is an alternative to ordinary
            # first-fold support; those silhouettes need not intersect.
            compact_alternative = self.skill == 1 and compact_effect == 'supported'
            self.effect = compact_effect if compact_alternative else ordinary_effect
            reached = self._measured_endpoint(measured, released=compact_alternative)
            if not reached or self.effect != 'supported':
                if compact_alternative:
                    self.boundary = 'waiting_compact_pose' if not self.endpoint['pose_reached'] else 'waiting_compact_release'
                else:
                    self.boundary = 'waiting_measured_endpoint' if not reached else 'waiting_observed_effect_' + self.effect
                held = self.plan[-1].copy()
                if compact_alternative:
                    held[[7,15]] = np.maximum(held[[7,15]], measured[[7,15]])
                return np.repeat(held[None], horizon, axis=0).astype(np.float32)
            previous = self.skill
            reason = 'ordinary_supported_effect'
            if compact_alternative:
                self.skill = 4
                self.compact_retreat = True
                self.plan = None
                reason = 'observed_compact_released_alternative'
            elif self.skill == 4:
                self.terminal = True
                self.sequence_end = True
                self.boundary = 'sequence_complete'
            else:
                self.skill += 1
                self.plan = None
            self.transitions.append({'from': previous, 'to': 'terminal' if self.terminal else self.skill, 'observed_effect': self.effect, 'measured_endpoint': reached, 'issued_total': self.issued_total, 'reason': reason})
            if self.terminal:
                return np.repeat(measured[None], horizon, axis=0).astype(np.float32)
        if self.plan is None:
            if not self.features.fresh:
                self.effect = 'unknown'
                self.boundary = 'waiting_fresh_entry_feature'
                return np.repeat(measured[None], horizon, axis=0).astype(np.float32)
            self._begin(measured)
        indices = np.minimum(self.progress + np.arange(horizon), len(self.plan)-1)
        return self.plan[indices].astype(np.float32)

    def on_action_issued(self, action):
        issued = normalize_actions(np.asarray(action).reshape(1,16))[0]
        if self.plan is not None and self.progress<len(self.plan) and not np.allclose(issued[[i for i in range(16) if i not in (7,15)]],self.plan[self.progress,[i for i in range(16) if i not in (7,15)]],atol=2e-5,rtol=2e-5):
            self.receipts_ignored+=1
            return
        self.last_issued = issued.copy()
        self.issued_total += 1
        if self.plan is not None and not self.terminal:
            previous_progress=self.progress
            self.progress = min(self.progress + 1, len(self.plan))
            if previous_progress<len(self.plan) and self.progress==len(self.plan):
                self.boundary_observation_after=self.observation_updates+1

    def get_debug_state(self):
        return {'skill': self.config['skill_names'][self.skill], 'skill_index': self.skill, 'skill_issued_rows': self.progress, 'skill_planned_rows': 0 if self.plan is None else len(self.plan), 'issued_total': self.issued_total, 'receipts_ignored': self.receipts_ignored, 'terminal': bool(self.terminal), 'sequence_end': bool(self.sequence_end), 'task_effect': self.effect, 'physical_task_success': 'unknown', 'boundary': self.boundary, 'feature_state': self.features.debug(), 'observation_updates': self.observation_updates, 'model': self.model_debug, 'measured_to_last_issued_max_m': self.last_tracking_error, 'endpoint': self.endpoint, 'compact_retreat': self.compact_retreat, 'boundary_effects': self.boundary_effects, 'transitions': self.transitions[-10:]}


def load_policy(bundle_dir):
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / 'manifest.json').read_text())
    for relative, expected in manifest['artifacts'].items():
        if hashlib.sha256((bundle_dir / relative).read_bytes()).hexdigest() != expected:
            raise ValueError('Artifact hash mismatch for ' + relative)
    return Policy(bundle_dir)
