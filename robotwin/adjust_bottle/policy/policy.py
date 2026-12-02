"""Interpretable five-skill, source-fitted RAW16 policy. No simulator dependency."""
from pathlib import Path
import importlib.util
import json
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('_bottle_features_' + hashlib.sha256(str(_here).encode()).hexdigest()[:12], _here/'features.py')
_features = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_features)
FeatureMemory, geometry_vector = _features.FeatureMemory, _features.geometry_vector
SKILLS = ('reach_hover', 'descend_contact', 'close_grasp', 'lift_clear', 'upright_transport')


def rotations(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def wxyz(r):
    return r.as_quat()[..., [3, 0, 1, 2]]


def normalize(a):
    a = np.asarray(a, float).copy()
    for k in (3, 11):
        norms = np.linalg.norm(a[..., k:k+4], axis=-1, keepdims=True)
        if np.any(norms < 1e-10):
            raise ValueError('A RAW16 quaternion is zero.')
        a[..., k:k+4] /= norms
    a[..., [7, 15]] = np.clip(a[..., [7, 15]], 0, 1)
    return a


def resample(states, count):
    states = normalize(states)
    old = np.linspace(0., 1., len(states))
    new = np.linspace(0., 1., count)
    out = np.stack([np.interp(new, old, states[:, j]) for j in range(16)], axis=1)
    for offset in (0, 8):
        out[:, offset+3:offset+7] = wxyz(Slerp(old, rotations(states[:, offset+3:offset+7]))(new))
    return normalize(out)


def boundaries(states, arm):
    """Find measured interaction landmarks; no task metadata or fixed timestamps."""
    grip = states[:, arm+7]
    closing = int(np.flatnonzero(grip < .99)[0])
    closed = int(np.flatnonzero(grip < .05)[0])
    contact = closing-1
    z = states[:, arm+2]
    hover_candidates = np.flatnonzero((np.arange(len(states)) < contact) & (z >= z[closed]+.095))
    if not len(hover_candidates):
        raise ValueError('No demonstrated hover-to-contact interval.')
    hover = int(hover_candidates[-1])
    raised = np.flatnonzero((np.arange(len(states)) > closed) & (z >= z[closed]+.095))
    lift_end = int(raised[0])
    relative = rotations(states[closed, arm+3:arm+7]).inv()*rotations(states[:, arm+3:arm+7])
    angle = np.linalg.norm(relative.as_rotvec(), axis=1)
    turning = np.flatnonzero((np.arange(len(states)) > lift_end) & (angle > .09))
    turn = int(turning[0]-1)
    return [0, hover, contact, closed, turn, len(states)-1]


def entry_vector(state, arm, model, appearance):
    q = state[arm+3:arm+7]
    rel = rotations(model['q_reference']).inv()*rotations(q)
    angle = float(rel.as_rotvec() @ np.asarray(model['orientation_axis']))
    return np.array([state[arm], state[arm+1], angle, appearance], float)


def model_vector(state, geometry, arm, skill, model):
    return np.asarray(geometry, float) if skill == 0 else entry_vector(state, arm, model, geometry[3])


def model_output(model, vector, arrays):
    prefix = model['prefix']
    mu, scale = arrays[prefix+'_mean'], arrays[prefix+'_scale']
    z = (vector-mu)/scale
    bank = arrays[prefix+'_x']
    distances = np.linalg.norm((bank-vector)/scale, axis=1)
    kind = model['kind']
    if kind == 'ridge':
        values = np.r_[1., z] @ arrays[prefix+'_coef']
    elif kind == 'mean':
        values = arrays[prefix+'_y'].mean(0)
    else:
        values = arrays[prefix+'_y'][int(np.argmin(distances))]
    n = model['nodes']
    d = model['representation_dim']
    trajectory = values[:n*d].reshape(n, d)
    duration = int(max(1, round(float(values[-1]))))
    # Duration is constrained to measured family support, avoiding regression
    # extrapolation in time. Geometry is not silently clipped.
    duration = int(np.clip(duration, model['duration_low'], model['duration_high']))
    return trajectory, duration, float(np.min(distances))


def segment_plan(model, vector, state, arm, arrays, geometry=None):
    representation, duration, support = model_output(model, vector, arrays)
    count = duration+1
    u = np.linspace(0., 1., count)
    old = np.linspace(0., 1., len(representation))
    r = np.stack([np.interp(u, old, representation[:, j]) for j in range(representation.shape[1])], axis=1)
    full = np.repeat(np.asarray(state, float)[None], count, axis=0)
    if model['relative']:
        full[:,arm:arm+3] = state[arm:arm+3]+r[:,:3]
        full[:,arm+3:arm+7] = wxyz(rotations(state[arm+3:arm+7])*Rotation.from_rotvec(r[:,3:6]))
        full[:,arm+7] = r[:,6]
    else:
        full[:,arm:arm+3] = r[:,:3]
        quat = representation[:,3:7]
        quat /= np.linalg.norm(quat,axis=1,keepdims=True)
        predicted = Slerp(old, rotations(quat))(u)
        correction = rotations(state[arm+3:arm+7])*predicted[0].inv()
        full[:,arm+3:arm+7] = wxyz(Rotation.from_rotvec((1-u[:,None])*correction.as_rotvec())*predicted)
        full[:,arm:arm+3] += (1-u[:,None])**2 * (state[arm:arm+3]-full[0,arm:arm+3])
        full[:,arm+7] = r[:,7]
    if model['skill'] in (0, 1) and 'anchor_prefix' in model and geometry is not None:
        prefix=model['anchor_prefix']
        z=(np.asarray(geometry)-arrays[prefix+'_mean'])/arrays[prefix+'_scale']
        anchor=np.r_[1.,z]@arrays[prefix+'_coef']
        desired=anchor[:3] if model['skill']==0 else anchor[7:10]
        full[:,arm:arm+3] += u[:,None]**2*(desired-full[-1,arm:arm+3])
        if model['skill']==0 and len(model['train_ids'])>1:
            q=anchor[10:14];q=q/np.linalg.norm(q)
            delta=rotations(q)*rotations(full[-1,arm+3:arm+7]).inv()
            full[:,arm+3:arm+7]=wxyz(Rotation.from_rotvec(u[:,None]**2*delta.as_rotvec())*rotations(full[:,arm+3:arm+7]))
    # The measured entry is an input, not a future command. Return successors.
    full[0] = state
    if model['skill'] == 2:
        full[:,arm:arm+7] = state[arm:arm+7]
        full[-1,arm+7] = 0.
    return normalize(full[1:]).astype(np.float32), support


class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        self.config = json.loads((self.bundle_dir/'parameters.json').read_text())
        with np.load(self.bundle_dir/'parameters.npz', allow_pickle=False) as archive:
            self.arrays = {k:archive[k] for k in archive.files}
        self.memory = FeatureMemory(self.config['feature_calibration'])
        self.reset()

    def reset(self):
        self.memory.reset()
        self.skill = 0
        self.arm = None
        self.branch = 'standard'
        self.geometry = None
        self.plan = None
        self.cursor = 0
        self.attained_cursor = 0
        self.pending = []
        self.issued = []
        self.skill_issued = 0
        self.entry_state = None
        self.previous_measurement = None
        self.transitions = []
        self.last_evidence = {'status':'unknown'}
        self.terminal = False
        self.task_effect = 'unknown'
        self.support_distance = None
        self.no_progress_decisions = 0
        self.last_rgb_color = None
        self.replans = 0
        self.last_adjustment = 'none'
        self.entry_feature_state = None
        self.effect_contradiction = None
        self.closure_floor = 1.
        self.skill_receipts = 0
        self.last_progress_receipts = 0
        self.progress_reference = None
        self.execution_block = None
        self.applicability_block = None
        self.execution_budget = None
        self.stagnation_budget = None

    def _choose_branch(self):
        arm_key = str(self.arm)
        examples = self.arrays['routing_geometry']
        scale = self.arrays['routing_scale']
        eligible = self.arrays['routing_arm'] == self.arm
        distance = np.linalg.norm((examples-self.geometry)/scale,axis=1)
        distance[~eligible] = np.inf
        index = int(np.argmin(distance))
        rare = bool(self.arrays['routing_rare'][index])
        self.branch = 'long_rotation' if rare else 'standard'
        return self.config['models'][arm_key][self.branch]

    def _model(self):
        return self.config['models'][str(self.arm)][self.branch][self.skill]

    def _initialize_plan(self, state):
        if self.skill <= 1 and self.memory.table_valid:
            self.geometry=geometry_vector(self.memory.table)
        model = self._model()
        self.entry_feature_state=dict(table_source=self.memory.table_source,table_age=self.memory.table_age,
                                      color_source=self.memory.color_source,color_age=self.memory.color_age,
                                      measured_state=state.tolist())
        vector = model_vector(state, self.geometry, self.arm, self.skill, model)
        self.plan, self.support_distance = segment_plan(model, vector, state, self.arm, self.arrays, self.geometry)
        self.entry_state = state.copy()
        self.cursor = self.attained_cursor = self.skill_issued = 0
        self.pending = []
        self.last_adjustment = 'entry_plan'
        self.plan_geometry=self.geometry.copy()
        self.skill_receipts=0
        self.last_progress_receipts=0
        self.progress_reference=state.copy()
        self.execution_block=None
        self.applicability_block=None
        self.no_progress_decisions=0
        self.execution_budget=2*(model['duration_high']+16)
        self.stagnation_budget=max(32,16*int(np.ceil(model['duration_high']/16)))
        if self.skill>=2:self.closure_floor=min(self.closure_floor,float(state[self.arm+7]))

    def _continue_from_measurement(self,state,start):
        """Reanchor only an unattained suffix; retain its endpoint and grip order.

        This uses reliable measured pose after a large deviation, not a new visual
        target. It is a numerical continuity mechanism, not a recovery success
        claim. Completed command history and skill identity remain unchanged.
        """
        if self.skill==2:
            # Closure phase is identified by gripper progression. Receipt and
            # measured lag never justify replaying an earlier open command.
            self.last_adjustment='retain_monotone_closure_progress'
            return
        start=max(self.attained_cursor,min(int(start),len(self.plan)-1))
        suffix=self.plan[start:].astype(float).copy()
        if len(suffix)<3:
            goal=suffix[-1].copy()
            distance=float(np.linalg.norm(goal[self.arm:self.arm+3]-state[self.arm:self.arm+3]))
            angle=float((rotations(state[self.arm+3:self.arm+7]).inv()*rotations(goal[self.arm+3:self.arm+7])).magnitude())
            density=self.config['continuity_density'][self.skill]
            count=max(3,int(np.ceil(distance/density['position_m'])),int(np.ceil(angle/density['orientation_rad'])))+1
            suffix=resample(np.vstack([state,goal]),count)[1:]
        else:
            u=np.linspace(0.,1.,len(suffix))
            offset=state[self.arm:self.arm+3]-suffix[0,self.arm:self.arm+3]
            suffix[:,self.arm:self.arm+3]+=(1-u[:,None])**2*offset
            delta=rotations(state[self.arm+3:self.arm+7])*rotations(suffix[0,self.arm+3:self.arm+7]).inv()
            suffix[:,self.arm+3:self.arm+7]=wxyz(Rotation.from_rotvec((1-u[:,None])**2*delta.as_rotvec())*rotations(suffix[:,self.arm+3:self.arm+7]))
        self.plan=np.vstack([self.plan[:start],normalize(suffix)]).astype(np.float32)
        self.cursor=start
        self.replans+=1
        self.last_adjustment='remaining_motion_reanchored_from_measurement'

    def _phase_cost(self,state,candidates):
        tolerance=self.config['attainment'][self.skill]
        position=np.linalg.norm(candidates[:,self.arm:self.arm+3]-state[self.arm:self.arm+3],axis=1)/tolerance['position_m']
        angle=(rotations(state[self.arm+3:self.arm+7]).inv()*rotations(candidates[:,self.arm+3:self.arm+7])).magnitude()/tolerance['orientation_rad']
        grip=np.abs(candidates[:,self.arm+7]-state[self.arm+7])/tolerance['gripper']
        return position**2+angle**2+grip**2

    def _hold(self,state,horizon,reason):
        hold=state.copy()
        if self.arm is not None and self.skill>=2:
            hold[self.arm+7]=min(float(hold[self.arm+7]),self.closure_floor)
        self.last_adjustment=reason
        self.pending=[(None,hold.copy()) for _ in range(horizon)]
        return np.repeat(hold[None],horizon,axis=0).astype(np.float32)

    def _applicability(self,state):
        if self.skill>1:return True
        invalid=self.memory.table_source=='invalidated_identity_contradiction'
        if invalid:
            self.applicability_block='reliable_target_identity_contradiction'
            return False
        if self.memory.table_valid:
            fresh=geometry_vector(self.memory.table)
            changed=(np.linalg.norm(fresh[:2]-self.plan_geometry[:2])>self.config['feature_calibration']['table_motion_px']
                     or abs(fresh[2]-self.plan_geometry[2])>self.config['feature_calibration']['table_motion_angle']
                     or fresh[3]!=self.plan_geometry[3])
            if changed:
                if self.skill_receipts==0 and self.skill==0:
                    self.geometry=fresh
                    self._choose_branch()
                    self._initialize_plan(state)
                else:
                    self.applicability_block='reliable_target_relocation_outside_active_plan'
                    return False
            elif self.applicability_block is not None:
                self.applicability_block=None
                if self.cursor<len(self.plan) and self.cursor>0:
                    self._continue_from_measurement(state,self.cursor)
        return self.applicability_block is None

    def _progress_budget(self,state):
        if self.terminal:return True
        if self.progress_reference is None:self.progress_reference=state.copy()
        delta=state-self.progress_reference
        pos=float(np.linalg.norm(delta[self.arm:self.arm+3]))
        angle=float((rotations(self.progress_reference[self.arm+3:self.arm+7]).inv()*rotations(state[self.arm+3:self.arm+7])).magnitude())
        grip=float(abs(delta[self.arm+7]))
        progress=pos>=.002 or angle>=.02 or grip>=.03
        if progress:
            self.progress_reference=state.copy()
            self.last_progress_receipts=self.skill_receipts
            self.no_progress_decisions=0
            if self.execution_block=='measured_stagnation_budget_exhausted':self.execution_block=None
        elif self.skill_receipts>self.last_progress_receipts:
            self.no_progress_decisions+=1
        # Attainment can still release a blocked stage if delayed tracking catches
        # its measured endpoint. Budgets do not limit the number of skill visits.
        if self.cursor>=len(self.plan) and self._attainment(state,self.plan[-1])['attained']:
            self.execution_block=None
            return True
        if self.skill_receipts>=self.execution_budget:
            self.execution_block='skill_execution_budget_exhausted'
        elif self.skill_receipts-self.last_progress_receipts>=self.stagnation_budget:
            self.execution_block='measured_stagnation_budget_exhausted'
        return self.execution_block is None

    def _attainment(self, state, target):
        pos = float(np.linalg.norm(state[self.arm:self.arm+3]-target[self.arm:self.arm+3]))
        angle = float((rotations(target[self.arm+3:self.arm+7]).inv()*rotations(state[self.arm+3:self.arm+7])).magnitude())
        grip = float(abs(state[self.arm+7]-target[self.arm+7]))
        tolerances = self.config['attainment'][self.skill]
        return dict(position_m=pos, orientation_rad=angle, gripper_error=grip,
                    attained=bool(pos<=tolerances['position_m'] and angle<=tolerances['orientation_rad'] and grip<=tolerances['gripper']))

    def _effect(self, state):
        """Task-effect evidence is separate from issued progress and attainment."""
        color = self.memory.color
        fresh = color is not None and self.memory.color_age == 0
        if fresh and self.last_rgb_color is not None:
            shift = np.asarray(color['center'])-np.asarray(self.last_rgb_color['center'])
            if self.skill == 3:
                wrist_lift = float(state[self.arm+2]-self.entry_state[self.arm+2])
                # Calibrated source color displacement in the raised phase.
                if wrist_lift >= self.config['effects']['lift_min_m'] and -shift[1] >= self.config['effects']['lift_min_px']:
                    self.memory.lift_evidence = dict(status='supported',decision=self.memory.step,wrist_lift_m=wrist_lift,color_dy_px=float(shift[1]))
            if self.skill == 4 and self.geometry[3] == 0 and (rotations(self.plan[-1,self.arm+3:self.arm+7]).inv()*rotations(state[self.arm+3:self.arm+7])).magnitude() <= self.config['effects']['upright_wrist_angle_rad']:
                axis=np.asarray(color['axis'])
                if abs(axis[1])>=self.config['effects']['upright_axis_y']:
                    self.memory.upright_evidence=dict(status='unknown',decision=self.memory.step,
                        source='visible_vertical_green_fragment',vertical_alignment='supported',neck_direction='unknown')
        if self.skill in (3,4):
            current=self.memory.latest_table_detection
            if self.memory.supported_table(current):
                unchanged=np.linalg.norm(np.asarray(current['center'])-np.asarray(self.memory.table['center'])) <= self.config['feature_calibration']['table_motion_px']
                same_identity=current['neck_sign']==self.memory.table['neck_sign'] and current['appearance']==self.memory.table['appearance']
                raised=state[self.arm+2] >= self.config['effects']['table_grasp_height_m']+self.config['effects']['lift_min_m']
                if unchanged and same_identity and raised and state[self.arm+7]<.15:
                    self.effect_contradiction=dict(status='contradicted',effect='bottle_remains_at_initial_table_pose_while_closed_wrist_is_raised',decision=self.memory.step)
        if self.effect_contradiction is not None:
            return self.effect_contradiction
        if self.skill == 0:
            return dict(status='supported' if self.memory.table_valid and self.applicability_block is None else 'unknown', effect='target_geometry_available')
        if self.skill == 1:
            return dict(status='supported' if self.memory.table_valid and self.applicability_block is None else 'unknown', effect='contact_relation_planned', physical_contact='unknown')
        if self.skill == 2:
            return dict(status='supported' if state[self.arm+7] < .15 else 'unknown', effect='measured_closure', object_attachment='unknown')
        if self.skill == 3:
            return self.memory.lift_evidence or dict(status='unknown', effect='object_lift_not_visible')
        return self.memory.upright_evidence or dict(status='unknown', effect='upright_object_not_reliably_identified', note='Late red components can be robot lettering; color alone is not accepted as neck-up evidence.')

    def predict(self, observation, horizon=16):
        if type(horizon) is not int or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        supplied = observation.robot_state if observation.robot_state is not None else observation.initial_state
        if supplied is None:
            raise ValueError('Current measured RAW16 is required.')
        state = normalize(np.asarray(supplied, float))
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError('Expected a finite measured RAW16 vector.')
        self.memory.update(observation.rgb, interaction=self.skill>=2)
        self.last_adjustment = 'continue'
        if self.arm is None:
            if not self.memory.table_valid:
                # Missing evidence is unknown; a new decision can initialize when
                # geometry becomes available. No unsupported search motion.
                self.last_evidence = dict(status='unknown',reason='no_supported_initial_geometry')
                self.pending = [(None,state.copy()) for _ in range(horizon)]
                return np.repeat(state[None],horizon,axis=0).astype(np.float32)
            self.geometry = geometry_vector(self.memory.table)
            self.arm = 0 if self.memory.table['neck_sign'] > 0 else 8
            self._choose_branch()
            self._initialize_plan(state)
            self.last_rgb_color = self.memory.color.copy() if self.memory.color is not None else None
        if not self._applicability(state):
            self.last_evidence=dict(task_effect=dict(status='contradicted',effect=self.applicability_block),issued_cursor=self.cursor)
            return self._hold(state,horizon,'precontact_applicability_suspended')
        effect = self._effect(state)
        self.last_evidence = dict(issued_cursor=self.cursor,plan_length=len(self.plan),task_effect=effect,
                                  measured=self._attainment(state,self.plan[min(max(self.cursor-1,0),len(self.plan)-1)]))
        if effect['status']=='contradicted':
            self.task_effect='contradicted'
            self.last_adjustment='unsupported_attachment_failure'
            self.pending=[(None,state.copy()) for _ in range(horizon)]
            return np.repeat(state[None],horizon,axis=0).astype(np.float32)
        if not self._progress_budget(state):
            self.last_evidence['execution_status']=dict(status='unsupported',reason=self.execution_block,receipts=self.skill_receipts,
                execution_budget_actions=self.execution_budget,stagnation_budget_actions=self.stagnation_budget)
            return self._hold(state,horizon,self.execution_block)
        if self.cursor >= len(self.plan):
            measured = self._attainment(state,self.plan[-1])
            if measured['attained']:
                self.transitions.append(dict(skill=SKILLS[self.skill],decision=self.memory.step,attainment=measured,effect=effect))
                if self.skill < len(SKILLS)-1:
                    # Unknown visual effects do not block demonstrated nominal
                    # execution. Reliable geometry and measured state enter the
                    # next independently fitted controller.
                    self.skill += 1
                    self._initialize_plan(state)
                    self.last_rgb_color = self.memory.color.copy() if self.memory.color is not None else None
                else:
                    self.terminal = True
                    self.task_effect = 'supported' if self.memory.upright_evidence is not None and self.memory.upright_evidence.get('status')=='supported' and self.memory.lift_evidence is not None else 'unknown'
            else:
                # Continue the final demonstrated suffix; never restart a skill.
                remaining=max(1,self.config['continuation_suffix'][self.skill])
                self._continue_from_measurement(state,max(self.attained_cursor,len(self.plan)-remaining))
                self.no_progress_decisions += 1
        elif self.cursor>0 and not self.terminal:
            measured = self._attainment(state,self.plan[self.cursor-1])
            if not measured['attained'] and self.skill!=2:
                lo=max(self.attained_cursor,self.cursor-horizon)
                hi=min(self.cursor,len(self.plan))
                candidates=self.plan[lo:hi]
                if len(candidates):
                    errors=self._phase_cost(state,candidates)
                    nearest=lo+int(np.argmin(errors))
                    self._continue_from_measurement(state,max(self.attained_cursor,nearest))
            else:
                self.attained_cursor=max(self.attained_cursor,self.cursor-1)
        if self.terminal:
            chunk=np.repeat(self.plan[-1:,:],horizon,axis=0)
            self.pending=[(len(self.plan),row.copy()) for row in chunk]
        else:
            indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
            chunk=self.plan[indices].copy()
            self.pending=[(int(index)+1,row.copy()) for index,row in zip(indices,chunk)]
        if self.skill>=2:
            self.closure_floor=min(self.closure_floor,float(state[self.arm+7]))
            chunk[:,self.arm+7]=np.minimum.accumulate(np.r_[self.closure_floor,chunk[:,self.arm+7]])[1:]
            self.pending=[(index,row.copy()) for (index,_),row in zip(self.pending,chunk)]
        self.previous_measurement=state.copy()
        return normalize(chunk).astype(np.float32)

    def on_action_issued(self, action):
        action=normalize(np.asarray(action,float))
        if action.shape!=(16,) or not np.isfinite(action).all():
            raise ValueError('Issued action must be finite RAW16.')
        self.issued.append(action.copy())
        if self.arm is not None:
            if self.skill>=2:self.closure_floor=min(self.closure_floor,float(action[self.arm+7]))
        if self.pending:
            index,predicted=self.pending.pop(0)
            if not np.allclose(action,predicted,atol=2e-5,rtol=0):
                raise ValueError('Issued callback does not match the pending prediction.')
            if index is not None:
                self.skill_receipts+=1
                self.cursor=max(self.cursor,index)
                self.skill_issued+=1

    def get_debug_state(self):
        return dict(skill=SKILLS[self.skill],skill_index=self.skill,arm=self.arm,branch=self.branch,
                    issued_count=len(self.issued),skill_issued_count=self.skill_issued,cursor=self.cursor,
                    attained_cursor=self.attained_cursor,plan_length=None if self.plan is None else len(self.plan),
                    terminal=self.terminal,task_effect=self.task_effect,verification=self.last_evidence,
                    features=self.memory.debug(),support_distance=self.support_distance,
                    execution_block=self.execution_block,applicability_block=self.applicability_block,skill_receipts=self.skill_receipts,execution_budget=self.execution_budget,stagnation_budget=self.stagnation_budget,closure_floor=self.closure_floor,replans=self.replans,last_adjustment=self.last_adjustment,transitions=self.transitions,entry_feature_state=self.entry_feature_state,
                    recovery='No post-contact recovery motion is supported by these demonstrations.')


def load_policy(bundle_dir):
    return Policy(bundle_dir)
