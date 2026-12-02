"""Single-episode illumination adaptation of the original policy.
Photometric appearance adaptation with causal cup tracking and committed motions.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prior_policy as prior

normalize_actions=prior.normalize_actions
interpolate=prior.interpolate

def canonical_rgb(rgb):
    if rgb is None:return None
    im=np.asarray(rgb,dtype=np.uint8)
    # Scalar exposure normalization preserves chromatic ordering. The fit-selected
    # 95th percentile is recomputed on every image, including zero-send updates.
    value=np.max(im,axis=2).astype(float)
    scale=120./max(float(np.percentile(value[45:180,75:240],95)),8.)
    return np.clip(im.astype(float)*scale,0,255).astype(np.uint8)

def extract_features(rgb,method='adapted'):
    if method=='base':return prior.extract_features(rgb)
    if rgb is None:return prior.extract_features(None)
    image=canonical_rgb(rgb)
    # Reuse the prior's component geometry and interpretable causal semantics.
    # Its saturated-red mask is now evaluated at normalized exposure.
    result=prior.extract_features(image)
    hsv=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,0]>145)&(hsv[:,:,0]<172)&(hsv[:,:,1]>42)&(hsv[:,:,1]<180)&(hsv[:,:,2]>9)).astype(np.uint8)
    mask[:108]=0;mask[150:]=0;mask[:,:80]=0;mask[:,230:]=0
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for k in range(1,n):
        x,y,w,h,a=stats[k]
        if 25<=a<=220 and 5<=w<=18 and 5<=h<=20:
            conf=float(min(a/55.,1.)*min(w,h)/max(w,h))
            candidates.append((conf,centers[k].tolist(),int(a)))
    candidates.sort(reverse=True)
    result['ball']=candidates[0][1] if candidates else None
    result['ball_confidence']=candidates[0][0] if candidates else 0.
    # Count normalized skin independently from cup saturation. This recovers the
    # dim handoff evidence without treating lights or accepted holds as a hand.
    hn=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    skin=((hn[:,:,0]>0)&(hn[:,:,0]<26)&(hn[:,:,1]>35)&(hn[:,:,1]<165)&(hn[:,:,2]>18))
    result['hand_pixels']=int(np.sum(skin[45:103,80:240]))
    result['exposure_gain']=float(120./max(float(np.percentile(np.max(np.asarray(rgb),axis=2)[45:180,75:240],95)),8.))
    for cup in result['cups']:
        cup['confidence']=float(min(1.,cup['area']/650.)*min(1.,cup['width']/26.))
    return result

class FeatureState(prior.FeatureState):
    def update(self,features,time,rgb=None):
        # Pale red highlights cannot overwrite the already covered identity.
        if self.target_id is not None:
            features=dict(features);features['ball']=None;features['ball_confidence']=0.
        return super().update(features,time,rgb)

class Policy(prior.Policy):
    def reset(self):
        super().reset()
        self.features=FeatureState()
        self.features.identity_calibration=float(self.model.get('identity_calibration',.9))
        self.features.hand_threshold=int(self.model.get('hand_threshold',300))
        self.sensor_tick=0
        self.last_sensor_key=None
        self.last_features=None
        self.sensor_updates=0
        self.last_prediction=None
        self._fresh_sensor=False
        self._current_measured=None
        self.boundary_state_admission={}
        self.boundary_guard_blocks=0
        self.model['hand_threshold']=np.asarray(int(self.model.get('hand_threshold',300)))

    def predict(self,observation,horizon=16):
        if int(horizon)<1:raise ValueError('positive horizon required')
        state=np.asarray(observation.robot_state,float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('finite measured EE16 required')
        if self.terminal:return np.tile(normalize_actions(state),(int(horizon),1)).astype(np.float32)
        self._current_measured=state.copy()
        rgb=observation.rgb
        key=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()+state.tobytes()+repr((observation.get('timestamp'),observation.get('action_index'))).encode()).hexdigest()
        # Repeated identical packets are idempotent, while changed RGB or state
        # at the same optional timestamp/index is still a fresh observation.
        self._fresh_sensor=key!=self.last_sensor_key
        if self._fresh_sensor:
            self.sensor_tick+=1;self.sensor_updates+=1
            self.last_features=extract_features(rgb)
            self.features.update(self.last_features,self.sensor_tick,canonical_rgb(rgb))
            self.last_sensor_key=key
        features=self.last_features
        if self.initial_state is None:self.initial_state=state.copy()
        self._verify(features,observation)
        target=self.features.target()
        if self.skill<0:
            if self.ready_for_manipulation():
                self.target_xy=target['xy'].copy()
                centers=self.model['arm_target_centers']
                self.arm=int(np.argmin(np.sum(((centers-self.target_xy)/[30.,20.])**2,axis=1)))
                self._begin_skill(0,observation)
            else:
                anchor=self.last_command if self.observe_start_count>0 else self.initial_state
                hold=np.tile(normalize_actions(anchor),(int(horizon),1))
                if self.observe_start_count==0:
                    ix=np.minimum(np.arange(len(self.issued),len(self.issued)+int(horizon)),len(self.model['settle_position_offsets'])-1)
                    hold[:,[0,1,2,8,9,10]]+=self.model['settle_position_offsets'][ix]
                    if 'settle_quaternions' in self.model:
                        hold[:,3:7]=self.model['settle_quaternions'][ix,:4]
                        hold[:,11:15]=self.model['settle_quaternions'][ix,4:]
                self.last_prediction=hold.astype(np.float32);return self.last_prediction.copy()
        progress=len(self.issued)-self.plan_issued_start
        if progress>=len(self.plan):
            self._boundary_decision(observation)
            if self.terminal:return np.tile(normalize_actions(state),(int(horizon),1)).astype(np.float32)
            if self.plan is None:return np.tile(normalize_actions(self.last_command),(int(horizon),1)).astype(np.float32)
            progress=len(self.issued)-self.plan_issued_start
        indices=np.minimum(np.arange(progress,progress+int(horizon)),len(self.plan)-1)
        self.last_prediction=self.plan[indices].astype(np.float32)
        return self.last_prediction.copy()

    def ready_for_manipulation(self):
        if not super().ready_for_manipulation():return False
        target=self.features.target()['xy']
        arm=int(np.argmin(np.sum(((self.model['arm_target_centers']-target)/[30.,20.])**2,axis=1)))
        selected=self.model['reference_arms'].astype(int)==arm
        references=self.model['reference_features'][selected,0,2:5]
        measured=self._current_measured[arm*8:arm*8+3]
        # Entry support comes from the authorized prior plus the single refit.
        return bool(len(references) and np.min(np.linalg.norm(references-measured,axis=1))<.09)

    def _boundary_decision(self,observation):
        # A complete command segment is necessary but not sufficient to admit
        # the next loaded motion. Preserve the committed endpoint until actual
        # active-arm orientation/grip agrees with the source-supported phase.
        state=np.asarray(observation.robot_state,float)
        offset=self.arm*8
        measured_q=state[offset+3:offset+7]
        target_q=self.plan[-1,offset+3:offset+7]
        norm=float(np.linalg.norm(measured_q))
        if norm<=np.finfo(np.float32).eps:
            angle=None
        else:
            cosine=float(np.clip(abs(np.dot(measured_q/norm,target_q/np.linalg.norm(target_q))),0.,1.))
            angle=float(2*np.arccos(cosine))
        tolerance=float(self.model['boundary_orientation_tolerance_rad'][self.skill])
        reasons=[]
        xyz_limit=float(self.model['attainment_tolerance_m'][self.arm,self.skill])
        xyz_pending=self.measured_error is not None and self.measured_error>xyz_limit
        if xyz_pending:reasons.append('active_xyz_endpoint_not_attained')
        else:self.boundary_wait_start=None
        if angle is None or angle>tolerance:reasons.append('active_orientation_outside_source_phase_support')
        grip=float(state[offset+7]);mode='unconstrained_free_approach';limit=None
        if not self.returning and self.skill in (1,2):
            mode='loaded_closure';limit=float(self.model['loaded_grip_upper'])
            if grip>limit:reasons.append('active_gripper_open_when_loaded_closure_expected')
        elif not self.returning and self.skill in (3,4):
            mode='released_open';limit=float(self.model['released_grip_lower'])
            if grip<limit:reasons.append('active_gripper_still_closed_after_release')
        diagnostic={'status':'blocked' if reasons else 'admitted',
                    'completed_skill':self.skill_names[self.skill],
                    'returning':bool(self.returning),'reasons':reasons,
                    'active_arm':int(self.arm),'measured_orientation_error_rad':angle,
                    'orientation_support_limit_rad':tolerance,
                    'measured_gripper':grip,'gripper_phase':mode,'gripper_support_limit':limit,
                    'gripper_evidence':'source measured loaded/open clusters; not equality to commanded closure',
                    'issued':len(self.issued),'progress':len(self.issued)-self.plan_issued_start,
                    'plan_rows':len(self.plan),'measured_xyz_endpoint_error_m':self.measured_error,'xyz_support_limit_m':xyz_limit}
        previous=self.boundary_state_admission
        self.boundary_state_admission=diagnostic
        if reasons:
            if previous.get('status')!='blocked' or previous.get('reasons')!=reasons or previous.get('completed_skill')!=diagnostic['completed_skill'] or previous.get('returning')!=diagnostic['returning']:
                self.boundary_guard_blocks+=1
                self.decisions.append({'issued':len(self.issued),'decision':'retain_completed_endpoint',
                                       'reason':'active_measured_state_not_admitted','state_admission':dict(diagnostic)})
            # Preserve the existing concrete XYZ attainment failure consumer.
            # Orientation/grip contradictions alone remain sensor-correctable.
            if xyz_pending:
                super()._boundary_decision(observation)
                return
            # No elapsed counter requests terminal here. Fresh corrected state
            # can admit immediately even after zero further sent commands.
            return
        super()._boundary_decision(observation)

    def _verify(self,features,observation):
        # Initial setup cannot certify completion. Once an actual approach has
        # been sent, newly visible goal evidence can also cancel closure safely.
        original_ball=features.get('ball')
        if self.skill<0 or (self.skill==0 and len(self.issued)-self.plan_issued_start<1):
            features=dict(features);features['ball']=None;features['ball_confidence']=0.
        previous_count=self.missed_lift_count
        super()._verify(features,observation)
        if not self._fresh_sensor:self.missed_lift_count=previous_count

    def get_debug_state(self):
        value=super().get_debug_state()
        value.update({'sensor_updates':self.sensor_updates,'sensor_tick':self.sensor_tick,'appearance':'per-image scalar exposure and broad chromatic ball','exposure_gain':None if self.last_features is None else self.last_features.get('exposure_gain'),'sequence_end_is_success':False,'boundary_state_admission':self.boundary_state_admission,'boundary_guard_blocks':self.boundary_guard_blocks})
        return value

def load_policy(bundle_dir):
    root=Path(bundle_dir);m=json.loads((root/'manifest.json').read_text())
    for name,digest in m['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch: '+name)
    return Policy(root)
