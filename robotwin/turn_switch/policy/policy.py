"""Interpretable causal skill policy; head RGB and current measured RAW16 only."""
from pathlib import Path
import sys
import json
import hashlib
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from features import FeatureState
from geometry import normalize_raw,decode,angle
from fit import predict_model,generate_plan


class Policy:
    def __init__(self,model,config):
        self.model=model;self.config=config
        self.memory=FeatureState(config)
        self.reset()

    def reset(self):
        self.memory.reset();self.skill=None;self.arm=None;self.reverse=None
        self.plan=None;self.cursor=0;self.issued_count=0;self.skill_issued=0
        self.history=[];self.entries=[];self.continuations=0;self.terminal=False
        self.status='uninitialized';self.effect='unknown';self.attainment={}
        self.support={};self.last_state=None;self.last_entry=None;self.last_rgb=None
        self.stall_decisions=0;self.previous_distance=None
        self.paused=False;self.pause_reason=None;self.prediction_mode='measured_hold'
        self.motion_issued=0;self.last_progress_motion_issued=0;self.measured_progress_index=-1
        self.best_endpoint_distance=None;self.best_endpoint_orientation=None;self.best_gripper_error=None

    def _enter(self,skill,entry,state):
        encoded,duration,arm,support=predict_model(self.model,self.config,skill,entry,self.arm,self.reverse)
        if self.arm is None:
            self.arm=arm
            q=(entry[self.model['columns']]-self.model['mean'][0])/self.model['scale'][0]*self.model['weights']
            if not self.config.get('mode_location',False):q[self.model['columns']<2]=0
            if self.config.get('mode_classifier')=='nearest':
                self.reverse=bool(self.model['reverse'][np.argmin(np.mean((self.model['z'][0]-q)**2,axis=1))])
            else:
                self.reverse=bool(np.r_[1.,q]@self.model['mode_coef']>self.config.get('mode_threshold',0.)) if self.config.get('separate_modes',False) else None
        self.skill=skill;self.plan=generate_plan(self.model,self.config,encoded,state,duration,arm)
        self.cursor=0;self.skill_issued=0;self.previous_distance=None;self.stall_decisions=0
        self.paused=False;self.pause_reason=None;self.motion_issued=0;self.last_progress_motion_issued=0
        self.measured_progress_index=-1;self.best_endpoint_distance=None
        self.best_endpoint_orientation=None;self.best_gripper_error=None
        self.last_entry=entry.copy();self.status='executing'
        self.support=support
        self._observe_progress(state,initialize=True)
        self.entries.append({'skill':skill,'issued_before_entry':self.issued_count,
                             'feature_sha256':hashlib.sha256(entry.tobytes()).hexdigest(),
                             'feature_state':self.memory.debug(),'duration':duration})

    def _effect(self,state):
        k=self.arm*8;target=self.plan[-1]
        pos=float(np.linalg.norm(state[k:k+3]-target[k:k+3]))
        ori=float(angle(state[k+3:k+7],target[k+3:k+7]))
        self.attainment={'position_error_m':pos,'orientation_error_rad':ori,
                         'measured_gripper':float(state[k+7])}
        if self.skill==0:
            return 'consistent' if state[k+7]<=.12 and self.memory.valid else ('unknown' if not self.memory.valid else 'contradicted')
        if pos>self.config.get('attainment_position_m',.025) or ori>self.config.get('attainment_orientation_rad',.25):
            return 'unattained'
        if self.skill==1:
            return 'consistent' if self.memory.valid else 'unknown'
        if not self.memory.live_valid:return 'unknown'
        indices=np.where((self.model['arms']==self.arm)&self.model['final_live_valid'])[0]
        if not len(indices):return 'unknown'
        colors=self.model['x'][0,:,8:11]
        pairwise=np.linalg.norm(colors[:,None,:]-colors[None,:,:],axis=-1)
        np.fill_diagonal(pairwise,np.inf)
        color_radius=float(np.quantile(pairwise.min(axis=1),.95)*2+1e-6)
        indices=indices[np.linalg.norm(colors[indices]-self.memory.vector[8:11],axis=1)<=color_radius]
        if not len(indices):return 'unknown'
        expected_change=float(np.median(np.sqrt(np.mean(self.model['final_live'][indices]**2,axis=1))))
        observed_change=float(np.sqrt(np.mean(self.memory.live**2)))
        self.attainment['observed_task_region_change']=observed_change
        self.attainment['demonstrated_task_region_change']=expected_change
        if expected_change<.01:return 'unknown'
        if observed_change<expected_change*.25:return 'unchanged_visible_region'
        distances=np.sqrt(np.mean((self.model['final_live'][indices]-self.memory.live)**2,axis=1))
        error=float(distances.min());self.attainment['appearance_effect_distance']=error
        # This checks task-region appearance, which can remain ambiguous under the tool.
        return 'consistent_appearance_change' if error<=min(self.config.get('effect_distance',.18),expected_change*.75) else 'contradicted_appearance'

    def _nearest_supported(self,state):
        k=self.arm*8
        d=np.linalg.norm(self.plan[:,k:k+3]-state[k:k+3],axis=1)
        a=angle(self.plan[:,k+3:k+7],state[k+3:k+7])
        grip=abs(self.plan[:,k+7]-state[k+7])
        scores=d+.05*a+.02*grip
        nearest=int(np.argmin(scores))
        support=d[nearest]<=self.config.get('continuation_support_m',.045) and a[nearest]<=.5
        return nearest,bool(support and self.memory.valid),float(d[-1]),float(a[-1]),float(grip[-1])

    def _observe_progress(self,state,initialize=False):
        nearest,supported,distance,orientation,gripper=self._nearest_supported(state)
        pe=self.config.get('progress_position_noise_m',1e-5)
        ae=self.config.get('progress_orientation_noise_rad',1e-4)
        ge=self.config.get('progress_gripper_noise',1e-4)
        improved=(not initialize and supported and
                  (nearest>self.measured_progress_index or
                   distance<self.best_endpoint_distance-pe or
                   orientation<self.best_endpoint_orientation-ae or
                   gripper<self.best_gripper_error-ge))
        if initialize:
            self.measured_progress_index=nearest
            self.best_endpoint_distance=distance;self.best_endpoint_orientation=orientation
            self.best_gripper_error=gripper
        elif improved:
            self.measured_progress_index=max(self.measured_progress_index,nearest)
            self.best_endpoint_distance=min(self.best_endpoint_distance,distance)
            self.best_endpoint_orientation=min(self.best_endpoint_orientation,orientation)
            self.best_gripper_error=min(self.best_gripper_error,gripper)
            self.last_progress_motion_issued=self.motion_issued
        return nearest,supported,improved

    def _no_progress_budget(self):
        return int(np.ceil(np.max(self.model['durations'][self.skill])/16)*16)

    def _pause(self,reason):
        self.paused=True;self.pause_reason=reason;self.status='awaiting_supported_progress'

    def _continue_supported_suffix(self,state):
        nearest,supported,_,_,_=self._nearest_supported(state)
        within_budget=self.motion_issued-self.last_progress_motion_issued<self._no_progress_budget()
        if supported and within_budget:
            # Continuing an unfinished fitted suffix never resets the skill or its entry geometry.
            self.cursor=min(nearest+1,len(self.plan)-1);self.continuations+=1
            self.status='continuing_unattained_suffix';return True
        self._pause('unsupported_measured_state' if not supported else 'no_measured_progress')
        return False

    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        if observation.rgb is None:raise ValueError('Current head RGB is required')
        raw=observation.robot_state
        if raw is None:raise ValueError('Current measured RAW16 is required')
        raw=np.asarray(raw)
        if raw.shape!=(16,) or not np.isfinite(raw).all():raise ValueError('Finite measured RAW16 required')
        if min(np.linalg.norm(raw[3:7]),np.linalg.norm(raw[11:15]))<=1e-12:raise ValueError('Nonzero measured quaternions required')
        state=normalize_raw(raw);self.last_state=state.copy();self.last_rgb=observation.rgb
        entry=self.memory.update(observation.rgb,state,self.issued_count)
        if self.skill is None:
            if not self.memory.valid:
                self.status='target_unknown';self.prediction_mode='measured_hold'
                return np.repeat(state[None],horizon,axis=0).astype(np.float32)
            self._enter(0,entry,state)
        nearest,supported,progressed=self._observe_progress(state)
        if self.paused:
            self.effect=self._effect(state)
            attained=self.effect not in ('unattained','contradicted') and supported
            if attained and self.cursor>=len(self.plan):
                self.paused=False;self.pause_reason=None
            elif supported and (progressed or self.pause_reason=='unsupported_measured_state'):
                self.paused=False;self.pause_reason=None
                self.cursor=min(nearest+1,len(self.plan)-1)
                self.status='continuing_after_measured_progress';self.continuations+=1
        if not self.terminal and not self.paused and self.cursor>=len(self.plan):
            self.effect=self._effect(state)
            if self.effect in ('unattained','contradicted'):
                self._continue_supported_suffix(state)
            elif self.skill<2:
                # Missing evidence stays unknown; known stable geometry permits nominal progression.
                self._enter(self.skill+1,entry,state)
            else:
                self.terminal=True;self.status='nominal_motion_finished'
        if (not self.terminal and not self.paused and
                self.motion_issued-self.last_progress_motion_issued>=self._no_progress_budget()):
            self._pause('no_measured_progress')
        if self.paused:
            # Unsuccessful applicability/budget outcomes hold the CURRENT measurement.
            # Every later observation can establish supported progress; no invocation cap is imposed.
            self.prediction_mode='measured_hold'
            return np.repeat(state[None],horizon,axis=0).astype(np.float32)
        if self.terminal:
            # A terminal hold reports effect uncertainty explicitly; it is not a success claim.
            self.prediction_mode='nominal_hold'
            return np.repeat(self.plan[-1][None],horizon,axis=0).astype(np.float32)
        indices=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1)
        self.prediction_mode='motion'
        return self.plan[indices].copy()

    def on_action_issued(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Finite issued RAW16 required')
        self.history.append(action.copy());self.issued_count+=1
        if len(self.history)>128:self.history.pop(0)
        if self.plan is not None:
            self.skill_issued+=1
            if self.prediction_mode=='motion' and not self.paused and not self.terminal:
                self.cursor=min(self.cursor+1,len(self.plan));self.motion_issued+=1

    def get_debug_state(self):
        return {'skill':self.skill,'arm':self.arm,'reverse_motion_mode':self.reverse,
                'status':self.status,'cursor':self.cursor,'plan_length':None if self.plan is None else len(self.plan),
                'issued_count':self.issued_count,'skill_issued_count':self.skill_issued,
                'effect':self.effect,'measured_attainment':self.attainment,
                'feature_state':self.memory.debug(),'support':self.support,
                'continuations':self.continuations,'terminal':self.terminal,
                'paused':self.paused,'pause_reason':self.pause_reason,'prediction_mode':self.prediction_mode,
                'motion_issued_count':self.motion_issued,
                'motion_commands_without_measured_progress':self.motion_issued-self.last_progress_motion_issued,
                'no_progress_motion_budget':None if self.skill is None else self._no_progress_budget(),
                'physical_success_certified':False,'entry_count':len(self.entries)}


def load_policy(bundle_dir):
    directory=Path(bundle_dir)
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,expected in manifest['artifacts'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Artifact hash mismatch: '+name)
    config=json.loads((directory/'config.json').read_text())
    with np.load(directory/'parameters.npz',allow_pickle=False) as a:
        model={k:a[k].copy() for k in a.files}
    return Policy(model,config)
