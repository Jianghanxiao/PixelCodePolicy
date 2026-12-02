"""Non-neural, measured-state-conditioned manipulation policy."""
from pathlib import Path
import importlib.util
import json
import numpy as np

_spec=importlib.util.spec_from_file_location('_open_laptop_features',Path(__file__).with_name('features.py'))
_features=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_features)


def normalize_q(q):
    q=np.asarray(q,dtype=float)
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)


def qmul(a,b):
    aw,ax,ay,az=np.moveaxis(np.asarray(a),-1,0);bw,bx,by,bz=np.moveaxis(np.asarray(b),-1,0)
    return np.stack([aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw],axis=-1)


def qinv(q):
    return np.asarray(q)*np.array([1,-1,-1,-1])


def qdistance(a,b):
    return 2*np.arccos(np.clip(np.abs(np.sum(normalize_q(a)*normalize_q(b),axis=-1)),0,1))


def matrix(q):
    w,x,y,z=np.moveaxis(normalize_q(q),-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),
                     2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1).reshape(np.shape(q)[:-1]+(3,3))


def tilt(q):
    r=matrix(q)
    return float(np.degrees(np.arctan2(-r[2,0],r[2,1])))


def interpolate(curve,n):
    curve=np.asarray(curve,float).copy()
    for i in range(1,len(curve)):
        if curve[i,3:7]@curve[i-1,3:7]<0:curve[i,3:7]*=-1
    out=np.stack([np.interp(np.linspace(0,1,n),np.linspace(0,1,len(curve)),curve[:,i]) for i in range(8)],axis=1)
    out[:,3:7]=normalize_q(out[:,3:7]);out[:,7]=np.clip(out[:,7],0,1)
    return out


def local_curve(states,offset,start,end,n=65):
    v=interpolate(states[start:end+1,offset:offset+8],n)
    entry=states[start,offset:offset+8];v[:,:3]=(v[:,:3]-entry[:3])@matrix(entry[3:7])
    v[:,3:7]=qmul(qinv(entry[3:7]),v[:,3:7]);v[v[:,3]<0,3:7]*=-1
    return v


def global_curve(curve,entry):
    v=curve.copy();v[:,:3]=v[:,:3]@matrix(entry[3:7]).T+entry[:3]
    v[:,3:7]=normalize_q(qmul(entry[3:7],v[:,3:7]))
    return v


def pulse_feature(anchor,current,cycle):
    return np.array([anchor[2],tilt(anchor[3:7]),tilt(current[3:7]),float(cycle)],float)


def nearest_weights(x,bank,scale,k=3):
    d=np.sum(((bank-np.asarray(x))/scale)**2,axis=1);ii=np.argsort(d)[:min(k,len(d))]
    w=1/(d[ii]+.01);w/=w.sum()
    return ii,w,float(d[ii[0]])


class FeatureState:
    """Current scene evidence plus explicitly historical initial geometry."""
    def __init__(self,parameters):
        self.p=parameters;self.reset()
    def reset(self):
        self.initial=None;self.current=None;self.reliable=None;self.age=0;self.observation_count=0
        self.confidence=0.;self.valid=False;self.source='none';self.measured=None
    def update(self,rgb,state):
        self.observation_count+=1;self.age+=1;self.measured=np.asarray(state,float).copy()
        raw=_features.observe(rgb);self.current=raw
        d=np.mean((self.p['scene_bank']-raw['scene'])**2,axis=1)
        distance=float(d.min());limit=float(self.p['scene_support_limit'])
        self.confidence=float(np.exp(-distance/max(limit,1e-9)))
        self.valid=bool(np.isfinite(raw['scene']).all() and distance<=limit and np.std(rgb)>1)
        if self.valid:
            if self.initial is None and raw['geometry_available']:self.initial=raw['initial_geometry'].copy()
            self.reliable=raw;self.age=0;self.source='current_head_rgb'
        else:
            self.source='historical_head_rgb' if self.reliable is not None else 'unreliable_current_head_rgb'
        return raw
    def debug(self):
        return {'valid':self.valid,'confidence':self.confidence,'source':self.source,'age_observations':self.age,
                'confidence_meaning':'appearance-manifold support, not contact localization or success probability',
                'initial_geometry_source':'first_head_rgb_historical_reference','initial_geometry_age':self.observation_count-1}


class Policy:
    def __init__(self,bundle_dir):
        self.directory=Path(bundle_dir)
        with np.load(self.directory/'parameters.npz',allow_pickle=False) as data:self.p={k:data[k].copy() for k in data.files}
        self.structure=json.loads((self.directory/'task_structure.json').read_text())
        self.features=FeatureState(self.p);self.reset()
    def reset(self):
        self.features.reset();self.arm=None;self.stage='approach';self.plan=None;self.plan_progress=0
        self.issued_count=0;self.issued_history=[];self.cycle=0;self.anchor=None;self.measured=None
        self.effect='unknown';self.evidence={};self.support_distance=None;self.neighbors=[]
        self.boundary_wait=0;self.last_boundary_state=None;self.last_boundary_count=0;self.measured_progress=0
        self.terminal=False;self.terminal_reason=None;self.entry_states=[];self.last_prediction=None
        self.outcome='running';self.invocation_start_issued=0;self.invocation_budget=0
        self.stopped_state=None;self.stopped_scene=None;self.last_progress_state=None
    def _active(self,state):return np.asarray(state)[self.arm*8:self.arm*8+8]
    def _scene_evidence(self):
        f=self.features
        if not f.valid:return {'status':'unknown','reason':'missing_or_unsupported_visual_evidence'}
        dist=np.mean((self.p['effect_scene']-f.current['scene'])**2,axis=1)
        # Condition comparisons on the historical object geometry, avoiding another object's appearance.
        gd=np.mean(((self.p['effect_geometry']-f.initial)/self.p['geometry_scale'])**2,axis=1)
        total=dist+self.p['effect_geometry_weight']*gd
        ids=np.argsort(total)[:3];w=1/(total[ids]+.0001);w/=w.sum();prob=float(w@self.p['effect_label'][ids])
        support=bool(float(total[ids[0]])<=float(self.p['effect_support_limit']))
        status='open_supported' if support and prob>=.75 else ('closed_or_partial_supported' if support and prob<=.25 else 'unknown')
        return {'status':status,'open_appearance_probability':prob,'nearest_distance':float(total[ids[0]]),'supported':support}
    def _new_plan(self,state):
        entry=self._active(state);self.entry_states.append({'stage':self.stage,'cycle':self.cycle,'measured':entry.tolist(),
                                                          'issued_count':self.issued_count,'feature_age':self.features.age})
        if self.stage=='approach':
            x=(self.features.initial-self.p['geometry_mean'])/self.p['geometry_scale']/np.sqrt(len(self.features.initial))
            curve=(np.r_[1,x]@self.p['approach_coeff']).reshape(65,8)
            if self.arm==1:curve[:,0]*=-1
            endpoint=np.r_[1,x]@self.p['approach_endpoint_coeff']
            phase=np.linspace(0,1,65)
            curve[:,:3]+=entry[:3]*(1-phase[:,None])+endpoint*phase[:,None]
            curve[:,3:7]=normalize_q(curve[:,3:7]);curve[:,7]=1
            # The fitted target remains fixed while the beginning matches actual measured bootstrap.
            curve[:,:3]+=(entry[:3]-curve[0,:3])*(1-phase[:,None])**3
            curve[0]=entry
            length=int(np.rint(np.clip(np.r_[1,x]@self.p['approach_duration_coeff'],*self.p['approach_duration_range'])))
            self.support_distance=float(np.min(np.sum((self.p['geometry_train']-x)**2,axis=1)));self.neighbors=[]
        else:
            if self.stage=='secure_lift':
                self.anchor=entry.copy();f=np.array([entry[2],tilt(entry[3:7])]);bank=self.p['secure_x'];scale=self.p['secure_scale'];prefix='secure'
            else:
                f=pulse_feature(self.anchor,entry,self.cycle);bank=self.p['pulse_x'];scale=self.p['pulse_scale'];prefix='pulse'
            ids,w,d=nearest_weights(f,bank,scale,int(self.p['neighbor_count']))
            curve=np.sum(self.p[prefix+'_curve'][ids]*w[:,None,None],axis=0)
            curve[:,3:7]=normalize_q(curve[:,3:7]);curve[0,:3]=0;curve[0,3:7]=[1,0,0,0];curve[0,7]=entry[7]
            curve=global_curve(curve,entry)
            length=int(np.rint(w@self.p[prefix+'_duration'][ids]));self.support_distance=d
            self.neighbors=self.p[prefix+'_episode'][ids].astype(int).tolist()
        length=max(1,length);active=interpolate(curve,length+1)[1:]
        self.plan=np.tile(state,(length,1)).astype(float);self.plan[:,self.arm*8:self.arm*8+8]=active
        self.plan[:,[7,15]]=np.clip(self.plan[:,[7,15]],0,1)
        self.plan_progress=0;self.boundary_wait=0
        self.invocation_start_issued=self.issued_count
        key='approach' if self.stage=='approach' else ('secure' if self.stage=='secure_lift' else 'pulse')
        self.invocation_budget=int(max(length,float(self.p[key+'_max_duration']))+float(self.p['stall_extra_commands']))
        self.last_progress_state=entry.copy();self.last_boundary_state=None
        self.terminal=False;self.terminal_reason=None;self.outcome='running'
    def _stop(self,reason,state):
        self.terminal=True;self.terminal_reason=reason;self.outcome=reason;self.effect=reason
        self.stopped_state=np.asarray(state,float).copy()
        self.stopped_scene=None if self.features.current is None else self.features.current['scene'].copy()
    def _plan_distance(self,state):
        a=self._active(state);o=self.arm*8
        distance=np.linalg.norm(self.plan[:,o:o+3]-a[:3],axis=1)
        angle=qdistance(self.plan[:,o+3:o+7],a[3:7]);cost=distance+.04*angle
        j=int(np.argmin(cost));return j,float(distance[j]),float(angle[j])
    def _reconsider_stopped(self,state):
        visual=self._scene_evidence();self.evidence['visual']=visual
        status=visual['status']
        if self.stage=='opening_pulse':
            prob,supported,dist=self._continuation(state)
            self.evidence.update(continue_probability=prob,continuation_supported=bool(supported),continuation_distance=float(dist))
            if supported and prob<float(self.p['continuation_threshold']) and status=='open_supported':
                self._stop('verified_open_appearance',state);return
            if status=='closed_or_partial_supported' and self.outcome in ('verified_open_appearance','unverified_motion_complete'):
                self.outcome='contradictory_closed_or_partial_effect';self.terminal_reason=self.outcome;self.effect=self.outcome
        if self.stopped_state is None:return
        o=self.arm*8;a=self._active(state);old=self._active(self.stopped_state)
        changed=(np.linalg.norm(a[:3]-old[:3])>float(self.p['minimum_progress_m']) or float(qdistance(a[3:7],old[3:7]))>np.radians(1) or abs(a[7]-old[7])>.05)
        if not changed:return
        if self.stage=='opening_pulse' and supported and prob>=float(self.p['continuation_threshold']) and a[7]<.15 and self.features.valid:
            self.effect='supported_reentry_after_new_evidence';self._new_plan(state);return
        # New measured progress can resume a supported suffix or advance a reached boundary.
        j,pos,angle=self._plan_distance(state)
        if pos<=float(self.p['attainment_position_m']) and angle<=float(self.p['attainment_angle_rad']):
            if j>=len(self.plan)-2:
                self.terminal=False;self.outcome='running';self.invocation_start_issued=self.issued_count
                self._at_boundary(state)
            else:
                self.terminal=False;self.outcome='resuming_supported_unfinished_motion';self.effect=self.outcome
                self.plan_progress=j;self.invocation_start_issued=self.issued_count
                self.invocation_budget=len(self.plan)-j+int(self.p['stall_extra_commands'])
    def _continuation(self,state):
        f=pulse_feature(self.anchor,self._active(state),self.cycle)[:3]
        ids,w,d=nearest_weights(f,self.p['boundary_x'],self.p['boundary_scale'],int(self.p['neighbor_count']))
        probability=float(w@self.p['boundary_continue'][ids]);supported=d<=float(self.p['boundary_support_limit'])
        relative=(self._active(state)[:3]-self.anchor[:3])@matrix(self.anchor[3:7])
        supported=bool(supported and np.linalg.norm(relative-w@self.p['boundary_position'][ids])<=float(self.p['boundary_position_support_m']))
        return probability,supported,d
    def _at_boundary(self,state):
        active=self._active(state);target=self._active(self.plan[-1]);pos=float(np.linalg.norm(active[:3]-target[:3]));ang=float(qdistance(active[3:7],target[3:7]))
        self.evidence={'measured_endpoint_position_error_m':pos,'measured_endpoint_angle_rad':ang,'visual':self._scene_evidence()}
        # Command acceptance does not imply attainment. Continue a lagged suffix only when progress is measured.
        attained=pos<=float(self.p['attainment_position_m']) and ang<=float(self.p['attainment_angle_rad'])
        spent=self.issued_count-self.invocation_start_issued
        if not attained:
            self.boundary_wait+=1
            if spent>=self.invocation_budget:
                self._stop('unsuccessful_tracking_budget_exhausted',state);return False
            if self.boundary_wait<=int(self.p['settle_decisions']):return False
            j,pdist,qdist=self._plan_distance(state);remaining=len(self.plan)-j
            moved=self.last_boundary_state is not None and (np.linalg.norm(active[:3]-self.last_boundary_state[:3])>float(self.p['minimum_progress_m']) or float(qdistance(active[3:7],self.last_boundary_state[3:7]))>np.radians(1))
            self.last_boundary_state=active.copy()
            if moved and remaining>1 and pdist<=float(self.p['attainment_position_m']) and qdist<=float(self.p['attainment_angle_rad']):
                self.plan_progress=j;self.boundary_wait=0;self.effect='continuing_unfinished_motion';return False
            self.effect='unsupported_lack_of_measured_progress';return False
        if self.stage=='approach':
            self.effect='contact_pose_attained_grasp_not_yet_verified';self.stage='secure_lift';self._new_plan(state);return True
        if self.stage=='secure_lift':
            self.effect='gripper_closed_visual_effect_unknown' if active[7]<.1 else 'gripper_not_yet_closed'
            if active[7]>.15:
                self.boundary_wait+=1
                if spent>=self.invocation_budget:
                    self._stop('unsuccessful_gripper_budget_exhausted',state);return False
                self.effect='gripper_closure_unsupported';return False
            self.stage='opening_pulse';self.cycle=1;self._new_plan(state);return True
        self.cycle+=1
        probability,supported,d=self._continuation(state)
        self.evidence.update(continue_probability=probability,continuation_supported=bool(supported),continuation_distance=float(d))
        visual=self.evidence['visual']['status']
        # Neither occlusion nor an unknown visual effect vetoes supported nominal continuation.
        if probability>=float(self.p['continuation_threshold']):
            if supported:
                self.effect='opening_progress_supported';self._new_plan(state);return True
            self._stop('unverified_configuration_outside_demonstrated_support',state);return False
        if not supported:self._stop('unverified_configuration_outside_demonstrated_support',state)
        elif visual=='closed_or_partial_supported':self._stop('contradictory_closed_or_partial_effect',state)
        elif visual=='open_supported':self._stop('verified_open_appearance',state)
        else:self._stop('unverified_motion_complete',state)
        return False
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        if observation.rgb is None or observation.robot_state is None:raise ValueError('Current head RGB and measured RAW16 required')
        state=np.asarray(observation.robot_state,dtype=float).copy()
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Finite measured RAW16 required')
        if min(np.linalg.norm(state[3:7]),np.linalg.norm(state[11:15]))<1e-12:raise ValueError('Nonzero measured quaternions required')
        state[3:7]=normalize_q(state[3:7]);state[11:15]=normalize_q(state[11:15]);state[[7,15]]=np.clip(state[[7,15]],0,1)
        self.measured=state;self.features.update(observation.rgb,state)
        if self.arm is None:
            if self.features.initial is None:
                self.effect='awaiting_reliable_initial_geometry'
                if self.issued_count>=int(self.p['approach_max_duration']+self.p['stall_extra_commands']):
                    self.terminal=True;self.outcome='unverified_initial_geometry_unavailable';self.terminal_reason=self.outcome;self.effect=self.outcome
                return np.tile(state,(horizon,1)).astype(np.float32)
            g=self.features.initial;angle=.5*np.arctan2(g[12],g[11]);self.arm=int(angle<float(self.p['arm_angle_threshold']))
            self._new_plan(state)
        if self.terminal:self._reconsider_stopped(state)
        if self.plan_progress>=len(self.plan) and not self.terminal:self._at_boundary(state)
        if self.terminal:
            result=np.tile(state,(horizon,1))
        else:
            idx=np.minimum(np.arange(self.plan_progress,self.plan_progress+horizon),len(self.plan)-1)
            result=self.plan[idx].copy()
            # The passive arm is commanded to its current measured pose, never a guessed target.
            other=8*(1-self.arm);result[:,other:other+8]=state[other:other+8]
        if self.plan is not None:
            active=self._active(state);cost=np.linalg.norm(self.plan[:,self.arm*8:self.arm*8+3]-active[:3],axis=1)
            cost+=.04*qdistance(self.plan[:,self.arm*8+3:self.arm*8+7],active[3:7]);self.measured_progress=int(np.argmin(cost))
        result[:,3:7]=normalize_q(result[:,3:7]);result[:,11:15]=normalize_q(result[:,11:15]);result[:,[7,15]]=np.clip(result[:,[7,15]],0,1)
        self.last_prediction=result.copy();return np.asarray(result,dtype=np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Expected finite issued RAW16')
        self.issued_count+=1;self.issued_history.append(a.tolist());self.issued_history=self.issued_history[-64:]
        if self.plan is not None and not self.terminal:self.plan_progress=min(len(self.plan),self.plan_progress+1)
    def get_debug_state(self):
        return {'stage':self.stage,'active_arm':self.arm,'pulse_cycle':self.cycle,'issued_count':self.issued_count,
                'planned_length':0 if self.plan is None else len(self.plan),'issued_plan_progress':self.plan_progress,
                'measured_plan_progress':self.measured_progress,'feature_state':self.features.debug(),
                'effect':self.effect,'evidence':self.evidence,'support_distance':self.support_distance,
                'outcome':self.outcome,'invocation_issued':self.issued_count-self.invocation_start_issued,'invocation_budget':self.invocation_budget,
                'retrieved_fit_episode_ids':self.neighbors,'terminal':self.terminal,'terminal_reason':self.terminal_reason}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
