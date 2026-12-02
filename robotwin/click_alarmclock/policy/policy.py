"""Causal phase-aware remaining skills. No measurement is synthesized from commands."""
from pathlib import Path
import importlib.util,json,copy
import numpy as np

def local_features():
    s=importlib.util.spec_from_file_location('own_features_'+str(abs(hash(__file__))),Path(__file__).with_name('features.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
F=local_features();SKILLS=('approach_surface','close_above_surface','press_down','retract')

def qmul(a,b):
 a=np.asarray(a);b=np.asarray(b);w=a[...,0]*b[...,0]-np.sum(a[...,1:]*b[...,1:],axis=-1);v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:]);return np.concatenate([w[...,None],v],axis=-1)
def qinv(q):
 q=np.asarray(q).copy();q[...,1:]*=-1;return q
def qlog(q):
 q=np.asarray(q,dtype=float).copy();q/=np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12);q=np.where(q[...,:1]<0,-q,q);n=np.linalg.norm(q[...,1:],axis=-1,keepdims=True);return q[...,1:]*(2*np.arctan2(n,np.maximum(q[...,:1],0))/np.maximum(n,1e-12))
def qexp(v):
 v=np.asarray(v);n=np.linalg.norm(v,axis=-1,keepdims=True);return np.concatenate([np.cos(n/2),v*np.sin(n/2)/np.maximum(n,1e-12)],axis=-1)
def normalize(x):
 x=np.asarray(x,dtype=float).copy()
 for k in (3,11):x[...,k:k+4]/=np.maximum(np.linalg.norm(x[...,k:k+4],axis=-1,keepdims=True),1e-12)
 x[...,[7,15]]=np.clip(x[...,[7,15]],0,1);return x.astype(np.float32)
def resample(x,n):
 x=np.asarray(x);return np.stack([np.interp(np.linspace(0,1,n),np.linspace(0,1,len(x)),x[:,j]) for j in range(x.shape[1])],axis=1)
def geometry_design(numeric,kind):
 x=np.asarray(numeric)[[0,1] if kind==0 else [0,1,9,10]];u=x[0]/160-1;v=x[1]/120-1;return np.r_[x,u*v,u*u,v*v]
def target(f,p):
 k=f['kind'];x=geometry_design(f['numeric'],k);xy=np.r_[1,(x-p[f'geo_mu_{k}'])/p[f'geo_sd_{k}']]@p[f'geo_coef_{k}'];return np.r_[xy,p['hover_z'][k]]
def duration_context(state,arm,f,p):return np.r_[target(f,p)-state[arm*8:arm*8+3],f['kind']]
def remaining_context(state,arm,stage,f,phase,p):
 b=arm*8;delta=target(f,p)-state[b:b+3];goal=p[f'qgoal_{arm}_{stage}'][f['kind']];rotation=qlog(qmul(qinv(state[b+3:b+7]),goal));u=float(phase)
 return np.r_[delta,rotation,state[b+7],f['kind'],u,u*u,u**3,u**4,delta*u]
def remaining_plan(p,arm,stage,state,f,phase,n):
 key=f'{arm}_{stage}';ctx=remaining_context(state,arm,stage,f,phase,p);x=np.r_[1,(ctx-p['ctx_mu_'+key])/p['ctx_sd_'+key]];motion=(x@p['motion_'+key]).reshape(49,7);motion[0]=0;v=resample(motion,max(1,int(n))+1);b=arm*8;out=np.repeat(np.asarray(state)[None],len(v),axis=0);out[:,b:b+3]+=v[:,:3];out[:,b+3:b+7]=qmul(np.asarray(state)[b+3:b+7],qexp(v[:,3:6]));out[:,b+7]+=v[:,6];out[0]=state;return normalize(out),ctx

def native_duration(p,arm,stage,state,f):
 key=f'{arm}_{stage}';x=duration_context(state,arm,f,p);z=np.r_[1,(x-p['dur_mu_'+key])/p['dur_sd_'+key]];lo,hi=p['duration_bounds_'+key];return int(np.clip(round(float(z@p['duration_'+key])),lo,hi))

class Policy:
 def __init__(self,bundle_dir):
  self.root=Path(bundle_dir);self.p=dict(np.load(self.root/'parameters.npz',allow_pickle=False));self.config=json.loads((self.root/'structure.json').read_text());self.reset()
 def reset(self):
  self.memory=F.FeatureMemory(self.config['feature_limits']);self.cursor=0;self.issued=[];self.measurements=[];self.phase=0;self.elapsed=0;self.total=0;self.local=0;self.plan=None;self.reference=None;self.approach_reference=None;self.approach_total=0;self.preview={};self.pending=[];self.phase_seen=-1;self.arm=None;self.target=None;self.transitions=[];self.replans=[];self.entries=[];self.effects={};self.interaction_reference=None;self.press_origin_z=None;self.press_issued_min=None;self.press_measured_min=None;self.last_assimilated_cursor=None;self.last_progress_cursor=0;self.best_distance=np.inf;self.done=False;self.applied_revision=0
 def _make(self,stage,state,f,phase,n,source):
  plan,ctx=remaining_plan(self.p,self.arm,stage,state,f,phase,n)
  self.entries.append({'issued_cursor':self.cursor,'skill':SKILLS[stage],'phase':float(phase),'state_source':source,'feature_observed_at':f['observed_at'],'feature_revision':f.get('revision',0),'measured_or_planned_state':np.asarray(state).tolist(),'context':ctx.tolist()});return plan
 def _activate(self,stage,state,f,phase=0,total=None,elapsed=0,source='current_measured'):
  self.phase=stage;self.total=native_duration(self.p,self.arm,stage,state,f) if total is None else int(total);self.elapsed=int(elapsed);self.local=0;self.plan=self._make(stage,state,f,phase,max(1,self.total-self.elapsed),source);self.reference=self.plan.copy();self.preview={};self.phase_seen=stage if source=='current_measured' else -1
  if stage==0 and self.approach_reference is None:self.approach_reference=self.plan.copy();self.approach_total=self.total
  if stage==2 and self.interaction_reference is None:self.interaction_reference=copy.deepcopy(f);self.press_origin_z=float(state[self.arm*8+2]);self.press_issued_min=self.press_origin_z;self.press_measured_min=self.press_origin_z
 def _nearest_approach(self,state):
  b=self.arm*8;ref=self.approach_reference;dist=np.linalg.norm(ref[:,b:b+3]-state[b:b+3],axis=1);ang=np.linalg.norm(qlog(qmul(qinv(ref[:,b+3:b+7]),state[b+3:b+7])),axis=1);idx=int(np.argmin(dist+self.config['orientation_metric_m_per_rad']*ang));return idx,float(dist[idx])
 def _continue_approach(self,state,f,reason):
  idx,d=self._nearest_approach(state)
  if d>self.config['clear_approach_miss_m'] or idx>=self.approach_total-1:
   # Cross-track/model uncertainty is not evidence of an unfinished earlier
   # phase. Keep it unknown and preserve supported nominal execution.
   self.effects[0]={'skill':SKILLS[0],'observation_issued_cursor':self.cursor,'continuation':'unknown_outside_suffix_support','task_activation':'unknown'}
   return False
  if self.cursor-self.last_progress_cursor>self.config['nonprogress_budget_native']:
   raise RuntimeError('Measured nonprogress exceeds the demonstrated approach duration plus one observation interval; no supported recovery')
  self._activate(0,state,f,idx/self.approach_total,self.approach_total,idx);self.replans.append({'issued':self.cursor,'reason':reason,'kind':'continue_unfinished_approach','retained_measured_phase':idx/self.approach_total})
 def _observe_effect(self,state,f):
  b=self.arm*8;end=self.plan[-1];err=float(np.linalg.norm(state[b:b+3]-end[b:b+3]));effect={'skill':SKILLS[self.phase],'observation_issued_cursor':self.cursor,'measured_attainment':bool(err<=self.config['attainment_position_m']),'position_error_m':err,'measured_gripper':float(state[b+7]),'measured_closed':bool(state[b+7]<=self.config['closed_reading_max']),'task_activation':'unknown'}
  if self.interaction_reference is not None:
   ref=self.interaction_reference;fresh=f['observed_at']==self.cursor;disp=float(np.linalg.norm(np.asarray(f['center'])-ref['center']));same=f['kind']==ref['kind'];contradiction=bool(f.get('revision',0)!=ref.get('revision',0) and disp>self.config['stationarity_px'])
   relation='unknown'
   if fresh and same:relation='motion_detected_geometrically' if contradiction or disp>self.config['stationarity_px'] else 'consistent_with_preinteraction_geometry'
   effect.update(object_motion=relation,preinteraction_displacement_px=disp,geometry_reference_observed_at=ref['observed_at'],current_geometry_observed_at=f['observed_at'])
   if self.phase>=2:
    self.press_measured_min=min(self.press_measured_min,float(state[b+2]));issued_drop=self.press_origin_z-self.press_issued_min;measured_drop=self.press_origin_z-self.press_measured_min;depth=float(self.p['press_depth'][f['kind']]);measured_down=measured_drop>=max(0,depth-self.config['press_depth_observation_tolerance_m']);issued_down=issued_drop>=max(0,depth-self.config['attainment_position_m']);effect.update(issued_downstroke_m=float(issued_drop),measured_downstroke_m=float(measured_drop),press_motion_consistency='consistent' if issued_down and measured_down and effect['measured_closed'] else 'unknown',press_geometry_consistency='consistent' if issued_down and measured_down and effect['measured_closed'] and relation=='consistent_with_preinteraction_geometry' else 'unknown')
  self.effects[self.phase]=effect;return effect
 def _preview(self,stage,state,f):
  if stage not in self.preview:
   total=native_duration(self.p,self.arm,stage,state,f);plan=self._make(stage,state,f,0,total,'causal_planned_prefix');self.preview[stage]=(plan,total,copy.deepcopy(f))
  return self.preview[stage]
 def predict(self,observation,horizon=16):
  if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
  if observation.robot_state is None:raise ValueError('Current measured RAW16 required')
  state=normalize(np.asarray(observation.robot_state)[None])[0];f=self.memory.update(observation.rgb,self.cursor)
  if f is None:raise ValueError('No supported object feature')
  new_observation=self.last_assimilated_cursor!=self.cursor
  if new_observation:self.measurements.append({'issued':self.cursor,'state':state.tolist(),'skill':self.phase});self.last_assimilated_cursor=self.cursor
  if self.plan is None:
   self.target=target(f,self.p);self.arm=int(self.target[0]>=float(self.p['arm_boundary']));self._activate(0,state,f);self.applied_revision=f.get('revision',0)
  b=self.arm*8;hover_distance=float(np.linalg.norm(state[b:b+3]-self.approach_reference[-1,b:b+3]))
  if new_observation and hover_distance<self.best_distance-self.config['attainment_position_m']:self.best_distance=hover_distance;self.last_progress_cursor=self.cursor
  # These checks run BEFORE a crossing chunk can forecast another invocation.
  # They concern clear measured lag/unmet preconditions, not missing success.
  expected=self.plan[min(self.local,len(self.plan)-1)]
  if not self.done and new_observation:
   if self.phase==0 and np.linalg.norm(state[b:b+3]-expected[b:b+3])>self.config['clear_approach_miss_m']:
    self._continue_approach(state,f,'clear_measured_approach_lag_at_native_decision')
   elif self.phase>0 and self.phase<3 and state[b+7]>=self.config['open_reading_min'] and hover_distance>self.config['clear_approach_miss_m']:
    self._continue_approach(state,f,'known_open_gripper_with_unfinished_approach')
   elif (self.phase==1 and state[b+7]>=self.config['open_reading_min'] and expected[b+7]<.5) or (self.phase==2 and state[b+7]>=self.config['open_reading_min']):
    if hover_distance>self.config['clear_approach_miss_m']:raise RuntimeError('Open gripper outside demonstrated closure-entry support')
    total=native_duration(self.p,self.arm,1,state,f);self._activate(1,state,f,0,total,0);self.replans.append({'issued':self.cursor,'reason':'known_open_measured_gripper','kind':'continue_unfinished_closure'})
   if self.phase_seen!=self.phase:
    # Same training/deployment remaining context: CURRENT measured RAW16,
    # retained phase, current causal feature state. No XYZ-only taper.
    phase=self.elapsed/max(self.total,1);self.plan=self._make(self.phase,state,f,phase,max(1,self.total-self.elapsed),'current_measured');self.local=0;self.phase_seen=self.phase;self.preview={}
  if f.get('revision',0)!=self.applied_revision and self.phase==0 and not self.done:
   updated=target(f,self.p)
   if np.all(updated[:2]>=self.p['target_min']-.002) and np.all(updated[:2]<=self.p['target_max']+.002):
    self.target=updated;phase=self.elapsed/max(self.total,1);self.plan=self._make(0,state,f,phase,max(1,self.total-self.elapsed),'current_measured');self.local=0;self.preview={};self.replans.append({'issued':self.cursor,'kind':'remaining_approach_replan','reason':'confirmed_new_supported_geometry','retained_phase':float(phase)})
   self.applied_revision=f.get('revision',0)
  self._observe_effect(state,f)
  rows=[];self.pending=[];stage=self.phase;local=self.local;plan=self.plan;elapsed=self.elapsed;total=self.total
  for _ in range(horizon):
   if local>=len(plan)-1:
    if stage<3:
     stage+=1;plan,total,pf=self._preview(stage,plan[-1],f);local=0;elapsed=0
    else:rows.append(plan[-1]);self.pending.append((stage,len(plan)-1,total,total));continue
   local+=1;elapsed+=1;rows.append(plan[local]);self.pending.append((stage,local,elapsed,total))
  return normalize(np.asarray(rows))
 def on_action_issued(self,action):
  if not self.pending:raise RuntimeError('No pending accepted target')
  stage,local,elapsed,total=self.pending.pop(0)
  if stage!=self.phase:
   old=self.phase;ev=copy.deepcopy(self.effects.get(old,{'skill':SKILLS[old],'task_activation':'unknown'}));self.transitions.append({'issued':self.cursor,'from':SKILLS[old],'to':SKILLS[stage],'evidence':ev,'invocation_status':'provisional_until_next_measured_observation','evidence_applies_to':SKILLS[old]});plan,total,pf=self.preview.pop(stage);self.phase=stage;self.plan=plan;self.total=total;self.phase_seen=-1
   if stage==2 and self.interaction_reference is None:self.interaction_reference=copy.deepcopy(pf);self.press_origin_z=float(plan[0,self.arm*8+2]);self.press_issued_min=self.press_origin_z;self.press_measured_min=self.press_origin_z
  self.local=local;self.elapsed=elapsed;self.total=total;accepted=normalize(np.asarray(action)[None])[0];self.issued.append(accepted.copy());self.cursor+=1
  if self.phase==2:self.press_issued_min=min(self.press_issued_min,float(accepted[self.arm*8+2]))
  self.done=self.phase==3 and self.local>=len(self.plan)-1
 def get_debug_state(self):
  return {'skill':SKILLS[self.phase],'issued_command_count':self.cursor,'phase_native':self.elapsed,'phase_duration':self.total,'feature_state':self.memory.diagnostic(),'arm':self.arm,'target':None if self.target is None else self.target.tolist(),'verification':self.effects.get(self.phase,{'skill':SKILLS[self.phase],'task_activation':'unknown'}),'replans':self.replans[-4:],'transitions':self.transitions[-4:],'causal_entry':self.entries[-1] if self.entries else None,'nominal_motion_complete':self.done,'task_success_certified':False}
def load_policy(bundle_dir):return Policy(bundle_dir)
