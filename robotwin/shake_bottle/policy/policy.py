"""Executable, non-neural skill policy learned only from this candidate's data."""
from pathlib import Path
import importlib.util,json
import numpy as np

def _module(bundle,name):
 spec=importlib.util.spec_from_file_location('_shake_bottle_'+name+'_'+str(abs(hash(str(bundle)))),bundle/(name+'.py'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Policy:
 def __init__(self,bundle):
  self.bundle=Path(bundle);self.f=_module(self.bundle,'features');self.m=_module(self.bundle,'model');self.config=json.loads((self.bundle/'configuration.json').read_text());self.background=np.load(self.bundle/'background.npy',allow_pickle=False)
  p=np.load(self.bundle/'parameters.npz',allow_pickle=False);self.models=[{k[3:]:p[k] for k in p.files if k.startswith(f's{s}_')} for s in range(4)];self.default=p['default_feature'];self.reset()
 def reset(self):
  self.memory=self.f.FeatureMemory(self.config['feature_calibration'],self.background);self.side=None;self.stage=0;self.plan=None;self.cursor=0;self.extra=0;self.issued_count=0;self.last_issued=None;self.inactive=None;self.initial=None;self.entry=None;self.secured_z=None;self.decisions=0;self.transitions=[];self.issued_history=[];self.measured_history=[];self.plan_debug={};self.verification={};self.terminal=False;self.stop_reason=None;self.initial_mask=None;self.attained_index=None;self.invocations=[0,0,0,0]
 def _state(self,observation):
  state=getattr(observation,'robot_state',None)
  if state is None:raise ValueError('Current measured RAW16 is required on every decision')
  state=np.asarray(state,float)
  if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid measured RAW16')
  state=state.copy()
  for off in (0,8):state[off:off+8]=self.m.pose(state[off:off+8])
  return state
 def _effect(self,rgb,state):
  if self.side is None:return
  a=state[self.side*8:self.side*8+8];effects=self.config['effects'];v={'measured_closed':bool(a[7]<=effects['closure_measured_threshold']),'visual_attachment':'unknown','table_vacated':'unknown','task_effect':'unknown','persistent_table_object':False}
  if self.secured_z is not None:v['measured_lift_m']=float(a[2]-self.secured_z)
  if rgb is not None and self.initial_mask is not None:
   diff=np.max(abs(np.asarray(rgb,float)-self.background.astype(float)),axis=2)>20
   occ=float(diff[self.initial_mask].mean());v['initial_footprint_occupancy']=occ
   if self.stage>=2 and v.get('measured_lift_m',0)>effects['measured_lift_min_m']:
    if occ<=effects.get('table_vacancy_max',.22):v['table_vacated']='supported'
    elif self.memory.fresh and self.memory.latest is not None:
     now=self.memory.latest;old=self.memory.initial;f=now['feature'];g=old['feature'];ratio=now['area']/old['area']
     cal=self.config['feature_calibration']
     persistent=(np.linalg.norm(f[:2]-g[:2])<cal['persistent_center_radius'] and np.dot(f[2:4],g[2:4])>cal['persistent_axis_min'] and cal['persistent_area_min']<ratio<cal['persistent_area_max'] and np.linalg.norm(f[6:]-g[6:])<cal['persistent_color_max'])
     if persistent:v['table_vacated']='not_observed';v['persistent_table_object']=True
  # The head image supports vacancy, not rigid attachment or unseen object contents.
  zs=np.array([z['z'] for z in self.measured_history if z['stage']==3]);peaks=0
  if len(zs)>=3:
   for k in range(1,len(zs)-1):
    if zs[k]>zs[k-1] and zs[k]>zs[k+1] and zs[k]-min(zs[k-1],zs[k+1])>.008:peaks+=1
  v['measured_cadence_peak_count']=peaks;v['measured_oscillation_span_m']=float(np.ptp(zs)) if len(zs) else 0.;v['oscillation_motion']='supported' if peaks>=effects['measured_cadence_peak_min'] and v['measured_oscillation_span_m']>=effects['measured_oscillation_span_min_m'] else 'unknown';v['issued_motion_complete']=bool(self.terminal and self.stop_reason in ('nominal_sequence_complete','issued_sequence_complete_motion_unverified'));self.verification=v
 def _new_plan(self,state):
  side=self.side;entry=state[side*8:side*8+8];mode=self.config['controllers'][self.stage]['feature_mode'];feature=self.memory.vector(self.default)
  x=self.m.vector(feature,state,side,self.stage,mode);active,dbg=self.m.predict_model(self.models[self.stage],x,entry,self.stage,side)
  plan=np.repeat(state[None,:],len(active),axis=0);plan[:,side*8:side*8+8]=active;other=1-side;plan[:,other*8:other*8+8]=self.inactive
  # Closure, lift and all oscillations preserve the demonstrated closed grasp.
  if self.stage>=2:plan[:,side*8+7]=0.
  elif self.last_issued is not None:
   # Lagged measured aperture must not reopen an already issued monotonic closure.
   plan[:,side*8+7]=np.minimum.accumulate(np.minimum(plan[:,side*8+7],self.last_issued[side*8+7]))
  self.plan=plan;self.cursor=0;self.extra=0;self.entry=state.copy();self.plan_debug=dbg;self.invocations[self.stage]+=1
  if self.stage==2:self.secured_z=float(entry[2])
  if self.stage==3:self.measured_history.append({'decision':self.decisions,'issued':self.issued_count,'stage':3,'z':float(entry[2]),'xyz':entry[:3].tolist(),'gripper':float(entry[7]),'entry':True})
 def _boundary(self,state):
  a=state[self.side*8:self.side*8+8];end=self.plan[-1,self.side*8:self.side*8+8];p=float(np.linalg.norm(a[:3]-end[:3]));q=float(np.rad2deg(2*np.arccos(np.clip(abs(np.dot(a[3:7],end[3:7])),0,1))))
  e=self.config['effects'];attained=p<=e['endpoint_position_tolerance_by_stage_m'][self.stage] and q<=e['endpoint_orientation_tolerance_by_stage_deg'][self.stage]
  actuator=(self.stage==0 or a[7]<=e['closure_measured_threshold'])
  record={'from':self.m.STAGES[self.stage],'issued':self.issued_count,'position_error_m':p,'orientation_error_deg':q,'measured_attained':bool(attained),'actuator_expected':bool(actuator),'task_effect':dict(self.verification)}
  if self.stage==2 and self.verification.get('persistent_table_object',False):
   self.terminal=True;self.stop_reason='unsupported_grasp_effect';record['effect_rejected']='Matching object remains in original table footprint after measured lift; no demonstrated retry start.';self.transitions.append(record);return
  if attained and actuator:
   self.transitions.append(record)
   if self.stage==3:
    self.terminal=True;self.stop_reason='nominal_sequence_complete' if self.verification.get('oscillation_motion')=='supported' else 'issued_sequence_complete_motion_unverified';self.verification['issued_motion_complete']=True
   else:self.stage+=1;self._new_plan(state)
  else:
   # Continue the endpoint of this same invocation; never silently restart it.
   budget=int(np.max(self.models[self.stage]['D']))
   self.plan_debug['continuing_endpoint']=True;self.plan_debug['endpoint_verification']=record
   if self.extra>=budget:
    self.terminal=True;self.stop_reason='unsupported_tracking_or_actuator_state';self.transitions.append(record)
 def predict(self,observation,horizon=16):
  if type(horizon)is not int or horizon<1:raise ValueError('Positive integer horizon required')
  state=self._state(observation);self.decisions+=1;rgb=getattr(observation,'rgb',None);z=self.memory.update(rgb,self.stage)
  if self.side is None:
   if self.memory.anchor is None or not self.memory.valid:
    # Unknown startup geometry is temporary. Issued holds remain in history.
    self.stop_reason='waiting_initial_geometry';self.terminal=False
    return np.repeat(state[None,:],horizon,axis=0).astype(np.float32)
   feature=self.memory.vector(self.default);self.side=int(feature[0]>self.config['routing_threshold']);self.initial=state.copy();self.inactive=state[(1-self.side)*8:(2-self.side)*8].copy();self.stop_reason=None
   if self.memory.initial is not None:self.initial_mask=self.memory.initial.get('mask')
   self._new_plan(state)
  a=state[self.side*8:self.side*8+8];self.measured_history.append({'decision':self.decisions,'issued':self.issued_count,'stage':self.stage,'z':float(a[2]),'xyz':a[:3].tolist(),'gripper':float(a[7])})
  self._effect(rgb,state)
  if self.plan is not None and not self.terminal:
   upto=min(self.cursor,len(self.plan));self.attained_index=None
   if upto:
    paths=self.plan[:upto,self.side*8:self.side*8+8];pd=np.linalg.norm(paths[:,:3]-a[:3],axis=1);qd=np.rad2deg(2*np.arccos(np.clip(abs(paths[:,3:7]@a[3:7]),0,1)));e=self.config['effects'];valid=np.flatnonzero((pd<=e['endpoint_position_tolerance_by_stage_m'][self.stage])&(qd<=e['endpoint_orientation_tolerance_by_stage_deg'][self.stage]));self.attained_index=int(valid[-1]) if len(valid) else None
   if self.cursor>=len(self.plan):self._boundary(state)
  if self.terminal:
   target=self.last_issued if self.last_issued is not None else state
   if self.stop_reason in ('unsupported_tracking_or_actuator_state','unsupported_grasp_effect'):target=state
   return np.repeat(target[None,:],horizon,axis=0).astype(np.float32)
  ix=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);return self.plan[ix].astype(np.float32)
 def on_action_issued(self,action):
  action=np.asarray(action,float)
  if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Invalid issued RAW16')
  self.last_issued=action.copy();self.issued_count+=1;self.issued_history.append(action.copy())
  if self.plan is not None and not self.terminal:
   if self.cursor<len(self.plan):self.cursor+=1
   else:self.extra+=1
 def get_debug_state(self):
  return {'skill':'terminal_hold' if self.terminal else 'waiting_initial_geometry' if self.plan is None else self.m.STAGES[self.stage],'active_arm':None if self.side is None else ['left','right'][self.side],'issued_count':self.issued_count,'skill_issued':self.cursor,'planned_duration':None if self.plan is None else len(self.plan),'measured_attained_index':self.attained_index,'extra_endpoint_commands':self.extra,'feature':self.memory.debug(),'plan':self.plan_debug,'verification':self.verification,'transitions':self.transitions,'invocations':self.invocations,'terminal':self.terminal,'stop_reason':self.stop_reason,'recovery':'No demonstrated dropped-object/regrasp recovery; unsupported states are identified explicitly.'}

def load_policy(bundle_dir):return Policy(Path(bundle_dir))
