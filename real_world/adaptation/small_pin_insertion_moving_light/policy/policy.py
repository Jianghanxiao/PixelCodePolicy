"""Local identities, retained two-arm geometry, and receipt-driven complete skills."""
from pathlib import Path
import hashlib,json
import numpy as np
from geometry import normalize_actions,choose_reference,make_plan,backproject_plane
from perception import LocalGeometry

def field(obs,key,default=None):return obs.get(key,default) if isinstance(obs,dict) else getattr(obs,key,default)
def qerror(a,b):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);return float(2*np.arccos(np.clip(abs(np.dot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)),0,1)))
class Policy:
 def __init__(self,bundle_dir):
  self.root=Path(bundle_dir);manifest=json.loads((self.root/'manifest.json').read_text())
  for path,digest in manifest['artifacts'].items():
   if hashlib.sha256((self.root/path).read_bytes()).hexdigest()!=digest:raise ValueError('Artifact mismatch '+path)
  self.cfg=json.loads((self.root/'task_structure.json').read_text())
  with np.load(self.root/'motion.npz',allow_pickle=False) as f:self.p={k:f[k] for k in f.files}
  with np.load(self.root/'appearance.npz',allow_pickle=False) as f:assets={k:f[k] for k in f.files}
  self.extractor=LocalGeometry(assets,self.cfg);self.reset()
 def reset(self):
  self.stage=0;self.cursor=0;self.plan=None;self.reference=None;self.arm=None;self.relative=None;self.tip=None;self.fixture=None
  self.packet=None;self.visual_packet=None;self.features=None;self.observations=0;self.state=None;self.issued=[];self.source_progress=0;self.feedback_repeats=0
  self.last_action=None;self.motion_target=None;self.mode=None;self.terminal=False;self.sequence_end=False;self.reason=None;self.waiting=None;self.transitions=[];self.boundaries=[];self.reacquisitions=0
  self.acquired=False;self.retained=False;self.released=False;self.retention_lost=False;self.errors=None
 def _observe(self,obs):
  image=np.asarray(field(obs,'rgb'));state=np.asarray(field(obs,'robot_state'),dtype=np.float32)
  if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Finite current EE16 required')
  self.state=state.copy();visual=hashlib.blake2b(image.tobytes(),digest_size=16).hexdigest()
  packet=hashlib.blake2b((visual+repr((field(obs,'timestamp'),field(obs,'action_index')))).encode()+state.tobytes(),digest_size=16).hexdigest()
  if packet!=self.packet:self.observations+=1;self.packet=packet
  if visual!=self.visual_packet:self.features=self.extractor.extract(image);self.visual_packet=visual
 def _hold(self,horizon,reason,target=None):
  self.waiting=reason;self.mode='feedback' if target is not None else 'hold'
  return normalize_actions(np.repeat((self.state if target is None else target)[None],horizon,axis=0))
 def _pose_errors(self,target):
  a=self.arm;return {'position_m':float(np.linalg.norm(self.state[a:a+3]-target[a:a+3])),'orientation_rad':qerror(self.state[a+3:a+7],target[a+3:a+7]),'gripper':abs(float(self.state[a+7]-target[a+7]))}
 def _attained(self,target,grip=False):
  self.errors=self._pose_errors(target);r=self.reference
  return self.errors['position_m']<=self.p['position_radius'][r] and self.errors['orientation_rad']<=self.p['orientation_radius'][r] and (not grip or self.errors['gripper']<=self.p['grip_radius'][r])
 def _commit(self,start_override=None):
  camera={k[7:]:v for k,v in self.p.items() if k.startswith('camera_')};source_fixture=self.p['reference_fixture_xy'][self.reference]
  shift=backproject_plane(camera,self.fixture)-backproject_plane(camera,source_fixture)
  anchor=None if self.motion_target is None else self.motion_target.copy()
  if anchor is not None:anchor[self.arm:self.arm+3]-=shift
  self.plan=make_plan(self.p,{},self.reference,self.stage,self.state,self.relative,start_override=start_override,tip_relative=self.tip,entry_command=anchor)
  if np.linalg.norm(shift)>0:
   if self.stage==0:
    start=int(self.p['boundaries'][self.reference,0]) if start_override is None else start_override
    weights=np.clip(np.arange(len(self.plan))/max(int(self.p['acquisition_rows'][self.reference])-start,1),0,1)
    self.plan[:,self.arm:self.arm+3]+=weights[:,None]*shift
   else:self.plan[:,self.arm:self.arm+3]+=shift
  self.plan=normalize_actions(self.plan);self.cursor=0;self.mode=None;self.feedback_repeats=0
 def _start(self,recovery=False):
  f=self.features
  if not f['admitted']:return False
  relative=np.array(f['peg']['xy'])-f['fixture']['xy'];tip=np.array(f['peg']['tip_xy'])-f['fixture']['xy'];ref,arm,distance=choose_reference(self.p,relative);start_override=None
  if recovery:
   if self.reacquisitions>=self.cfg['max_reacquisitions']:self.waiting='supported_recovery_budget_exhausted';return False
   origin=0 if ref==0 else int(self.p['episode_ends'][ref-1]);stop=int(self.p['acquisition_rows'][ref]);values=self.p['actions'][origin:origin+stop]
   positions=np.linalg.norm(values[:,arm:arm+3]-self.state[arm:arm+3],axis=1);angles=np.array([qerror(v[arm+3:arm+7],self.state[arm+3:arm+7]) for v in values]);mask=(positions<=float(self.p['reinvoke_radius']))&(angles<=float(self.p['orientation_radius'][ref]))&(values[:,arm+7]>self.cfg['release_threshold'])
   if not np.any(mask):self.waiting='known_free_object_requires_supported_precontact_reentry';return False
   start_override=int(np.argmin(np.where(mask,positions+angles*.01,np.inf)))
  self.reference=int(ref);self.arm=int(arm);self.relative=relative;self.tip=tip;self.fixture=np.array(f['fixture']['xy']);self.stage=0;self.motion_target=None;self.retention_lost=False;self.sequence_end=False;self.terminal=False;self.reason=None;self.errors=None
  self._commit(start_override);self.waiting=None
  if recovery:self.reacquisitions+=1;self.acquired=False;self.retained=False;self.released=False
  return True
 def _boundary(self,horizon):
  f=self.features;g=self.arm+7
  if f['peg'] is not None and f['fixture']['valid']:
   previous=self.stage
   if self._start(recovery=True):self.transitions.append({'from':previous,'to':0,'reason':'current_local_free_peg_supported_reacquisition','issued':len(self.issued)});return None
   return self._hold(horizon,self.waiting or 'known_free_object_contradicts_effect')
  if not self._attained(self.plan[-1],grip=False):
   if self.errors['position_m']>max(.25,3*self.p['position_radius'][self.reference]) or self.errors['orientation_rad']>max(1.,3*self.p['orientation_radius'][self.reference]):return self._hold(horizon,'unsupported_measured_pose_fault')
   return self._hold(horizon,'continue_unattained_committed_endpoint',self.plan[-1])
  desired=float(self.plan[-1,g]);actual=float(self.state[g])
  # Each reference retains its actual source grip values, including partial
  # openings; readiness is relative to that plan's target, not another arm's thresholds.
  if abs(actual-desired)>self.p['grip_radius'][self.reference]:
   target=self.state.copy();target[g]=desired;return self._hold(horizon,'continue_unfinished_source_gripper',target)
  if self.stage>=2 and f['effect']=='empty_fixture':return self._hold(horizon,'current_empty_fixture_contradicts_placement')
  self.boundaries.append({'stage':self.stage,'reference':self.reference,'arm':self.arm,'issued':len(self.issued),'effect':f['effect'],'pose_errors':self.errors})
  if self.stage==0:self.acquired=True
  if self.stage==1:self.retained=True
  if self.stage==2:self.released=True
  before=self.stage;self.stage+=1;self.transitions.append({'from':before,'to':self.stage,'issued':len(self.issued),'reference':self.reference})
  if self.stage==4:
   self.sequence_end=True
   if f['effect']=='object_over_fixture':self.terminal=True;self.reason='complete_motion_and_current_visible_placement'
   else:self.waiting='sequence_end_task_effect_unknown'
   return self._hold(horizon,self.reason or self.waiting)
  self._commit();return None
 def predict(self,observation,horizon=16):
  self._observe(observation)
  if self.terminal:return self._hold(horizon,'terminal')
  if self.sequence_end:
   # A nonterminal motion end keeps monitoring task effects. Supported fresh
   # free-object geometry must use the same checked recovery as a boundary,
   # before consulting the now-obsolete final endpoint. No issued history resets.
   if self.features['admitted']:
    if self._start(recovery=True):
     self.transitions.append({'from':4,'to':0,'reason':'current_local_free_peg_after_unknown_sequence_end','issued':len(self.issued)})
    else:return self._hold(horizon,self.waiting or 'sequence_end_free_geometry_needs_supported_reentry')
   else:
    if self.features['candidate_count']>1:return self._hold(horizon,'sequence_end_ambiguous_free_geometry')
    if self.features['effect']=='object_over_fixture' and self.arm is not None and self._attained(self.plan[-1],grip=True):self.terminal=True;self.reason='sequence_end_later_visible_placement'
    return self._hold(horizon,self.reason or 'sequence_end_task_effect_unknown')
  if self.plan is None:
   if not self._start():return self._hold(horizon,'need_current_local_peg_and_fixture')
  if self.cursor>=len(self.plan):
   answer=self._boundary(horizon)
   if answer is not None:return answer
  if self.motion_target is not None and self.cursor>0:
   if not self._attained(self.motion_target,grip=True):
    if self.errors['position_m']>max(.25,3*self.p['position_radius'][self.reference]) or self.errors['orientation_rad']>max(1.,3*self.p['orientation_radius'][self.reference]):return self._hold(horizon,'unsupported_measured_pose_fault')
    return self._hold(horizon,'continue_unattained_issued_target',self.motion_target)
  indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);self.mode='plan';self.waiting=None;return self.plan[indices].copy()
 def on_action_issued(self,action):
  if self.terminal:raise RuntimeError('Terminal must suppress new sends')
  a=np.asarray(action,dtype=np.float32);self.issued.append(a.copy());self.last_action=a.copy()
  if self.mode=='plan' and self.plan is not None and self.cursor<len(self.plan) and np.allclose(a[np.r_[0:7,8:15]],self.plan[self.cursor,np.r_[0:7,8:15]],rtol=0,atol=1e-6):self.motion_target=a.copy();self.cursor+=1;self.source_progress+=1;self.feedback_repeats=0
  else:self.feedback_repeats+=1
 def get_debug_state(self):
  return {'terminal':bool(self.terminal),'sequence_end':bool(self.sequence_end),'terminal_reason':self.reason,'stage_index':self.stage,'active_skill':self.cfg['phase_names'][self.stage] if self.stage<4 else 'sequence_end','reference':self.reference,'active_arm_offset':self.arm,'plan_cursor':self.cursor,'plan_rows':0 if self.plan is None else len(self.plan),'issued_count':len(self.issued),'source_progress':self.source_progress,'feedback_repeats':self.feedback_repeats,'waiting_reason':self.waiting,'mode':self.mode,'observations':self.observations,'local_geometry':self.features,'task_effect':{'relation':'unknown' if self.features is None else self.features['effect'],'insertion_depth':'unknown','physical_success':'unassessed'},'pose_errors':self.errors,'committed_target':None if self.motion_target is None else self.motion_target.tolist(),'transitions':self.transitions[-12:],'boundary_effects':self.boundaries[-8:],'reacquisitions':self.reacquisitions,'causal_acquisition_supported':self.acquired,'causal_retention_supported':self.retained,'causal_release_supported':self.released,'execution_prefix':1,'prediction_horizon':16}

def load_policy(bundle_dir):return Policy(bundle_dir)
