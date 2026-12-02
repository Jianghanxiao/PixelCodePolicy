"""Non-neural geometry policy with attained-state skill boundaries."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
_spec=importlib.util.spec_from_file_location('_place_a2b_left_vision',Path(__file__).with_name('vision.py'));_v=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_v)

def unit(q):
 q=np.asarray(q,float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
def rot(q):return Rotation.from_quat(np.asarray(q)[...,[1,2,3,0]])
def quat(r):return r.as_quat()[...,[3,0,1,2]]
def angle(a,b):return float((rot(a).inv()*rot(b)).magnitude())
def qinterp(q,t):return quat(Slerp(np.linspace(0,1,len(q)),rot(unit(q)))(np.clip(t,0,1)))
def objvec(o):return np.r_[o['center']/[160.,120.],o['descriptor'][:22]]
def geo(o):return np.r_[1.,o['center']/[160.,120.]]
def kernel_score(p,prefix,x):
 z=x/p[prefix+'scale'];k=np.exp(-p[prefix+'gamma'][0]*np.sum((p[prefix+'support']-z)**2,axis=1));return float(k@p[prefix+'dual']+p[prefix+'intercept'][0])
def motion_features(stage,state,grasp,release):
 if stage==0:return np.r_[grasp[:3],np.sin(2*rot(grasp[3:7]).as_euler('xyz')[2]),np.cos(2*rot(grasp[3:7]).as_euler('xyz')[2])]
 return np.r_[state[:3],release[:3],np.linalg.norm(release[:3]-state[:3]),angle(state[3:7],release[3:7])]

class Policy:
 def __init__(self,p):self.p=p;self.memory=_v.FeatureMemory(p['background'],float(p['tracking_threshold'][0]));self.reset()
 def reset(self):
  self.memory.reset();self.stage=0;self.arm=None;self.plan=None;self.cursor=0;self.total=0;self.issued=[];self.status='initializing';self.transition=[];self.last_effect='unknown';self.attained_index=0
  self.current_rgb=None;self.identity_evidence=None;self.identity_supported=None;self.grasp=None;self.release=None;self.role_margin=None;self.identity_confidence=None;self.match_score=None;self.support_distance=None;self.duration=None;self.reference=None;self.branch_support=None;self.no_progress=0;self.last_endpoint_error=None;self.release_issued=False;self.release_attained=False;self.source_departed=False;self.effect_candidate=None;self.effect_streak=0;self.last_state=None
 def role(self,objects):
  d=objvec(objects[0])-objvec(objects[1]);f=kernel_score(self.p,'role_',d);shape=kernel_score(self.p,'shape_role_',d[self.p['shape_role_indices']]);appearance=kernel_score(self.p,'appearance_role_',d[self.p['appearance_role_indices']]);selected=0 if f>0 else 1
  costs=[]
  for o in objects:
   arm=int((geo(o)@self.p['source_xy'])[0]>self.p['arm_threshold'][0]);ids=np.where(self.p['arms']==arm)[0];patch,mask=_v.object_patch(self.current_rgb,o)
   a=_v.match_patch(patch,mask,self.p['patches'][ids],self.p['patch_masks'][ids])[0];b=_v.match_patch(patch,mask,self.p['target_patches'],self.p['target_masks'])[0];costs.append((a,b))
  delta=costs[1][0]+costs[0][1]-costs[0][0]-costs[1][1]
  opposition=np.sign(shape)==np.sign(appearance) and np.sign(shape)!=np.sign(f)
  patch_support=np.sign(f)*delta/max(sum(a+b for a,b in costs),1e-8)
  ambiguous=opposition and patch_support<self.p['identity_patch_separation'][0]
  self.role_margin=abs(f);self.identity_confidence=.35 if ambiguous else .85;self.identity_supported=not ambiguous
  self.identity_evidence={'full':f,'shape':shape,'appearance':appearance,'patch_separation':float(delta),'normalized_patch_support':float(patch_support),'ambiguous':bool(ambiguous)}
  return selected
 def _grasp_reference(self,source):
  patch,mask=_v.object_patch(self.current_rgb,source);xy=geo(source)@self.p['source_xy'];arm=int(xy[0]>self.p['arm_threshold'][0]);candidates=[]
  for i in np.where(self.p['arms']==arm)[0]:
   sc,_,degrees=_v.match_patch(patch,mask,self.p['patches'][i:i+1],self.p['patch_masks'][i:i+1]);q=quat(Rotation.from_rotvec([0,0,-np.radians(degrees)])*rot(self.p['grasp'][i,3:7]));candidates.append((sc,int(i),q))
  candidates.sort(key=lambda x:x[0]);chosen=candidates[0];support=1.
  # Compare independent same-arm correspondences before choosing a physical branch.
  if len(candidates)>1 and candidates[1][0]<1.15*max(chosen[0],1e-8) and angle(chosen[2],candidates[1][2])>np.pi/2:
   near=[c for c in candidates[:5]if c[0]<1.5*max(chosen[0],1e-8)];groups=[]
   for c in near:
    group=[v for v in near if angle(c[2],v[2])<np.pi/4];groups.append((len(group),-sum(v[0]for v in group),group))
   groups.sort(key=lambda x:(x[0],x[1]),reverse=True);group=groups[0][2];support=len(group)/max(len(near),1)
   if support>.5:chosen=min(group,key=lambda x:x[0])
   else:self.identity_supported=False;self.identity_confidence=min(self.identity_confidence,.35)
  sc,i,q=chosen;g=self.p['grasp'][i].copy();g[:2]=xy+.5*self.p['grasp_xy_residual'][i];g[3:7]=q
  self.reference=i;self.match_score=float(sc);self.branch_support=float(support);return arm,g
 def _initialize(self,rgb,state):
  if rgb is None:return False
  self.current_rgb=rgb
  if not self.memory.initialize(rgb,self.role):self.status='waiting_for_reliable_pair';return False
  if not self.identity_supported:
   for o in self.memory.items:o.update(confidence=self.identity_confidence,valid=False)
   self.memory.items=[];self.status='waiting_for_identity_evidence';return False
  source,target=self.memory.items;self.arm,self.grasp=self._grasp_reference(source)
  if not self.identity_supported:self.arm=None;self.memory.items=[];self.status='waiting_for_orientation_evidence';return False
  for o in self.memory.items:o.update(confidence=self.identity_confidence,valid=True)
  self.release=self.p['release'][self.reference].copy();self.release[:2]=geo(target)@self.p['target_xy'];self.release[2]=self.grasp[2]+self.p['release_height_delta'][0]
  ds=np.linalg.norm(self.p['release'][:,:2]-self.release[:2],axis=1);ids=np.argsort(ds)[:3];w=1/(ds[ids]+.025)**2;qs=self.p['release'][ids,3:7].copy();qs[np.sum(qs*qs[0],1)<0]*=-1;self.release[3:7]=unit(np.sum(qs*w[:,None],axis=0))
  self.initial_source=source['center'].copy();self.initial_source_rect=source['rect'].copy();x,y,w,h=source['rect'];self.initial_source_pixels=rgb[y:y+h,x:x+w].copy();self.initial_source_mask=source['mask'][y:y+h,x:x+w].copy();self.initial_source_descriptor=source['descriptor'].copy();self.initial_source_area=source['area']
  self.status='executing';self._make_plan(state);return True
 def _make_plan(self,state):
  off=self.arm*8;active=state[off:off+8];s=self.stage
  if s in (1,3):
   profile=self.p['close_profile']if s==1 else self.p['open_profile'];length=int(self.p['contact_length'][0]);out=np.repeat(state[None],length,axis=0);out[:,off+7]=np.r_[profile,np.repeat(profile[-1],length-len(profile))]
   self.plan=out;self.cursor=0;self.duration=length;self.status='executing';return
  self.release[:2]=geo(self.memory.items[1])@self.p['target_xy'];x=motion_features(s,active,self.grasp,self.release);prefix=f'a{self.arm}_s{s}_';z=(x-self.p[prefix+'mean'])/self.p[prefix+'scale'];grid=(np.r_[1,z]@self.p[prefix+'coef']).reshape(-1,3);dist=np.linalg.norm((self.p[prefix+'contexts']-x)/self.p[prefix+'scale'],axis=1);k=int(np.argmin(dist));native=int(self.p[prefix+'durations'][k]);native=max(2,native);length=int(np.ceil(native/16))*16
  qbase=self.p[prefix+'quaternions'][k];goal=self.grasp if s==0 else self.release;phase=np.linspace(0,1,len(grid));grid+=(active[:3]-grid[0])*(1-phase[:,None]);grid+=(goal[:3]-grid[-1])*phase[:,None]
  times=np.arange(1,native+1)/native;xyz=np.stack([np.interp(times,phase,grid[:,j])for j in range(3)],1);qs=qinterp(qbase,times);start=rot(active[3:7])*rot(qbase[0]).inv();end=rot(goal[3:7])*rot(qbase[-1]).inv();corr=Slerp([0,1],Rotation.from_quat(np.stack([start.as_quat(),end.as_quat()])))(times);qs=quat(corr*rot(qs));out=np.repeat(state[None],length,axis=0);out[:native,off:off+3]=xyz;out[:native,off+3:off+7]=qs;out[:native,off+7]=1. if s==0 else 0.;out[native:]=out[native-1]
  self.plan=out;self.cursor=0;self.duration=length;self.support_distance=float(dist[k]);self.status='executing'
 def _applicable(self,state):
  off=self.arm*8;target=self.plan[-1,off:off+8];position=np.linalg.norm(state[off:off+3]-target[:3]);orientation=angle(state[off+3:off+7],target[3:7]);grip=state[off+7];self.last_endpoint_error={'position_m':float(position),'orientation_rad':orientation,'grip':float(grip)}
  pose=position<=self.p['position_tolerance'][0] and orientation<=self.p['orientation_tolerance'][0]
  hand=grip>.9 if self.stage in (0,3) else grip<.1
  return bool(pose and hand)
 def _observe_effect(self,rgb,state):
  if rgb is None or self.arm is None:return 'unknown'
  off=self.arm*8;x,y,w,h=self.initial_source_rect;patch=rgb[y:y+h,x:x+w];mask=self.initial_source_mask
  difference=float(np.mean(np.abs(patch.astype(float)-self.initial_source_pixels)[mask]))
  if difference>self.p['departure_difference'][0]:self.source_departed=True
  if not(self.release_issued and self.release_attained and state[off+7]>.9):return 'unknown'
  if difference<self.p['static_difference'][0]:return 'source_still_at_start'
  candidates=[];projected=np.r_[self.release[:3],1.]@self.p['world_to_pixel']
  for o in _v.detect(rgb,self.p['background']):
   appearance=np.linalg.norm(o['descriptor'][:18]-self.initial_source_descriptor[:18]);ratio=o['area']/self.initial_source_area
   if appearance<.23 and .55<ratio<1.65 and np.linalg.norm(o['center']-projected)<self.p['effect_radius'][0]:candidates.append(o)
  if self.source_departed and len(candidates)==1:return 'source_at_destination'
  return 'unknown'
 def _terminal_observe(self,rgb,state):
  effect=self._observe_effect(rgb,state)
  if effect==self.effect_candidate:self.effect_streak+=1
  else:self.effect_candidate=effect;self.effect_streak=1
  if effect=='source_still_at_start':self.last_effect=effect;self.status='failed_source_not_transported'
  elif effect=='source_at_destination' and self.effect_streak>=2:self.last_effect=effect;self.status='complete_verified'
  elif self.last_effect not in ('source_still_at_start','source_at_destination'):self.last_effect='unknown';self.status='trajectory_finished_effect_unknown'
 def predict(self,observation,horizon=16):
  if type(horizon)is not int or horizon<1:raise ValueError('positive integer horizon required')
  state=np.asarray(observation.robot_state if observation.robot_state is not None else observation.initial_state,float).copy()
  if state.shape!=(16,)or not np.isfinite(state).all():raise ValueError('current measured RAW16 required')
  for j in (3,11):state[j:j+4]=unit(state[j:j+4])
  state[[7,15]]=np.clip(state[[7,15]],0,1);self.last_state=state;rgb=observation.rgb
  hold=lambda:np.repeat(state[None],horizon,axis=0).astype(np.float32)
  if self.total>=int(self.p['execution_budget'][0]):
   if self.stage==4:self._terminal_observe(rgb,state)
   if self.status!='complete_verified'and not self.status.startswith('failed'):self.status='unresolved_execution_budget'
   return hold()
  if self.arm is None:
   if not self._initialize(rgb,state):return hold()
  else:self.memory.update(rgb,holding=self.stage>=1)
  if self.stage==4:self._terminal_observe(rgb,state);return hold()
  off=self.arm*8;lo=max(0,min(self.cursor,len(self.plan))-17);hi=max(lo+1,min(self.cursor+1,len(self.plan)));self.attained_index=lo+int(np.argmin(np.linalg.norm(self.plan[lo:hi,off:off+3]-state[off:off+3],axis=1)))
  if self.cursor>=len(self.plan):
   if not self._applicable(state):self.status='continuing_unattained_motion'
   else:
    self.transition.append({'from':self.stage,'issued':self.total,'measured':self.last_endpoint_error});self.no_progress=0
    if self.stage==3:
     self.release_attained=True;self.stage=4;self._terminal_observe(rgb,state);return hold()
    self.stage+=1;self._make_plan(state)
  self._observe_effect(rgb,state)
  indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);out=self.plan[indices].copy();inactive=(1-self.arm)*8;out[:,inactive:inactive+8]=state[inactive:inactive+8];return out.astype(np.float32)
 def on_action_issued(self,action):
  a=np.asarray(action,float)
  if a.shape!=(16,)or not np.isfinite(a).all():raise ValueError('issued RAW16 required')
  self.issued.append(a.copy());self.issued=self.issued[-256:];self.total+=1
  if self.plan is not None and self.stage<4:
   if self.stage==3:self.release_issued=True
   self.cursor+=1
 def get_debug_state(self):
  return {'status':self.status,'skill':['approach','close','carry','release','terminal'][self.stage],'active_arm':self.arm,'issued':self.total,'skill_issued':self.cursor,'planned_length':len(self.plan)if self.plan is not None else 0,'feature_age':[int(o['age'])for o in self.memory.items],'feature_source':[o['source']for o in self.memory.items],'feature_valid':[bool(o['valid'])for o in self.memory.items],'effect':self.last_effect,'identity_confidence':self.identity_confidence,'role_margin':self.role_margin,'template_score':self.match_score,'branch_support':self.branch_support,'support_distance':self.support_distance,'attained_index':self.attained_index,'endpoint_error':self.last_endpoint_error,'transitions':self.transition[-4:]}
def load_policy(bundle_dir):
 folder=Path(bundle_dir);m=json.loads((folder/'manifest.json').read_text())
 for name,digest in m['artifacts'].items():
  if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch: '+name)
 return Policy(dict(np.load(folder/'parameters.npz',allow_pickle=False)))
