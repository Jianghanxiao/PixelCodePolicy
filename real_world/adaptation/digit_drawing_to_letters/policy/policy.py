"""Character-free temporal handwriting copier in normalized coordinates."""
from pathlib import Path
import hashlib,json
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from temporal import ink,thin,LOWER
from continuous import ContinuousReference
from metric_motion import place,project
from metric_effect import assess

def unit(a):
 a=np.asarray(a,dtype=float).copy()
 for o in (3,11):a[...,o:o+4]/=np.maximum(np.linalg.norm(a[...,o:o+4],axis=-1,keepdims=True),1e-12)
 a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
 return a.astype(np.float32)
def tool_probability(wrist,p):
 patch=np.asarray(wrist)[45:175,132:203];g=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY);h=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
 x=np.r_[cv2.resize(g,(10,16),interpolation=cv2.INTER_AREA).ravel()/255.,cv2.resize(((g<75)&(h[:,:,1]<145)).astype(np.float32),(6,10),interpolation=cv2.INTER_AREA).ravel(),cv2.resize(((g>150)&(h[:,:,1]<70)).astype(np.float32),(6,10),interpolation=cv2.INTER_AREA).ravel()]
 return float(1/(1+np.exp(-np.clip(((x-p['tool_mean'])/p['tool_scale'])@p['tool_coef']+p['tool_intercept'],-50,50)))) if np.ptp(x[:160])>0 else 0.
def blend_plan(seq,anchor,n=9):
 seq=unit(seq);offset=np.asarray(anchor)[[0,1,2,8,9,10]]-seq[0,[0,1,2,8,9,10]]
 for j,w in enumerate((1-np.linspace(0,1,min(n,len(seq))))**2):seq[j,[0,1,2,8,9,10]]+=w*offset
 return unit(seq)
def interpolate_segment(a,b,step):
 a=unit(a);b=unit(b);n=max(1,int(np.ceil(max(np.linalg.norm(b[:3]-a[:3]),np.linalg.norm(b[8:11]-a[8:11]))/max(step,1e-7))))
 t=np.arange(1,n+1)/n;out=a[None]+t[:,None]*(b-a)[None]
 for o in (3,11):
  q=b[o:o+4].copy()
  if q@a[o:o+4]<0:q=-q
  out[:,o:o+4]=a[o:o+4]+t[:,None]*(q-a[o:o+4])
 return unit(out)
def drawing_stages(paths,p,anchor,metric_paths):
 """Every observed human stroke gets complete lift/move/lower/contact/lift commands."""
 stages=[];pose=unit(p['contact_pose']);r=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();offset=(r-p['rotation_reference'])@p['tool'][:3];plane=p['tool'][3:];step=float(p['step_m']);lift=float(p['lift_m']);last=unit(anchor)
 for k,path in enumerate(paths):
  xy=metric_paths[k];tip=np.c_[xy,xy@plane[:2]+plane[2]];ee=tip-offset;contact=np.repeat(pose[None],len(ee),axis=0);contact[:,:3]=ee
  seq=[];labels=[]
  def add(target,label):
   nonlocal last
   part=interpolate_segment(last,target,step);seq.extend(part);labels.extend([label]*len(part));last=part[-1]
  up=last.copy();up[2]=max(last[2],contact[0,2]+lift);add(up,'lift')
  move=contact[0].copy();move[2]+=lift;add(move,'pen_up_move');add(contact[0],'lower_contact')
  # A one-pixel dot retains a contact row. No contact interpolation crosses
  # between paths, even when they share a topological junction.
  for row in contact:add(row,'ink_contact')
  end=last.copy();end[2]+=lift;add(end,'lift')
  stages.append({'name':f'stroke_{k}','actions':unit(seq),'labels':labels,'uv':path['uv'].tolist(),'source_xy':path['xy'].tolist(),'metric_xy':xy.tolist(),'uncertain_order':path['uncertain'],'orientation_evidence':path['orientation_evidence'],'temporal_order_interval':path.get('birth_interval'),'known_precedes':path.get('known_precedes',[]),'relative_order_uncertain':path.get('relative_order_uncertain',True),'contact_skeleton_points':len(ee)})
 return stages
class Policy:
 def __init__(self,bundle_dir):
  self.root=Path(bundle_dir);self.manifest=json.loads((self.root/'manifest.json').read_text())
  for f,h in self.manifest['artifacts'].items():
   if hashlib.sha256((self.root/f).read_bytes()).hexdigest()!=h:raise ValueError('Checksum mismatch '+f)
  with np.load(self.root/'prior_parameters.npz',allow_pickle=False) as z:self.prior={k:z[k] for k in z.files}
  with np.load(self.root/'geometry.npz',allow_pickle=False) as z:self.p={k:z[k] for k in z.files}
  with np.load(self.root/'contact_model.npz',allow_pickle=False) as z:self.contact={k:z[k] for k in z.files}
  with np.load(self.root/'metric_plane.npz',allow_pickle=False) as z:self.metric={k:z[k] for k in z.files}
  self.reset()
 def reset(self):
  self.temporal=ContinuousReference(self.prior,self.contact);self.plan=None;self.cursor=0;self.stage='approach';self.last_action=None;self.last_state=None;self.issued=[];self.terminal=False;self.sequence_end=False;self.task_effect='unknown';self.effect_evidence={};self.boundaries=[];self.paths=None;self.strokes=[];self.stroke_index=0;self.plan_count=0;self.frozen_reference=None;self.current_tool_probability=0.;self.terminal_reason=None;self.plan_labels=[];self.last_boundary_signature=None;self.metric_paths=None;self.metric_evidence={};self.initial_head=None
 def _set(self,name,seq,state,labels=None):
  self.stage=name;self.plan=blend_plan(seq,self.last_action if self.last_action is not None else state);self.cursor=0;self.plan_count+=1;self.plan_labels=labels or [name]*len(self.plan)
 def _effect(self,head):
  if self.paths is None:return
  self.task_effect,self.effect_evidence=assess(head,self.initial_head,self.metric_paths,self.metric)
 def predict(self,observation,horizon=16):
  if horizon!=16:raise ValueError('horizon must be16')
  get=lambda k,d=None:observation.get(k,d) if hasattr(observation,'get') else getattr(observation,k,d)
  state=np.asarray(get('robot_state'),float);head=np.asarray(get('rgb'));views=get('rgb_views') or {};wrist=np.asarray(views.get('wrist_2'))
  if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Measured current EE16 required')
  if head.shape!=(240,320,3) or wrist.shape!=(240,320,3) or head.dtype!=np.uint8 or wrist.dtype!=np.uint8:raise ValueError('Current full RGB head+wrist_2 required')
  self.last_state=state.copy();self.current_tool_probability=tool_probability(wrist,self.prior);
  if self.initial_head is None:self.initial_head=head.copy()
  if self.paths is None:self.temporal.update(head,wrist,state,(get('timestamp'),get('action_index')))
  self.current_rgb_sha256=hashlib.sha256(head.tobytes()).hexdigest()
  if self.terminal:return np.repeat(unit(state)[None],16,axis=0)
  if self.plan is None:self._set('approach',self.p['plan_approach'],state)
  if self.cursor>=len(self.plan):
   gap=float(np.linalg.norm(state[:3]-self.plan[-1,:3]));boundary={'stage':self.stage,'issued':len(self.issued),'measured_endpoint_gap_m':gap,'measured_grip':float(state[7]),'tool_probability':self.current_tool_probability}
   self._effect(head);boundary['task_effect']=self.task_effect
   # Tracking is checked with the separately fitted measured-vs-target scale.
   # Unreached endpoints continue holding the committed endpoint.
   if gap>float(self.p['tracking_tolerance_m']):
    self.effect_evidence['endpoint_tracking']='waiting_measured_endpoint';return np.repeat(self.plan[-1][None],16,axis=0)
   if self.stage=='approach':
    if self.current_tool_probability<float(self.prior['tool_threshold']):return np.repeat(self.plan[-1][None],16,axis=0)
    paths,geo=self.temporal.recover()
    if not paths:return np.repeat(self.plan[-1][None],16,axis=0)
    self.metric_paths,self.metric_evidence=place(paths,self.metric)
    if not self.metric_evidence['supported_placement']:
     self.terminal_reason='true_size_exceeds_supported_paper_motion_domain';return np.repeat(self.plan[-1][None],16,axis=0)
    self.paths=paths;self.frozen_reference={'geometry':geo,'observations':self.temporal.observations,'tool_probability':self.current_tool_probability,'paths':[{'uv':p['uv'].tolist(),'birth':p['birth'],'uncertain':p['uncertain'],'orientation_evidence':p['orientation_evidence'],'birth_interval':p.get('birth_interval'),'qualified_temporal_points':p.get('qualified_temporal_points'),'missing_temporal_points':p.get('missing_temporal_points'),'known_precedes':p.get('known_precedes',[]),'relative_order_uncertain':p.get('relative_order_uncertain',True),'temporal_point_events':p.get('temporal_point_events',[])} for p in paths]};self._set('receive',self.p['plan_receive'],state)
   elif self.stage=='receive':
    if state[7]>float(self.p['closed_state_max']):return np.repeat(self.plan[-1][None],16,axis=0)
    self._set('transfer',self.p['plan_transfer'],state)
   elif self.stage=='transfer':
    self.strokes=drawing_stages(self.paths,self.p,self.last_action if self.last_action is not None else state,self.metric_paths);self.stroke_index=0;s=self.strokes[0];self._set(s['name'],s['actions'],state,s['labels'])
   elif self.stage.startswith('stroke_'):
    self.stroke_index+=1
    if self.stroke_index<len(self.strokes):s=self.strokes[self.stroke_index];self._set(s['name'],s['actions'],state,s['labels'])
    else:self._set('retract',self.p['plan_retract'],state)
   else:self.sequence_end=True;self.terminal=True;self.terminal_reason='all_committed_strokes_and_retract_issued';self.boundaries.append(boundary);return np.repeat(self.plan[-1][None],16,axis=0)
   self.boundaries.append(boundary)
  ids=np.minimum(np.arange(self.cursor,self.cursor+16),len(self.plan)-1);return self.plan[ids].copy()
 def on_action_issued(self,action):
  if self.terminal:raise RuntimeError('Cannot issue after terminal')
  a=unit(action)
  if a.shape!=(16,):raise ValueError('Accepted callback requires one EE16')
  # Driver supplies actually accepted actions. Holding a completed endpoint
  # records sent history without advancing a finished committed stage.
  if self.plan is not None and self.cursor<len(self.plan):
   deviation=float(np.max(np.abs(a-self.plan[self.cursor])))
   label=self.plan_labels[self.cursor];self.cursor+=1
  else:label='boundary_hold';deviation=0.
  self.issued.append({'stage':self.stage,'row':self.cursor-1,'kind':label,'accepted_target_deviation_max_abs':deviation});self.last_action=a.copy()
 def get_debug_state(self):
  return {'terminal':bool(self.terminal),'sequence_end':bool(self.sequence_end),'task_effect':self.task_effect,'effect_evidence':self.effect_evidence,'stage':self.stage,'plan_cursor':int(self.cursor),'plan_length':0 if self.plan is None else len(self.plan),'plan_count':self.plan_count,'issued_count':len(self.issued),'stroke_index':self.stroke_index,'stroke_count':len(self.strokes),'temporal':self.temporal.debug(),'tool_probability':self.current_tool_probability,'frozen_reference':self.frozen_reference,'boundaries':self.boundaries[-8:],'terminal_reason':self.terminal_reason,'identity_classifier_used':False,'metric_size':self.metric_evidence}
def load_policy(bundle_dir):return Policy(bundle_dir)
