"""Classical glyph correspondence, visual handoff and committed skill trajectories."""
from pathlib import Path
import hashlib,json
import numpy as np
import cv2

CAMERAS=('head','wrist_2')
SKILLS=('approach','receive','transfer','trace','retract')

def unit(actions):
 a=np.array(actions,dtype=np.float64,copy=True)
 for q in (3,11):a[...,q:q+4]/=np.maximum(np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True),1e-12)
 return a.astype(np.float32)

def glyph(image,lower=False,return_spatial=False):
 """A dark thin connected stroke in the demonstrated board interior."""
 gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
 y0,y1,x0,x1=(113,179,165,235) if lower else (76,116,174,214)
 r=gray[y0:y1,x0:x1];hsv=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2HSV)[y0:y1,x0:x1]
 bh=cv2.morphologyEx(r,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))
 mask=((bh>5)&(hsv[:,:,1]<90)).astype(np.uint8)
 n,cc,stats,cents=cv2.connectedComponentsWithStats(mask,8);can=np.zeros((32,32),np.uint8);cand=[]
 for k in range(1,n):
  x,y,w,h,a=stats[k]
  if a>=5 and (not lower or (h>=10 and y+h<mask.shape[0]-1)) and w<(55 if lower else 35) and h<(61 if lower else 39) and a<(600 if lower else 300) and 2<cents[k,0]<mask.shape[1]-3 and cents[k,1]<mask.shape[0]-2:cand.append((a,k))
 meta={'area':0.,'center':[0.,0.],'extent':[0.,0.],'bbox':[0,0,0,0],'valid':False};selected=np.zeros_like(mask,dtype=bool)
 if cand:
  _,k=max(cand);selected=(cc==k)
  if lower:
   # Multi-stroke ink can have tiny gaps at a crossing. Join neighboring thin
   # components geometrically; never replace a glyph with a lone largest leg.
   for _ in range(n):
    yy0,xx0=np.where(selected);xmin,xmax=xx0.min(),xx0.max();ymin,ymax=yy0.min(),yy0.max();changed=False
    for j in range(1,n):
     xj,yj,wj,hj,aj=stats[j]
     if aj<4 or wj>=55 or hj>=64 or yj+hj>=mask.shape[0]-1 or np.any(selected[cc==j]):continue
     gapx=max(xmin-(xj+wj-1),xj-xmax,0);gapy=max(ymin-(yj+hj-1),yj-ymax,0)
     if max(gapx,gapy)<=4:selected|=(cc==j);changed=True
    if not changed:break
  yy,xx=np.where(selected);x,y=int(xx.min()),int(yy.min());w,h=int(xx.max()-x+1),int(yy.max()-y+1);area=len(xx);crop=selected[y:y+h,x:x+w].astype(np.uint8);size=max(h,w);pad=np.zeros((size+6,size+6),np.uint8);oy=(size-h)//2+3;ox=(size-w)//2+3;pad[oy:oy+h,ox:ox+w]=crop;can=cv2.resize(pad,(32,32),interpolation=cv2.INTER_NEAREST)
  meta={'area':float(area),'center':[float(np.mean(xx)+x0),float(np.mean(yy)+y0)],'extent':[float(w),float(h)],'bbox':[int(x+x0),int(y+y0),int(w),int(h)],'valid':bool(area>=12 and h>=10 and (not lower or (x>0 and y>0 and x+w<mask.shape[1] and y+h<mask.shape[0])))}
 return (can,meta,selected.astype(np.uint8)) if return_spatial else (can,meta)

def holes(mask):
 contours,hierarchy=cv2.findContours(np.asarray(mask,dtype=np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
 if hierarchy is None:return 0
 return sum(1 for c,h in zip(contours,hierarchy[0]) if h[3]>=0 and cv2.contourArea(c)>=10)

def shape_dist(a,bank,topology_weight=0.):
 """Symmetric chamfer with a small silhouette penalty; all values interpretable."""
 a=np.asarray(a,dtype=np.uint8);bank=np.asarray(bank,dtype=np.uint8)
 if not np.any(a):return np.full(len(bank),100.,float)
 da=cv2.distanceTransform(1-a,cv2.DIST_L2,3);out=[]
 for b in bank:
  db=cv2.distanceTransform(1-b,cv2.DIST_L2,3)
  out.append((float(db[a>0].mean())+float(da[b>0].mean()))*.5 + .3*float(np.abs(a.astype(float)-b).mean()))
 if not float(topology_weight):return np.asarray(out)
 return np.asarray(out)+float(topology_weight)*np.asarray([abs(holes(a)-holes(b)) for b in bank])

def tool_features(image):
 """Wrist-local appearance; no pixel is treated as a fixed world point."""
 p=np.asarray(image)[45:175,132:203];gray=cv2.cvtColor(p,cv2.COLOR_RGB2GRAY)
 g=cv2.resize(gray,(10,16),interpolation=cv2.INTER_AREA).astype(float)/255
 hsv=cv2.cvtColor(p,cv2.COLOR_RGB2HSV)
 dark=cv2.resize(((gray<75)&(hsv[:,:,1]<145)).astype(np.float32),(6,10),interpolation=cv2.INTER_AREA)
 bright=cv2.resize(((gray>150)&(hsv[:,:,1]<70)).astype(np.float32),(6,10),interpolation=cv2.INTER_AREA)
 return np.r_[g.ravel(),dark.ravel(),bright.ravel()]

def reference_background_score(crop,bank,exclude=None):
 """Colour support of board pixels after masking all thin ink components."""
 crop=np.asarray(crop,dtype=np.uint8);gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
 ink=((cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))>5)&(hsv[:,:,1]<90)).astype(np.uint8)
 background=cv2.dilate(ink,np.ones((3,3),np.uint8))==0
 if not np.any(background):return None
 delta=(np.asarray(bank,dtype=np.float32)-crop.astype(np.float32)[None])/255.;distance=np.sqrt(np.sum(delta*delta,axis=3));scores=np.quantile(distance[:,background],.99,axis=1)
 if exclude is not None:scores[int(exclude)]=np.inf
 return float(np.min(scores))

class FeatureState:
 def __init__(self,params):
  self.p=params;self.current=None;self.age=0;self.observations=0;self.signature=None;self.last_raw=None;self.confidence=0.;self.invalidations=0;self.corrections=0;self.tool_probability=0.;self.reason='unobserved';self.geometry=None;self.reliable_geometry=None;self.tool_valid=False;self.reference_saturation=None;self.background_score=None;self.foreground_occluded=False;self.occlusion_preservations=0;self.reference_settled=False
 def update(self,head,wrist,state,metadata=None):
  digest=hashlib.blake2b(head.tobytes()+wrist.tobytes()+np.asarray(state).tobytes()+str(metadata).encode(),digest_size=12).hexdigest()
  if digest==self.signature:return False
  self.signature=digest;self.observations+=1;self.age+=1
  mask,geometry,spatial=glyph(head,return_spatial=True)
  return self.consume(mask,geometry,tool_features(wrist),spatial,head[76:116,174:214])
 def consume(self,mask,geo,x,spatial=None,current_crop=None):
  """Same causal image validity/shape consumer for fitting and deployment."""
  z=(x-self.p['tool_mean'])/self.p['tool_scale'];score=float(np.clip(z@self.p['tool_coef']+self.p['tool_intercept'],-50,50));self.tool_valid=bool(np.ptp(np.asarray(x)[:160])>0);self.tool_probability=float(1/(1+np.exp(-score))) if self.tool_valid else 0.
  self.last_raw=mask;self.geometry=geo
  if current_crop is not None:
   self.reference_saturation=float(cv2.cvtColor(np.asarray(current_crop,dtype=np.uint8),cv2.COLOR_RGB2HSV)[:,:,1].mean()/255.)
   self.background_score=reference_background_score(current_crop,self.p['reference_background_bank']);self.foreground_occluded=self.reference_saturation>float(self.p['reference_saturation_threshold']) or self.background_score is None or self.background_score>float(self.p['reference_background_threshold'])
  else:self.foreground_occluded=False;self.reference_saturation=None;self.background_score=None
  # Independent current RGB evidence of the demonstrated foreground occluder
  # invalidates a normalized fragment, regardless of its large template margin.
  # This is an observation-validity decision, never a stop/restart motion gate.
  if self.foreground_occluded:self.reason='foreground_occlusion_preserved';self.occlusion_preservations+=1;return True
  if not geo['valid']:self.reason='missing_or_occluded_preserved';return True
  d=shape_dist(mask,self.p['glyph_bank']);classes=self.p['glyph_labels'];per={int(k):float(d[classes==k].min()) for k in np.unique(classes)};ordered=sorted(per,key=per.get);winner=ordered[0];best=per[winner];margin=per[ordered[1]]-best
  reliable=best<=float(self.p['shape_max']) and margin>=float(self.p['shape_margin']);self.confidence=float(np.exp(-best));self.reason='ambiguous_preserved'
  if not reliable:return True
  if self.current is not None and winner!=self.current:self.invalidations+=1;self.corrections+=1
  self.current=winner;self.age=0;self.reliable_geometry=dict(geo);self.reason='reliable_current';self.best_mask=mask.copy();self.best_distance=best;self.margin=margin
  if self.tool_probability>=float(self.p['tool_threshold']):self.reference_settled=True
  return True
 def debug(self):return {'identity':self.current,'age_observations':self.age,'confidence':self.confidence,'source':'current_head' if self.age==0 else 'causal_head_memory','update':self.reason,'observations':self.observations,'tool_probability':self.tool_probability,'tool_valid':self.tool_valid,'geometry':self.reliable_geometry,'current_detection_geometry':self.geometry,'corrections':self.corrections,'invalidations':self.invalidations,'occlusion_preservations':self.occlusion_preservations,'reference_crop_mean_saturation':self.reference_saturation,'source_fitted_foreground_threshold':float(self.p['reference_saturation_threshold']),'foreground_occluded':self.foreground_occluded,'current_board_background_score':self.background_score,'source_fitted_background_threshold':float(self.p['reference_background_threshold']),'reference_settled_by_handoff_evidence':self.reference_settled}

def plan_motion(p,klass,skill,state,last_action=None):
 ci=int(np.argmin(np.abs(p['class_ids']-klass)));ki=SKILLS.index(skill);seq=p['motion'][ci,ki,:int(p['lengths'][ci,ki])].copy()
 delta=np.asarray(state)[:3]-p['entry_states'][ci,ki,:3]
 support=p['entry_support'][ci,ki]
 supported=bool(np.all(np.abs(delta)<=support))
 # A source-supported entry translation carries the whole contact path. This
 # corrects demonstrated entry geometry rather than integrating tracking error.
 if skill=='trace' and supported:seq[:,:3]+=delta
 anchor=last_action if last_action is not None else np.asarray(state)
 offset=np.zeros(16)
 for o in (0,8):offset[o:o+3]=anchor[o:o+3]-seq[0,o:o+3]
 blend=(1-np.linspace(0,1,min(9,len(seq))))**2
 for j,w in enumerate(blend):
  for o in (0,8):seq[j,o:o+3]+=w*offset[o:o+3]
 return unit(seq),{'measured_entry_delta_m':delta.tolist(),'source_supported':supported,'whole_trace_translation_applied':skill=='trace' and supported,'previous_command_used':last_action is not None}

class Policy:
 def __init__(self,bundle_dir):
  self.root=Path(bundle_dir);self.manifest=json.loads((self.root/'manifest.json').read_text())
  for f,h in self.manifest['artifacts'].items():
   if hashlib.sha256((self.root/f).read_bytes()).hexdigest()!=h:raise ValueError('Artifact checksum mismatch: '+f)
  with np.load(self.root/'parameters.npz',allow_pickle=False) as p:self.p={k:p[k] for k in p.files}
  self.reset()
 def reset(self):
  self.features=FeatureState(self.p);self.skill='approach';self.plan=None;self.cursor=0;self.issued=[];self.terminal=False;self.sequence_end=False;self.task_effect='unknown';self.effect_evidence={};self.boundaries=[];self.last_state=None;self.last_action=None;self.trace_identity=None;self.invocation_identity=None;self.pending_transition=False;self.terminal_reason=None;self.plan_count=0;self.reinvocations=0;self.last_observation=None;self.source_identity=None
 def _plan(self,skill,state):
  klass=self.features.current if self.features.current is not None else int(self.p['class_ids'][0])
  if skill=='receive':self.invocation_identity=klass
  elif skill in ('transfer','trace','retract') and self.invocation_identity is not None:klass=self.invocation_identity
  self.plan,self.plan_context=plan_motion(self.p,klass,skill,state,self.last_action);self.cursor=0;self.skill=skill;self.plan_count+=1;self.source_identity=klass
  if skill=='trace':self.trace_identity=klass
 def _verify(self,head,state,skill):
  lower,meta=glyph(head,lower=True)
  if skill in ('trace','retract'):
   geometry_vector=np.array(meta['center']+meta['extent']+[meta['area']]);geometry_supported=bool(meta['valid'] and np.all(geometry_vector>=self.p['lower_geometry_min']) and np.all(geometry_vector<=self.p['lower_geometry_max']))
   if geometry_supported and self.trace_identity is not None:
    labels=self.p['lower_labels'];d=shape_dist(lower,self.p['lower_bank'],self.p['effect_topology_weight']);same=labels==self.trace_identity
    own=float(d[same].min()) if same.any() else 100.;other=float(d[~same].min()) if (~same).any() else 100.
    contour=shape_dist(lower,self.p['lower_bank'],0.);topology=shape_dist(lower,self.p['lower_bank'],1.);contour_identity=int(labels[np.argmin(contour)]);topology_identity=int(labels[np.argmin(topology)]);agreement=contour_identity==topology_identity
    own_limit=float(self.p['effect_class_max'][np.argmin(np.abs(self.p['class_ids']-self.trace_identity))]);other_identity=int(labels[np.argmin(np.where(same,100.,d))]);other_limit=float(self.p['effect_class_max'][np.argmin(np.abs(self.p['class_ids']-other_identity))])
    self.task_effect='unknown' if not agreement else 'supported' if own<=own_limit and own<other else 'contradicted' if other<=other_limit and other+float(self.p['effect_margin'])<own else 'unknown'
    self.effect_evidence={'lower_geometry':meta,'contour_identity':contour_identity,'topology_identity':topology_identity,'complementary_shape_checks_agree':agreement,'intended_class_support_limit':own_limit,'other_class_support_limit':other_limit,'intended_shape_distance':own,'other_shape_distance':other,'observation_source':'current_head','issued_trace_commands':int(sum(b.get('skill')=='trace' for b in self.issued))}
   else:self.task_effect='unknown';self.effect_evidence={'lower_geometry':meta,'reason':'no complete interior ink component in source-supported writing geometry; effect remains unknown','geometry_supported':geometry_supported}
  return {'skill':skill,'task_effect':self.task_effect,'measured_left_xyz':state[:3].tolist(),'issued_count':len(self.issued),'geometry':meta}
 def predict(self,observation,horizon=16):
  get=lambda k,d=None:observation.get(k,d) if hasattr(observation,'get') else getattr(observation,k,d)
  state=np.asarray(get('robot_state'),dtype=float);views=get('rgb_views') or {};head=np.asarray(get('rgb'));wrist=np.asarray(views.get('wrist_2'))
  if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Current measured EE16 required')
  if head.shape!=(240,320,3) or wrist.shape!=(240,320,3):raise ValueError('Head and wrist_2 uint8 current views required')
  self.last_state=state.copy();self.last_observation=(head,wrist);self.features.update(head,wrist,state,(get('timestamp'),get('action_index')))
  if self.terminal:return np.repeat(unit(state)[None,:],horizon,axis=0)
  if self.plan is None:self._plan('approach',state)
  if self.cursor>=len(self.plan):
   prior=self.skill;self.boundaries.append(self._verify(head,state,prior))
   if prior=='approach':
    # Wait with the demonstrated receiving pose until both causal reference and
    # the independently learned wrist-local insertion appearance are supported.
    if self.features.current is None or self.features.tool_probability<float(self.p['tool_threshold']):return np.repeat(self.plan[-1][None,:],horizon,axis=0)
    self._plan('receive',state)
   elif prior=='receive':
    # Closure is measured independently of command. Occluded tool evidence is
    # unknown; a measured open gripper continues the unfinished supported close.
    if state[7]>float(self.p['closed_state_max']):return np.repeat(self.plan[-1][None,:],horizon,axis=0)
    self._plan('transfer',state)
   elif prior=='transfer':self._plan('trace',state)
   elif prior=='trace':self._plan('retract',state)
   else:
    self.sequence_end=True;self.terminal=True;self.terminal_reason='demonstrated_sequence_complete';return np.repeat(self.plan[-1][None,:],horizon,axis=0)
  idx=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
  return self.plan[idx].copy()
 def on_action_issued(self,action):
  if self.terminal:raise RuntimeError('Terminal policy cannot receive newly issued commands')
  a=unit(np.asarray(action));self.issued.append({'action':a.tolist(),'skill':self.skill,'plan_cursor':self.cursor});self.last_action=a.copy()
  if self.plan is not None and self.cursor<len(self.plan):self.cursor+=1
 def get_debug_state(self):
  return {'terminal':bool(self.terminal),'sequence_end':bool(self.sequence_end),'task_effect':self.task_effect,'effect_evidence':self.effect_evidence,'skill':self.skill,'plan_cursor':int(self.cursor),'plan_length':0 if self.plan is None else len(self.plan),'issued_count':len(self.issued),'plan_count':self.plan_count,'feature_state':self.features.debug(),'trace_identity':self.trace_identity,'invocation_identity':self.invocation_identity,'selected_plan_identity':self.source_identity,'terminal_reason':self.terminal_reason,'recent_boundaries':self.boundaries[-5:]}

def load_policy(bundle_dir):return Policy(bundle_dir)
