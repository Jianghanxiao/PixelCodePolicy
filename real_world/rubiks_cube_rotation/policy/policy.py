"""Interpretable, demonstration-fitted colour geometry and committed skill retrieval."""
from pathlib import Path
import hashlib,json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp

SKILLS=['approach','acquire_present','opposing_grasp','base_regrasp','layer_turn','withdraw']
XYZ=np.array([0,1,2,8,9,10]); AXES=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)

def sha(path):
 return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def normalize(a):
 a=np.asarray(a,dtype=float).copy()
 for k in [3,11]:a[...,k:k+4]/=np.maximum(np.linalg.norm(a[...,k:k+4],axis=-1,keepdims=True),1e-12)
 return a

def hsv_vector(rgb):
 hsv=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2HSV).astype(float)
 h=hsv[...,0]*np.pi/90
 return np.stack([np.cos(h),np.sin(h),hsv[...,1]/255,hsv[...,2]/255],-1)

def table_feature(rgb,roi=None,limits=None,alternative='shape'):
 im=np.asarray(rgb,dtype=np.uint8);h,w=im.shape[:2]; hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
 # The unrestricted discovery pass rejects image-border robot components by size/compactness.
 sat=int(limits.get('saturation',80)) if limits else 80
 mask=((hsv[:,:,1]>sat)&(hsv[:,:,2]>35)).astype(np.uint8)
 if roi is None:roi=[int(.12*w),int(.29*h),int(.73*w),int(.88*h)]
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
 x0,y0,x1,y1=map(int,roi); mask[:y0]=0;mask[y1:]=0;mask[:,:x0]=0;mask[:,x1:]=0
 n,lab,st,cen=cv2.connectedComponentsWithStats(mask)
 candidates=[]
 for i in range(1,n):
  x,y,bw,bh,area=map(int,st[i]); solidity=area/max(1,bw*bh)
  if limits:valid=limits['area'][0]<=area<=limits['area'][1] and limits['width'][0]<=bw<=limits['width'][1] and limits['height'][0]<=bh<=limits['height'][1]
  else:valid=40<area<1800 and 8<bw<55 and 6<bh<55
  if not valid:continue
  score=area if alternative=='area' else area*solidity/(1+abs(bw-bh)/max(bw,bh))
  candidates.append((score,x,y,bw,bh,area,solidity,cen[i]))
 if not candidates:return {'valid':False,'source':'current_head','reason':'no supported compact chromatic component'}
 candidates.sort(reverse=True,key=lambda x:x[0]);_,x,y,bw,bh,area,solidity,cent=candidates[0]
 # Bottom and width remain observable when the top face is white; centroid does not.
 u=x+(bw-1)/2;v=y+bh-bw/2
 radius=max(bw,bh)*.66;xa=max(0,int(u-radius));xb=min(w,int(u+radius)+1);ya=max(0,int(v-radius));yb=min(h,int(v+radius)+1)
 patch=cv2.resize(im[ya:yb,xa:xb],(12,12),interpolation=cv2.INTER_AREA)
 corners=np.c_[np.nonzero(lab==int(np.argmax(st[1:,4])+1))[::-1]] if False else None
 f=np.array([u,v,bw,bh,area,solidity],float)
 return {'valid':True,'geometry':f,'patch':hsv_vector(patch).reshape(-1),'bbox':[x,y,bw,bh],'score':float(solidity),'source':'current_head','ambiguous':len(candidates)>1 and candidates[1][0]>.8*candidates[0][0]}

def table_similarity(a,b):
 def vector(v):
  z=np.asarray(v).reshape(-1,4);return np.c_[z[:,:2]*z[:,2,None],z[:,2]].reshape(-1)
 a=vector(a);b=vector(b);return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))

def update_table_memory(old,reference,candidate,model,observation_count,issued_count,events):
 if not candidate.get('valid') or candidate.get('ambiguous'):return old,reference
 similarity=1 if reference is None else table_similarity(candidate['patch'],reference)
 if similarity<model['table_identity_similarity_min']:
  if old:events.append({'type':'preserve_table_through_ambiguous_or_occluded_observation','old_observed_at':old['observed_at'],'new_observed_at':observation_count,'identity_similarity':similarity,'detection_score':candidate['score']})
  return old,reference
 if old and old.get('valid'):
  distance=float(np.linalg.norm(candidate['geometry'][:2]-np.asarray(old['value']['geometry'])[:2]))
  if distance>model['table_update_distance']:events.append({'type':'correct_supported_table_geometry','old_source':old['source'],'old_observed_at':old['observed_at'],'new_observed_at':observation_count,'distance_pixels':distance,'identity_similarity':similarity})
 if reference is None:reference=candidate['patch'].copy()
 return {'value':candidate,'valid':True,'source':'current_head','confidence':float(candidate['score']),'identity_similarity':similarity,'observed_at':observation_count,'age_observations':0,'issued_at':issued_count},reference

def face_feature(rgb,geometry=None):
 """Rigid wrist view: dark four-way face junction, front quadrants and top runs.
 No wrist pixel difference is interpreted as world motion.
 """
 im=np.asarray(rgb,dtype=np.uint8);h,w=im.shape[:2]
 if geometry is None:geometry={'center':[.52*w,.63*h],'spread':[.065*w,.085*h],'roi':[int(.41*w),int(.48*h),int(.64*w),int(.78*h)]}
 cx,cy=geometry['center'];sx,sy=geometry['spread'];x0,y0,x1,y1=map(int,geometry['roi'])
 gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(float);local=cv2.blur(gray,(3,3));quadrants=np.stack([np.roll(np.roll(local,dy,axis=0),dx,axis=1) for dx,dy in [(-5,-5),(5,-5),(-5,5),(5,5)]]);contrast=np.min(quadrants,axis=0)-gray
 yy,xx=np.mgrid[:h,:w];score=contrast*np.exp(-((xx-cx)/sx)**2-((yy-cy)/sy)**2);valid=np.zeros((h,w),bool);valid[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]=True;score[~valid]=-1
 y,x=np.unravel_index(np.argmax(score),score.shape)
 # Store raw sampled pixels; learned role-specific colour models provide semantics.
 vec=hsv_vector(im);front=np.stack([np.median(vec[y+dy-2:y+dy+3,x+dx-2:x+dx+3],axis=(0,1)) for dx,dy in [(-12,-12),(12,-12),(-12,12),(12,12)]])
 rgbrows=np.arange(y-12,max(2,y-73),-1,dtype=int)
 ys=rgbrows[:,None,None]+np.array([-1,0,1])[None,:,None]
 xs=np.r_[np.arange(x-15,x-9),np.arange(x+9,x+15)][None,None,:]
 rows=np.median(vec[ys,xs],axis=(1,2))
 bx=np.r_[np.arange(max(0,x-49),max(1,x-41)),np.arange(min(w-1,x+41),min(w,x+49))][None,None,:]
 background=np.median(vec[ys,bx],axis=(1,2))
 return {'valid':bool(score[y,x]>0),'center':np.array([x,y],float),'contrast':float(contrast[y,x]),'weighted_contrast':float(score[y,x]),'front':front,'rows':np.array(rows),'row_y':np.array(rgbrows),'background_rows':np.array(background),'source':'current_wrist_1'}

def colour_vector_rgb(v):
 v=np.asarray(v);h=(np.arctan2(v[...,1],v[...,0])*90/np.pi)%180
 hsv=np.stack([h,v[...,2]*255,v[...,3]*255],-1).clip(0,255).astype(np.uint8)
 return cv2.cvtColor(hsv.reshape(1,-1,3),cv2.COLOR_HSV2RGB).reshape(v.shape[:-1]+(3,)).astype(float)/255

def colour_distance(v,centres,scale):
 v=np.asarray(v);centres=np.asarray(centres);scale=np.asarray(scale)
 d=np.sum(((v[...,None,:]-centres)/scale)**2,axis=-1)
 d[...,5]=((v[...,2]-centres[5,2])/scale[2])**2
 return d

def face_colour_roles(raw,model,geometric=False,forced_start=None):
 centres=np.asarray(model['colour_centres']);scale=np.asarray(model['colour_scale']);front_raw=np.median(raw['front'],0);fd=colour_distance(raw['front'],centres,scale);fl=fd.argmin(-1);front=int(np.bincount(fl,minlength=6).argmax())
 delta=(raw['rows']-front_raw)/scale
 if front_raw[2]<model.get('white_saturation_upper',.4):delta[:,:2]=0
 cross=np.sum(delta[:,:3]**2,axis=1)>model.get('front_distance_max',9);start=None
 for ii in range(len(cross)-2):
  if np.all(cross[ii:ii+3]):start=ii;break
 if forced_start is not None:start=int(forced_start);geometric=True
 labels=colour_distance(raw['rows'],centres,scale).argmin(-1);runs=[]
 for i,ll in enumerate(labels):
  if geometric and start is not None and i<start:continue
  if not runs or runs[-1][0]!=int(ll):runs.append([int(ll),[i]])
  else:runs[-1][1].append(i)
 merged=[]
 for ll,idx in runs:
  if len(idx)<model['short_run']:continue
  if merged and merged[-1][0]==ll:merged[-1][1]+=idx
  else:merged.append([ll,idx])
 merged=[v for v in merged if len(v[1])>=model['colour_run']]
 if (not geometric or start is None) and merged and merged[0][0]==front:merged=merged[1:]
 if not merged:return None,merged,front,fl,start
 near=np.median(raw['rows'][merged[0][1]],0);far=np.median(raw['rows'][merged[1][1]],0) if len(merged)>1 else near
 return np.stack([front_raw,near,far]),merged,front,fl,start

def face_role_candidates(raw,model):
 out=[]
 for geometric,label in [(False,'ordered_colour_runs'),(True,'front_boundary_colour_runs')]:
  roles,runs,_,_,_=face_colour_roles(raw,model,geometric=geometric)
  if roles is not None:out.append((roles,runs,label))
 for gap in model.get('front_gap_candidates',[]):
  roles,runs,_,_,_=face_colour_roles(raw,model,forced_start=int(gap)-12)
  if roles is not None:out.append((roles,runs,'supported_front_gap_'+str(gap)))
 return out

def face_semantics(raw,model):
 if not raw.get('valid'):return {'valid':False,'reason':'junction missing','mode':0,'effect':'unknown'}
 centres=np.asarray(model['colour_centres']);scale=np.asarray(model['colour_scale']);raw_roles,merged,front,fl,start=face_colour_roles(raw,model)
 if raw_roles is None:return {'valid':False,'reason':'top surface missing','mode':0,'effect':'unknown','front':front}
 near=int(merged[0][0]);far=int(merged[1][0]) if len(merged)>1 else None;near_raw=raw_roles[1];far_raw=raw_roles[2] if len(merged)>1 else None
 # Goal evidence uses the raw ordered visible top region, independently of the
 # mode-matching hypothesis below. A short near strip cannot stand for both parts.
 effect_region=merged[0];effect_extent=len(effect_region[1]);effect_colour=int(effect_region[0])
 # Locate the top/front colour boundary relative to the detected four-way
 # face junction. Sample the near/far top strips in that camera frame; printed
 # marks, white hue noise and background runs do not define world geometry.
 effect_dist=float('inf');top_samples=None;top_visibility=0
 if start is not None and start+21<len(raw['rows']):
  near_effect=np.median(raw['rows'][start+3:start+9],0);far_effect=np.median(raw['rows'][start+15:start+21],0)
  white=model.get('white_saturation_upper',.4)
  if near_effect[2]<white and far_effect[2]<white:effect_dist=float(abs(near_effect[2]-far_effect[2]))
  elif near_effect[2]<white or far_effect[2]<white:effect_dist=float(2*abs(near_effect[2]-far_effect[2]))
  else:effect_dist=float(np.linalg.norm(near_effect[:2]-far_effect[:2])+.2*abs(near_effect[2]-far_effect[2]))
  bg=np.median(raw.get('background_rows',raw['rows'])[start+15:start+21],0);top_visibility=float(np.linalg.norm(far_effect[:2]*far_effect[2]-bg[:2]*bg[2]));top_samples={'front_to_top_start_row':int(raw['row_y'][start]),'near':near_effect.tolist(),'far':far_effect.tolist(),'source':'current wrist top-strip geometry'}
 front_vectors=np.c_[raw['front'][:,:2]*raw['front'][:,2,None],raw['front'][:,2]];frontspread=float(np.max(np.linalg.norm(front_vectors-np.median(front_vectors,0),axis=1)))
 reasons=[]
 if raw['contrast']<model['contrast_min']:reasons.append('weak junction')
 if frontspread>model['front_spread_max']:reasons.append('front quadrants inconsistent')
 raw_roles=np.stack([np.median(raw['front'],0),near_raw,far_raw if far_raw is not None else near_raw])
 triples=np.asarray(model['valid_triples'],int);modes=np.asarray(model['triple_modes'],int);means=np.asarray(model['role_means']);var=np.asarray(model['role_var'])
 role_candidates=face_role_candidates(raw,model)
 candidate_cost=[]
 for roles0,_,_ in role_candidates:
  c0=np.zeros(len(triples));first_role=0
  if 'front_rgb_means' in model:
   c0+=np.sum((colour_vector_rgb(roles0[0])-np.asarray(model['front_rgb_means'])[triples[:,0]])**2/np.asarray(model['front_rgb_variance']),axis=1);first_role=1
  for role in range(first_role,3):c0+=np.sum((roles0[role]-means[role,triples[:,role]])**2/var[role,triples[:,role]],axis=1)
  candidate_cost.append(c0)
 candidate_cost=np.array(candidate_cost);best_hypothesis=int(np.argmin(candidate_cost.min(1)));cost=np.min(candidate_cost,axis=0);raw_roles,merged,representation=role_candidates[best_hypothesis];near=merged[0][0];far=merged[1][0] if len(merged)>1 else None;far_raw=raw_roles[2] if far is not None else None
 order=np.argsort(cost);best=int(order[0]);opposite=cost[modes!=modes[best]];margin=float(opposite.min()-cost[best]) if len(opposite) else 0
 mode=int(modes[best]);semantic_triple=triples[best].tolist()
 if far_raw is None:reasons.append('far top run unavailable')
 # Observation support, rather than score magnitude alone, governs consumers.
 supported=not reasons and float(cost[best])<=model['semantic_cost_max'] and margin>=model['mode_margin_min']
 effect='unknown'
 if raw['contrast']>=model['contrast_min'] and frontspread<=model['front_spread_max'] and top_visibility>=model.get('top_visibility_min',0):
  if effect_dist<=model['uniform_effect_max']:effect='uniform_top'
  elif effect_dist>=model['split_effect_min'] and np.isfinite(effect_dist):effect='split_top'
 # The complete same-colour top region must extend beyond every fitted split
 # near-part extent. This is a goal-geometry condition, never a mode-confidence
 # exception. Missing/ambiguous part coverage stays unknown and permits nominal
 # continuation. Background following a complete visible top is not a top part.
 effect_identity_supported=effect_extent>model.get('effect_run_threshold',float('inf'))
 if effect=='uniform_top' and not effect_identity_supported:effect='unknown'
 effect_support={'source':'raw ordered top-region identity, independent of mode inference','colour':effect_colour,'observed_extent_rows':effect_extent,'split_part_extent_max':model.get('effect_run_threshold'),'complete_region_supported':bool(effect_identity_supported),'visible':bool(top_visibility>=model.get('top_visibility_min',0)),'front_consistent':bool(not reasons)}
 return {'valid':not reasons,'mode':mode,'mode_supported':bool(supported),'margin':margin,'semantic_cost':float(cost[best]),'mode_costs':{str(mm):float(np.min(cost[modes==mm])) for mm in [-1,1]},'role_representation':representation,'triple':semantic_triple,'raw_triple':[front,near,far],'effect':effect,'effect_distance':effect_dist,'effect_support':effect_support,'top_samples':top_samples,'top_visibility':top_visibility,'front':front,'center':raw['center'].tolist(),'contrast':raw['contrast'],'front_spread':frontspread,'first_top_run_length':len(merged[0][1]),'second_top_run_length':len(merged[1][1]) if len(merged)>1 else 0,'top_run_labels':[v[0] for v in merged],'reasons':reasons,'source':'current_wrist_1'}

def calibration_vector(table,face,state,kind):
 geom=np.asarray(table.get('geometry',np.zeros(6)),float)
 if kind=='table':return geom[:4]
 s=np.asarray(state,float);q=Rotation.from_quat(s[[12,13,14,11]]).as_rotvec()
 f=np.r_[np.asarray(face.get('center',[166,150]),float),face.get('contrast',0),q,s[8:11]]
 if kind=='wrist':return f
 return np.r_[geom[:4],f]

def regress(model,x):
 X=(np.asarray(x)-np.asarray(model['mean']))/np.asarray(model['scale']);return np.r_[1,X]@np.asarray(model['coef'])

def interp_actions(a,length):
 a=normalize(a);length=int(length)
 if len(a)==length:return a.copy()
 times=np.linspace(0,len(a)-1,length);lo=np.floor(times).astype(int);hi=np.minimum(lo+1,len(a)-1);u=times-lo;out=a[lo]*(1-u[:,None])+a[hi]*u[:,None]
 for k in [3,11]:
  q=a[:,k:k+4][:,[1,2,3,0]];out[:,k:k+4]=Slerp(np.arange(len(a)),Rotation.from_quat(q))(times).as_quat()[:,[3,0,1,2]] if len(a)>1 else a[0,k:k+4]
 return normalize(out)

class Policy:
 def __init__(self,bundle_dir):
  self.root=Path(bundle_dir);self.manifest=json.loads((self.root/'manifest.json').read_text())
  for name,digest in self.manifest['artifacts'].items():
   if sha(self.root/name)!=digest:raise ValueError('Artifact hash mismatch: '+name)
  self.model=json.loads((self.root/'model.json').read_text());self.bank=np.load(self.root/'bank.npz',allow_pickle=False);self.reset()
 def reset(self):
  self.terminal=False;self.sequence_end=False;self.skill=0;self.plan=None;self.plan_progress=0;self.issued=[];self.issued_count=0;self.decision_count=0;self.observation_count=0;self.packet=None;self.features={};self.source=None;self.interaction_source=None;self.mode=None;self.mode_provenance=None;self.boundaries=[];self.effects=[];self.end_wait=0;self.last_state=None;self.last_action=None;self.last_rgb=None;self.task_effect='unknown';self.end_reason=None;self.reinvocations=[];self.plan_metadata=None;self.current_face_raw=None;self.current_face=None;self.current_table=None;self.skill_issued_budget={};self.boundary_wait=0;self.last_boundary_observation=None;self.uncertain_mode=False;self.table_identity_patch=None;self.feature_update_events=[]
 def _update(self,observation):
  def get(k,d=None):return observation.get(k,d) if hasattr(observation,'get') else getattr(observation,k,d)
  state=get('robot_state',None)
  if state is None:raise ValueError('Current measured robot_state is required')
  state=normalize(np.asarray(state,float))
  if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Measured EE16 must be finite')
  rgb=get('rgb');views=get('rgb_views') or {}
  if rgb is None or 'wrist_1' not in views:raise ValueError('head and wrist_1 current RGB are required')
  rgb=np.asarray(rgb,dtype=np.uint8);wrist=np.asarray(views['wrist_1'],dtype=np.uint8)
  digest=hashlib.blake2b(rgb.tobytes()+wrist.tobytes()+state.tobytes()+str((get('timestamp'),get('action_index'))).encode(),digest_size=16).hexdigest()
  self.last_state=state;self.last_rgb=rgb
  if digest==self.packet:return
  self.packet=digest;self.observation_count+=1
  table=table_feature(rgb,self.model['table_roi'],self.model['table_limits'],self.model['recipe']['table_feature'])
  face_raw=face_feature(wrist,self.model['face_geometry']);face=face_semantics(face_raw,self.model['face_model'])
  for f in self.features.values():f['age_observations']=self.observation_count-f['observed_at']
  # Table geometry is valid only before object acquisition. Uncertain current detections
  # preserve historical geometry, with its original timestamp/source/confidence.
  if self.skill<=1:
   feature,self.table_identity_patch=update_table_memory(self.features.get('table'),self.table_identity_patch,table,self.model,self.observation_count,self.issued_count,self.feature_update_events)
   if feature is not None:self.features['table']=feature
  if self.skill>=2 and 'table' in self.features:self.features['table']['valid']=False;self.features['table']['invalidated_by']='object acquired; table geometry no longer a contact reference'
  self.current_face_raw=face_raw;self.current_face=face;self.current_table=table
  if face.get('valid'):
   self.features['face']={'value':face,'valid':True,'source':'current_wrist_1','confidence':float(face.get('margin',0)),'observed_at':self.observation_count,'age_observations':0,'issued_at':self.issued_count}
  orientation_bank=np.asarray(self.model.get('mode_right_orientation_wxyz',[]));orientation_supported=True
  if len(orientation_bank):
   angle=np.degrees(2*np.arccos(np.clip(np.abs(orientation_bank@state[11:15]),0,1)));orientation_supported=bool(np.min(angle)<=self.model['mode_right_orientation_support_deg'])
  face['orientation_applicable']=orientation_supported
  if not orientation_supported:face['mode_supported']=False
  if self.skill in [1,2] and face.get('mode_supported') and len(face.get('top_run_labels',[]))>=2:
   self.features['mode']={'value':face['mode'],'valid':True,'source':'current_wrist_1_colour_relation','confidence':face['margin'],'observed_at':self.observation_count,'age_observations':0,'issued_at':self.issued_count,'triple':face['triple']}
  if self.skill>=4 and 'mode' in self.features:self.features['mode']['valid']=False;self.features['mode']['invalidated_by']='layer interaction changes colour relation'
  self.task_effect=face.get('effect','unknown') if self.skill>=4 else 'unknown'
 def _source_candidates(self):
  b=self.bank['bounds'];ids=np.arange(len(b));state=self.last_state;stage=self.skill;mode=None;self.uncertain_mode=False
  if stage>=3 and self.interaction_source is not None:ids=np.array([self.interaction_source],dtype=int)
  if stage>=2:
   mode=self.mode
   if stage==2:
    fresh=self.features.get('mode')
    if fresh and fresh['valid']:
     mode=int(fresh['value']);self.mode_provenance={k:v for k,v in fresh.items() if k!='value'}
    elif self.current_face.get('mode_supported'):
     mode=int(self.current_face['mode']);self.mode_provenance={'source':'current_wrist_1','confidence':self.current_face['margin'],'certainty':'supported'}
    else:
     # An uncertain detector does not establish a categorical identity. Both source
     # modes remain eligible; geometry and soft evidence rank them, with unknown
     # certainty retained at the action consumer and subsequent effect checks.
     mode=None;self.uncertain_mode=True;self.mode_provenance={'source':'current_colour_relation_and_entry_geometry','confidence':self.current_face.get('margin',0),'certainty':'unknown','candidate_modes':[-1,1],'hard_mode_filter':False}
    self.mode=mode
   if mode in [-1,1]:ids=ids[self.bank['modes'][ids]==mode]
  entry=self.bank['entry_states'][ids,stage];dist=np.sum(((entry[:,XYZ]-state[XYZ])/np.asarray(self.model['state_scale']))**2,axis=1)
  if stage>=2 and self.uncertain_mode and self.current_face.get('mode_costs'):
   costs=self.current_face['mode_costs'];low=min(costs.values());dist+=np.array([costs[str(int(self.bank['modes'][ii]))]-low for ii in ids]);self.mode_provenance['soft_mode_costs']=costs
  if stage<=1:
   table=self.features.get('table')
   if table and table['valid']:
    target=regress(self.model['calibrators']['table'],calibration_vector(table['value'],self.current_face_raw,state,'table'))
    dist=np.sum(((self.bank['grasp_targets'][ids]-target)/np.asarray(self.model['grasp_scale']))**2,axis=1)
  if stage>=2 and self.source is not None:dist+=np.where(ids==self.source,0,self.model['recipe']['source_switch_penalty'])
  chosen=int(ids[np.argmin(dist)])
  if stage==2:self.interaction_source=chosen
  if stage>=2 and self.mode is None:
   self.mode=int(self.bank['modes'][chosen]);self.mode_provenance['selected_source_mode']=self.mode;self.mode_provenance['eligible_source_count']=int(len(ids))
  return chosen,float(np.min(dist))
 def _make_plan(self):
  i,support=self._source_candidates();self.source=i;b=self.bank['bounds'][i];a=self.bank['actions'][int(b[self.skill]):int(b[self.skill+1])].copy();entry=self.bank['entry_states'][i,self.skill];state=self.last_state
  n=len(a);u=np.linspace(0,1,n);self.plan_metadata={'source_id':self.model['episodes'][i]['id'],'source_index':i,'source_rows':[int(b[self.skill]-self.bank['offsets'][i]),int(b[self.skill+1]-self.bank['offsets'][i])],'support_distance':support,'entry_observation':self.observation_count,'entry_issued':self.issued_count,'entry_measured':state.tolist(),'mode':self.mode,'skill':SKILLS[self.skill]}
  if self.skill<=1:
   table=self.features.get('table');kind='table'
   target=self.bank['grasp_targets'][i].copy()
   if table and table['valid']:
    if self.skill==1 and self.current_face_raw.get('valid'):kind=self.model['recipe']['grasp_calibrator']
    target=regress(self.model['calibrators'][kind],calibration_vector(table['value'],self.current_face_raw,state,kind))
    if kind!='table':target+=state[8:11]
   delta=target-self.bank['grasp_targets'][i]
   rc=int(self.bank['grasp_rows'][i]-b[self.skill]);rc=max(0,min(n-1,rc))
   if self.skill==0:weight=u
   else:
    weight=np.maximum(0,1-(np.arange(n)-rc)/max(1,n-1-rc));weight[:rc+1]=np.linspace(0,1,rc+1) if rc>0 else 1
   a[:,8:11]+=weight[:,None]*delta
   for arm in [0,8]:
    d=state[arm:arm+3]-entry[arm:arm+3];fade=np.maximum(0,1-u*4) if self.skill==0 else np.maximum(0,1-np.arange(n)/max(1,rc));a[:,arm:arm+3]+=fade[:,None]*d
   self.plan_metadata['grasp_target']=target.tolist();self.plan_metadata['grasp_calibrator']=kind
  else:
   # The source selected at opposing-grasp entry remains committed until release.
   # The currently holding arm defines the object reference at each fresh entry.
   anchor=0 if self.skill==3 else 8;other=8 if anchor==0 else 0
   delta=state[anchor:anchor+3]-entry[anchor:anchor+3]
   residual=state[other:other+3]-entry[other:other+3]-delta
   for arm in [0,8]:a[:,arm:arm+3]+=delta
   if self.skill==2:
    fade=np.maximum(0,1-2*u);a[:,other:other+3]+=fade[:,None]*residual
    transport='free approach entry offset fades before opposing contact'
   elif self.skill==4:
    entry_correction=Rotation.from_quat(state[3:7][[1,2,3,0]])*Rotation.from_quat(entry[3:7][[1,2,3,0]]).inv();left_rotation=entry_correction*Rotation.from_quat(a[:,3:7][:,[1,2,3,0]]);relative=left_rotation*left_rotation[0].inv();a[:,:3]+=relative.apply(np.repeat(residual[None],n,axis=0));fade=np.ones(n)
    transport='preserve measured left grasp offset in the rotating source tool frame'
   else:
    gripcol=other+7;g=a[:,gripcol];opened=np.maximum.accumulate(g);span=float(np.max(g)-g[0]);fade=1-(opened-g[0])/span if span>1e-8 else np.ones(n);a[:,other:other+3]+=fade[:,None]*residual
    transport='preserve held geometry until source gripper opening permits reference change'
   for k in [3,11]:
    correction_weight=np.ones(n) if self.skill in [3,4] or k==anchor+3 else fade
    r=Rotation.from_quat(state[k:k+4][[1,2,3,0]])*Rotation.from_quat(entry[k:k+4][[1,2,3,0]]).inv();rv=r.as_rotvec();corr=Rotation.from_rotvec(correction_weight[:,None]*rv)
    a[:,k:k+4]=(corr*Rotation.from_quat(a[:,k:k+4][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
   self.plan_metadata.update(shared_translation=delta.tolist(),holding_reference='left' if anchor==0 else 'right',grasp_offset_transport=transport,entry_other_arm_residual=residual.tolist(),committed_interaction_source=self.interaction_source)
  source_end=int(b[self.skill+1]-1);expected=self.bank['states'][source_end,XYZ]+a[-1,XYZ]-self.bank['actions'][source_end,XYZ];self.plan_metadata['expected_end_measured_xyz']=expected.tolist()
  expected_quats=[]
  for k in [3,11]:
   change=Rotation.from_quat(a[-1,k:k+4][[1,2,3,0]])*Rotation.from_quat(self.bank['actions'][source_end,k:k+4][[1,2,3,0]]).inv();expected_r=change*Rotation.from_quat(self.bank['states'][source_end,k:k+4][[1,2,3,0]]);expected_quats.append(expected_r.as_quat()[[3,0,1,2]].tolist())
  self.plan_metadata['expected_end_measured_wxyz']=expected_quats
  self.plan=normalize(a);self.plan_progress=0;self.end_wait=0;self.plan_metadata['committed_length']=n;self.plan_metadata['plan_sha256']=hashlib.sha256(self.plan.tobytes()).hexdigest()
 def _boundary(self):
  face=self.current_face;effect=face.get('effect','unknown');state=self.last_state;source=self.source;end=int(self.bank['bounds'][source,self.skill+1]-1);end_measured=self.bank['states'][end]
  error=float(np.linalg.norm(state[XYZ]-end_measured[XYZ]));evidence={'skill':SKILLS[self.skill],'issued_progress':self.plan_progress,'plan_length':len(self.plan),'measured_state_source':'current_robot_state','raw_measured_source_end_distance_m':error,'visual_effect':effect,'visual_source':'current_wrist_1','effect_observation':self.observation_count,'mode_provenance':self.mode_provenance,'actual_issued':self.issued_count}
  if self.skill==1:evidence['meaningful_effect']='cube face present after pickup' if face.get('valid') else 'unknown'
  elif self.skill==2:evidence['meaningful_effect']='opposing grasp geometry supported' if face.get('valid') and state[7]<=self.model['left_grasp_upper'] else 'unknown'
  elif self.skill==3:evidence['meaningful_effect']='right regrasp measured closure' if state[15]<=self.model['right_grasp_upper'] else 'unknown'
  elif self.skill==4:evidence['meaningful_effect']=effect
  elif self.skill==5:evidence['meaningful_effect']=effect
  else:evidence['meaningful_effect']='approach complete; contact remains unverified'
  # A reliable already-uniform top removes an unnecessary new turn at its valid entry.
  # Unknown/temporary occlusion does not interrupt committed nominal motion.
  expected=end_measured.copy()
  expected[XYZ]=np.asarray(self.plan_metadata['expected_end_measured_xyz'])
  pose_error=np.array([np.linalg.norm(state[k:k+3]-expected[k:k+3]) for k in [0,8]])
  pose_limit=np.asarray(self.model['attainment_xyz_limit']);pose_limit=pose_limit[self.skill] if pose_limit.ndim==2 else pose_limit
  rotation_error=[]
  for arm,k in enumerate([3,11]):
   actual_r=Rotation.from_quat(state[k:k+4][[1,2,3,0]]);expected_r=Rotation.from_quat(np.asarray(self.plan_metadata['expected_end_measured_wxyz'][arm])[[1,2,3,0]]);rotation_error.append(float(np.degrees((actual_r*expected_r.inv()).magnitude())))
  # Before opposing contact only the right arm approaches/acquires the cube.
  # Left parking orientation is incidental; both orientations matter once the
  # left arm participates in opposing grasp, holder regrasp and layer turning.
  rotation_applicable=np.array([self.skill>=2,True],dtype=bool)
  rotation_limit=np.asarray(self.model['attainment_so3_limit_deg'][self.skill]);rotation_contradiction=self.skill<=4 and bool(np.any((np.asarray(rotation_error)>rotation_limit)&rotation_applicable))
  # The free arm's precontact position is incidental for the same reason as
  # its orientation; both arm poses remain relevant once contact begins.
  gross_unattained=bool(np.any((pose_error>pose_limit)&rotation_applicable)) or rotation_contradiction
  evidence.update(measured_expected_end_so3_error_deg=rotation_error,demonstrated_attainment_so3_limit_deg=rotation_limit.tolist(),orientation_task_relevant_arms=['left' if i==0 else 'right' for i in np.flatnonzero(rotation_applicable)],rotation_contradiction=rotation_contradiction)
  grip_contradiction=(self.skill==2 and state[7]>self.model.get('left_open_lower',.7)) or (self.skill==3 and state[15]>self.model.get('right_open_lower',.65))
  evidence['position_task_relevant_arms']=['left' if i==0 else 'right' for i in np.flatnonzero(rotation_applicable)];evidence['measured_expected_end_xyz_error_m']=pose_error.tolist();evidence['demonstrated_attainment_xyz_limit_m']=pose_limit.tolist();evidence['gross_measured_contradiction']=gross_unattained;evidence['grasp_contradiction']=bool(grip_contradiction)
  if gross_unattained or grip_contradiction:
   # These conditions have measured support independent of image availability.
   # Missing visual evidence by itself never enters this branch.
   used=self.skill_issued_budget.get(self.skill,0);budget=int(self.model.get('skill_execution_budgets',[300]*6)[self.skill]);evidence['used_commands']=used;evidence['demonstrated_execution_budget']=budget
   start=self.bank['entry_states'][source,self.skill];entry_error=np.linalg.norm((state[XYZ]-start[XYZ])/np.asarray(self.model['state_scale']))
   entry_rotation_error=[]
   for k in [3,11]:entry_rotation_error.append(float(np.degrees((Rotation.from_quat(state[k:k+4][[1,2,3,0]])*Rotation.from_quat(start[k:k+4][[1,2,3,0]]).inv()).magnitude())))
   rotation_entry_supported=bool(np.all(np.asarray(entry_rotation_error)<=np.asarray(self.model['entry_reinvoke_so3_limit_deg'][self.skill])))
   entry_grips=self.bank['entry_states'][:,self.skill,:][:,[7,15]];grip_min=np.min(entry_grips,axis=0);grip_max=np.max(entry_grips,axis=0)
   grip_entry_supported=(state[7]>=grip_min[0] and state[15]<=grip_max[1]) if self.skill==2 else (state[7]<=grip_max[0]) if self.skill==3 else (state[7]<=grip_max[0] and state[15]<=grip_max[1])
   evidence['reinvoke_gripper_support']={'source':'fitted measured entries of this skill; pickup and regrasp widths remain distinct','minimum':grip_min.tolist(),'maximum':grip_max.tolist(),'applicable':bool(grip_entry_supported)}
   valid_reentry=self.skill in [2,3,4] and entry_error<=self.model.get('entry_reinvoke_support',0) and rotation_entry_supported and grip_entry_supported and face.get('valid') and face.get('effect')=='split_top'
   if valid_reentry and used+len(self.plan)<=budget:
    self.reinvocations.append({'skill':SKILLS[self.skill],'source':'reliable measured contradiction at a supported fresh entry','feature_observation':self.observation_count,'entry_error':float(entry_error),'preserved_issued':self.issued_count,'old_plan_sha256':self.plan_metadata['plan_sha256']});self.effects.append(evidence);self.plan=None;self.plan_progress=0;return
   if used<budget:
    self.effects.append(dict(evidence,decision='continue unfinished motion by holding committed end target; no progress reset'));return
   self.effects.append(dict(evidence,decision='end unresolved after demonstrated execution support exhausted'));self.terminal=True;self.sequence_end=False;self.task_effect='unknown';self.end_reason='reliable_measured_contradiction_unresolved';return
  # A visible still-split top after withdrawal contradicts the inferred visual goal.
  # Request an unresolved end; no unsupported extra layer turn is invented.
  if self.skill==5 and effect=='split_top':
   self.effects.append(dict(evidence,decision='goal contradiction; unsupported recovery not invented'));self.terminal=True;self.sequence_end=False;self.task_effect='split_top';self.end_reason='fresh_visual_goal_contradiction';return
  self.effects.append(evidence);self.boundaries.append({'from':SKILLS[self.skill],'decision_observation':self.observation_count,'issued':self.issued_count,'evidence':evidence})
  self.skill+=1;self.plan=None;self.plan_progress=0
  if self.skill>=len(SKILLS):self.sequence_end=True;self.terminal=True;self.task_effect=effect;self.end_reason='complete_demonstrated_sequence';return
  if self.skill==2 and effect=='uniform_top':
   self.terminal=True;self.sequence_end=False;self.task_effect=effect;self.end_reason='fresh_goal_evidence_after_acquisition';self.boundaries[-1]['selected_next']='terminal';self.boundaries[-1]['reason']='fresh supported uniform top at the valid interaction entry'
  else:self.boundaries[-1]['selected_next']=SKILLS[self.skill]
 def predict(self,observation,horizon=16):
  if int(horizon)<1:raise ValueError('horizon must be positive')
  self._update(observation);self.decision_count+=1
  if self.terminal:return np.repeat(self.last_state[None],int(horizon),0)
  if self.plan is not None and self.plan_progress>=len(self.plan):self._boundary()
  if self.terminal:return np.repeat(self.last_state[None],int(horizon),0)
  if self.plan is None:
   if self.skill<=1 and not self.features.get('table',{}).get('valid',False):return np.repeat(self.last_state[None],int(horizon),0)
   self._make_plan()
  idx=np.minimum(self.plan_progress+np.arange(int(horizon)),len(self.plan)-1)
  return self.plan[idx].copy()
 def on_action_issued(self,action):
  a=np.asarray(action,dtype=float).copy()
  if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Issued target must be finite EE16')
  self.issued.append(a.copy());self.last_action=a.copy();self.issued_count+=1
  if self.plan is not None:
   self.plan_progress=min(len(self.plan),self.plan_progress+1);self.skill_issued_budget[self.skill]=self.skill_issued_budget.get(self.skill,0)+1
 def get_debug_state(self):
  def safe(v):
   if isinstance(v,np.ndarray):return v.tolist()
   if isinstance(v,(np.integer,np.floating)):return v.item()
   if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
   if isinstance(v,(list,tuple)):return [safe(x) for x in v]
   if isinstance(v,float) and not np.isfinite(v):return None
   return v
  return safe({'terminal':bool(self.terminal),'sequence_end':self.sequence_end,'task_effect':self.task_effect,'end_reason':self.end_reason,'skill':SKILLS[self.skill] if self.skill<len(SKILLS) else 'sequence_end','issued_count':self.issued_count,'decision_count':self.decision_count,'observation_count':self.observation_count,'plan_progress':self.plan_progress,'plan_length':0 if self.plan is None else len(self.plan),'plan':getattr(self,'plan_metadata',None),'mode':self.mode,'committed_interaction_source':self.interaction_source,'mode_provenance':self.mode_provenance,'features':self.features,'current_face':getattr(self,'current_face',None),'boundaries':self.boundaries,'effects':self.effects,'reinvocations':self.reinvocations,'feature_update_events':self.feature_update_events,'issued_tail':[x.tolist() for x in self.issued[-16:]],'measured_state':None if self.last_state is None else self.last_state.tolist()})

def load_policy(bundle_dir):return Policy(bundle_dir)
