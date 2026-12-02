"""Temporal, character-free ink geometry. No fonts, labels or motion templates."""
import hashlib
import numpy as np
import cv2
REF=(76,116,174,214)
LOWER=(113,179,165,235)

def ink(image,region=REF):
 y0,y1,x0,x1=region;rgb=np.asarray(image)[y0:y1,x0:x1];g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
 bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))
 mask=((bh>5)&(hsv[:,:,1]<90)).astype(np.uint8)
 # Keep every interior thin component, including dots and disconnected strokes.
 n,cc,stats,_=cv2.connectedComponentsWithStats(mask,8);out=np.zeros_like(mask)
 for j in range(1,n):
  x,y,w,h,a=stats[j]
  if a>=2 and w<mask.shape[1] and h<mask.shape[0] and a<.45*mask.size:out[cc==j]=1
 return out

def thin(mask):
 a=np.pad(np.asarray(mask,dtype=np.uint8),1)
 for _ in range(100):
  changed=False
  for phase in (0,1):
   p=[a[:-2,1:-1],a[:-2,2:],a[1:-1,2:],a[2:,2:],a[2:,1:-1],a[2:,:-2],a[1:-1,:-2],a[:-2,:-2]]
   n=sum(p);s=sum((p[j]==0)&(p[(j+1)%8]>0) for j in range(8));c=a[1:-1,1:-1]
   if phase==0:gate=(p[0]*p[2]*p[4]==0)&(p[2]*p[4]*p[6]==0)
   else:gate=(p[0]*p[2]*p[6]==0)&(p[0]*p[4]*p[6]==0)
   remove=(c>0)&(n>=2)&(n<=6)&(s==1)&gate
   if remove.any():c[remove]=0;changed=True
  if not changed:break
 return a[1:-1,1:-1]

def paths_from_mask(mask,birth,tip_samples=(),birth_lower=None):
 """Cover every skeleton edge; temporal orientation, explicit lifts at uncertain joins."""
 sk=thin(mask);ys,xs=np.where(sk);nodes=set(zip(ys.tolist(),xs.tolist()));adj={p:set() for p in nodes}
 for y,x in nodes:
  for dy in (-1,0,1):
   for dx in (-1,0,1):
    q=(y+dy,x+dx)
    if q==(y,x) or q not in nodes:continue
    if dy and dx and ((y,x+dx) in nodes or (y+dy,x) in nodes):continue
    adj[(y,x)].add(q)
 edges={tuple(sorted((p,q))) for p in nodes for q in adj[p]};original=len(edges);chains=[]
 while edges:
  possible={p for edge in edges for p in edge};ends=[p for p in possible if sum(tuple(sorted((p,q))) in edges for q in adj[p])!=2]
  start=min(ends or list(possible),key=lambda p:(birth[p],p))
  path=[start];p=start
  while True:
   opts=[q for q in adj[p] if tuple(sorted((p,q))) in edges]
   if not opts:break
   q=min(opts,key=lambda q:(birth[q],q));edges.remove(tuple(sorted((p,q))));path.append(q);p=q
   if p==start or len(adj[p])!=2:break
  if len(path)>1:chains.append(path)
 for p in nodes:
  if not adj[p]:chains.append([p])
 ordered=[]
 if birth_lower is None:birth_lower=birth.copy()
 for chain in chains:
  ts=np.array([birth[p] for p in chain]);ls=np.array([birth_lower[p] for p in chain]);valid=np.isfinite(ts)&np.isfinite(ls);finite=ts[valid];low=ls[valid];when=float(np.median(finite)) if len(finite) else None
  # Only qualified, locally observable ink events can order/orient a chain.
  # A visible reveal after a gap bounds appearance; it never invents hidden
  # order. Optional tip cues are hints and cannot turn ambiguity into certainty.
  reverse=False;direction_known=False;orient='qualified_appearance_direction_unknown'
  if valid[0] and valid[-1]:
   if ts[0]<ls[-1]:direction_known=True;orient='qualified_disjoint_endpoint_intervals'
   elif ts[-1]<ls[0]:direction_known=True;reverse=True;orient='qualified_disjoint_endpoint_intervals'
  if not direction_known and len(tip_samples):
   scores=[]
   for endpoint in (chain[0],chain[-1]):
    hits=[(float(t),np.linalg.norm(np.asarray(endpoint)-np.asarray(xy))) for t,xy in tip_samples]
    scores.append(min(hits,key=lambda z:(z[1],z[0]))[0])
   reverse=scores[0]>scores[1];orient='qualified_tip_hint_uncertain'
  if reverse:chain=chain[::-1];ts=ts[::-1];ls=ls[::-1];valid=valid[::-1]
  interval=[float(np.median(low)),when] if len(finite) else None
  ordered.append({'xy':np.array([[x,y] for y,x in chain],float),'birth':when,'birth_interval':interval,'birth_semantics':'median qualified ink appearance interval; raw candidate timestamps excluded','qualified_temporal_points':int(valid.sum()),'missing_temporal_points':int((~valid).sum()),'temporal_point_events':[{'positive_observation':float(t) if np.isfinite(t) else None,'last_blank_observation':float(l) if np.isfinite(l) else None,'order_bearing':bool(v)} for t,l,v in zip(ts,ls,valid)],'orientation_evidence':orient,'direction_uncertain':not direction_known,'join':'pen_up_conservative','uncertain':bool(not valid.all() or not direction_known),'relative_order_uncertain':False,'known_precedes':[]})
 ordered.sort(key=lambda p:(float('inf') if p['birth'] is None else p['birth'],p['xy'][0,1],p['xy'][0,0]))
 # A deterministic schedule linearizes only observed partial order; overlaps
 # remain explicit uncertainty and still execute with a lifted transition.
 for i,p in enumerate(ordered):
  for j,q in enumerate(ordered):
   if i==j:continue
   a=p['birth_interval'];b=q['birth_interval']
   if a is not None and b is not None and a[1]<b[0]:p['known_precedes'].append(j)
   if a is None or b is None or not(a[1]<b[0] or b[1]<a[0]):p['relative_order_uncertain']=True;p['uncertain']=True
 if len(xs):center=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]);scale=float(max(np.ptp(xs),np.ptp(ys),1))
 else:center=np.zeros(2);scale=1.
 for p in ordered:p['uv']=(p['xy']-center)/scale
 return ordered,{'skeleton_pixels':int(len(xs)),'skeleton_edges':original,'covered_edges':sum(max(0,len(p['xy'])-1) for p in ordered),'paths':len(ordered),'uncertain_paths':sum(p['uncertain'] for p in ordered),'center':center.tolist(),'scale':scale,'all_components_retained':True}

class TemporalReference:
 def __init__(self,prior):
  self.p=prior;self.reset()
 def reset(self):
  self.signature=None;self.observations=0;self.last_head_signature=None;self.ink_frame_count=0;self.clean_history=[];self.qualification_history=[];self.qualified_mask=np.zeros((40,40),np.uint8);self.last_qualification=None;self.qualification_report=[];self.initial_gray=None;self.previous_gray=None;self.pen_tip_samples=[];self.growth_samples=[];self.raw_candidate_birth=np.full((40,40),np.inf);self.birth=np.full((40,40),np.inf);self.birth_lower=np.full((40,40),np.inf);self.last_blank=np.full((40,40),np.nan);self.birth_provenance={};self.temporal_rejections=0;self.temporal_invalidations=0;self.support=np.zeros((40,40),np.int32);self.clean_mask=None;self.last_mask=np.zeros((40,40),np.uint8);self.tip_samples=[];self.last_tip=None;self.occluded=0;self.reason='unobserved';self.paths=[];self.geometry={};self.foreground=False;self.new_ink_rows=[]
 def update(self,head,wrist,state,metadata=None):
  sig=hashlib.blake2b(np.asarray(head).tobytes()+np.asarray(wrist).tobytes()+np.asarray(state).tobytes()+str(metadata).encode(),digest_size=12).digest()
  if sig==self.signature:return False
  self.signature=sig;self.observations+=1;head_signature=hashlib.blake2b(np.asarray(head).tobytes(),digest_size=12).digest()
  if head_signature==self.last_head_signature:return True
  self.last_head_signature=head_signature;self.ink_frame_count+=1;roi=np.asarray(head)[76:116,174:214];hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV);mask=ink(head)
  # Per-pixel hand/marker foreground is retained as visibility uncertainty.
  gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY);background=np.median(np.asarray(self.p['reference_background_bank']),axis=0)
  color=np.linalg.norm((roi.astype(float)-background)/255.,axis=2)
  occ=(hsv[:,:,1]>90)|((color>float(self.p['reference_background_threshold']))&(cv2.dilate(mask,np.ones((3,3),np.uint8))==0))
  self.current_background_score=background_score(roi,self.p['reference_background_bank']);self.foreground=bool(np.mean(hsv[:,:,1])/255.>float(self.p['reference_saturation_threshold']) or self.current_background_score>float(self.p['reference_background_threshold']))
  visible=~cv2.dilate(occ.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
  # The ink operator uses a7x7 footprint. Its foreground validity must see
  # the same full-image neighborhood, including outside the reference crop.
  full_hsv=cv2.cvtColor(np.asarray(head),cv2.COLOR_RGB2HSV);context_foreground=cv2.dilate((full_hsv[:,:,1]>90).astype(np.uint8),np.ones((7,7),np.uint8))[76:116,174:214]>0
  evidence_visible=visible&(~context_foreground)
  
  if self.initial_gray is None:self.initial_gray=gray.copy()
  mask=mask*((self.initial_gray.astype(float)-gray.astype(float)>5).astype(np.uint8))
  # Subtract local illumination changes relative to the observed blank board.
  # A diffuse shadow can darken a pixel without adding thin ink. The local
  # residual uses the existing ink operator footprint, not character/size IDs.
  g=gray.astype(np.float32);base=self.initial_gray.astype(np.float32)
  contrast=(cv2.GaussianBlur(g,(7,7),0)-g)-(cv2.GaussianBlur(base,(7,7),0)-base)
  quiet=contrast[(mask==0)&evidence_visible];center=float(np.median(quiet)) if len(quiet) else 0.;spread=float(np.median(np.abs(quiet-center))) if len(quiet) else 0.;contrast_floor=max(5.,center+3.*1.4826*spread)
  qualified=(mask>0)&evidence_visible&(contrast>contrast_floor)
  self.last_qualification={'contrast_floor':contrast_floor,'current_strong_pixels':int(qualified.sum()),'context_foreground_pixels':int(context_foreground.sum())}
  raw_seen=(mask>0)&visible;raw_new=raw_seen&(~np.isfinite(self.raw_candidate_birth));self.raw_candidate_birth[raw_new]=self.observations
  # Birth has the SAME photometric and full-context validity as real ink.
  # A raw shadow candidate cannot supply earlier temporal evidence when ink
  # later arrives at the same pixel. Locally observed blank evidence can
  # invalidate a transient strong candidate before final ink qualification.
  blank=evidence_visible&(contrast<=center+1.4826*spread)
  invalidate=blank&np.isfinite(self.birth)
  self.temporal_invalidations+=int(invalidate.sum());self.birth[invalidate]=np.inf;self.birth_lower[invalidate]=np.inf
  for y,x in np.argwhere(invalidate):self.birth_provenance.pop((int(y),int(x)),None)
  self.last_blank[blank]=self.observations
  new=qualified&(~np.isfinite(self.birth));self.birth[new]=self.observations;self.birth_lower[new]=self.last_blank[new];self.support[qualified]+=1;self.temporal_rejections+=int((raw_new&(~qualified)).sum())
  for y,x in np.argwhere(new):
   self.birth_provenance[(int(y),int(x))]={'positive_observation':self.observations,'last_blank_observation':float(self.last_blank[y,x]) if np.isfinite(self.last_blank[y,x]) else None,'photometric_contrast':float(contrast[y,x]),'qualification_floor':contrast_floor,'context_visible':bool(evidence_visible[y,x]),'qualified_ink':bool(qualified[y,x]),'global_foreground':bool(self.foreground)}
  if new.any():
   yy,xx=np.where(new);front=np.array([np.median(yy),np.median(xx)]);self.growth_samples.append((self.observations,front.tolist()));self.last_tip=front.tolist();self.new_ink_rows.append(self.observations)
  self.last_temporal_qualified=qualified.copy();self.last_temporal_blank=blank.copy()
  
  # Moving dark pen-tip candidates are independent of persistent ink. Optical
  # flow is only a temporal direction cue; it never adds a contact connector.
  if self.previous_gray is not None:
   flow=cv2.calcOpticalFlowFarneback(self.previous_gray,gray,None,.5,2,9,2,5,1.1,0);speed=np.linalg.norm(flow,axis=2);dark=(cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))>5)&(hsv[:,:,1]<90);moving=qualified&(speed>np.median(speed[qualified]) if qualified.any() else np.zeros_like(qualified))
   ty,tx=np.where(moving)
   if len(tx) and self.last_tip is not None:
    pts=np.c_[ty,tx];j=int(np.argmin(np.linalg.norm(pts-np.asarray(self.last_tip),axis=1)));self.pen_tip_samples.append((self.observations,pts[j].astype(float).tolist()))
  self.previous_gray=gray.copy();self.tip_samples=self.pen_tip_samples+self.growth_samples
  if not self.foreground:
   self.qualification_history.append((qualified.copy(),evidence_visible.copy()));self.qualification_history=self.qualification_history[-16:];qvisible=np.sum([v for q,v in self.qualification_history],axis=0);qpositive=np.sum([q for q,v in self.qualification_history],axis=0);qknown=qvisible>0;self.qualified_mask[qknown]=(qpositive[qknown]>.5*qvisible[qknown]).astype(np.uint8)
   # A clear complete view can include delayed revelations after occlusion;
   # it supplies geometry, but does not invent a connection through the hand.
   
   self.clean_history.append((mask.copy(),visible.copy()));self.clean_history=self.clean_history[-16:];visibility=np.sum([v for m,v in self.clean_history],axis=0);positive=np.sum([m*v for m,v in self.clean_history],axis=0);prior=np.zeros_like(mask) if self.clean_mask is None else self.clean_mask.copy();known=visibility>0;prior[known]=(positive[known]>.5*visibility[known]).astype(np.uint8);self.clean_mask=prior
   self.reason='current_visible_geometry'
  else:self.occluded+=1;self.reason='occlusion_preserve_temporal_evidence'
  self.last_mask=mask
  return True
 def recover(self):
  mask=self.clean_mask
  if mask is None:return [],{'reason':'no_visible_reference'}
  # Source handoff gives a clear geometry; isolated one-row noise is omitted.
  raw=mask.copy();n,cc,stats,_=cv2.connectedComponentsWithStats(raw,8);mask=np.zeros_like(raw);self.qualification_report=[]
  for j in range(1,n):
   component=cc==j;support=component&(self.qualified_mask>0);accepted=bool(support.any());x,y,w,h,a=stats[j]
   # Size-independent: a dot can qualify by its own observed ink contrast.
   # Unsupported components remain memory/diagnostics, never normalization or
   # contact points. Existing known ink survives locally unobservable pixels.
   if accepted:mask[component]=1
   self.qualification_report.append({'bbox_xywh':[int(x),int(y),int(w),int(h)],'candidate_pixels':int(a),'qualified_evidence_pixels':int(support.sum()),'status':'qualified' if accepted else 'withheld_unknown','reason':'persistent_local_new_ink_and_context_visibility' if accepted else 'no_persistent_photometric_ink_evidence'})
  birth=self.birth.copy()
  self.paths,self.geometry=paths_from_mask(mask,birth,self.tip_samples,self.birth_lower);self.geometry.update({'all_components_retained':False,'qualification':'persistent_local_new_ink_with_full_context_visibility','raw_candidate_components':n-1,'qualified_components':sum(x['status']=='qualified' for x in self.qualification_report),'withheld_components':sum(x['status']=='withheld_unknown' for x in self.qualification_report),'component_evidence':self.qualification_report});return self.paths,self.geometry
 def debug(self):
  return {'observations':self.observations,'unique_ink_frames':self.ink_frame_count,'temporal_ink_pixels':int(np.isfinite(self.birth).sum()),'rejected_unqualified_temporal_candidates':self.temporal_rejections,'invalidated_transient_qualified_events':self.temporal_invalidations,'birth_provenance':'only locally qualified contrast/context events; blank-to-positive intervals; raw candidates diagnostic only','growth_events':len(self.new_ink_rows),'tip_front_samples':len(self.tip_samples),'independent_motion_tip_samples':len(self.pen_tip_samples),'growth_front_samples':len(self.growth_samples),'reference_evidence_qualification':self.last_qualification,'component_qualification':self.qualification_report,'current_foreground':self.foreground,'occlusion_preservations':self.occluded,'reason':self.reason,'geometry':self.geometry,'identity_classes_used':False,'penup_policy':'lift between graph chains when continuity is not observed'}

def background_score(crop,bank):
 g=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV);m=((cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))>5)&(hsv[:,:,1]<90)).astype(np.uint8);valid=cv2.dilate(m,np.ones((3,3),np.uint8))==0
 if not valid.any():return 1.
 dist=np.linalg.norm((np.asarray(bank,dtype=float)-crop[None])/255.,axis=3)
 return float(np.min(np.quantile(dist[:,valid],.99,axis=1)))
