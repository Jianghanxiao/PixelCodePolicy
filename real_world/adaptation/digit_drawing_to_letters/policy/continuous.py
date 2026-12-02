"""Recover human stroke identity from observed marker motion, never glyph classes."""
import numpy as np, cv2, heapq
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from temporal import TemporalReference,thin
from stroke_decode import contact_emissions
from stroke_groups import decode_groups as decode
from stroke_geometry import build_path,extend_observed,collapse_subresolution_cycles

def head_tip(image,clear,tree):
 roi=image[60:125,155:230];g=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype(float);h=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV);final=cv2.cvtColor(clear[60:125,155:230],cv2.COLOR_RGB2GRAY).astype(float)
 ridge=lambda v:(np.roll(v,3,1)+np.roll(v,-3,1))/2-v
 dr=ridge(g)-ridge(final);score=np.full(g.shape,-1000.);wide=cv2.boxFilter((h[:,:,1]>105).astype(np.float32),-1,(9,1))
 for y in range(14,56):
  shaft=np.mean(dr[y-5:y-1],axis=0);nib=np.mean(g[y+1:y+3],axis=0)-g[y];below=np.mean(h[y+2:y+5,:,1]>100,axis=0);above=np.mean(h[y-12:y-5,:,1]>90,axis=0);neutral=np.mean(h[y-4:y-1,:,1]<90,axis=0)
  score[y]=shaft+np.maximum(nib,0)*.4+above*8-below*40-(1-neutral)*30
  under=np.mean(wide[y+1:y+8],axis=0);score[y,under>.16]=-1000
 yy,xx=np.indices(score.shape);dist=tree.query(np.c_[xx.ravel()+155,yy.ravel()+60])[0].reshape(score.shape);score[dist>10]=-1000;y,x=np.unravel_index(np.argmax(score),score.shape)
 rawscore=float(score[y,x]);candidates=[]
 for dy in range(0,13):
  for dx in range(-2,3):
   yy1=y+dy;xx1=x+dx
   if yy1<6 or yy1>60 or xx1<3 or xx1>71:continue
   current=float(g[yy1,xx1]);res=float(final[yy1,xx1]-current);nib=float(np.mean(g[yy1+1:yy1+3,xx1-1:xx1+2])-current);barrel=float(np.mean(g[yy1-5:yy1-1,xx1-1:xx1+2])-current)
   neutral=float(np.mean(h[yy1-5:yy1-1,xx1-1:xx1+2,1]<100));under=float(np.mean(wide[yy1+1:yy1+5,xx1-1:xx1+2]))
   if res>4 and nib>3 and barrel>8 and neutral>.6 and under<.2:candidates.append((nib+max(res,0)*.3+barrel*.3,dy,xx1,yy1))
 if candidates:
  val,dy,xx1,yy1=max(candidates);x,y=xx1,yy1
 distance=float(tree.query([x+155,y+60])[0])
 return {'xy':[int(x+155),int(y+60)],'score':rawscore,'distance':distance}


def distal_geometry_tip(image,clear,ht):
 """Resolve a printed barrel band using its visible lower white barrel/nib.
 Geometry only: primary contact features and coefficients are unchanged.
 The dynamic current-versus-completed-image residual rejects static old ink.
 """
 g=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(float);fg=cv2.cvtColor(clear,cv2.COLOR_RGB2GRAY).astype(float);h=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);x0,y0=ht['xy'];candidates=[]
 for y in range(y0+4,min(y0+14,120)):
  for x in range(x0-5,x0+6):
   v=g[y,x];barrel=g[y-4:y-1,x];below=g[y+1:y+3,x-1:x+2].mean();neutral=np.mean(h[y-4:y-1,x,1]<100);res=fg[y,x]-v
   if res>4 and float(np.mean(barrel-fg[y-4:y-1,x]))>4 and min(barrel)>v+8 and below>v+3 and neutral>.6 and np.mean(h[y+1:y+4,x-2:x+3,1]>100)<.2:candidates.append((below-v+res*.3+(min(barrel)-v)*.3,x,y))
 if not candidates:return ht['xy']
 _,x,y=max(candidates);return [int(x),int(y)]

def wrist_tip(image,clear):
 g=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY);fg=cv2.cvtColor(clear,cv2.COLOR_RGB2GRAY);h=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);m=((g<72)&(h[:,:,1]<115)).astype('uint8');m[:15]=0;m[150:]=0;m[:,:165]=0;m[:,315:]=0
 _,cc,stats,_=cv2.connectedComponentsWithStats(m,8);best=None
 for i in range(1,len(stats)):
  x,y,w,hh,area=stats[i];points=np.argwhere(cc==i)[:,::-1]
  if area<8:continue
  values,vectors=np.linalg.eigh(np.cov(points.T));v=vectors[:,-1];v*=1 if v[1]>0 else -1
  if values[-1]<8 or v[0]>0 or v[1]<.5:continue
  if np.mean(np.abs(g[cc==i].astype(float)-fg[cc==i].astype(float))>10)<.5:continue
  support=np.mean(h[max(0,y-3):min(240,y+hh+3),max(0,x-3):min(320,x+w+8),1]>90)
  if support<.05:continue
  end=points[np.argmax(points@v)];score=values[-1]/max(values[0],1)*support;options=[]
  for distance in range(5,25):
   p=np.rint(end+v*distance).astype(int);xx,yy=p
   if xx<2 or yy<2 or xx>317 or yy>237:continue
   sat=float(np.mean(h[yy-1:yy+2,xx-1:xx+2,1]));dark=255-float(np.mean(g[yy-1:yy+2,xx-1:xx+2]));res=float(np.mean(fg[yy-1:yy+2,xx-1:xx+2].astype(float)-g[yy-1:yy+2,xx-1:xx+2].astype(float)))
   options.append((dark+max(res,0)*.5-sat*.5,p))
  if not options:continue
  point=max(options,key=lambda z:z[0])[1]
  if best is None or score>best[0]:best=(score,point)
 if best is None:return None
 return {'xy':best[1].tolist(),'score':float(best[0])}

def graph(mask,already_thinned=False):
 ys,xs=np.where(mask if already_thinned else thin(mask));nodes=set(zip(xs.tolist(),ys.tolist()));adj={p:[] for p in nodes}
 for x,y in nodes:
  for dx in (-1,0,1):
   for dy in (-1,0,1):
    q=x+dx,y+dy
    if q not in nodes or q==(x,y):continue
    if dx and dy and ((x+dx,y) in nodes or (x,y+dy) in nodes):continue
    adj[x,y].append((q,float(np.hypot(dx,dy))))
 return nodes,adj

def shortest(adj,a,b):
 todo=[(0.,a)];dist={a:0.};prev={}
 while todo:
  d,p=heapq.heappop(todo)
  if d!=dist[p]:continue
  if p==b:
   out=[p]
   while p!=a:p=prev[p];out.append(p)
   return out[::-1]
  for q,w in adj[p]:
   if d+w<dist.get(q,float('inf')):dist[q]=d+w;prev[q]=p;heapq.heappush(todo,(d+w,q))
 return []

def contact_feature(head,wrist,clear,wclear,ht,wt):
 x,y=ht['xy'];hg=cv2.cvtColor(head,cv2.COLOR_RGB2GRAY).astype(float);cg=cv2.cvtColor(clear,cv2.COLOR_RGB2GRAY).astype(float);hs=cv2.cvtColor(head,cv2.COLOR_RGB2HSV)[:,:,1].astype(float)
 feats=[cv2.resize(hg[y-12:y+6,x-8:x+9],(7,8)).ravel()/255.,cv2.resize(hs[y-12:y+6,x-8:x+9],(7,8)).ravel()/255.,cv2.resize((hg-cg)[y-12:y+6,x-8:x+9],(7,8)).ravel()/128.]
 if wt is None:wx,wy=240,80
 else:wx,wy=wt['xy']
 wx=int(np.clip(wx,21,298));wy=int(np.clip(wy,31,208));wg=cv2.cvtColor(wrist,cv2.COLOR_RGB2GRAY).astype(float);wcg=cv2.cvtColor(wclear,cv2.COLOR_RGB2GRAY).astype(float);ws=cv2.cvtColor(wrist,cv2.COLOR_RGB2HSV)[:,:,1].astype(float)
 for a in [wg,ws,wg-wcg]:feats.append(cv2.resize(a[wy-30:wy+31,wx-20:wx+21],(8,12)).ravel()/128.)
 # The primary point can lie on a printed barrel band during a lift.
 # Include its visible distal barrel/nib below the old crop boundary; these
 # local pixels do not encode a digit class, source time or episode identity.
 for a in [hg,hs,hg-cg]:feats.append(cv2.resize(a[y-12:y+18,x-10:x+11],(11,16)).ravel()/128.)
 # Retain the current physical pen/board relation when the point detector
 # chooses an old-ink or barrel-band maximum far from the actual distal nib.
 # These fixed camera regions train only binary contact, with whole-episode
 # exclusion; no digit, row index, target identity or source action is input.
 for a in [hg,hs,hg-cg]:feats.append(cv2.resize(a[60:125,155:230],(15,13)).ravel()/128.)
 for a in [wg,ws,wg-wcg]:feats.append(cv2.resize(a[15:165,165:315],(15,15)).ravel()/128.)
 feats.append(np.array([ht['score']/100,ht['distance']/10,0 if wt is None else 1]))
 return np.concatenate(feats).astype(np.float32)


class ContinuousReference(TemporalReference):
 def __init__(self,prior,contact=None):
  self.contact=contact;super().__init__(prior)
 def reset(self):super().reset();self.frames=[];self.wrists=[];self.motion_events=[];self.stroke_report={};self.frame_observation_counts=[];self.frame_metadata=[];self.frame_signature=None;self.secondary_geometry_history=[];self.geometry_mask=None
 def update(self,head,wrist,state,metadata=None):
  changed=super().update(head,wrist,state,metadata)
  signature=(np.asarray(head).tobytes(),np.asarray(wrist).tobytes())
  if signature!=self.frame_signature:
   self.frames.append(np.asarray(head).copy());self.wrists.append(np.asarray(wrist).copy());self.frame_metadata.append(metadata);self.frame_signature=signature;self.frame_observation_counts.append(self.observations)
  if not self.foreground and self.initial_gray is not None:
   roi=np.asarray(head)[76:116,174:214];gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY);h=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV);bh=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8));base=self.initial_gray.astype(float);g=gray.astype(float);contrast=(cv2.GaussianBlur(g,(7,7),0)-g)-(cv2.GaussianBlur(base,(7,7),0)-base)
   # Secondary geometry admits the source low-value brown ink excluded by
   # the inherited neutral-colour operator. Primary classifier inputs remain
   # byte-equivalent; only persistent completed visible geometry is extended.
   m=(bh>5)&((h[:,:,1]<90)|(h[:,:,2]<100))&(base-g>5)&(contrast>5)
   self.secondary_geometry_history.append(m);self.secondary_geometry_history=self.secondary_geometry_history[-16:]
  return changed

 def recover(self):
  qualified,geo=super().recover()
  if not qualified or len(self.frames)<2:return [],geo
  mask=np.zeros((40,40),np.uint8)
  for p in qualified:
   xy=np.rint(p['xy']).astype(int);mask[xy[:,1],xy[:,0]]=1
  primary_mask_pixel_count=int(mask.sum());primary_nodes,primary_adj=graph(mask);primary_ordered=sorted(primary_nodes);primary_tree=cKDTree(np.asarray(primary_ordered)+[174,76])
  if self.secondary_geometry_history:
   supplemental=np.mean(self.secondary_geometry_history,axis=0)>.5;sy,sx=np.where(thin(supplemental.astype(np.uint8)));ends={p for p in primary_nodes if len(primary_adj[p])==1};sample=[]
   for frame,wrist in zip(self.frames,self.wrists):
    ht=head_tip(frame,self.frames[-1],primary_tree)
    if ht['score']>0 and wrist_tip(wrist,self.wrists[min(10,len(self.wrists)-1)]) is not None:sample.append(ht['xy'])
   source_tree=cKDTree(sample) if sample else None
   for x,y in zip(sx,sy):
    distance,j=primary_tree.query([x+174,y+76]);near=primary_ordered[int(j)]
    if near not in ends or (x,y) in primary_nodes or source_tree is None:continue
    neighbor=primary_adj[near][0][0];outward=np.asarray(near)-neighbor
    if (np.array([x,y])-near)@outward<=0:continue
    if source_tree.query([x+174,y+76])[0]<=3.+np.sqrt(.5):mask[y,x]=1
  # Complete visible geometry comes from accepted full ink components, not
  # solely their eroded primary skeleton or contact-positive packet subset.
  raw_support=np.zeros_like(mask);count,labels,stats,_=cv2.connectedComponentsWithStats(np.asarray(self.clean_mask,np.uint8),8)
  for j in range(1,count):
   component=labels==j
   if np.any(component&(mask>0)):raw_support[component]=1
  complete=skeletonize(raw_support>0);yy,xx=np.where(complete);ends={p for p in primary_nodes if len(primary_adj[p])==1};endpoint_tails={}
  for x,y in zip(xx,yy):
   distance,j=primary_tree.query([x+174,y+76]);near=primary_ordered[int(j)]
   if near not in ends or (x,y) in primary_nodes:continue
   neighbor=primary_adj[near][0][0];outward=np.asarray(near)-neighbor
   if (np.array([x,y])-near)@outward>0:endpoint_tails.setdefault(near,[]).append((int(x),int(y),float(distance)))
  # The alternate thinning of the same optical-width endpoint is not a new
  # human displacement. Recover a missing tail only when its persistent core
  # extends beyond the existing nib footprint, then retain its whole bridge.
  for tail in endpoint_tails.values():
   if max(q[2] for q in tail)>3.:
    for x,y,distance in tail:mask[y,x]=1
  raw_support|=mask;self.route_support_mask=raw_support
  self.geometry_mask=mask.copy();nodes,adj=graph(mask,already_thinned=True);ordered=sorted(nodes);globalxy=np.asarray(ordered)+[174,76];tree=cKDTree(globalxy);clear=self.frames[-1];wclear=self.wrists[min(10,len(self.wrists)-1)]
  # The wrist plane is only a visibility cue: no wrist->head calibration and no
  # hidden marker position is fabricated when the gripper obscures the nib.
  wg=cv2.cvtColor(wclear,cv2.COLOR_RGB2GRAY);wh=cv2.cvtColor(wclear,cv2.COLOR_RGB2HSV);wm=(cv2.morphologyEx(wg,cv2.MORPH_BLACKHAT,np.ones((9,9),np.uint8))>10)&(wh[:,:,1]<100);wm[:45]=0;wm[155:]=0;wm[:,:170]=0;wm[:,310:]=0
  yy,xx=np.where(wm);wtree=cKDTree(np.c_[xx,yy]) if len(xx) else None
  events=[]
  for t,(frame,wrist) in enumerate(zip(self.frames,self.wrists)):
   ht=head_tip(frame,clear,primary_tree);wt=wrist_tip(wrist,wclear);tracking=distal_geometry_tip(frame,clear,ht);_,gi=tree.query(tracking);distance,ni=primary_tree.query(ht['xy']);e={'row':t,'observation_count':self.frame_observation_counts[t],'head':ht,'tracking_head_xy':tracking,'geometry_node':ordered[int(gi)],'primary_node':primary_ordered[int(ni)],'node':ordered[int(gi)],'wrist':wt,'wrist_ink_distance':None,'lift_evidence':False}
   if wt is not None and wtree is not None:
    wx,wy=wt['xy'];sat=cv2.cvtColor(wrist,cv2.COLOR_RGB2HSV)[max(0,wy-2):wy+3,max(0,wx-2):wx+3,1]
    wd=float(wtree.query(wt['xy'])[0]);e['wrist_ink_distance']=wd
    e['lift_evidence']=bool(wd>4 and sat.size and np.median(sat)<100)
   x,y=e['primary_node'];low=self.birth_lower[y,x];e['last_visible_blank_observation']=float(low) if np.isfinite(low) else None;e['blank_after_marker_observation']=bool(np.isfinite(low) and self.frame_observation_counts[t]<=low);events.append(e)
  resolved=[{'row':e['row'],'printed_band_or_static_ink_xy':e['head']['xy'],'distal_nib_xy':e['tracking_head_xy'],'support':'visible lower neutral barrel and dynamic dark distal nib; geometry-only association, primary classifier features unchanged'} for e in events if e['tracking_head_xy']!=e['head']['xy']]
  for t in range(1,len(events)-1):
   before=np.asarray(events[t-1]['head']['xy'],float);after=np.asarray(events[t+1]['head']['xy'],float);current=np.asarray(events[t]['head']['xy'],float);delta=after-before
   f=np.clip((current-before)@delta/max(delta@delta,1e-9),0.,1.);segment_distance=np.linalg.norm(current-(before+f*delta))
   im=cv2.cvtColor(self.frames[t],cv2.COLOR_RGB2GRAY).astype(float);final=cv2.cvtColor(clear,cv2.COLOR_RGB2GRAY).astype(float);h=cv2.cvtColor(self.frames[t],cv2.COLOR_RGB2HSV);cx,cy=np.rint(current).astype(int);current_residual=final[cy,cx]-im[cy,cx];candidates=[]
   if segment_distance<=3.:continue
   for y in range(max(66,int(min(before[1],after[1])-4)),min(120,int(max(before[1],after[1])+5))):
    for x in range(max(170,int(min(before[0],after[0])-4)),min(218,int(max(before[0],after[0])+5))):
     q=np.array([x,y],float);f=np.clip((q-before)@delta/max(delta@delta,1e-9),0.,1.)
     if np.linalg.norm(q-(before+f*delta))>3.+np.sqrt(.5):continue
     v=im[y,x];barrel=im[y-4:y-1,x];below=im[y+1:y+3,x-1:x+2].mean();residual=final[y,x]-v
     if min(barrel)>v+8 and below>v+3 and np.mean(h[y-4:y-1,x,1]<100)>.6 and residual>current_residual+8:candidates.append((residual+below-v,q))
   if candidates:
    alternative=max(candidates,key=lambda v:v[0])[1];events[t]['tracking_head_xy']=alternative.tolist();_,gi=tree.query(alternative);events[t]['geometry_node']=ordered[int(gi)];resolved.append({'row':t,'printed_band_or_static_ink_xy':current.tolist(),'distal_nib_xy':alternative.tolist(),'support':'dynamic distal white barrel/dark nib near preceding/following visible marker; old ink has weaker current-vs-clear evidence; isolated optical route correction'})
  blank=np.array([e['head']['score'] for e in events[:min(8,len(events))]]);floor=float(np.max(blank)+5)
  if self.contact is None:
   margins=np.array([1. if e['head']['score']>floor and e['head']['distance']<=3 and not e['lift_evidence'] else -1. for e in events])
  else:
   baseline=self.wrists[min(10,len(self.wrists)-1)];features=np.stack([contact_feature(f,w,clear,baseline,e['head'],e['wrist']) for f,w,e in zip(self.frames,self.wrists,events)]);margins=contact_emissions(self.contact,features,events)
  for e,m in zip(events,margins):e['contact_margin']=float(m);e['blank_score_floor']=floor
  # Geometry blank evidence must see actual exposed paper, not the old
  # contrast operator's absence of qualified dark ink under a white barrel.
  # Pixel/3x3 agreement with the observed initial paper and distance from
  # both marker associations qualify a clear blank; shadow/occlusion stays
  # unknown. This changes no contact-feature/scaler/SVC dependency.
  geometry_blank=np.full((40,40),np.inf);initial=cv2.cvtColor(self.frames[0][76:116,174:214],cv2.COLOR_RGB2GRAY).astype(float);yy,xx=np.indices((40,40));grid=np.stack([xx+174,yy+76],axis=-1)
  for frame,event in zip(self.frames,events):
   g=cv2.cvtColor(frame[76:116,174:214],cv2.COLOR_RGB2GRAY).astype(float);h=cv2.cvtColor(frame,cv2.COLOR_RGB2HSV);context=cv2.dilate((h[:,:,1]>90).astype(np.uint8),np.ones((7,7),np.uint8))[76:116,174:214]>0
   paper=cv2.erode((abs(g-initial)<=5).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
   distance=np.minimum(np.linalg.norm(grid-np.asarray(event['head']['xy']),axis=2),np.linalg.norm(grid-np.asarray(event['tracking_head_xy']),axis=2))
   visible_blank=paper&(~context)&(distance>3.+np.sqrt(2.));geometry_blank[visible_blank]=event['observation_count']
  for event in events:
   x,y=event['geometry_node'];value=geometry_blank[y,x];event['last_visible_exposed_blank_observation']=float(value) if np.isfinite(value) else None
  groups,decoding=decode(events,margins,adj,shortest)
  rejected=[{'row':e['row'],'head_ink_distance_px':e['head']['distance'],'wrist_departure_cue':True} for group in groups for e in group if e['head']['distance']>3. and e['lift_evidence']]
  groups=[[dict(e,node=e['geometry_node']) for e in group if not(e['head']['distance']>3. and e['lift_evidence'])] for group in groups]
  groups=[group for group in groups if group]
  rawpaths=[];connectors=[]
  for group in groups:
   path,bridges=build_path(group,adj,shortest,self.route_support_mask,self.geometry_mask);rawpaths.append(path);connectors.extend(bridges)
  covered=set(tuple(q) for path in rawpaths for q in path);rawpaths,extensions=extend_observed(rawpaths,groups,events,adj,covered,source_blank=geometry_blank,source_birth=self.birth)
  rawpaths,subresolution=collapse_subresolution_cycles(rawpaths)
  paths=[];center=np.asarray(geo['center']);scale=geo['scale']
  for group,component in zip(groups,rawpaths):
   xy=np.asarray(component,float)
   paths.append({'xy':xy,'uv':(xy-center)/scale,'birth':float(group[0]['row']),'birth_interval':[float(group[0]['row']),float(group[-1]['row'])],'uncertain':False,'orientation_evidence':'observed_marker_temporal_motion','relative_order_uncertain':False,'known_precedes':[],'source_rows':[e['row'] for e in group],'temporal_point_events':[],'qualified_temporal_points':len(xy),'missing_temporal_points':0})
  for i,p in enumerate(paths):p['known_precedes']=list(range(i+1,len(paths)))
  covered=set(tuple(np.rint(q).astype(int)) for p in paths for q in p['xy']);missing=nodes-covered
  self.motion_events=events;self.stroke_report={'method':'marker_motion_on_source_qualified_ink_geometry','supplemental_brown_ink_pixels':int(mask.sum())-primary_mask_pixel_count,'primary_contact_feature_geometry_unchanged':True,'blank_score_bound':floor,'human_contact_runs':len(paths),'missing_skeleton_points':len(missing),'total_skeleton_points':len(nodes),'marker_observations':int(np.sum(margins>0)),'contact_decoder':decoding,'observed_endpoint_extensions':extensions,'ordered_event_routes':connectors,'continuous_ink_connectors':[c for c in connectors if c['method']=='observed_contact_gap_connector'],'off_ink_wrist_departure_geometry_rejections':rejected,'single_packet_nib_resolutions':resolved,'subresolution_centerline_alternatives':subresolution,'no_junction_lifts':True,'all_graph_edges_single_pass_assumption':False,'limitations':'Pressure and fully hidden contact motion cannot be inferred from RGB; wrist cue is used only when nib is visible.'}
  geo.update(self.stroke_report);self.paths=paths;self.geometry=geo
  return paths,geo
 def debug(self):
  d=super().debug();d.update(self.stroke_report);d['penup_policy']='observed marker departure; graph junctions never create boundaries';return d
