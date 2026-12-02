"""Temporal marker-constrained routing through observed ink, including raster gaps."""
import heapq
import numpy as np
from scipy.ndimage import distance_transform_edt

def segment_distance(points,a,b):
 points=np.asarray(points,float);a=np.asarray(a,float);b=np.asarray(b,float);d=b-a
 f=np.clip((points-a)@d/max(float(d@d),1e-12),0.,1.)
 return np.linalg.norm(points-(a+f[:,None]*d),axis=1)

def local_ink_route(a,b,marker_a,marker_b,support,centerline,radius):
 """Use only visible ink plus one raster-pixel uncertainty, inside marker motion.
 This joins a broken raster junction without selecting an unsupported circuit.
 It does not mark edges visited or suppress a later source-supported repeat.
 """
 h,w=support.shape;y,x=np.indices(support.shape);points=np.c_[x.ravel(),y.ravel()];ink_distance=distance_transform_edt(~np.asarray(support,bool));center_distance=distance_transform_edt(~np.asarray(centerline,bool));tube=segment_distance(points,marker_a,marker_b).reshape(support.shape)
 allowed=(ink_distance<=np.sqrt(2.))&(tube<=radius);a=tuple(a);b=tuple(b)
 if not all(0<=p[0]<w and 0<=p[1]<h and allowed[p[1],p[0]] for p in [a,b]):return []
 queue=[(0.,a)];dist={a:0.};previous={}
 while queue:
  cost,p=heapq.heappop(queue)
  if cost!=dist[p]:continue
  if p==b:
   path=[p]
   while p!=a:p=previous[p];path.append(p)
   return path[::-1]
  for dx in (-1,0,1):
   for dy in (-1,0,1):
    q=(p[0]+dx,p[1]+dy)
    if q==p or not(0<=q[0]<w and 0<=q[1]<h) or not allowed[q[1],q[0]]:continue
    weight=np.hypot(dx,dy)*(1.+ink_distance[q[1],q[0]]**2+center_distance[q[1],q[0]]**2)
    new=cost+weight
    if new<dist.get(q,float('inf')):dist[q]=new;previous[q]=p;heapq.heappush(queue,(new,q))
 return []

def route_pair(before,after,adj,shortest,support=None,centerline=None,radius=3.+np.sqrt(2.)):
 a=tuple(before['node']);b=tuple(after['node']);raw=shortest(adj,a,b);ma=np.asarray(before.get('tracking_head_xy',before.get('head',{}).get('xy',np.asarray(a)+[174,76])),float)-[174,76];mb=np.asarray(after.get('tracking_head_xy',after.get('head',{}).get('xy',np.asarray(b)+[174,76])),float)-[174,76]
 violation=float(segment_distance(raw,ma,mb).max()) if raw else None
 chosen=raw;method='source_ink_centerline';changed=False
 if support is not None and centerline is not None and (not raw or violation>radius):
  local=local_ink_route(a,b,ma,mb,support,centerline,radius)
  if local:chosen=local;method='visible_ink_inside_observed_marker_corridor';changed=True
 if not chosen:
  n=max(1,int(np.ceil(np.linalg.norm(np.asarray(b)-a))));chosen=[tuple(p) for p in np.asarray(a)+np.linspace(0,1,n+1)[:,None]*(np.asarray(b)-a)];method='observed_contact_gap_connector'
 def length(p):return float(np.linalg.norm(np.diff(np.asarray(p,float),axis=0),axis=1).sum()) if len(p)>1 else 0.
 evidence={'start_source_event_row':int(before['row']),'end_source_event_row':int(after['row']),'start_head_xy':ma.tolist(),'end_head_xy':mb.tolist(),'from_xy':list(a),'to_xy':list(b),'method':method,'original_centerline_length_px':length(raw),'original_centerline_marker_corridor_max_distance_px':violation,'marker_corridor_radius_px':radius,'chosen_path_length_px':length(chosen),'chosen_chord_px':float(np.linalg.norm(np.asarray(b)-a)),'route_changed':changed,'path_xy':[list(p) for p in chosen]}
 return chosen,evidence
