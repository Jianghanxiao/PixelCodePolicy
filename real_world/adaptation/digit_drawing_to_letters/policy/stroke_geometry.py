"""Complete observed temporal stroke paths without inserting graph-junction lifts."""
import numpy as np
from scipy.spatial import cKDTree,ConvexHull

def build_path(group,adj,shortest,support=None,centerline=None):
 from ink_route import route_pair
 path=[tuple(group[0]['node'])];segments=[]
 for before,after in zip(group,group[1:]):
  part,evidence=route_pair(before,after,adj,shortest,support,centerline);evidence['path_start_index']=len(path)-1;path.extend(part[1:]);evidence['path_end_index']=len(path)-1;segments.append(evidence)
 return path,segments

def extend_observed(paths,groups,events,adj,covered,radius=3.+np.sqrt(2.),source_blank=None,source_birth=None,context_rows=4):
 extensions=[]
 def blank_bound(x,y):
  if source_blank is None:return None
  local=source_blank[max(0,y-1):y+2,max(0,x-1):x+2];finite=local[np.isfinite(local)]
  return float(finite.min()) if finite.size else None
 for k,path in enumerate(paths):
  for side in ['prefix','suffix']:
   prior_covered=set(tuple(q) for pp in paths[:k] for q in pp);future_covered=set(tuple(q) for pp in paths[k+1:] for q in pp);current_covered=set(tuple(q) for q in path);attach=tuple(path[0] if side=='prefix' else path[-1]);starts=[q for q,w in adj.get(attach,[]) if q not in current_covered];proposals=[]
   lo=(groups[k-1][-1]['row']+1 if k else 0) if side=='prefix' else groups[k][-1]['row'];hi=groups[k][0]['row'] if side=='prefix' else (groups[k+1][0]['row'] if k+1<len(groups) else len(events)-1)
   lo=max(lo,groups[k][0]['row']-context_rows) if side=='prefix' else lo;hi=min(hi,groups[k][-1]['row']+context_rows) if side=='suffix' else hi
   # Geometry uses all observed head positions in the bounded boundary
   # context. A missing wrist detector cannot erase a visible head traversal;
   # actual motion displacement below guards against footprint-only branches.
   if side=='prefix':
    contradicted=[e['row'] for e in events[lo:hi+1] if e.get('contact_contradicted',False)]
    if contradicted:lo=max(lo,max(contradicted)+1)
   history=[e for e in events[lo:hi+1] if not e.get('contact_contradicted',False) and (e['head']['score']>0 or e.get('model_contact',False))]
   if not history:continue
   dense=[]
   for j,e in enumerate(history):
    if j and 0<e['row']-history[j-1]['row']<=2:
     prev=history[j-1];a=np.asarray(prev.get('tracking_head_xy',prev['head']['xy']),float);b=np.asarray(e.get('tracking_head_xy',e['head']['xy']),float);n=max(1,int(np.ceil(np.linalg.norm(b-a))))
     dense.extend([{'head':{'xy':(a+(b-a)*f).tolist()},'row':prev['row']+(e['row']-prev['row'])*f} for f in np.arange(1,n)/n])
    dense.append(e)
   history=dense;coords=np.array([e.get('tracking_head_xy',e['head']['xy']) for e in history],float)-[174,76];tree=cKDTree(coords)
   stack=[([attach,q],{attach,q}) for q in starts]
   while stack:
    walk,seen=stack.pop();oriented=walk[::-1] if side=='prefix' else walk
    # A nearby earlier airborne approach must not win over the same nib
    # position later on the actual stroke. Match chronological observations
    # jointly instead of assigning each pixel its independently nearest time.
    costs=np.linalg.norm(np.asarray(oriented,float)[:,None,:]-coords[None,:,:],axis=2);valid=costs<=radius;total=np.where(valid[0],costs[0],np.inf);parents=[]
    for row in costs[1:]:
     best=np.minimum.accumulate(total);arg=np.zeros(len(total),int);winner=0
     for j in range(len(total)):
      if total[j]<total[winner]:winner=j
      arg[j]=winner
     parents.append(arg);total=np.where(row<=radius,best+row,np.inf)
    if not np.isfinite(total).any():continue
    idx=[int(np.argmin(total))]
    for parent in parents[::-1]:idx.append(int(parent[idx[-1]]))
    idx=idx[::-1];dist=costs[np.arange(len(oriented)),idx];times=np.array([history[j]['row'] for j in idx])
    if side=='prefix' and source_blank is not None:
     # A later visible blank contradicts an earlier first-painting extension.
     # This rejects airborne approaches over a separate bar created later.
     contradicted=False
     for point,j in zip(oriented,idx):
      x,y=map(int,point);low=source_blank[y,x];event=history[j];observation=event.get('observation_count',event['row']+1)
      if tuple(point) in future_covered and np.isfinite(low) and low-observation>=2:contradicted=True;break
     if contradicted:continue
    if len(oriented)>2 and np.ptp(times)<=0:continue
    # The localization footprint permits optical residual, not a new
    # displacement perpendicular to the observed marker movement.
    predicted_displacement=np.asarray(oriented[-1],float)-oriented[0]
    observed_displacement=coords[idx[-1]]-coords[idx[0]]
    if np.linalg.norm(predicted_displacement-observed_displacement)>np.sqrt(2.):continue
    if walk[-1] in current_covered and np.ptp(np.asarray(walk,float),axis=0).max()<=3.:continue
    proposals.append((len(walk)-1,-float(np.sum(dist)),oriented,dist.tolist(),times.tolist()))
    if walk[-1] in current_covered or walk[-1] in prior_covered:continue
    if k and side=='prefix' and source_birth is not None:
     x,y=walk[-1];born=source_birth[y,x];previous_end=groups[k-1][-1].get('observation_count',groups[k-1][-1]['row']+1)
     if np.isfinite(born) and born<=previous_end:continue
    for q,w in adj[walk[-1]]:
     if q not in seen:stack.append((walk+[q],seen|{q}))
   if proposals:
    _,_,oriented,dist,times=max(proposals,key=lambda p:(p[0],p[1]));new=oriented[:-1] if side=='prefix' else oriented[1:]
    paths[k]=new+path if side=='prefix' else path+new;path=paths[k];covered.update(tuple(q) for q in new);extensions.append({'stroke':k,'side':side,'xy':new,'source_observation_rows':times,'marker_distance_px':dist,'support':'observed marker traversed missing source-ink segment in this temporal order; branch choice follows current-source evidence, no glyph template'})
 return paths,extensions

def collapse_subresolution_cycles(paths,radius=3.):
 """Suppress only original raster cycles inside the optical nib footprint.
 Original indices prevent recursively erasing a large observed out-and-back.
 """
 result=[];ambiguous=[]
 for k,path in enumerate(paths):
  original=[tuple(q) for q in path]
  # A short final return can come from the rising nib projected onto old ink.
  # Keep its observed farthest ink endpoint rather than erasing that real
  # terminal segment back to the raster cycle base. Pressure on the tiny
  # return is unresolved; this does not assert an extra human pass.
  terminal=[j for j,q in enumerate(original[:-1]) if q==original[-1] and np.ptp(np.asarray(original[j:],float),axis=0).max()<=radius]
  if terminal:
   j=min(terminal);part=original[j:];distance=np.linalg.norm(np.asarray(part,float)-original[j],axis=1);turn=j+int(np.argmax(distance))
   if turn>j:
    ambiguous.append({'stroke':k,'raw_xy':part,'retained_endpoint_xy':list(original[turn]),'reason':'terminal sub-footprint return; preserve observed farthest created-ink endpoint, raised-nib projection versus exact hidden micro-pass remains unobservable'});original=original[:turn+1]
  out=[];indices=[];protected=set();seen={}
  # A cycle can contain a real outer corner before the source turns onto a
  # bar. Preserve the complete observed ink footprint even when that return
  # is smaller than the nib width; size alone never disproves this corner.
  unique=np.unique(np.asarray(original,float),axis=0)
  if len(unique)>=3 and np.linalg.matrix_rank(unique-unique[0])==2:
   corners={tuple(q) for q in unique[ConvexHull(unique).vertices]}
   protected.update(j for j,q in enumerate(original) if q in corners)

  # A real out-and-back contains small nested returns near its apex. Preserve
  # every point inside a larger original return before considering raster
  # alternatives; deleting the nested pieces would shorten observed retraces.
  for i,point in enumerate(original):
   for j in seen.get(point,[]):
    if np.ptp(np.asarray(original[j:i+1],float),axis=0).max()>radius:protected.update(range(j,i+1))
   seen.setdefault(point,[]).append(i)
  for i,point in enumerate(original):
   if point in out:
    j=len(out)-1-out[::-1].index(point);part=original[indices[j]:i+1]
    if len(part)>2 and np.ptp(np.asarray(part,float),axis=0).max()<=radius and not any(q in protected for q in range(indices[j],i+1)):
     ambiguous.append({'stroke':k,'raw_xy':part,'reason':'closed original raster-centreline alternative smaller than observed nib footprint; exact hidden micro-pass unobservable'});out=out[:j];indices=indices[:j]
   out.append(point);indices.append(i)
  result.append(out)
 return result,ambiguous
