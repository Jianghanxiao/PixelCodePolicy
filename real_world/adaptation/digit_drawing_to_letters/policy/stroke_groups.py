"""Decode contact-emission jitter using observed ink and marker continuity."""
import numpy as np
from scipy.spatial import cKDTree

def runs(flags,minimum=3):
 f=np.asarray(flags,bool);s=np.flatnonzero(f&~np.r_[False,f[:-1]]);e=np.flatnonzero(f&~np.r_[f[1:],False]);return [(int(a),int(b)) for a,b in zip(s,e) if b-a+1>=minimum]

def endpoint_tail(group,adj,shortest,radius):
 ends=[p for p in adj if len(adj[p])==1]
 if not ends or not group:return False
 walk=[tuple(group[0]['node'])]
 for e in group[1:]:
  part=shortest(adj,walk[-1],tuple(e['node']));walk.extend(part[1:] if part else [tuple(e['node'])])
 last=None
 for j,p in enumerate(walk):
  if min(np.linalg.norm(np.asarray(p)-q) for q in ends)<=radius:last=j
 if last is None:return False
 before=set(walk[:last+1]);return all(p in before for p in walk[last+1:])

def onset_conflict(group):
 """Resolve competing visible lift/blank evidence at a proposed onset.
 Nearness to final ink is not evidence that the nib is on the paper. The
 unit functional margin is the existing SVC's ambiguity band, not a newly
 fitted threshold. Genuine established contact/retraces remain untouched.
 """
 e=group[0];m=float(e.get('contact_margin',0.));weak=0.<m<1.
 if not (weak and e.get('lift_evidence',False) and e.get('blank_after_marker_observation',False)):return None
 obs=e.get('observation_count',e['row']+1);last=e.get('last_visible_exposed_blank_observation');later_blank=bool(last is not None and last-obs>=2)
 landing=next((j for j,v in enumerate(group[1:],1) if not v.get('blank_after_marker_observation',False)),None);reversal=False;detail={}
 if landing is not None:
  a=np.asarray(e.get('geometry_node',e['node']),float);b=np.asarray(group[landing].get('geometry_node',group[landing]['node']),float)
  moving=next((v for v in group[landing+1:] if not v.get('blank_after_marker_observation',False) and not np.array_equal(v.get('geometry_node',v['node']),b)),None)
  if moving is not None:
   c=np.asarray(moving.get('geometry_node',moving['node']),float);incoming=b-a;outgoing=c-b
   reversal=bool(incoming@outgoing<0 and not group[landing].get('lift_evidence',False))
   detail={'landing_row':group[landing]['row'],'next_observed_motion_row':moving['row'],'incoming_xy':incoming.tolist(),'outgoing_xy':outgoing.tolist(),'dot':float(incoming@outgoing)}
 return {'row':e['row'],'contact_margin':m,'inside_existing_svc_unit_margin':weak,'head_final_ink_distance_px':e['head']['distance'],'wrist_lift_evidence':True,'qualified_blank_evidence':True,'later_actual_exposed_blank':later_blank,'last_visible_exposed_blank_observation':last,'landing_reverses_projected_approach':reversal,'landing_motion':detail,'rejected':bool(later_blank or reversal),'reason':'competing current lift/blank and low confidence establish projected approach, irrespective of proximity to future ink'}

def decode_groups(events,margin,adj,shortest,footprint_radius=3.):
 for e,m in zip(events,margin):e['model_contact']=bool(m>0)
 ends=[p for p in adj if len(adj[p])==1];endtree=cKDTree(ends) if ends else None;raw=runs(np.asarray(margin)>0);all_runs=runs(np.asarray(margin)>0,minimum=1);rescued=[];completed=[]
 for a,b in raw:
  for x,y in all_runs:
   if y-x+1>=3:continue
   if 0<a-y-1<=2 and all(e['head']['distance']<=footprint_radius for e in events[y+1:a]):rescued.append([x,y]);a=x
  completed.append((a,b))
 raw=completed;groups=[];decisions=[]
 for a,b in raw:
  group=events[a:b+1]
  if groups:
   prev=groups[-1];p=np.asarray(prev[-1]['node']);q=np.asarray(group[0]['node']);near_end=endpoint_tail(prev,adj,shortest,footprint_radius)
   gap=events[prev[-1]['row']+1:a];leave=max([v['head']['distance'] for v in gap]+[0.]);separation=float(np.linalg.norm(p-q));boundary=bool(near_end and (separation>footprint_radius or leave>footprint_radius))
   # A contact classifier's missing packets inside a moving ink contour do
   # not create pen-up. Endpoint departures remain separate human strokes.
   decisions.append({'previous_end_row':prev[-1]['row'],'next_start_row':a,'endpoint_departure':boundary,'endpoint_proximity_supported':bool(near_end),'observed_off_ink_excursion_px':float(leave),'image_node_separation_px':separation})
   if not boundary:groups[-1]=prev+gap+group;continue
  groups.append(group)
 # A proposed lead-in that is followed by visible blank at those same ink
 # points is contradicted as a first painting pass. Trim only such a prefix;
 # a genuine repeated pass retains already persistent ink evidence.
 trimmed=[];resolved=[];conflicts=[]
 for group in groups:
  while len(group)>3:
   conflict=onset_conflict(group)
   if conflict is None:break
   conflicts.append(conflict)
   if not conflict['rejected']:break
   group[0]['contact_contradicted']=True;group[0]['contact_contradiction_reason']=conflict['reason'];trimmed.append({'start_row':group[0]['row'],'end_row':group[0]['row'],'reason':conflict['reason']});group=group[1:]
  # A projected approach point cannot be a painting pass when source paper
  # remains visibly blank there after that observation and the actual nib
  # then reaches the ink. Preserve later genuine revisits of persistent ink.
  while len(group)>3:
   first=group[0];low=first.get('last_visible_blank_observation');obs=first.get('observation_count',first['row']+1);later=group[1:];node=tuple(first['node']);walk=[tuple(later[0]['node'])]
   for e in later[1:]:
    part=shortest(adj,walk[-1],tuple(e['node']));walk.extend(part[1:] if part else [tuple(e['node'])])
   covered_later=node in set(walk)
   closer=later[0]['head']['distance']<first['head']['distance']
   if low is not None and low-obs>=2 and first['head']['distance']>1. and closer and covered_later:
    trimmed.append({'start_row':first['row'],'end_row':first['row'],'reason':'projected approach point visibly blank after observation; closer actual nib then reaches source ink and route revisits projection later'});group=group[1:]
   else:break
  # A sign gap does not prove that an earlier physical onset was air.
  # Keep the observed traversal; photometric blank timestamps can be late
  # where the finite marker covers faint brown ink.
  if len(group)>=3:resolved.append(group);trimmed.append({'retained_start_row':group[0]['row'],'retained_end_row':group[-1]['row']})
 # The raw run lists are retained in diagnostics so unresolved emissions are
 # visible. Full RGB temporal paths, not raw sign crossings, define actions.
 return resolved,{'onset_evidence_conflicts':conflicts,'trimmed_prefixes':trimmed,'raw_contact_runs':all_runs,'supported_short_boundary_packets':rescued,'decoded_core_runs':raw,'boundary_decisions':decisions,'prefix_evidence':trimmed,'operator_footprint_radius_px':footprint_radius}
