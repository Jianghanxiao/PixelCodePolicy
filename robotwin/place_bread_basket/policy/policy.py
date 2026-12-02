"""Classical component geometry and event-aligned demonstrated motion skills."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np


def extract(rgb, variant="hsv"):
    """Return explicit warm-object/receptacle components in a fixed image frame."""
    if rgb is None:
        return [], None
    im = cv2.resize(np.asarray(rgb, np.uint8), (320, 240))
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    if variant == "rgb":
        r,g,b=im.astype(float).transpose(2,0,1)
        mask=(r-b>25)&(g-b>10)&(r>=.95*g)&(r>90)
    elif variant == "tight":
        mask=(hsv[:,:,0]>=5)&(hsv[:,:,0]<=35)&(hsv[:,:,1]>=65)&(hsv[:,:,2]>=40)
    else:
        mask=(hsv[:,:,0]<=40)&(hsv[:,:,1]>=35)&(hsv[:,:,2]>=40)
    mask[:60]=False
    mask=mask.astype(np.uint8)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
    rows=[]
    for k in range(1,n):
        x,y,w,h,area=map(int,stats[k])
        if area<60: continue
        yy,xx=np.where(labels==k); pts=np.column_stack((xx,yy)).astype(np.float32)
        hull=cv2.convexHull(pts); ha=float(cv2.contourArea(hull)); m=cv2.moments(hull)
        if ha<1: continue
        center=np.array([m['m10']/m['m00'],m['m01']/m['m00']])
        ev,vec=np.linalg.eigh(np.cov(pts.T)); angle=float(np.arctan2(vec[1,-1],vec[0,-1]))
        aspect=float(np.sqrt(ev[-1]/max(ev[0],.01)))
        color=np.mean(hsv[yy,xx],0)/np.array([180,255,255])
        rect=cv2.minAreaRect(hull);box=cv2.boxPoints(rect);edges=np.roll(box,-1,axis=0)-box;longest=edges[np.argmax(np.linalg.norm(edges,axis=1))]
        rect_angle=float(np.arctan2(longest[1],longest[0]));rect_fill=ha/max(1.,rect[1][0]*rect[1][1])
        desc=np.array([center[0]/320,center[1]/240,w/320,h/240,np.log(ha)/10,aspect/3,np.cos(2*angle),np.sin(2*angle),*color,area/ha],float)
        rows.append(dict(center=center, bbox=np.array([x,y,w,h]), area=area,hull_area=ha,hull=hull,angle=angle,aspect=aspect,rect_angle=rect_angle,rect_fill=rect_fill,desc=desc))
    large=[r for r in rows if r['hull_area']>3000]
    basket=max(large,key=lambda r:r['hull_area']) if large else None
    objects=[r for r in rows if 90<=r['hull_area']<=2600 and max(r['bbox'][2:])<=70 and (basket is None or cv2.pointPolygonTest(basket['hull'],tuple(r['center']),False)<0)]
    objects.sort(key=lambda r:(r['center'][0]>=160,-r['center'][1]))
    return objects,basket


def mode_for(objects):
    return tuple(sum((o['center'][0]>=160)==bool(s) for o in objects) for s in (0,1))


def calibration_features(desc, kind):
    d=np.asarray(desc,float); x,y=d[0],d[1]
    if kind=='pick': return np.array([1,x,y,x*x,x*y,y*y,d[4],d[5],d[8],d[9],d[10],d[11]])
    return np.array([1,x,y,d[2],d[3],d[4],d[5],d[6],d[7],d[9],d[10],d[11]])


def normalize_actions(a):
    a=np.asarray(a,float).copy()
    for j in (3,11):
        q=a[...,j:j+4]; n=np.linalg.norm(q,axis=-1,keepdims=True)
        a[...,j:j+4]=q/np.maximum(n,1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a.astype(np.float32)


def qmul(a,b):
    w,x,y,z=np.moveaxis(a,-1,0); v,p,q,r=np.moveaxis(b,-1,0)
    return np.stack([w*v-x*p-y*q-z*r,w*p+x*v+y*r-z*q,w*q-x*r+y*v+z*p,w*r+x*q-y*p+z*v],-1)


def rotate_yaw(q, angle):
    angles=np.asarray(angle); yaw=np.zeros(q.shape);yaw[...,0]=np.cos(angles/2);yaw[...,3]=np.sin(angles/2)
    return qmul(yaw,q)


def wrap_axis(angle):
    return (angle+np.pi/2)%np.pi-np.pi/2


def events(actions):
    """Observed gripper transitions define interaction knots, not success labels."""
    result=[]
    for side,j in enumerate((7,15)):
        g=actions[:,j]
        closes=np.flatnonzero((g[1:]<.5)&(g[:-1]>=.5))+1
        opens=np.flatnonzero((g[1:]>.5)&(g[:-1]<=.5))+1
        for c in closes:
            later=opens[opens>c]
            if not len(later): continue
            o=int(later[0]);c=int(c)
            cs=c
            while cs>0 and g[cs-1]<.999: cs-=1
            ce=c
            while ce<len(g)-1 and g[ce]>.001: ce+=1
            os=o
            while os>c and g[os-1]>.001: os-=1
            oe=o
            while oe<len(g)-1 and g[oe]<.999: oe+=1
            xyz=actions[:,side*8:side*8+3]
            pick=xyz[c]; place=xyz[o]
            # Hold the same object-relative offset through lift/wait, then transport.
            leave=ce
            while leave<os and np.linalg.norm(xyz[leave,:2]-pick[:2])<.009: leave+=1
            arrive=os
            while arrive>leave and np.linalg.norm(xyz[arrive-1,:2]-place[:2])<.009: arrive-=1
            result.append(dict(side=side,close=c,close_start=cs,close_end=ce,open=o,open_start=os,open_end=oe,leave=leave,arrive=arrive))
    return sorted(result,key=lambda e:(e['close'],e['side']))


def world_angle(desc, coef):
    d=np.asarray(desc,float); a=.5*np.arctan2(d[7],d[6]);v=np.array([np.cos(a)/320,np.sin(a)/240])
    u=d.copy();u[:2]+=v
    p=calibration_features(d,'pick')@coef; q=calibration_features(u,'pick')@coef
    return np.arctan2(q[1]-p[1],q[0]-p[0])


def translate_component(prior, center):
    """Translate current spatial support while keeping immutable appearance/shape."""
    value=dict(prior);delta=np.asarray(center)-prior['center']
    value['center']=np.asarray(center).copy();value['desc']=prior['desc'].copy();value['desc'][:2]=center/np.array([320,240])
    value['bbox']=np.asarray(prior['bbox'],float).copy();value['bbox'][:2]+=delta
    value['hull']=prior['hull']+delta.astype(np.float32).reshape(1,1,2)
    return value


class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir)
        manifest=json.loads((self.root/'manifest.json').read_text())
        for name,digest in manifest['artifacts'].items():
            if hashlib.sha256((self.root/name).read_bytes()).hexdigest()!=digest: raise ValueError('Artifact hash mismatch: '+name)
        self.data=dict(np.load(self.root/'parameters.npz',allow_pickle=False))
        self.structure=json.loads((self.root/'structure.json').read_text())
        self.config=self.structure['selected_controller']
        self.reset()

    def reset(self):
        self.issued_count=0;self.cursor=0;self.issued_history=[];self.frame=0;self.tracks=[];self.basket=None
        self.template=None;self.plan=None;self.stage=-1;self.stage_bounds=[];self.last_measured=None
        self.evidence=[];self.last_chunk=None;self.debug={};self.verified=set();self.completed=self.verified;self.attempted=set();self.initialized=False;self.pending_advances=[];self.initial_rgb=None
        self.inventory_candidates=[];self.inventory_revision=0;self.planned_inventory_revision=-1;self.interaction_started=False
        self.event_states={};self.meta=None;self.outcomes={};self.lag=None;self.halted=None;self.reentry_count=0

    def _new_track(self,obj,rgb):
        image=cv2.resize(rgb,(320,240));x,y,w,h=np.rint(obj['bbox']).astype(int)
        return dict(value=obj,frame=self.frame,shape_frame=self.frame,source='current_rgb',valid=True,status='available',misses=0,contradiction_count=0,appearance_patch=image[y:y+h,x:x+w].copy(),source_bbox=obj['bbox'].copy(),clear_count=0)

    def _update_features(self,rgb):
        objects,basket=extract(rgb,self.structure['feature_variant'])
        if basket is not None:
            if self.basket is None:
                self.basket=dict(value=basket,frame=self.frame,source='current_rgb',valid=True)
            else:
                prior=self.basket['value'];ratio=basket['hull_area']/prior['hull_area']
                if .97<ratio<1.03 and np.linalg.norm(basket['center']-prior['center'])<self.structure['memory']['basket_jump_pixels']:
                    value=translate_component(prior,basket['center'])
                    self.basket=dict(value=value,frame=self.frame,source='current_center_historical_shape',valid=True)
        if not self.initialized:
            if not objects or self.basket is None:return
            self.initial_rgb=cv2.resize(rgb,(320,240)).copy() if rgb is not None else None
            self.tracks=[self._new_track(o,rgb) for o in objects]
            self.initialized=True
            return
        used=set()
        for i,track in enumerate(self.tracks):
            if track['status']!='available': continue
            prior=track['value']; candidates=[]
            for j,o in enumerate(objects):
                if j in used: continue
                dist=np.linalg.norm(o['center']-prior['center']);ratio=o['hull_area']/prior['hull_area']
                if dist<=self.structure['memory']['object_jump_pixels'] and .85<=ratio<=1.18:
                    candidates.append((dist,j,o))
            candidates.sort(key=lambda c:c[0])
            if candidates and (len(candidates)==1 or candidates[1][0]-candidates[0][0]>3):
                _,j,o=candidates[0];used.add(j)
                # Shape/orientation measured before occlusion remains causal identity evidence.
                # Only the center is refreshed; occluded shapes never enter the geometry map.
                updated=translate_component(prior,o['center'])
                track.update(value=updated,frame=self.frame,source='current_center_historical_shape',valid=True,misses=0,contradiction_count=0)
            else:
                track['misses']+=1
                track['source']='historical_rgb'
                # Missing/occluded is unknown and preserves the last reliable geometry.
                alternatives=[]
                for j,o in enumerate(objects):
                    if j in used:continue
                    dist=np.linalg.norm(o['center']-prior['center']);ratio=o['hull_area']/prior['hull_area']
                    shape=np.linalg.norm(o['desc'][[4,5,8,9,10,11]]-prior['desc'][[4,5,8,9,10,11]])
                    if self.structure['memory']['object_jump_pixels']<dist<45 and .85<ratio<1.18 and shape<.2:alternatives.append((j,o))
                if len(alternatives)==1:
                    j,o=alternatives[0]
                    old=track.get('contradiction_center')
                    same=old is not None and np.linalg.norm(o['center']-old)<3
                    track['contradiction_count']=track['contradiction_count']+1 if same else 1
                    track['contradiction_center']=o['center'].copy()
                    if track['contradiction_count']>=self.structure['memory']['contradiction_observations']:
                        updated=translate_component(prior,o['center'])
                        track.update(value=updated,frame=self.frame,source='relocalized_current_center',valid=True,misses=0,contradiction_count=0);used.add(j)
                else:track['contradiction_count']=0
        # A stable new component may revise inventory only before any interaction.
        # Once contact started, retain it as unresolved evidence, never restart a grasp.
        unmatched=[o for j,o in enumerate(objects) if j not in used and all(np.linalg.norm(o['center']-t['value']['center'])>12 for t in self.tracks)]
        candidates=[]
        for obj in unmatched:
            old=next((c for c in self.inventory_candidates if np.linalg.norm(c['value']['center']-obj['center'])<4),None)
            count=old['count']+1 if old else 1;candidates.append(dict(value=obj,count=count))
            if count>=2 and not self.interaction_started and len(self.tracks)<2:
                self.tracks.append(self._new_track(obj,rgb));self.inventory_revision+=1
        self.inventory_candidates=candidates
        if not self.interaction_started and rgb is not None:
            im=cv2.resize(rgb,(320,240));remove=[]
            for i,track in enumerate(self.tracks):
                if track['misses']<2:continue
                x,y,w,h=np.rint(track['value']['bbox']).astype(int);roi=im[max(0,y):min(240,y+h),max(0,x):min(320,x+w)]
                clear=roi.size>0 and float(np.mean(np.min(roi,axis=2)>225))>.97
                track['clear_count']=track['clear_count']+1 if clear else 0
                if track['clear_count']>=2:remove.append(i)
            if remove and len(remove)<len(self.tracks):
                self.tracks=[t for i,t in enumerate(self.tracks) if i not in remove];self.inventory_revision+=1
        if not self.interaction_started:self.tracks.sort(key=lambda t:(t['value']['center'][0]>=160,-t['value']['center'][1]))

    def _template(self,template):
        import copy
        meta=copy.deepcopy(self.structure['templates'][template]);a=self.data['trajectories'][template,:meta['length']].astype(float).copy()
        if self.structure.get('timing_mode','source')!='median':return meta,a
        goal=self.structure['timing_medians'][','.join(map(str,meta['mode']))]
        pairs=[(0.,0.),(float(meta['length']-1),float(goal['length']-1))]
        for i,e in enumerate(meta['events']):
            for k in ('close_start','close_end','open_start','open_end'):pairs.append((float(e[k]),float(goal['events'][i][k])))
        pairs.sort();sx=[];tx=[]
        for s,t in pairs:
            if not sx or s>sx[-1]:sx.append(s);tx.append(max(t,tx[-1]+.01) if tx else t)
        times=np.interp(np.arange(goal['length']),tx,sx)
        a=normalize_actions(np.stack([np.interp(times,np.arange(len(a)),a[:,j]) for j in range(16)],1))
        for e in meta['events']:
            for k in ('close','close_start','close_end','open','open_start','open_end','leave','arrive'):
                e[k]=int(np.clip(round(np.interp(e[k],sx,tx)),0,len(a)-1))
        meta['length']=len(a)
        return meta,a

    def _choose(self):
        mode=mode_for([t['value'] for t in self.tracks]);eligible=[i for i,m in enumerate(self.structure['templates']) if tuple(m['mode'])==mode]
        if not eligible:
            self.debug['unsupported_mode']=list(mode);return None
        f=np.concatenate([t['value']['desc'] for t in self.tracks]+[self.basket['value']['desc']])
        distance=[]
        weights=np.tile(np.array(self.structure.get('retrieval_weights',[6,6,.8,.8,1,.7,.13,.13,.2,.2,.2,.2])),len(self.tracks)+1)
        for i in eligible:
            d=f-self.data['features'][i,:len(f)]
            distance.append(float(np.sum((d*weights)**2)))
        k=int(np.argmin(distance));self.debug['template_distance']=distance[k]
        return eligible[k]

    def _warp(self,template):
        meta,a=self._template(template)
        if self.config=='raw_retrieval': return normalize_actions(a)
        t=np.arange(len(a));cal=self.data['pick_coef'];release=self.data['place_coef']
        for side in (0,1):
            ev=[e for e in meta['events'] if e['side']==side]
            if not ev: continue
            knots=[0.];offsets=[np.zeros(3)];yawknots=[0.];yaws=[0.]
            for e in ev:
                track=self.tracks[e['object']];state=self.event_states.get(e['object'],{})
                d=state.get('pick',track['value']['desc']);source=self.data.get('pick_entry_features',self.data['features'].reshape(len(self.data['features']),3,12))[template,e['object']]
                pick=calibration_features(d,'pick')@cal
                # Calibrated source subtraction isolates geometric changes from model bias.
                delta=pick-calibration_features(source,'pick')@cal
                b=state.get('place',self.basket['value']['desc']);sb=self.data['place_entry_features'][template,e['object']]
                delta_place=calibration_features(b,'place')@release-calibration_features(sb,'place')@release
                if self.config=='absolute_geometry':
                    delta=pick-a[e['close'],side*8:side*8+3]
                    delta_place=calibration_features(b,'place')@release+self.data['place_bias'][side]-a[e['open'],side*8:side*8+3]
                # Long-object principal axes support a unique axial orientation correction.
                angle=0.
                if d[5]*3>1.65 and source[5]*3>1.65:
                    angle=wrap_axis(world_angle(d,cal)-world_angle(source,cal))
                elif 'object_rect' in self.data and track['value']['rect_fill']>=.90 and self.data['object_rect'][template,e['object'],1]>=.90:
                    dd=d.copy();ss=source.copy();da=track['value']['rect_angle'];sa=self.data['object_rect'][template,e['object'],0]
                    dd[6:8]=[np.cos(2*da),np.sin(2*da)];ss[6:8]=[np.cos(2*sa),np.sin(2*sa)]
                    delta_angle=world_angle(dd,cal)-world_angle(ss,cal)
                    angle=(delta_angle+np.pi/4)%(np.pi/2)-np.pi/4
                cs=e['close_start'];ce=e['close_end'];leave=e['leave'];arrive=e['arrive'];oe=e['open_end']
                approach=max(knots[-1]+1,cs-12)
                for pos,off in [(approach,delta),(leave,delta),(max(leave+1,arrive),delta_place),(oe,delta_place)]:
                    if pos>knots[-1]:knots.append(float(pos));offsets.append(off)
                yawknots.extend([float(approach),float(oe)]);yaws.extend([float(angle),float(angle)])
            last=ev[-1];j=side*8
            # A demonstrated home return remains a home return; terminal deposit is held.
            home=np.linalg.norm(a[-1,j:j+3]-a[0,j:j+3])<.025
            if home:
                knots.append(float(len(a)-1));offsets.append(np.zeros(3));yawknots.append(float(len(a)-1));yaws.append(0.)
            a[:,j:j+3]+=np.stack([np.interp(t,knots,np.array(offsets)[:,k]) for k in range(3)],1)
            ya=np.interp(t,yawknots,yaws)
            a[:,j+3:j+7]=rotate_yaw(a[:,j+3:j+7],ya)
        return normalize_actions(a)

    def _interior_correspondence(self,track):
        missing=dict(new_correspondence=False,score=None,baseline=None)
        if self.initial_rgb is None or self.current_rgb is None or self.basket is None:return missing
        patch=track['appearance_patch'];bx,by,bw,bh=np.rint(self.basket['value']['bbox']).astype(int)
        bx=max(0,bx);by=max(0,by);now=cv2.resize(self.current_rgb,(320,240))
        roi=now[by:min(240,by+bh),bx:min(320,bx+bw)];old=self.initial_rgb[by:min(240,by+bh),bx:min(320,bx+bw)]
        if patch.size==0 or roi.shape!=old.shape or patch.shape[0]>roi.shape[0] or patch.shape[1]>roi.shape[1]:return missing
        score=float(np.max(cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)));base=float(np.max(cv2.matchTemplate(old,patch,cv2.TM_CCOEFF_NORMED)))
        return dict(new_correspondence=bool(score>=.65 and score-base>=.12),score=score,baseline=base)

    def _boundary_evidence(self,measured):
        if self.meta is None:return
        for e in self.meta['events']:
            i=e['object'];j=e['side']*8;track=self.tracks[i]
            if self.cursor>=e['close_end'] and track['status']=='available':
                near=np.linalg.norm(measured[j:j+3]-self.plan[e['close_end'],j:j+3])<self.structure['attainment_tolerance_m']
                grip=measured[j+7]<.35
                track['status']='carried_assumed' if near and grip else 'pickup_uncertain'
                track['source_bbox']=track['value']['bbox'].copy()
                self.evidence.append(dict(event='pickup_attempt',object=i,result='unknown',measured_attainment=bool(near),gripper_closed=bool(grip)))
            if self.cursor<e['open_end']:continue
            self.attempted.add(i)
            if i not in self.verified:track['status']='released_pending'
            # Reassess after release, even when the first observation was occluded.
            interior=self._interior_correspondence(track);clear=False;present=False
            if self.current_rgb is not None:
                image=cv2.resize(self.current_rgb,(320,240));x,y,w,h=np.rint(track['source_bbox']).astype(int)
                roi=image[max(0,y):min(240,y+h),max(0,x):min(320,x+w)]
                if roi.size:
                    hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)
                    warm=(hsv[:,:,1]>55)&(hsv[:,:,0]<40)&(hsv[:,:,2]>100)
                    clear=bool(np.mean(warm)<.10)
                    patch=track['appearance_patch']
                    if roi.shape==patch.shape:
                        similarity=float(cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)[0,0])
                        present=similarity>.90 and np.mean(np.max(roi,axis=2)<60)<.02
            old=self.outcomes.get(i,{})
            # Attainment is remembered from the boundary; later clear views can verify.
            near=old.get('measured_attainment',False) or np.linalg.norm(measured[j:j+3]-self.plan[e['open_end'],j:j+3])<self.structure['attainment_tolerance_m']
            opened=old.get('gripper_open',False) or measured[j+7]>.65
            contradiction_count=old.get('contradiction_count',0)+1 if present else 0
            result='supported' if near and opened and clear and interior['new_correspondence'] else ('contradicted' if contradiction_count>=2 else 'unknown')
            if i in self.verified and result=='unknown':result='supported'
            row=dict(event='deposit',object=i,result=result,measured_attainment=bool(near),gripper_open=bool(opened),original_location_clear=clear,source_object_present=present,contradiction_count=contradiction_count,interior_correspondence=interior,observation=self.frame)
            if result=='supported':self.verified.add(i);track['status']='verified_deposited'
            if result=='contradicted':self.verified.discard(i);track['status']='release_contradicted'
            if not old or old.get('result')!=result:self.evidence.append(row.copy())
            self.outcomes[i]=row

    def _unfinished_boundary(self,measured):
        if self.meta is None:return None
        for e in self.meta['events']:
            for boundary,closed in ((e['close_end'],True),(e['open_end'],False)):
                if boundary<=self.cursor<boundary+16:
                    grip=float(measured[e['side']*8+7])
                    if (closed and grip>.75) or (not closed and grip<.25):return boundary,e['side'],closed,grip
        return None

    def _start_plan(self,measured,reentry=False):
        self.template=self._choose()
        if self.template is None:return False
        self.meta,_=self._template(self.template);self.event_states={};self.cursor=0;self.stage=-1
        self.stage_bounds=sorted({0,self.meta['length'],*[e[k] for e in self.meta['events'] for k in ('close_end','open_end')]})
        for e in self.meta['events']:
            if not any(x['side']==e['side'] and x['close']<e['close'] for x in self.meta['events']):
                self.event_states[e['object']]={'pick':self.tracks[e['object']]['value']['desc'].copy()}
        self.plan=self._warp(self.template);self.planned_inventory_revision=self.inventory_revision
        if reentry:
            # No contact has occurred: a new invocation starts at measured pose.
            end=max(1,min(e['close_start'] for e in self.meta['events'])-12)
            for side in (0,1):
                j=side*8;delta=measured[j:j+3]-self.plan[0,j:j+3]
                self.plan[:end,j:j+3]+=np.linspace(1,0,end)[:,None]*delta
                q0=measured[j+3:j+7].copy();qt=self.plan[:end,j+3:j+7].copy()
                if np.dot(q0,qt[0])<0:q0=-q0
                mix=np.linspace(1,0,end)[:,None];self.plan[:end,j+3:j+7]=mix*q0+(1-mix)*qt
            self.plan=normalize_actions(self.plan);self.reentry_count+=1
        return True

    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        measured=getattr(observation,'robot_state',None)
        if measured is None:measured=getattr(observation,'initial_state',None)
        if measured is None:raise ValueError('current measured RAW16 state is required')
        measured=normalize_actions(np.asarray(measured)[None])[0]
        self.current_rgb=getattr(observation,'rgb',None);self.frame+=1;self._update_features(self.current_rgb)
        reentry=self.template is not None and not self.interaction_started and self.inventory_revision!=self.planned_inventory_revision
        if self.template is None or reentry:
            if self.basket is None or not self.tracks or not self._start_plan(measured,reentry):
                self.pending_advances=[self.cursor]*horizon;self.debug.update(stage='await_supported_visual_configuration',issued_count=self.issued_count,task_effect='unknown')
                return np.repeat(measured[None],horizon,0)
        lag=self._unfinished_boundary(measured)
        if lag is not None:
            boundary,side,closed,grip=lag;error=grip if closed else 1-grip
            if self.lag is None or self.lag['boundary']!=boundary:
                self.lag=dict(boundary=boundary,start_issued=self.issued_count,progress_issued=self.issued_count,best_error=error)
            if self.lag['best_error']-error>=.02:self.lag.update(best_error=error,progress_issued=self.issued_count)
            limits=self.structure.get('continuation_budget',{'no_progress_commands':32,'total_commands':48})
            stopped=self.issued_count-self.lag['progress_issued']>=limits['no_progress_commands'] or self.issued_count-self.lag['start_issued']>=limits['total_commands']
            self.pending_advances=[self.cursor]*horizon
            if stopped:
                self.halted='unsupported_gripper_nonattainment';self.last_chunk=np.repeat(measured[None],horizon,0)
                self.debug.update(stage=self.halted,task_effect='unknown',cursor=self.cursor,issued_count=self.issued_count,continuation_attempts=self.issued_count-self.lag['start_issued'])
            else:
                self.last_chunk=np.repeat(self.plan[boundary:boundary+1],horizon,0)
                self.debug.update(stage='continue_unfinished_interaction',task_effect='unknown',cursor=self.cursor,issued_count=self.issued_count,continuation_attempts=self.issued_count-self.lag['start_issued'])
            return self.last_chunk.copy()
        self.lag=None;self.halted=None;self._boundary_evidence(measured)
        newstage=int(np.searchsorted(self.stage_bounds,self.cursor,side='right')-1)
        if newstage!=self.stage:
            self.stage=newstage
            for e in self.meta['events']:
                state=self.event_states.setdefault(e['object'],{})
                previous=[x for x in self.meta['events'] if x['side']==e['side'] and x['close']<e['close']]
                if 'pick' not in state and (not previous or self.cursor>=previous[-1]['open_end']):state['pick']=self.tracks[e['object']]['value']['desc'].copy()
                if 'place' not in state and self.cursor>=e['close_end']:state['place']=self.basket['value']['desc'].copy()
            refreshed=self._warp(self.template)
            # An initial/reentry prefix is already anchored at the measured start.
            if self.cursor>0:self.plan[self.cursor:]=refreshed[self.cursor:]
            start=min(self.cursor,len(self.plan)-1);n=min(8,len(self.plan)-start)
            for j in (0,8):
                delta=measured[j:j+3]-self.plan[start,j:j+3]
                if np.linalg.norm(delta)<.06:self.plan[start:start+n,j:j+3]+=np.linspace(1,0,n)[:,None]*delta
        idx=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);self.pending_advances=(idx+1).tolist()
        self.last_chunk=normalize_actions(self.plan[idx]);self.last_measured=measured.copy()
        terminal=self.cursor>=len(self.plan);contradicted=any(o['result']=='contradicted' for o in self.outcomes.values())
        effect='supported' if len(self.verified)==len(self.tracks) else ('contradicted' if contradicted else 'unknown')
        stage='unsupported_outcome' if terminal and contradicted else ('terminal_pending_verification' if terminal and effect=='unknown' else self.stage)
        self.debug.update(stage=stage,cursor=self.cursor,issued_count=self.issued_count,template_episode=self.meta['episode'],mode=self.meta['mode'],terminal=terminal,task_effect=effect,attempted_objects=sorted(self.attempted),verified_objects=sorted(self.verified),inventory_revision=self.inventory_revision,reentry_count=self.reentry_count,late_unresolved_components=len(self.inventory_candidates) if self.interaction_started else 0,feature_tracks=[dict(status=t['status'],valid=bool(t['valid']),age=self.frame-t['frame'],shape_age=self.frame-t['shape_frame'],source=t['source']) for t in self.tracks],outcomes=list(self.outcomes.values()))
        return self.last_chunk.copy()

    def on_action_issued(self,action):
        a=normalize_actions(np.asarray(action)[None])[0];self.issued_history.append(a.copy());self.issued_history=self.issued_history[-512:];self.issued_count+=1
        if self.pending_advances:self.cursor=max(self.cursor,int(self.pending_advances.pop(0)))
        if self.meta and self.cursor>=min(e['close_start'] for e in self.meta['events']):self.interaction_started=True

    def get_debug_state(self):
        return json.loads(json.dumps(self.debug))


def load_policy(bundle_dir):
    return Policy(bundle_dir)
