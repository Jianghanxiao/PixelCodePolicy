"""Non-neural causal geometry and event-aligned manipulation policy.

Learned numerical assets contain only the declared demonstration partition.
RGB is already RGB: no recording-specific channel conversion is done here.
"""
from pathlib import Path
import json
import zlib
import numpy as np
import cv2
from scipy.spatial.transform import Rotation, Slerp

SKILLS = ('approach', 'secure', 'lift', 'transport_place', 'release_settle')
XYZ = np.array([0, 1, 2, 8, 9, 10])

def unit(q):
    q = np.asarray(q, dtype=float)
    return q / max(float(np.linalg.norm(q)), 1e-12)

def rquat(q):
    q = unit(q)
    return Rotation.from_quat(q[[1, 2, 3, 0]])

def wquat(r):
    q = r.as_quat()
    return q[..., [3, 0, 1, 2]]

def qdist(a, b):
    return float(2 * np.arccos(np.clip(abs(np.dot(unit(a), unit(b))), 0, 1)))

def qslerp(a, b, t):
    aa, bb = unit(a), unit(b)
    if np.dot(aa, bb) < 0:
        bb = -bb
    t = np.asarray(t, dtype=float)
    angle = np.arccos(np.clip(np.dot(aa, bb), -1, 1))
    if angle < 1e-7:
        return np.broadcast_to(aa, t.shape + (4,)).copy()
    return (np.sin((1-t)[..., None] * angle)*aa + np.sin(t[..., None]*angle)*bb)/np.sin(angle)

def normalize_rows(a):
    a = np.asarray(a, dtype=float).copy()
    for q in (3, 11):
        a[..., q:q+4] /= np.maximum(np.linalg.norm(a[..., q:q+4], axis=-1, keepdims=True), 1e-12)
    a[..., [7, 15]] = np.clip(a[..., [7, 15]], 0, 1)
    return a

def _contours(mask):
    return cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

def extract_features(rgb, variant='separate'):
    """Three appearance masks plus polygon/ellipse geometry, no hidden labels.

    The top-left and two edge directions remain meaningful when the far edge of
    the region is outside the image. An ellipse fit excludes image clipping
    edges, instead of treating that edge as part of the rounded object's shape.
    """
    if rgb is None:
        return {'pad': None, 'mouse': None}
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Expected uint8 HWC RGB')
    H, W = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    _, sat, val = np.moveaxis(hsv, -1, 0)
    roi = np.zeros((H,W), bool)
    roi[int(.30*H):, :] = True
    if variant == 'saturation':
        masks = [('saturated', (sat > 90) & (val > 60))]
    elif variant == 'union':
        masks = [('union', (sat > 90) | ((val < 198) & (sat < 75)))]
    else:
        masks = [('saturated', (sat > 90) & (val > 60)),
                 ('black', val < 48),
                 ('gray', (val > 140) & (val < 205) & (sat < 75))]
    pads = []
    for appearance, mask in masks:
        for c in _contours(cv2.morphologyEx((mask & roi).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))):
            area = cv2.contourArea(c)
            if not 400 < area < .06*H*W:
                continue
            rect = cv2.minAreaRect(c)
            dims = sorted(rect[1]); small, big = dims
            if small < 12 or not 1.15 < big/small < 4.8:
                continue
            fill = area/max(small*big,1)
            solidity = area/max(cv2.contourArea(cv2.convexHull(c)),1)
            if fill < .62 or solidity < .90:
                continue
            poly = cv2.approxPolyDP(c, max(1.0,.025*cv2.arcLength(c,True)),True)[:,0,:].astype(float)
            if not 4 <= len(poly) <= 7:
                continue
            # The region's short upper edge is approximately horizontal.
            upper = np.flatnonzero(poly[:,1] < poly[:,1].min()+20*H/240)
            k = int(upper[np.argmin(poly[upper,0])]); tl = poly[k]
            adjacent = [poly[(k-1)%len(poly)], poly[(k+1)%len(poly)]]
            top = [p for p in adjacent if p[0] > tl[0]+8 and abs(p[1]-tl[1]) < .65*(p[0]-tl[0])]
            left = [p for p in adjacent if p[1] > tl[1]+20 and abs(p[0]-tl[0]) < .6*(p[1]-tl[1])]
            if not top or not left:
                continue
            tr, bl = top[0], left[0]
            top_slope = (tr[1]-tl[1])/max(tr[0]-tl[0],1)
            left_slope = (bl[0]-tl[0])/max(bl[1]-tl[1],1)
            cm=np.zeros((H,W),np.uint8);cv2.drawContours(cm,[c],-1,1,-1)
            boundary=[]
            for yy in range(int(tl[1])+4,min(int(bl[1])-3,int(tl[1]+.65*(bl[1]-tl[1])))):
                xx=np.flatnonzero(cm[yy])
                if len(xx):boundary.append((yy,float(xx.min())))
            if len(boundary)>8:
                arr=np.array(boundary);co=np.polyfit(arr[:,0],arr[:,1],1);res=arr[:,1]-np.polyval(co,arr[:,0]);keep=np.abs(res-np.median(res))<2
                if keep.sum()>7:left_slope=float(np.polyfit(arr[keep,0],arr[keep,1],1)[0])
            clipped = bool(np.any(poly[:,0] <= 0) or np.any(poly[:,0] >= W-1) or np.any(poly[:,1] >= H-1))
            conf = min(1., solidity)*min(1.,fill/.80)
            pads.append({'anchor':tl, 'top_slope':float(top_slope), 'left_slope':float(left_slope),
                         'visible_width':float(np.linalg.norm(tr-tl)), 'visible_height':float(np.linalg.norm(bl-tl)),
                         'polygon':poly, 'appearance':appearance, 'area':float(area), 'fill':float(fill),
                         'confidence':float(conf), 'clipped':clipped, '_contour':c})
    pads.sort(key=lambda p:(p['confidence'],p['area']),reverse=True)
    pad = pads[0] if pads else None
    excluded = np.zeros((H,W), np.uint8)
    # Neutral black region fringes can touch the rounded object after JPEG.
    for p in pads:
        if p['appearance'] == 'black':
            cv2.drawContours(excluded,[p['_contour']],-1,1,-1)
    excluded = cv2.dilate(excluded,np.ones((7,7),np.uint8))
    mice = []
    dark = (val >= 45) & (val < 145) & (sat < 65) & roi & ~excluded.astype(bool)
    kernel=np.ones((3,3),np.uint8)
    primary=cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    fallback=cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_OPEN,kernel)
    def qualifying_contours(mask):
        result=[]
        for cc in _contours(mask):
            aa=cv2.contourArea(cc);rr=cv2.minAreaRect(cc);pp=cv2.arcLength(cc,True)
            ff=aa/max(np.prod(rr[1]),1);ss=aa/max(cv2.contourArea(cv2.convexHull(cc)),1)
            if 400<aa<3500 and .72<ff<.94 and ss>.90 and 4*np.pi*aa/max(pp*pp,1)>.66:
                result.append(cc)
        return result
    contours=qualifying_contours(primary)
    if not contours:contours=qualifying_contours(fallback)
    for c in contours:
        area = cv2.contourArea(c)
        if not 180 < area < .05*H*W or len(c) < 6:
            continue
        rect = cv2.minAreaRect(c); fill=area/max(np.prod(rect[1]),1)
        hull = cv2.contourArea(cv2.convexHull(c)); solidity=area/max(hull,1)
        perimeter = cv2.arcLength(c,True); circularity=4*np.pi*area/max(perimeter**2,1)
        if solidity < .86 or fill < .62 or fill > .96 or circularity < .40:
            continue
        pts = c[:,0,:]
        clean = pts[(pts[:,0]>1)&(pts[:,0]<W-2)&(pts[:,1]>1)&(pts[:,1]<H-2)]
        if len(clean)<6:
            continue
        (cx,cy),(d0,d1),angle = cv2.fitEllipse(clean[:,None,:])
        major,minor=max(d0,d1),min(d0,d1)
        if not 1.20 < major/max(minor,1) < 3.2 or not 16 < minor < 65 or not 25 < major < 105:
            continue
        theta=np.deg2rad(angle + (90 if d1>d0 else 0))
        axis=np.array([np.cos(theta),np.sin(theta)])
        if axis[0] < 0:
            axis=-axis
        center=np.array([cx,cy]); clipped=bool(np.any(pts[:,0]<=1)|np.any(pts[:,0]>=W-2)|np.any(pts[:,1]>=H-2))
        if not -5<cx<W+10 or not .3*H<cy<H+10:
            continue
        conf=min(1.,solidity/.97)*min(1.,circularity/.66)*min(1.,fill/.77)
        # End asymmetry is retained as evidence, never a hard identity label.
        moment=cv2.moments(c); centroid=np.array([moment['m10'],moment['m01']])/moment['m00']
        asym=float(np.dot(centroid-center,axis)/max(major,1))
        mice.append({'center':center,'axis':axis,'major':float(major),'minor':float(minor),
                     'asymmetry':asym,'area':float(area),'confidence':float(conf),
                     'clipped':clipped,'fill':float(fill),'circularity':float(circularity),
                     'solidity':float(solidity)})
    mice.sort(key=lambda m:m['confidence'],reverse=True)
    # Ambiguity is a confidence penalty, rather than a confident arbitrary pick.
    mouse=mice[0] if mice else None
    if mouse is not None and len(mice)>1 and mice[1]['confidence']>.90*mouse['confidence']:
        mouse=dict(mouse);mouse['confidence']*=.55;mouse['ambiguous']=True
    if pad is not None:
        pad={k:v for k,v in pad.items() if k!='_contour'}
    return {'pad':pad,'mouse':mouse,'pad_candidates':len(pads),'mouse_candidates':len(mice)}

def mouse_vector(mouse):
    u,v=mouse['center']/np.array([320.,240.]);x,y=mouse['axis']
    return np.array([1,u,v,u*u,u*v,v*v,x*x-y*y,2*x*y,mouse['major']/70,mouse['minor']/40,mouse['asymmetry']])

def pad_vector(pad):
    u,v=pad['anchor']/np.array([320.,240.]);ls=pad['left_slope'];ts=pad['top_slope']
    return np.array([1,u,v,u*u,u*v,v*v,ls,ts])

def target_position(pad,model):
    if 'pad_use_projective' in model and bool(model['pad_use_projective'][0]):
        u,v=pad['anchor']/np.array([320.,240.]);h=model['pad_homography'];den=1+h[6]*u+h[7]*v
        if abs(den)<.1:raise ValueError('Unsupported projective destination geometry')
        xy=np.array([h[0]*u+h[1]*v+h[2],h[3]*u+h[4]*v+h[5]])/den
        return np.r_[xy,model['pad_coef'][0,2]]
    return pad_vector(pad)@model['pad_coef']


def segmentation(actions):
    """Events from the active measured gripper and lift, never task metadata."""
    side=0 if np.ptp(actions[:,0:3],axis=0).sum()>np.ptp(actions[:,8:11],axis=0).sum() else 8
    g=actions[:,side+7]
    close=int(np.flatnonzero(g<.5)[0]);release=int(np.flatnonzero((np.arange(len(g))>close)&(g>.5))[0])
    close_start=int(np.flatnonzero(g<.995)[0])
    # Stable closure dwell ends at the first clear upward motion.
    base=float(np.median(actions[close+5:close+14,side+2]))
    lift_start=int(np.flatnonzero((np.arange(len(g))>close+5)&(actions[:,side+2]>base+.002))[0])
    peak=int(close+np.argmax(actions[close:release,side+2]))
    high=int(np.flatnonzero((np.arange(len(g))>lift_start)&(actions[:,side+2]>=base+.095))[0])
    release_start=int(np.flatnonzero((np.arange(len(g))>high)&(g>.005))[0])
    return side,np.array([0,close_start,lift_start,high+1,release_start,len(actions)],int)

class FeatureMemory:
    def __init__(self, calibration):
        self.cal=calibration;self.reset()
    def reset(self):
        self.items={};self.observation_index=-1;self.events=[];self.attached=False;self.last_stamp=None
    def update(self,rgb,issued,stage):
        fresh=extract_features(rgb)
        stamp=(int(issued),None if rgb is None else zlib.adler32(np.ascontiguousarray(rgb).tobytes()))
        if stamp==self.last_stamp:return fresh
        self.last_stamp=stamp;self.observation_index+=1
        for name,key in [('pad','anchor'),('mouse','center')]:
            d=fresh[name];old=self.items.get(name)
            if d is None or d['confidence']<self.cal['feature_min_confidence']:
                continue
            if name=='mouse' and self.attached:
                # A moved/occluded source estimate cannot still be a world-fixed target.
                continue
            if old is not None:
                previous=old['feature']
                if name=='pad' and (d['appearance']!=previous['appearance'] or abs(d['left_slope']-previous['left_slope'])>.05 or not .65<d['area']/previous['area']<1.15):
                    continue
                if name=='mouse' and (not .70<d['major']/previous['major']<1.3 or abs(np.dot(d['axis'],previous['axis']))<.94):
                    continue
                jump=float(np.linalg.norm(d[key]-old['feature'][key]))
                limit=self.cal['stationary_update_px'][name]
                if jump>limit:
                    if d['confidence']<previous['confidence']*.97:continue
                    self.events.append({'type':'contradiction','entity':name,'jump_px':jump,'issued':int(issued)})
                    # Strong contradictory observations need a second consistent decision.
                    pending=old.get('pending')
                    if pending is None or np.linalg.norm(d[key]-pending[key])>limit:
                        old['pending']=d;old['contradictory']=True;continue
                elif old.get('contradictory'):
                    old.pop('pending',None);old['contradictory']=False
            self.items[name]={'feature':d,'issued':int(issued),'observation':self.observation_index,'valid':True,
                              'source':'current_head_rgb','contradictory':False}
        return fresh
    def get(self,name):
        x=self.items.get(name)
        return x['feature'] if x is not None and x['valid'] else None
    def invalidate_source(self):
        self.attached=True
        if 'mouse' in self.items:self.items['mouse']['valid']=False
    def summary(self,issued):
        return {k:{'confidence':float(v['feature']['confidence']),'age_issued':int(issued-v['issued']),
                   'source':v['source'],'valid':bool(v['valid']),'contradictory':bool(v.get('contradictory',False))}
                for k,v in self.items.items()}

def _warp(template,source_start,new_start,new_end):
    """Endpoint-conditioned reuse of a complete measured motion, including SO(3)."""
    n=len(template);u=np.linspace(1/max(n,1),1,n);a=template.copy();source_end=template[-1]
    # Arc-length blending preserves the exemplar's non-straight path and dwell.
    for side in (0,8):
        p0=source_start[side:side+3];p1=source_end[side:side+3]
        delta=p1-p0;den=float(delta@delta)
        if den>1e-7:
            w=np.clip((template[:,side:side+3]-p0)@delta/den,0,1)
        else:w=u
        a[:,side:side+3]+=(1-w[:,None])*(new_start[side:side+3]-p0)+w[:,None]*(new_end[side:side+3]-p1)
        ds=rquat(new_start[side+3:side+7])*rquat(source_start[side+3:side+7]).inv()
        de=rquat(new_end[side+3:side+7])*rquat(source_end[side+3:side+7]).inv()
        corrections=Slerp([0,1],Rotation.concatenate([ds,de]))(u)
        base=Rotation.from_quat(template[:,[side+4,side+5,side+6,side+3]])
        a[:,side+3:side+7]=wquat(corrections*base)
    return normalize_rows(a)

class Policy:
    def __init__(self,bundle_dir):
        self.bundle=Path(bundle_dir)
        self.meta=json.loads((self.bundle/'task_structure.json').read_text())
        self.cal=self.meta['calibration'];self.model=np.load(self.bundle/'parameters.npz',allow_pickle=False)
        self.reset()
    def reset(self):
        self.memory=FeatureMemory(self.cal);self.stage=0;self.plan=None;self.cursor=0;self.stage_issued=0
        self.issued=0;self.issued_history=[];self.active_side=None;self.entry_records=[]
        self.evidence=[];self.status='awaiting_features';self.last_measured=None;self.last_issued=None
        self.source_feature=None;self.source_goal=None;self.source_q=None;self.template_episode=None
        self.measured_progress=0;self.wait_issued=0;self.terminal=False;self.last_fresh=None
        self.contrary_source_observations=0;self.last_effect_observation_issued=-1;self.terminal_hold_command=None
    def _support(self,x,kind):
        lo=self.model[kind+'_lo'];hi=self.model[kind+'_hi'];scale=np.maximum(hi-lo,.02)
        return float(np.max(np.maximum(np.maximum(lo-x,x-hi),0)/scale))
    def _geometry(self):
        m=self.memory.get('mouse');p=self.memory.get('pad')
        if m is None or p is None:return False
        x=mouse_vector(m);self.source_feature=m
        self.source_goal=x@self.model['mouse_coef']
        self.active_side=int(self.source_goal[0]>self.cal['arm_split_x'])*8
        self.source_q=self._grasp_q(m,self.active_side)
        self.geometry_support={'mouse':self._support(x,'mouse'),'pad':self._support(pad_vector(p),'pad')}
        return True
    def _grasp_q(self,m,side):
        x=mouse_vector(m);samples=self.model['mouse_samples'];sides=self.model['sides']
        angle=np.arctan2(m['axis'][1],m['axis'][0]);sample_angle=self.model['mouse_angles']
        da=.5*np.abs(np.arctan2(np.sin(2*(sample_angle-angle)),np.cos(2*(sample_angle-angle))))
        score=da/.40+np.linalg.norm((samples[:,1:3]-x[1:3])*np.array([1.0,.3]),axis=1)
        score[sides!=side]=np.inf
        if 'mouse_valid_mask' in self.model:score[~self.model['mouse_valid_mask']]=np.inf
        if not np.isfinite(score).any():raise ValueError('No supported visual grasp sample for active arm')
        k=int(np.argmin(score))
        # A fitted planar derivative converts the observed axis into world yaw.
        def mapped(point):
            f=x.copy();u,v=point/np.array([320.,240.]);f[1:6]=[u,v,u*u,u*v,v*v]
            return f@self.model['mouse_coef']
        d=mapped(m['center']+m['axis']*3)-mapped(m['center']-m['axis']*3)
        world_angle=np.arctan2(d[1],d[0]);alpha=-world_angle/2
        sourceq=self.model['grasp_quats'][k];sourcealpha=np.arctan2(sourceq[1],sourceq[0])
        # Gripper symmetry creates demonstrated 180-degree EE branches. Preserve
        # the nearest supported branch, rather than averaging across it.
        alphas=alpha+np.arange(-2,3)*np.pi/2
        alpha=float(alphas[np.argmin(np.abs(np.arctan2(np.sin(alphas-sourcealpha),np.cos(alphas-sourcealpha))))])
        nominal=np.array([np.cos(alpha),np.sin(alpha),np.cos(alpha),-np.sin(alpha)])/np.sqrt(2)
        reference=self.model['ideal_grasp_quats'][k]
        residual=rquat(sourceq)*rquat(reference).inv()
        return unit(wquat(residual*rquat(nominal)))
    def _end(self,state):
        side=self.active_side;end=state.copy();j=side//8
        if self.stage==0:
            end[side:side+3]=self.source_goal+self.model['source_stage_offsets'][j,0]
            end[side+3:side+7]=self.source_q;end[side+7]=1.
        elif self.stage==1:
            # Close from this invocation's measured contact pose, preserving
            # approach geometry rather than returning to an initial estimate.
            end[side:side+3]+=self.model['close_deltas'][j]
            end[side+7]=0.
        elif self.stage==2:
            end[side:side+3]+=self.model['lift_deltas'][j]
            # Hold the acquired relation; no source-pose re-estimation after grasp.
            end[side+7]=0.
        elif self.stage==3:
            pad=self.memory.get('pad')
            if pad is None:raise RuntimeError('No historically supported destination geometry')
            end[side:side+3]=target_position(pad,self.model)+self.model['place_stage_offsets'][j]
            candidates=np.flatnonzero(self.model['sides']==side)
            # Final orientations have distinct symmetry branches. Keep the
            # branch supported by this acquired grasp; never average branches.
            k=min(candidates,key=lambda k:qdist(self.model['grasp_quats'][k],state[side+3:side+7]))
            end[side+3:side+7]=self.model['place_quat_samples'][k];end[side+7]=0.
        elif self.stage==4:
            end[side:side+3]+=self.model['release_deltas'][j]
            end[side+7]=1.
        return normalize_rows(end)
    def _make_plan(self,state):
        end=self._end(state);side=self.active_side
        lengths=self.model['lengths'];sides=self.model['sides'];starts=self.model['starts'];ends=self.model['ends']
        # Reuse an entire corresponding skill, adapting both entry and exit.
        score=np.full(len(sides),np.inf)
        for k in np.flatnonzero(sides==side):
            ds=np.linalg.norm((starts[k,self.stage,side:side+3]-state[side:side+3])/np.array([.12,.12,.05]))
            de=np.linalg.norm((ends[k,self.stage,side:side+3]-end[side:side+3])/np.array([.12,.12,.05]))
            dq=qdist(starts[k,self.stage,side+3:side+7],state[side+3:side+7])+qdist(ends[k,self.stage,side+3:side+7],end[side+3:side+7])
            score[k]=ds+de+dq/.7
        k=int(np.argmin(score));n=int(lengths[k,self.stage]);template=self.model['trajectories'][k,self.stage,:n]
        self.plan=_warp(template,starts[k,self.stage],state,end)
        # Inactive arm stays at the latest actual measured pose.
        other=8-side;self.plan[:,other:other+8]=state[other:other+8]
        self.plan=normalize_rows(self.plan);self.cursor=0;self.stage_issued=0;self.wait_issued=0
        self.template_episode=int(self.model['episode_ids'][k]);self.status='executing'
        self.entry_records.append({'skill':SKILLS[self.stage],'issued':int(self.issued),'template_episode':self.template_episode,
                                   'features':self.memory.summary(self.issued),'support_distance':float(score[k])})
    def _effect(self,state,fresh):
        side=self.active_side;out={'skill':SKILLS[self.stage],'issued':int(self.issued),'effect':'unknown'}
        if self.stage==0:
            out['effect']='approach_attained' if np.linalg.norm(state[side:side+3]-self.plan[-1,side:side+3])<self.cal['attainment_position_m'][0] else 'unknown'
        elif self.stage==1:
            out['effect']='gripper_closed_object_unverified' if state[side+7]<self.cal['closed_gripper'] else 'unknown'
        elif self.stage==2:
            # Absence from the original location supports movement but does not
            # establish contact. A separately visible source is contrary evidence.
            m=fresh['mouse'];src=self.source_feature
            if m is not None and m['confidence']>=self.cal['verification_confidence']:
                gap=float(np.linalg.norm(m['center']-src['center']));out['source_distance_px']=gap
                if gap>src['major']*.65:out['effect']='source_moved'
                elif self.contrary_source_observations>=2:
                    out['effect']='source_still_visible_twice_with_identity_support';out['failure']=True
        elif self.stage in (3,4):
            m=fresh['mouse'];p=self.memory.get('pad')
            if m is not None and p is not None and m['confidence']>=self.cal['verification_confidence']:
                desired=pad_vector(p)@self.model['pad_center_coef'];gap=float(np.linalg.norm(m['center']-desired))
                out['untracked_candidate_destination_distance_px']=gap
                out['visual_identity']='unverified_post_contact'
                out['candidate_near_region']=bool(gap<self.cal['on_region_distance_px'])
                # Shape confidence is not post-contact identity. An unrelated
                # silhouette cannot prove placement success or terminal failure.
                out['effect']='unknown'
            out['release_measured']=bool(state[side+7]>.8)
        return out
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive integer')
        raw=getattr(observation,'robot_state',None)
        if raw is None:raw=getattr(observation,'initial_state',None)
        if raw is None:raise ValueError('Current measured RAW16 robot state is required')
        state=normalize_rows(np.asarray(raw,dtype=float))
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid measured RAW16 state')
        self.last_measured=state.copy();self.last_fresh=self.memory.update(observation.rgb,self.issued,self.stage)
        if self.stage==2 and self.source_feature is not None and self.issued!=self.last_effect_observation_issued:
            self.last_effect_observation_issued=self.issued;m=self.last_fresh['mouse'];src=self.source_feature
            consistent=m is not None and m['confidence']>=self.cal['verification_confidence'] and np.linalg.norm(m['center']-src['center'])<5 and .8<m['major']/src['major']<1.2 and abs(np.dot(m['axis'],src['axis']))>.97
            if consistent and np.linalg.norm(state[self.active_side:self.active_side+3]-self.source_goal)>.075:self.contrary_source_observations+=1
            elif m is not None:self.contrary_source_observations=0
        if self.terminal:
            self.status='terminal_'+self.status.removeprefix('terminal_')
            hold=state if self.terminal_hold_command is None else self.terminal_hold_command
            return np.repeat(hold[None,:],horizon,axis=0).astype(np.float32)
        if self.active_side is None:
            if not self._geometry():
                self.status='awaiting_reliable_initial_geometry'
                return np.repeat(state[None,:],horizon,axis=0).astype(np.float32)
            self._make_plan(state)
        side=self.active_side
        if self.plan is not None:
            d=np.linalg.norm(self.plan[:,side:side+3]-state[side:side+3],axis=1)
            self.measured_progress=int(np.argmin(d))
        if self.cursor>=len(self.plan):
            pos=float(np.linalg.norm(state[side:side+3]-self.plan[-1,side:side+3]))
            rot=qdist(state[side+3:side+7],self.plan[-1,side+3:side+7])
            grip=float(state[side+7]);grip_ok=grip>=.8 if self.stage in (0,4) else grip<=self.cal['closed_gripper']
            attained=pos<=self.cal['attainment_position_m'][self.stage] and rot<=self.cal['attainment_orientation_rad'] and grip_ok
            if not attained and self.wait_issued<self.cal['tracking_wait_budget'][self.stage]:
                self.status='waiting_for_measured_attainment' if grip_ok else 'waiting_for_measured_gripper'
                return np.repeat(self.plan[-1:,:],horizon,axis=0).astype(np.float32)
            effect=self._effect(state,self.last_fresh);effect.update(measured_endpoint_position_error_m=pos,measured_endpoint_orientation_error_rad=rot,attained=bool(attained),measured_gripper=grip,gripper_attained=bool(grip_ok));self.evidence.append(effect)
            if effect.get('failure'):
                self.terminal=True;self.status='unsupported_effect_failure'
                return np.repeat(state[None,:],horizon,axis=0).astype(np.float32)
            if not attained:
                self.terminal=True;self.status='unsupported_tracking_failure' if grip_ok else 'unsupported_gripper_nonattainment'
                if not grip_ok:self.terminal_hold_command=self.plan[-1].copy()
                hold=state if self.terminal_hold_command is None else self.terminal_hold_command
                return np.repeat(hold[None,:],horizon,axis=0).astype(np.float32)
            if self.stage==1:self.memory.invalidate_source()
            if self.stage==4:
                self.terminal=True;self.status='nominal_motion_complete_effect_'+effect['effect']
                return np.repeat(state[None,:],horizon,axis=0).astype(np.float32)
            self.stage+=1;self._make_plan(state)
        idx=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
        return self.plan[idx].astype(np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Invalid issued RAW16 action')
        self.issued+=1;self.last_issued=a.copy();self.issued_history.append(a.copy())
        # Compact actual-command history is sufficient for continuity diagnostics.
        self.issued_history=self.issued_history[-128:]
        if self.plan is not None and not self.terminal:
            if self.cursor<len(self.plan):self.cursor+=1;self.stage_issued+=1
            else:self.wait_issued+=1
    def get_debug_state(self):
        return {'skill':SKILLS[min(self.stage,4)],'status':self.status,'active_arm':None if self.active_side is None else ('left' if self.active_side==0 else 'right'),
                'issued_count':int(self.issued),'skill_issued':int(self.stage_issued),'planned_length':None if self.plan is None else len(self.plan),
                'measured_nearest_plan_row':int(self.measured_progress),'template_episode':self.template_episode,
                'feature_state':self.memory.summary(self.issued),'task_evidence':self.evidence[-5:],
                'feature_events':self.memory.events[-5:],'terminal':bool(self.terminal),'supported_retry':'new initial detection while awaiting geometry; no demonstrated post-contact retry'}

def load_policy(bundle_dir):
    return Policy(bundle_dir)
