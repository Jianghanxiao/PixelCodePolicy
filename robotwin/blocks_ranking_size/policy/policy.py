"""Interpretable color/shape features and geometrically adapted measured motions."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

XYZ = [0, 1, 2, 8, 9, 10]

def unit(q):
    q = np.asarray(q, float)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)

def qmul(a, b):
    a, b = np.broadcast_arrays(a, b)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw], -1)

def qinv(q):
    q = np.array(q, float, copy=True); q[..., 1:] *= -1
    return q

def blendq(a, b, w):
    a, b = np.broadcast_arrays(a, b)
    b = np.where(np.sum(a*b, axis=-1, keepdims=True)<0, -b, b)
    w = np.asarray(w)[..., None]
    return unit(a*(1-w)+b*w)

def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)

def yaw_of(q):
    return float(2*np.arctan2(-q[1], q[0]))

def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi

def polygon_feature(hull, seed, score, rgb, hue, sat):
    p = hull[:, 0].astype(float)
    area = float(cv2.contourArea(hull))
    if area < 25:
        return None
    mom = cv2.moments(hull)
    center = np.array([mom['m10']/mom['m00'], mom['m01']/mom['m00']])
    lo, hi = p.min(0), p.max(0)
    poly = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull, True), True)[:, 0]
    dp = np.roll(poly, -1, axis=0)-poly
    vec = np.c_[dp[:, 0]/480, -dp[:, 1]/400]
    angle = np.arctan2(vec[:, 1], vec[:, 0]); weights = np.sum(vec*vec, axis=1)
    weights[np.abs(dp[:, 0])<4] = 0
    z = np.sum(weights*np.exp(4j*angle))/max(float(weights.sum()), 1e-12)
    # Upper outline is less affected by table shadows than the full silhouette.
    top = p[p[:, 1] <= lo[1]+.45*(hi[1]-lo[1])]
    top_width = float(np.ptp(top[:, 0])) if len(top)>1 else hi[0]-lo[0]
    return dict(center=center, seed=np.array(seed, float), area=area, lo=lo, hi=hi,
                angle=np.array([z.real,z.imag]), rgb=np.array(rgb,float), hue=float(hue),
                sat=float(sat), score=float(score), top_width=top_width)

def component(im, hsv, seed, hue, sat, score=0, radius=40):
    y, x = int(np.clip(seed[1],0,im.shape[0]-1)), int(np.clip(seed[0],0,im.shape[1]-1))
    yy, xx = np.indices(im.shape[:2]); hh = hsv[:,:,0].astype(float)
    dh = np.minimum(abs(hh-hue), 180-abs(hh-hue))
    m = ((dh<12)&(hsv[:,:,1]>max(10,sat*.6))&(hsv[:,:,2]>80)&
         ((xx-x)**2+(yy-y)**2<radius**2)).astype('uint8')
    m = cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(m)
    if n<2: return None
    k = int(labels[y,x])
    if k==0:
        costs = np.linalg.norm(centers[1:]-[x,y],axis=1)
        k = 1+int(np.argmin(costs))
        if costs[k-1]>15: return None
    contours = cv2.findContours((labels==k).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours: return None
    hull = cv2.convexHull(max(contours,key=cv2.contourArea))
    return polygon_feature(hull,[x,y],score,np.median(im[labels==k],axis=0),hue,sat)

def detect_scene(im):
    """Hue-aware distance seeds separate colorful and pale neighboring objects."""
    im = np.asarray(im); hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    sat=hsv[:,:,1]; hue=hsv[:,:,0].astype(float)
    mask=((sat>10)&(hsv[:,:,2]>80)).astype('uint8')
    mask[:60]=0; mask[210:]=0
    dist=cv2.GaussianBlur(cv2.distanceTransform(mask,cv2.DIST_L2,5),(5,5),0)
    yy,xx=np.indices(sat.shape); objects=[]
    for _ in range(3):
        y,x=np.unravel_index(dist.argmax(),dist.shape)
        score=float(dist[y,x])
        hh=float(np.median(hsv[max(0,y-2):y+3,max(0,x-2):x+3,0]))
        ss=float(np.median(sat[max(0,y-2):y+3,max(0,x-2):x+3]))
        obj=component(im,hsv,[x,y],hh,ss,score)
        if obj is not None: objects.append(obj)
        dh=np.minimum(abs(hue-hh),180-abs(hue-hh));rr=(xx-x)**2+(yy-y)**2
        dist[(rr<25**2)|((rr<46**2)&(dh<20))]=0
    return objects

def rank_features(o):
    w,h=o['hi']-o['lo'];u,v=o['center']
    return np.array([1,np.log(max(o['area'],1)),h/40,w/40,o['top_width']/40,
                     o['score']/20,abs(u-160)/160,float(o['hi'][0]>=318)],float)

def geometry_features(o, rank, method=0):
    u,v=o['center']; sx,sy=o['seed'];lo,hi=o['lo'],o['hi']
    x=(u-177)/100;y=(v-120)/100
    if method==0:return np.array([1,x,y,rank,x*x,x*y,y*y])
    if method==1:return np.array([1,(sx-177)/100,(sy-120)/100,rank,(lo[1]-120)/100,(hi[1]-120)/100])
    return np.array([1,x,y,rank,(sx-u)/30,(sy-v)/30,(lo[1]-v)/40,(hi[1]-v)/40])

def orientation_features(o, rank, method=0):
    a,b=o['angle'];u,v=o['center']
    basic=[1,a,b]
    if method>=1:basic.extend([a*a,b*b,a*b])
    if method>=2:basic.extend([(u-177)/100,(v-120)/100,rank,a*(u-177)/100,b*(u-177)/100])
    return np.array(basic)

class UnsupportedGeometry(ValueError):
    pass

class FeatureState:
    def __init__(self, params):
        self.p=params; self.objects=[];self.age=0;self.events=[]
    def project(self,o,rank):
        return geometry_features(o,rank,int(self.p['geometry_method']))@self.p['geometry_w']
    def orientation(self,o,rank):
        v=orientation_features(o,rank,int(self.p.get('orientation_method',0)))@self.p['orientation_w']
        return float(np.arctan2(v[1],v[0])/4),float(np.linalg.norm(v))
    def initialize(self,im):
        obs=detect_scene(im)
        if len(obs)!=3:raise ValueError('Initial scene lacks three supported visual entities')
        scores=[rank_features(o)@self.p['rank_w'] for o in obs]
        obs=[obs[i] for i in np.argsort(scores)]
        for rank,o in enumerate(obs):
            xy=self.project(o,rank);ang,conf=self.orientation(o,rank)
            self.objects.append(dict(feature=o,source_xy=xy,xy=xy.copy(),angle=ang,
                angle_confidence=conf,contradiction=None,contradiction_count=0,source='initial_detection',age=0,valid=True,
                status='source',last_observed=0,updates=0,rejected=0,destination=None,effect='unknown',
                invocation=0,effect_invocation=-1,effect_observed=-1,release_observed=-1,release_seen=False))
    def begin_invocation(self,rank):
        item=self.objects[rank];item['invocation']+=1
        item['effect']='unknown';item['effect_invocation']=-1;item['effect_observed']=-1
        item['release_seen']=False;item['release_observed']=-1;item['status']='source'
    def invalidate_interaction(self,rank):
        item=self.objects[rank];item['valid']=False;item['source']='interaction_invalidated'
        item['effect']='unknown';item['effect_invocation']=-1;item['effect_observed']=-1
    def current_effect(self,rank):
        item=self.objects[rank]
        if (not item['valid'] or item['effect_invocation']!=item['invocation'] or
            item['effect_observed']<=item['release_observed']):return 'unknown'
        return item['effect']
    def observe(self,im,stage,carrying=False):
        self.age+=1
        for item in self.objects:item['age']+=1
        if im is None:return
        hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
        for rank,item in enumerate(self.objects):
            if rank==stage and carrying:
                self.invalidate_interaction(rank);continue
            o=item['feature']
            candidates=[o['center']]
            if item['destination'] is not None:
                # Image-to-world inverse local Jacobian is fitted, not a camera model.
                dst=np.asarray(item['destination']);base=self.project(o,rank)
                candidates.insert(0,o['center']+(dst-base)@self.p['world_to_pixel'])
            found=[];contradictions=[]
            for center in candidates:
                new=component(im,hsv,center,o['hue'],o['sat'],o['score'],radius=35)
                if new is None:continue
                ratio=new['area']/o['area']; shift=np.linalg.norm(new['center']-center)
                color=np.linalg.norm((new['rgb']/(new['rgb'].sum()+1e-8))-(o['rgb']/(o['rgb'].sum()+1e-8)))
                if .8<=ratio<=1.2 and color<float(self.p['color_gate'])*.6 and float(self.p['center_gate'])<shift<25:
                    contradictions.append(self.project(new,rank))
                if (self.p['area_ratio'][0]<=ratio<=self.p['area_ratio'][1] and
                    shift<=float(self.p['center_gate']) and color<float(self.p['color_gate'])):
                    found.append((shift,new))
            if not found:
                if contradictions:
                    contradictory=contradictions[0]
                    if item['contradiction'] is not None and np.linalg.norm(contradictory-item['contradiction'])<.008:
                        item['contradiction_count']+=1
                    else:item['contradiction_count']=1
                    item['contradiction']=contradictory
                    if item['contradiction_count']>=2:
                        item['valid']=False;item['source']='contradictory_detection'
                item['rejected']+=1;continue
            _,new=min(found,key=lambda x:x[0]);xy=self.project(new,rank)
            is_source=np.linalg.norm(xy-item['source_xy'])<float(self.p['source_gate'])
            is_target=item['destination'] is not None and np.linalg.norm(xy-item['destination'])<float(self.p['effect_gate'])
            if rank<stage or item['status']=='released':
                if is_target:
                    item['xy']=xy;item['effect']='observed_at_target';item['status']='placed'
                elif is_source:
                    item['effect']='observed_at_source';item['xy']=xy
                    if rank==stage:item['source_xy']=xy.copy()
                else:
                    item['rejected']+=1;continue
            elif is_source:
                # Stationary-source updates are bounded by learned scene stability.
                item['source_xy']=.5*item['source_xy']+.5*xy;item['xy']=item['source_xy'].copy()
                ang,conf=self.orientation(new,rank)
                if conf>.4:item['angle']=ang;item['angle_confidence']=conf
            else:
                item['rejected']+=1;continue
            item['contradiction']=None;item['contradiction_count']=0
            item['age']=0;item['valid']=True;item['last_observed']=self.age
            item['source']='current_detection';item['updates']+=1
            if item['effect']!='unknown':
                item['effect_invocation']=item['invocation'];item['effect_observed']=self.age
    def row_effect(self):
        known=[o for k,o in enumerate(self.objects) if self.current_effect(k)=='observed_at_target' and o['age']<=5]
        if len(known)!=3:return 'unknown'
        xy=np.array([o['xy'] for o in self.objects])
        return 'observed_ordered_row' if np.all(np.diff(xy[:,0])<-.025) and np.ptp(xy[:,1])<float(self.p['row_gate']) else 'contradicted_row'
    def source(self,rank):
        o=self.objects[rank]
        if not o['valid'] or o['source']=='contradictory_detection':
            raise UnsupportedGeometry('Source geometry is explicitly invalidated; reacquisition required')
        xy=o['source_xy'];arm=int(xy[0]>=0)
        canonical=float(o['angle'])
        center=(.5*np.pi if arm==0 else np.pi)
        candidates=canonical+np.arange(-4,5)*np.pi/2
        valid=candidates[(candidates>=center-np.pi/2-.25)&(candidates<=center+.25)]
        # Learned arm-specific demonstrated grasp interval resolves square symmetry.
        interval=self.p['yaw_ranges'][arm]
        return xy,arm,float(candidates[np.argmin(np.maximum(interval[0]-candidates,0)+np.maximum(candidates-interval[1],0)+.001*abs(candidates-interval.mean()))])
    def destination(self,rank):
        dst=self.p['destinations'][rank].copy();ys=[]
        for k,o in enumerate(self.objects[:rank]):
            if self.current_effect(k)=='observed_at_target' and o['age']<=3:ys.append(o['xy'][1])
        if ys:dst[1]=float(np.median(ys))
        elif rank and self.objects[rank-1]['destination'] is not None:
            dst[1]=self.objects[rank-1]['destination'][1]
        return dst

def make_plan(params,rank,source_xy,yaw,arm,destination,state,adapt=True,mix=True,forced_index=None):
    """Retrieve a supported complete skill, then preserve source/target geometry."""
    ids=np.where((params['ranks']==rank)&(params['arms']==arm)&params.get('entry_valid',np.ones(len(params['ranks']),bool)))[0]
    if len(ids)==0:raise ValueError('Unsupported skill/arm mode')
    s=arm*8
    # Preserve demonstrated home-versus-prior-placement coordination modes.
    if rank>0:
        active_home=np.linalg.norm(state[s:s+3]-params['home'][s:s+3])<.05
        supported=ids[params['active_home'][ids]==active_home]
        if len(supported):ids=supported
    xy=params.get('entry_sources',params['sources'])[ids];dy=np.array([wrap(yaw-v) for v in params.get('entry_yaws',params['yaws'])[ids]])
    entry=params['starts'][ids][:,XYZ]
    scales=params.get('retrieval_scales',np.array([.12,.08,.8,.18]))
    distances=np.sum(((xy-source_xy)/scales[:2])**2,axis=1)+(dy/scales[2])**2+np.sum(((entry-state[XYZ])/scales[3])**2,axis=1)
    k=int(ids[np.argmin(distances)]) if forced_index is None else int(forced_index);n=int(params['lengths'][k]);c,r=params['contacts'][k].astype(int)
    plan=params['trajectories'][k,:n].astype(float).copy();t=np.arange(n,dtype=float)
    if adapt:
        approach=smooth(t/max(c-12,1));transport=smooth((t-(c+17))/max(r-15-(c+17),1))
        source_weight=approach*(1-transport);target_weight=transport
        start_weight=1-approach
        dsrc=np.asarray(source_xy)-params['sources'][k];ddst=np.asarray(destination)-params['targets'][k]
        plan[:,s:s+2]+=source_weight[:,None]*dsrc+target_weight[:,None]*ddst
        for side in (0,8):
            plan[:,side:side+3]+=start_weight[:,None]*(state[side:side+3]-params['starts'][k,side:side+3])
            if side==s:
                target_yaw=round(yaw/(np.pi/2))*(np.pi/2)
                target_yaw=np.clip(target_yaw,0 if arm==0 else np.pi/2,np.pi/2 if arm==0 else np.pi)
                delta=source_weight*wrap(yaw-params['yaws'][k])+target_weight*wrap(target_yaw-params['target_yaws'][k])
                zq=np.c_[np.cos(delta/2),np.zeros(n),np.zeros(n),np.sin(delta/2)]
                plan[:,side+3:side+7]=qmul(zq,plan[:,side+3:side+7])
            correction=qmul(unit(state[side+3:side+7]),qinv(unit(plan[0,side+3:side+7])))
            cq=blendq(np.array([1.,0,0,0]),correction,start_weight)
            plan[:,side+3:side+7]=unit(qmul(cq,plan[:,side+3:side+7]))
    if adapt and mix and int(params.get('trajectory_neighbors',1))>1:
        nearest=np.argsort(distances)[:int(params['trajectory_neighbors'])]
        weights=np.exp(-(distances[nearest]-distances[nearest].min())/.15);weights/=weights.sum()
        averaged=np.zeros((n,6),float)
        for jj,weight in zip(nearest,weights):
            peer,meta=make_plan(params,rank,source_xy,yaw,arm,destination,state,adapt=True,mix=False,forced_index=int(ids[jj]))
            time=np.interp(np.arange(n),[0,c,r,n-1],[0,meta['close'],meta['release'],len(peer)-1])
            averaged+=weight*np.column_stack([np.interp(time,np.arange(len(peer)),peer[:,j]) for j in XYZ])
        plan[:,XYZ]=averaged
    for side in (0,8):plan[:,side+3:side+7]=unit(plan[:,side+3:side+7])
    plan[:,[7,15]]=np.clip(plan[:,[7,15]],0,1)
    return plan,dict(template=int(k),template_episode=int(params['episodes'][k]),support_distance=float(np.min(distances)),close=int(c),release=int(r),arm=int(arm))

class Policy:
    def __init__(self,params):self.p=params;self.reset()
    def reset(self):
        self.features=FeatureState(self.p);self.stage=0;self.plan=None;self.cursor=0
        self.issued_count=0;self.issued_history=[];self.info={};self.transitions=[]
        self.retry_evidence=None;self.terminal=False;self.measured=None;self.pending=None
    def _start(self,state):
        try:xy,arm,yaw=self.features.source(self.stage)
        except UnsupportedGeometry:
            self.plan=None;self.cursor=0
            self.info=dict(recovery='await_reliable_source_geometry',blocked_stage=int(self.stage))
            return False
        destination=self.features.destination(self.stage)
        self.plan,self.info=make_plan(self.p,self.stage,xy,yaw,arm,destination,state)
        self.features.begin_invocation(self.stage)
        self.features.objects[self.stage]['destination']=destination.copy();self.cursor=0
        return True
    def _attained(self,state):
        target=self.plan[-1];position=[];orientation=[];gripper=[]
        for side in (0,8):
            position.append(float(np.linalg.norm(state[side:side+3]-target[side:side+3])))
            orientation.append(float(2*np.arccos(np.clip(abs(np.dot(unit(state[side+3:side+7]),unit(target[side+3:side+7]))),0,1))))
            gripper.append(float(abs(state[side+7]-target[side+7])))
        result=bool(max(position)<float(self.p['attainment_gate']) and
                    max(orientation)<float(self.p.get('readiness_orientation_gate',.35)) and
                    max(gripper)<float(self.p.get('readiness_gripper_gate',.2)))
        self.info['measured_readiness']=dict(position_error_m=position,orientation_error_rad=orientation,
            gripper_error=gripper,attained=result)
        return result
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        state=np.asarray(state,float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Current measured RAW16 required')
        self.measured=state.copy();im=getattr(observation,'rgb',None)
        if not self.features.objects:
            if im is None:raise ValueError('Initial RGB required')
            self.features.initialize(im)
        carrying=self.plan is not None and self.info['close']<=self.cursor<self.info['release']
        self.features.observe(im,self.stage,carrying)
        if self.plan is not None and self.cursor>=len(self.plan) and not self.terminal:
            item=self.features.objects[self.stage];s=self.info['arm']*8
            attained=self._attained(state)
            effect=self.features.current_effect(self.stage)
            if not attained:
                self.info['attainment']='unfinished_measured_motion'
            elif effect=='observed_at_source' and state[s+7]>.7:
                signature=np.round(item['source_xy']/float(self.p['retry_resolution'])).astype(int).tolist()
                if signature!=self.retry_evidence:
                    self.transitions.append(dict(stage=self.stage,effect=effect,decision='retry_from_visible_source'))
                    self.retry_evidence=signature;self._start(state)
                else:
                    self.info['recovery']='no_new_progress_evidence';self.info['effect']=effect
            else:
                self.transitions.append(dict(stage=self.stage,effect=effect,attained=attained,decision='advance'))
                self.stage+=1;self.retry_evidence=None
                if self.stage>=3:self.terminal=True
                else:self._start(state)
        if self.plan is None:self._start(state)
        if self.plan is None:
            hold=state.copy()
            for side in (0,8):hold[side+3:side+7]=unit(hold[side+3:side+7])
            hold[[7,15]]=np.clip(hold[[7,15]],0,1)
            self.pending=np.repeat(hold[None],horizon,axis=0)
            return self.pending.astype(np.float32)
        idx=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1)
        chunk=self.plan[idx].copy()
        # Repeated predictions do not consume progress; only native-issued callbacks do.
        self.pending=chunk.copy()
        return chunk.astype(np.float32)
    def on_action_issued(self,action):
        action=np.asarray(action,float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Invalid issued RAW16')
        self.issued_count+=1;self.issued_history.append(action.tolist())
        if len(self.issued_history)>64:self.issued_history.pop(0)
        if self.plan is not None:
            self.cursor+=1
            if not self.terminal:
                obj=self.features.objects[self.stage]
                if self.info['close']<=self.cursor<self.info['release']:
                    self.features.invalidate_interaction(self.stage)
                if self.cursor>=self.info['release'] and not obj['release_seen']:
                    obj['release_seen']=True;obj['release_observed']=self.features.age;obj['status']='released'
    def get_debug_state(self):
        objs=[]
        for o in self.features.objects:
            objs.append(dict(source_xy=o['source_xy'].tolist(),xy=o['xy'].tolist(),age=int(o['age']),
                valid=bool(o['valid']),source=o['source'],effect=self.features.current_effect(len(objs)),status=o['status'],
                invocation=int(o['invocation']),effect_invocation=int(o['effect_invocation']),effect_observed=int(o['effect_observed']),
                updates=int(o['updates']),rejected=int(o['rejected'])))
        return dict(stage=int(self.stage),terminal=bool(self.terminal),progress=int(self.cursor),
            planned_length=0 if self.plan is None else int(len(self.plan)),issued_count=int(self.issued_count),
            skill=self.info,objects=objs,task_effect=self.features.row_effect(),transitions=self.transitions[-8:],attainment_source='current_measured_RAW16',
            effect_scope='head_RGB_geometric_evidence; occlusion is unknown')

def load_policy(bundle_dir):
    root=Path(bundle_dir);manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Artifact hash mismatch: '+name)
    with np.load(root/'parameters.npz',allow_pickle=False) as data:params={k:data[k] for k in data.files}
    return Policy(params)
