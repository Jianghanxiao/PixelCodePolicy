"""Demonstration-fitted classical pixel policy. No simulator or task-source inputs."""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

PHASES=['approach_hover','descend_contact','close_settle','lift','carry_reorient','lower','release_settle']

def unit(q):
    q=np.asarray(q,float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
def qblend(a,b,u):
    a=unit(a);b=unit(b);b=np.where(np.sum(a*b,axis=-1,keepdims=True)<0,-b,b)
    return unit((1-np.asarray(u)[...,None])*a+np.asarray(u)[...,None]*b)
def qmul(a,b):
    a=np.asarray(a);b=np.asarray(b);w=a[...,0]*b[...,0]-np.sum(a[...,1:]*b[...,1:],axis=-1)
    v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:]);return np.concatenate([w[...,None],v],axis=-1)
def qinv(q):
    x=np.array(q,copy=True);x[...,1:]*=-1;return x

def ordered(xy):
    xy=np.asarray(xy);s=xy.sum(1);d=xy[:,0]-xy[:,1];return xy[[s.argmin(),d.argmax(),s.argmax(),d.argmin()]]

def marker_quads(im):
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);out=[]
    for method,m in [('saturation',(hsv[:,:,1]>30).astype(np.uint8)*255),('edges',cv2.Canny(gray,7,22))]:
        m[:85]=0;m[215:]=0;m[:,:20]=0
        for c in cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(c)
            if not 1100<area<4300:continue
            a=cv2.approxPolyDP(c,.025*cv2.arcLength(c,True),True)
            if len(a)!=4 or not cv2.isContourConvex(a):continue
            xy=a[:,0];_,_,w,h=cv2.boundingRect(xy)
            if not 40<w<85 or not 25<h<75:continue
            mask=np.zeros(gray.shape,np.uint8);cv2.fillConvexPoly(mask,xy,255);mask=cv2.erode(mask,np.ones((9,9),np.uint8))>0
            pix=im[mask].astype(float)
            if not len(pix):continue
            spread=float(np.sqrt(np.mean(np.var(pix,axis=0))))
            out.append(dict(center=xy.mean(0),corners=ordered(xy),spread=spread,method=method))
    return sorted(out,key=lambda x:x['spread'])

class Vision:
    def __init__(self,coef):
        self.coef=np.asarray(coef)
        self.centers=np.array([(x,y) for y in range(125,198) for x in list(range(30,125))+list(range(235,316))])
        self.corners=(np.c_[np.ones(len(self.centers)),self.centers]@self.coef).reshape(-1,4,2)+self.centers[:,None,:]
        ts=np.linspace(0,1,31)
        b=np.concatenate([self.corners[:,k,None,:]*(1-ts)[None,:,None]+self.corners[:,(k+1)%4,None,:]*ts[None,:,None] for k in range(4)],axis=1)
        interior=np.concatenate([((1-u)*(1-v)*self.corners[:,0]+u*(1-v)*self.corners[:,1]+u*v*self.corners[:,2]+(1-u)*v*self.corners[:,3])[:,None,:] for u in (.2,.35,.5,.65,.8) for v in (.2,.35,.5,.65,.8)],axis=1)
        bi=np.rint(b).astype(int);ii=np.rint(interior).astype(int)
        self.valid=(bi[:,:,0]>=0)&(bi[:,:,0]<320)&(bi[:,:,1]>=0)&(bi[:,:,1]<240)
        self.ix=np.clip(bi[:,:,0],0,319);self.iy=np.clip(bi[:,:,1],0,239);self.jx=np.clip(ii[:,:,0],0,319);self.jy=np.clip(ii[:,:,1],0,239)
    def marker(self,im):
        candidates=marker_quads(im)
        if candidates and candidates[0]['spread']<12:
            r=candidates[0];return dict(center=r['center'],corners=r['corners'],confidence=1.,method=r['method'],margin=1.,spread=r['spread'])
        gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);edge=cv2.Canny(gray,7,22);dist=cv2.distanceTransform(255-edge,cv2.DIST_L2,3)
        cost=np.minimum(dist[self.iy,self.ix],7);cost[~self.valid]=np.nan
        perimeter=np.nanmean(np.sort(cost,axis=1)[:,:100],axis=1)
        pix=im[self.jy,self.jx].astype(float);spread=np.sqrt(np.mean(np.var(pix,axis=1),axis=1))
        outside=np.stack([im[np.clip(self.centers[:,1]+dy,0,239),np.clip(self.centers[:,0]+dx,0,319)] for dx,dy in [(-38,0),(38,0),(0,-30),(0,30)]],axis=1).astype(float)
        contrast=np.linalg.norm(pix.mean(1)-outside.mean(1),axis=1)
        score=perimeter+.018*np.minimum(spread,50)-.008*np.minimum(contrast,150)
        rank=np.argsort(score);k=int(rank[0]);m=next(int(j) for j in rank[1:] if np.linalg.norm(self.centers[j]-self.centers[k])>20)
        margin=float(score[m]-score[k]);conf=float(np.clip(min((1.1-perimeter[k])/.8,margin/.22),0,1))
        return dict(center=self.centers[k].astype(float),corners=self.corners[k],confidence=conf,method='learned_chamfer',margin=margin,spread=float(spread[k]))
    def extract(self,rgb):
        im=np.asarray(rgb)
        if im.shape!=(240,320,3):im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
        marker=self.marker(im);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(float)
        mask=np.zeros(gray.shape,np.uint8);cv2.fillConvexPoly(mask,np.rint(marker['corners']).astype(int),255);mask=cv2.dilate(mask,np.ones((7,7),np.uint8))>0
        high=np.abs(gray-cv2.GaussianBlur(gray,(0,0),2));w=np.clip(high-2,0,20);w[:75]=0;w[211:]=0;w[:,:90]=0;w[:,250:]=0;w[mask]=0
        yy,xx=np.mgrid[:240,:320];mass=max(w.sum(),1e-9);cx=(xx*w).sum()/mass;cy=(yy*w).sum()/mass;dx=xx-cx;dy=yy-cy
        cov=np.array([[(w*dx*dx).sum(),(w*dx*dy).sum()],[(w*dx*dy).sum(),(w*dy*dy).sum()]])/mass
        vals,vec=np.linalg.eigh(cov);theta=np.arctan2(vec[1,-1],vec[0,-1]);mom=np.array([cx,cy,*np.sqrt(np.maximum(vals,0)),np.cos(2*theta),np.sin(2*theta)])
        patch=cv2.getRectSubPix(gray.astype(np.float32),(100,110),(float(cx),float(cy)));patch=cv2.resize(patch,(20,22));patch-=cv2.GaussianBlur(patch,(0,0),1.3);patch/=max(3,float(patch.std()))
        local=patch.ravel();cleaned=gray.copy();cleaned[mask]=255;hp=cv2.getRectSubPix(cleaned.astype(np.float32),(100,110),(float(cx),float(cy)));h80=cv2.resize(hp,(80,80));hog=cv2.HOGDescriptor((80,80),(32,32),(16,16),(16,16),9).compute(np.clip(h80,0,255).astype(np.uint8)).ravel();coarse=cv2.resize(im[65:215,20:320],(20,10)).astype(float).ravel()/255
        asym=np.array([(w*(dx/max(np.sqrt(max(vals[-1],0)),1))**a*(dy/max(np.sqrt(max(vals[-1],0)),1))**b).sum()/mass for a,b in [(3,0),(2,1),(1,2),(0,3),(4,0),(3,1),(2,2),(1,3),(0,4)]])
        dark=float(np.mean(gray[85:200,100:245]<85))
        return dict(image=im,marker=marker,fan=mom,local=local,hog=hog,coarse=coarse,asym=asym,fan_confidence=float(np.clip((mass-500)/2500,0,1)*(1-min(1,dark/.12))),mass=float(mass),dark=dark)

class FeatureState:
    """Causal, confidence-aware memory; static source invalidates at pickup."""
    def __init__(self,vision):self.vision=vision;self.reset()
    def reset(self):
        self.tick=0;self.marker=None;self.source=None;self.last=None;self.marker_age=0;self.source_age=0;self.pending=None;self.pending_count=0;self.source_valid=False;self.marker_source='none';self.initial_occupancy=None;self.occupancy=None;self.source_pending=None;self.source_pending_count=0;self.source_invalid_reason=None;self.pickup_started=False
    def update(self,rgb,phase):
        self.tick+=1;self.marker_age+=1;self.source_age+=1
        if phase>=3:self.source_valid=False;self.source_invalid_reason='pickup';self.pickup_started=True
        if rgb is None:return
        obs=self.vision.extract(rgb);self.last=obs;m=obs['marker']
        if m['confidence']>=.35:
            delta=np.inf if self.marker is None else np.linalg.norm(m['center']-self.marker['center'])
            if self.marker is None or delta<8:
                self.marker=m;self.marker_age=0;self.marker_source='current'
                self.pending=None;self.pending_count=0
            elif m['confidence']>=.75:
                if self.pending is not None and np.linalg.norm(m['center']-self.pending['center'])<5:self.pending_count+=1
                else:self.pending=m;self.pending_count=1
                if self.pending_count>=2:
                    self.marker=m;self.marker_age=0;self.marker_source='contradiction_corrected';self.pending=None;self.pending_count=0
        if phase<2 and obs['fan_confidence']>=.5:
            if self.source is None or np.linalg.norm(obs['fan'][:2]-self.source['fan'][:2])<10:
                self.source=obs;self.source_age=0;self.source_valid=True;self.source_invalid_reason=None;self.source_pending=None;self.source_pending_count=0
            elif obs['fan_confidence']>=.85:
                if self.source_pending is not None and np.linalg.norm(obs['fan'][:2]-self.source_pending['fan'][:2])<5:self.source_pending_count+=1
                else:self.source_pending=obs;self.source_pending_count=1
                if self.source_pending_count>=2:
                    # A displaced texture packet is not certified object identity.
                    # Invalidate free geometry, retain historical appearance/reference.
                    self.source_valid=False;self.source_invalid_reason='repeated_pre_pickup_contradiction'
        if phase>=3:self.source_valid=False;self.source_invalid_reason='pickup';self.pickup_started=True
        if self.marker_age:self.marker_source='historical'
        if self.marker is not None:
            im=obs['image'];g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(float);h=np.abs(g-cv2.GaussianBlur(g,(0,0),2));inside=np.zeros(g.shape,np.uint8);cv2.fillConvexPoly(inside,np.rint(self.marker['corners']).astype(int),255);inside=cv2.erode(inside,np.ones((9,9),np.uint8))>0
            dark=cv2.dilate(((g<95)&(cv2.cvtColor(im,cv2.COLOR_RGB2HSV)[:,:,1]<50)).astype(np.uint8),np.ones((7,7),np.uint8))>0
            valid=inside&~dark
            self.occupancy=dict(visible_fraction=float(np.mean(~dark[inside])) if inside.any() else 0.,texture_fraction=float(np.mean(h[valid]>2)) if valid.any() else None)
            if self.initial_occupancy is None:self.initial_occupancy=self.occupancy.copy()
    def vector(self,kind,state,arm,phase):
        if self.source is None:
            if self.last is None:raise ValueError('A current RGB observation is required for initialization')
            self.source=self.last
        src=self.source;m=self.marker if self.marker is not None else src['marker']
        geom=np.r_[src['fan'],src['asym'],m['center']]
        base=np.r_[src['fan'],m['center']] if kind=='geometry' else geom if kind=='moments' else np.r_[geom,src['local']] if kind=='local' else np.r_[geom,src['hog']] if kind=='hog' else np.r_[geom,src['coarse']]
        sign=2*arm-1;v=np.r_[base,base*sign,sign]
        if phase==4:
            s=np.asarray(state)[arm*8:arm*8+7].copy();q=s[3:7];q*=1 if q[np.argmax(abs(q))]>=0 else -1
            v=np.r_[v,s,float(getattr(self,'selected_mode',0))*2-1]
        return v
    def debug(self):
        return dict(marker_occupancy=self.occupancy,marker_initial_occupancy=self.initial_occupancy,marker_center=None if self.marker is None else self.marker['center'].tolist(),marker_age_decisions=self.marker_age,marker_source=self.marker_source,marker_confidence=None if self.marker is None else self.marker['confidence'],source_age_decisions=self.source_age,source_geometry_valid=self.source_valid,source_invalid_reason=self.source_invalid_reason,source_contradiction_count=self.source_pending_count,source_conditioning='current'if self.source_valid else'historical_unverified',attachment_hypothesis=self.source is not None and self.pickup_started)

def regress(model,x):
    z=(x-model['mean'])/model['scale'];return z@model['coef']+model['ymean']
def rot6_to_q(y):
    r=np.asarray(y).reshape(3,2);a=r[:,0]/max(np.linalg.norm(r[:,0]),1e-9);b=r[:,1]-a*np.dot(a,r[:,1]);b/=max(np.linalg.norm(b),1e-9)
    mat=np.c_[a,b,np.cross(a,b)]
    if abs(np.linalg.det(mat))<.5:return np.array([1.,0,0,0])
    return Rotation.from_matrix(mat).as_quat()[[3,0,1,2]]

def phase_plan(params,phase,state,memory,arm,mode,method='regression'):
    """Fit and deployment share this entry-only complete trajectory generator."""
    memory.selected_mode=mode;key=f'p{phase}';kind=str(params[key+'_kind']);x=memory.vector(kind,state,arm,phase)
    mean=params[key+'_mean'];scale=params[key+'_scale'];z=(x-mean)/scale
    feats=params[key+'_features'];eligible=np.flatnonzero((params['arms']==arm)&(params['modes']==mode))
    if not len(eligible):eligible=np.flatnonzero(params['arms']==arm)
    distances=np.mean((feats[eligible]-z)**2,axis=1);idx=int(eligible[np.argmin(distances)])
    knots=params['paths'][idx,phase];entry=np.asarray(state)[8*arm:8*arm+8];goal=knots[-1,:3].copy()
    relative=phase not in (0,4)
    if relative:goal=entry[:3]+params['deltas'][idx,phase]
    if method!='retrieval' and phase in (0,4):
        goal=regress({'mean':mean,'scale':scale,'coef':params[key+'_coef'],'ymean':params[key+'_ymean']},x)[:3]
    qgoal=knots[-1,3:7].copy()
    if phase==0 and method!='retrieval':
        ox=memory.vector(str(params['ori_kind']),state,arm,phase);y=regress({k:params['ori_'+k] for k in ['mean','scale','coef','ymean']},ox);qgoal=rot6_to_q(y)
    if phase in (1,2,3,5,6):qgoal=entry[3:7]
    duration=int(params['durations'][idx,phase]);u=np.linspace(0,1,duration+1);tk=np.linspace(0,1,len(knots))
    pos=np.stack([np.interp(u,tk,knots[:,j]) for j in range(3)],axis=1)
    residual=pos-((1-u[:,None])*knots[0,:3]+u[:,None]*knots[-1,:3])
    pos=(1-u[:,None])*entry[:3]+u[:,None]*goal+residual
    if phase in (0,4):
        delta=knots[-1,:3]-knots[0,:3]
        for j in range(3):
            if abs(delta[j])>.015:pos[:,j]=entry[j]+(goal[j]-entry[j])*(np.interp(u,tk,knots[:,j])-knots[0,j])/delta[j]
    if method in ('regression','curve_regression') and (phase==4 or method=='curve_regression') and phase in (0,4) and 'curve'+str(phase)+'_coef' in params:
        prefix='curve'+str(phase)+'_';model={k:params[prefix+k]for k in ['mean','scale','coef','ymean']};curve=regress(model,x).reshape(96,3);learned=np.stack([np.interp(u,tk,curve[:,j])for j in range(3)],axis=1)
        pos=(1-u[:,None])*entry[:3]+u[:,None]*goal+learned
    qraw=unit(np.stack([np.interp(u,tk,knots[:,j]) for j in range(3,7)],axis=1))
    c0=qmul(entry[3:7],qinv(qraw[0]));c1=qmul(qgoal,qinv(qraw[-1]));qs=qmul(qblend(c0,c1,u),qraw)
    grip=np.interp(u,tk,knots[:,7]);active=np.c_[pos,unit(qs),np.clip(grip,0,1)]
    full=np.tile(np.asarray(state,float),(duration+1,1));full[:,arm*8:arm*8+8]=active
    return full[1:].astype(np.float32),dict(template_episode_id=int(params['ids'][idx]),entry_support_distance=float(np.min(distances)),mode=int(mode),duration=duration,kind=kind)

class Policy:
    def __init__(self,params):self.p=params;self.vision=Vision(params['marker_coef']);self.reset()
    def reset(self):
        self.memory=FeatureState(self.vision);self.phase=0;self.arm=None;self.mode=None;self.mode_evidence=None;self.plan=None;self.progress=0;self.total_issued=0;self.last_issued=None;self.issued_history=[];self.predicted=None;self.last_state=None;self.evidence=[];self.info={};self.terminal=False
    def _select(self,state):
        m=self.memory.marker or self.memory.source['marker'];x=float(m['center'][0]);cent=self.p['arm_marker_centers'];self.arm=int(np.argmin(abs(cent-x)))
        kind=str(self.p['mode_kind']);feat=self.memory.vector(kind,state,self.arm,0);n=(len(feat)-1)//2;feat=np.r_[feat[:6],feat[-1]] if kind=='geometry' else np.r_[feat[:15],feat[17:n],feat[-1]]
        if 'mode_kernel_centers' in self.p:
            full=self.memory.vector(kind,state,self.arm,0);n=(len(full)-1)//2;feat=np.r_[full[2:15],full[17:n]];z=(feat-self.p['mode_mean'])/self.p['mode_scale'];dist=((self.p['mode_kernel_centers']-z)**2).sum(1);value=np.exp(-dist/(2*float(self.p['mode_bandwidth'])))@self.p['mode_kernel_coef']
        else:value=regress({k:self.p['mode_'+k]for k in ['mean','scale','coef','ymean']},feat)
        self.mode=int(float(np.ravel(value)[0])>=0);self.mode_evidence=float(abs(np.ravel(value)[0]))
    def _verify(self,state,record=True):
        end=self.plan[-1];sl=slice(self.arm*8,self.arm*8+3);pos=float(np.linalg.norm(state[sl]-end[sl]));a=state[self.arm*8+3:self.arm*8+7];b=end[self.arm*8+3:self.arm*8+7];ang=float(2*np.arccos(np.clip(abs(np.dot(unit(a),unit(b))),0,1))*180/np.pi)
        measured='attained' if pos<float(self.p['attainment_pos']) and ang<float(self.p['attainment_angle']) else 'lagging'
        effect='unknown';obs=self.memory.last
        if self.phase==2 and state[self.arm*8+7]<.15:effect='closed_gripper_observed_attachment_unknown'
        occ=self.memory.occupancy;initial=self.memory.initial_occupancy
        if self.phase in (4,5,6) and occ is not None and initial is not None and occ['texture_fraction'] is not None and initial['texture_fraction'] is not None:
            if occ['visible_fraction']>=float(self.p['occupancy_visibility']) and occ['texture_fraction']-initial['texture_fraction']>=float(self.p['occupancy_increase']):effect='support_interior_appearance_change'
        if self.phase==6 and state[self.arm*8+7]>.85 and effect=='support_interior_appearance_change':effect='release_and_support_occupancy_evidence_identity_unverified'
        g=float(state[self.arm*8+7]);discrepancy=(self.phase==2 and g>.15)or(self.phase==6 and g<.85)
        gripper_effect='measured_open_after_close'if self.phase==2 and g>.15 else'measured_closed_after_release'if self.phase==6 and g<.85 else'compatible_or_not_applicable'
        outcome=dict(phase=PHASES[self.phase],issued_complete=True,measured_attainment=measured,position_error_m=pos,angle_error_deg=ang,measured_gripper=g,gripper_effect=gripper_effect,task_effect=effect,needs_continuation=bool(discrepancy or(measured=='lagging'and self.phase in(1,2,5))))
        if record:self.evidence.append(outcome)
        return outcome
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive integer')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('Current measured RAW16 state is required')
        state=np.asarray(state,float).copy()
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid measured RAW16 state')
        for j in (3,11):state[j:j+4]=unit(state[j:j+4])
        self.last_state=state
        complete=self.plan is not None and self.progress>=len(self.plan)and not self.terminal
        outcome=self._verify(state,False)if complete else None
        continuation=complete and outcome['needs_continuation']and not self.info.get('continued',False)
        incoming=self.phase if not complete or continuation or self.phase==6 else self.phase+1
        # Consume this real RGB exactly once, using actual incoming/continuation
        # semantics. Fitting uses this same phase-entry updater convention.
        self.memory.update(observation.rgb,incoming)
        if self.arm is None:self._select(state)
        if complete:
            self._verify(state,True)  # outgoing phase, with current visual evidence
            if continuation:
                self.info['continued']=True;self.info['continuation_reason']=outcome['gripper_effect']if outcome['gripper_effect']!='compatible_or_not_applicable'else'measured_pose_lag'
                self.plan=np.vstack([self.plan,np.tile(self.plan[-1],(16,1))]);ix=np.minimum(np.arange(self.progress,self.progress+horizon),len(self.plan)-1);self.predicted=self.plan[ix].copy();return self.predicted.copy()
            self.info['unresolved_after_bounded_continuation']=bool(outcome['needs_continuation']and self.info.get('continued',False))
            if self.phase==6:self.terminal=True
            else:self.phase+=1;self.plan=None;self.progress=0
        if self.terminal:
            out=np.tile(self.plan[-1],(horizon,1));self.predicted=out;return out.astype(np.float32)
        if self.plan is None:self.plan,self.info=phase_plan(self.p,self.phase,state,self.memory,self.arm,self.mode)
        ix=np.minimum(np.arange(self.progress,self.progress+horizon),len(self.plan)-1);out=self.plan[ix].copy();self.predicted=out
        return out
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Invalid issued RAW16 action')
        self.total_issued+=1;self.last_issued=a.copy();self.issued_history.append(a.copy());self.issued_history=self.issued_history[-64:]
        if self.plan is not None and self.progress<len(self.plan):self.progress+=1
    def get_debug_state(self):
        return dict(phase=PHASES[self.phase],phase_index=self.phase,arm=self.arm,orientation_mode=self.mode,facing_evidence_magnitude=getattr(self,'mode_evidence',None),issued_progress=self.progress,planned_duration=None if self.plan is None else len(self.plan),actually_issued_count=self.total_issued,terminal=self.terminal,feature_state=self.memory.debug(),controller=self.info,boundary_evidence=self.evidence[-3:],replanning='skill_entry_only',task_success='unverified')

def load_policy(bundle_dir):
    d=Path(bundle_dir);manifest=json.loads((d/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((d/name).read_bytes()).hexdigest()!=digest:raise ValueError('Artifact hash mismatch: '+name)
    with np.load(d/'parameters.npz',allow_pickle=False) as data:params={k:data[k] for k in data.files}
    return Policy(params)
