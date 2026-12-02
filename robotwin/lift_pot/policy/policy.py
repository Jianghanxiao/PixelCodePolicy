"""Demonstration-fitted bilateral manipulation, using head RGB and measured RAW16."""
from pathlib import Path
import json
import cv2
import numpy as np

SKILLS = ('prepare', 'approach_handles', 'seat_handles', 'acquire', 'raise')

def unit(q):
    q=np.asarray(q,dtype=float); n=np.linalg.norm(q,axis=-1,keepdims=True)
    return q/np.maximum(n,1e-12)

def qmul(a,b):
    a=np.asarray(a);b=np.asarray(b)
    w=a[...,0]*b[...,0]-np.sum(a[...,1:]*b[...,1:],axis=-1)
    v=a[...,0,None]*b[...,1:]+b[...,0,None]*a[...,1:]+np.cross(a[...,1:],b[...,1:])
    return np.concatenate([w[...,None],v],axis=-1)

def qinv(q):
    return np.asarray(q)*np.array([1,-1,-1,-1])

def qlog(q):
    q=unit(q);q=q*np.where(q[...,:1]<0,-1,1)
    v=q[...,1:];n=np.linalg.norm(v,axis=-1,keepdims=True)
    return v*(2*np.arctan2(n,np.maximum(q[...,:1],0))/np.maximum(n,1e-12))

def qexp(v):
    v=np.asarray(v);a=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.concatenate([np.cos(a/2),v*np.sin(a/2)/np.maximum(a,1e-12)],axis=-1)

def normalized_state(state):
    x=np.asarray(state,dtype=float).copy()
    if x.shape!=(16,) or not np.isfinite(x).all(): raise ValueError('Measured RAW16 state is required')
    for j in (3,11):
        if np.linalg.norm(x[j:j+4])<1e-8: raise ValueError('Invalid measured quaternion')
        x[j:j+4]=unit(x[j:j+4])
    x[[7,15]]=np.clip(x[[7,15]],0,1)
    return x

def relative_trajectory(states,entry):
    y=np.empty((len(states),14))
    for side,j in enumerate((0,8)):
        k=side*7;y[:,k:k+3]=states[:,j:j+3]-entry[j:j+3]
        y[:,k+3:k+6]=qlog(qmul(qinv(entry[j+3:j+7]),states[:,j+3:j+7]))
        y[:,k+6]=states[:,j+7]
    return y

def absolute_trajectory(y,entry):
    out=np.empty((len(y),16))
    for side,j in enumerate((0,8)):
        k=side*7;out[:,j:j+3]=y[:,k:k+3]+entry[j:j+3]
        out[:,j+3:j+7]=unit(qmul(entry[j+3:j+7],qexp(y[:,k+3:k+6])))
        out[:,j+7]=np.clip(y[:,k+6],0,1)
    return out

def detect_lid(rgb,threshold=190):
    """Interior lid ellipse plus principal axis of its dark central handle.

    Bounds identify the demonstrated object scale/central working region;
    confidence also requires an enclosed bright interior and anisotropic knob.
    """
    if rgb is None:return None
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8: raise ValueError('uint8 HWC RGB required')
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);h,w=gray.shape
    mask=(gray<threshold).astype('uint8')*255
    contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    yy,xx=np.mgrid[:h,:w];candidates=[]
    for contour in contours:
        if len(contour)<30:continue
        (cx,cy),(minor,major),angle=cv2.fitEllipse(contour)
        if not (.12*w<minor<.29*w and .18*w<major<.31*w and .24*w<cx<.77*w and .035*h<cy<.70*h):continue
        phi=np.deg2rad(angle);dx=xx-cx;dy=yy-cy
        # fitEllipse first/second axes are rotated by angle.
        u=(dx*np.cos(phi)+dy*np.sin(phi))/(minor/2)
        v=(-dx*np.sin(phi)+dy*np.cos(phi))/(major/2)
        radius=u*u+v*v
        interior=radius<.70**2
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(((gray<180)&interior).astype('uint8'))
        if n<2:continue
        idx=1+int(np.argmax(stats[1:,4]));ys,xs=np.where(labels==idx)
        if not (120<len(xs)<1300):continue
        cov=np.cov(xs,ys);eig,vec=np.linalg.eigh(cov);axis=vec[:,-1]
        theta=(np.arctan2(axis[1],axis[0])+np.pi/2)%np.pi-np.pi/2
        points=contour[:,0,:].astype(float)-[cx,cy]
        uc=(points[:,0]*np.cos(phi)+points[:,1]*np.sin(phi))/(minor/2)
        vc=(-points[:,0]*np.sin(phi)+points[:,1]*np.cos(phi))/(major/2)
        residual=float(np.sqrt(np.mean((np.sqrt(uc*uc+vc*vc)-1)**2)))
        white=float(np.mean(gray[(radius<.9**2)&(radius>.7**2)]>threshold))
        anisotropy=float(eig[1]/max(eig[0],1e-4))
        score=(1-min(residual/.15,1))*.6+min(white,1)*.25+min(max(anisotropy-1,0),1)*.15
        candidates.append((score,np.array([cx,cy,theta,major,minor]),residual,white,anisotropy))
    if not candidates:return None
    candidates.sort(key=lambda a:a[0],reverse=True);a=candidates[0]
    # Competing similarly convincing objects are ambiguous.
    ambiguous=len(candidates)>1 and candidates[1][0]>a[0]-.03 and np.linalg.norm(candidates[1][1][:2]-a[1][:2])>8
    return {'value':a[1],'score':float(a[0]),'residual':a[2],'white':a[3],
            'anisotropy':a[4],'ambiguous':bool(ambiguous)}

def _knob_component(rgb,lo,hi):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    h,w=gray.shape;mask=((gray>=lo)&(gray<=hi)&(hsv[:,:,1]<=65)).astype(np.uint8)
    mask[:int(.06*h)]=0;mask[int(.76*h):]=0;mask[:,:int(.25*w)]=0;mask[:,int(.79*w):]=0
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask);candidates=[]
    for j in range(1,n):
        x,y,ww,hh,area=stats[j];cx,cy=centers[j]
        if not(250<=area<=1150 and 20<=ww<=52 and 12<=hh<=39 and .36*w<=cx<=.68*w and .10*h<=cy<=.60*h):continue
        yy,xx=np.where(labels==j);eig,vec=np.linalg.eigh(np.cov(xx,yy));v=vec[:,-1]
        angle=(np.arctan2(v[1],v[0])+np.pi/2)%np.pi-np.pi/2
        cs,_=cv2.findContours((labels==j).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        solidity=area/max(1,cv2.contourArea(cv2.convexHull(cs[0])));ratio=eig[-1]/max(eig[0],1e-6)
        if not(.88<=solidity<=1.18 and 1.25<=ratio<=3.2):continue
        score=abs(area-630)/630+abs(ww/hh-1.65)*.25+abs(cx-w*.53)/w+abs(cy-h*.39)/h
        candidates.append((score,np.array([cx,cy,angle,ww,hh]),float(solidity),float(ratio)))
    candidates.sort(key=lambda x:x[0]);return candidates

def detect(rgb,threshold=190):
    """Shape-filtered neutral-gray lid handle, checked at two gray bands.

    Head RGB channel order is unchanged. The PCA axis is unsigned modulo pi.
    The independently explored lid ellipse is retained in detect_lid for audits.
    """
    if rgb is None:return None
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('uint8 HWC RGB required')
    a=_knob_component(rgb,80,threshold+10);b=_knob_component(rgb,90,threshold)
    if not a or not b:return None
    value=a[0][1];cd=float(np.linalg.norm(value[:2]-b[0][1][:2]));ad=float(abs((value[2]-b[0][1][2]+np.pi/2)%np.pi-np.pi/2))
    ambiguous=len(a)>1 or len(b)>1 or cd>.6 or ad>.15
    score=float(1-.1*min(cd/.6,1)-.1*min(ad/.15,1))
    return {'value':value,'score':score,'residual':cd,'white':ad,'anisotropy':a[0][3],'ambiguous':bool(ambiguous)}

class FeatureMemory:
    def __init__(self,config):self.config=config;self.value=None;self.age=0;self.confidence=0.;self.source='missing';self.pending=None;self.valid=False
    def update(self,rgb,phase=0):
        self.age+=1;d=detect(rgb,int(self.config.get('threshold',190)))
        if d is None or d['ambiguous'] or d['score']<self.config.get('min_score',.70):
            self.source='held_missing_or_ambiguous' if self.value is not None else 'missing';return d
        new=d['value'];old=self.value
        if old is not None:
            xy=np.linalg.norm(new[:2]-old[:2]);da=abs((new[2]-old[2]+np.pi/2)%np.pi-np.pi/2)
            allowed=self.config.get('lift_jump_px',55) if phase==4 else self.config.get('static_jump_px',7)
            if xy>allowed or da>self.config.get('angle_jump_rad',.25):
                if (self.pending is None or np.linalg.norm(new[:2]-self.pending[:2])>self.config.get('static_jump_px',7)
                    or abs((new[2]-self.pending[2]+np.pi/2)%np.pi-np.pi/2)>self.config.get('angle_jump_rad',.25)):
                    self.pending=new.copy();self.source='held_contradiction';self.valid=False;return d
                self.source='confirmed_correction'
            else:self.source='fresh'
        else:self.source='fresh'
        self.value=new.copy();self.age=0;self.confidence=d['score'];self.valid=True;self.pending=None
        return d
    def snapshot(self):
        return {'value':None if self.value is None else self.value.tolist(),'age_decisions':self.age,'confidence':self.confidence,'source':self.source,'valid':self.valid}

def features(visual,state,mode='full'):
    v=np.asarray(visual);base=[v[0],v[1]]
    if mode!='center':base += [v[2],v[3],v[4],v[0]*v[2]/100.,v[1]*v[2]/100.]
    if mode=='full':
        base+=state[[0,1,2,8,9,10]].tolist()+qlog(state[3:7]).tolist()+qlog(state[11:15]).tolist()+state[[7,15]].tolist()
    return np.asarray(base,dtype=float)

def predict_model(params,k,visual,state):
    mode=str(params['feature_mode'].item());x=features(visual,state,mode)
    z=(x-params[f'mean{k}'])/params[f'scale{k}'];design=np.r_[1,z]
    y=(design@params[f'coef{k}']).reshape(-1,14)
    duration=int(np.clip(round(float(design@params[f'duration{k}'])),*params[f'duration_bounds{k}']))
    # Force the complete plan to begin at the actual measured entry; fade the
    # correction by progress to retain fitted final contact/lift geometry.
    y[:,[0,1,2,3,4,5,7,8,9,10,11,12]]-=y[0,[0,1,2,3,4,5,7,8,9,10,11,12]][None]*(1-np.linspace(0,1,len(y)))[:,None]
    y[0,[6,13]]=state[[7,15]]
    t=np.linspace(0,1,duration+1);out=np.stack([np.interp(t,np.linspace(0,1,len(y)),y[:,j]) for j in range(14)],axis=1)
    return absolute_trajectory(out,state)[1:],float(np.linalg.norm(z)),duration

class Policy:
    def __init__(self,bundle_dir):
        self.params=dict(np.load(Path(bundle_dir)/'parameters.npz',allow_pickle=False))
        self.config=json.loads((Path(bundle_dir)/'task_structure.json').read_text())
        self.reset()
    def reset(self):
        self.memory=FeatureMemory(self.config['vision']);self.skill=0;self.plan=None;self.cursor=0
        self.issued_count=0;self.skill_issued=0;self.last_issued=None;self.state=None;self.entry=None
        self.entry_visual=None;self.advance_issued=False;self.contact_visual=None;self.completed=False;self.status='awaiting_evidence';self.effects=[]
        self.support_distance=None;self.pending_limit=0;self.debug={};self.boundary_best=None;self.stall_start=0;self.hold_no_progress=False
    def _enter(self):
        if not self.memory.valid:raise RuntimeError('Cannot enter a skill with invalidated geometry')
        self.entry_visual=self.memory.value.copy();self.entry=self.state.copy();self.plan,self.support_distance,_=predict_model(self.params,self.skill,self.memory.value,self.state)
        self.cursor=0;self.skill_issued=0;self.status='executing';self.boundary_best=None;self.stall_start=0;self.hold_no_progress=False
        if self.skill==3:self.contact_visual=self.memory.value.copy()
    def _evidence(self):
        final=self.plan[-1];position=max(np.linalg.norm(self.state[j:j+3]-final[j:j+3]) for j in (0,8))
        orientation=max(np.linalg.norm(qlog(qmul(qinv(final[j:j+4]),self.state[j:j+4]))) for j in (3,11))
        attained=position<self.config['attainment_position_m'][self.skill] and orientation<self.config['attainment_orientation_rad'][self.skill]
        effect='unknown';ready=attained
        if self.skill==0:
            ready=attained and np.max(abs(self.state[[7,15]]-.5))<.08;effect='prepared' if ready else 'unknown'
        elif self.skill==1:
            effect='object_observed_at_approach' if self.memory.age==0 else 'unknown'
        elif self.skill==2:
            effect='bilateral_contact_geometry_observed' if self.memory.age==0 else 'unknown'
        elif self.skill==3:
            ready=attained and np.max(self.state[[7,15]])<.08
            effect='bilateral_closure_with_object_visible' if ready and self.memory.age==0 else 'unknown'
        elif self.skill==4:
            if self.contact_visual is not None and self.memory.age==0:
                rise=self.contact_visual[1]-self.memory.value[1]
                effect='raised' if rise>self.config['verified_rise_px'] else 'contradicted_no_visible_rise'
        return ready,{'skill':SKILLS[self.skill],'measured_position_error_m':float(position),'measured_orientation_error_rad':float(orientation),'measured_attainment':bool(attained),'effect':effect,'feature_age':self.memory.age}
    def _debug(self):
        self.debug={'skill':SKILLS[self.skill],'cursor':self.cursor,
                    'plan_length':0 if self.plan is None else len(self.plan),'status':self.status,
                    'issued_count':self.issued_count,'feature':self.memory.snapshot(),
                    'support_distance':self.support_distance,'recent_effect_checks':self.effects[-4:],
                    'completed_verified':self.completed}
    def _pending_hold(self,horizon,status):
        self.status=status;self.advance_issued=False;self.pending_limit=horizon;self._debug()
        return np.repeat(self.state[None],horizon,axis=0).astype(np.float32)
    def predict(self,observation,horizon=16):
        if type(horizon)is not int or horizon<1:raise ValueError('positive integer horizon required')
        self.state=normalized_state(observation.robot_state)
        self.memory.update(observation.rgb,self.skill)
        if self.memory.value is None:
            return self._pending_hold(horizon,'awaiting_object')
        if self.plan is None:
            if not self.memory.valid:return self._pending_hold(horizon,'awaiting_entry_geometry')
            self._enter()
        elif self.cursor==0 and self.skill_issued==0:
            # An unissued plan may be reconciled with stronger entry evidence;
            # this is not a restart of an executed skill.
            if not self.memory.valid:return self._pending_hold(horizon,'awaiting_entry_geometry')
            if self.memory.source=='confirmed_correction':self._enter()
        if self.cursor>=len(self.plan):
            ready,evidence=self._evidence();self.effects.append(evidence);self.effects=self.effects[-12:]
            if ready and self.skill<4:
                # Missing detections retain valid historical geometry. Explicit
                # contradiction invalidation must be resolved before new entry.
                if not self.memory.valid:return self._pending_hold(horizon,'awaiting_entry_geometry')
                self.skill+=1;self._enter()
            elif ready and self.skill==4:
                self.completed=evidence['effect']=='raised';self.status='complete_verified' if self.completed else 'terminal_'+evidence['effect']
            else:
                error=evidence['measured_position_error_m']+.1*evidence['measured_orientation_error_rad']
                if self.boundary_best is None or error<self.boundary_best-.001:
                    self.boundary_best=error;self.stall_start=self.skill_issued;self.hold_no_progress=False
                self.hold_no_progress=self.skill_issued-self.stall_start>=self.config['continuation_budget_commands']
                self.status='unsupported_no_progress' if self.hold_no_progress else 'finishing_measured_attainment'
        indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
        out=np.repeat(self.state[None],horizon,axis=0) if self.hold_no_progress else self.plan[indices].copy()
        self.pending_limit=horizon;self.advance_issued=True;self._debug()
        return out.astype(np.float32)
    def on_action_issued(self,action):
        a=normalized_state(action)
        self.last_issued=a.copy();self.issued_count+=1
        if self.advance_issued and self.plan is not None:
            self.skill_issued+=1;self.cursor=min(self.cursor+1,len(self.plan))
        if self.pending_limit>0:self.pending_limit-=1
    def get_debug_state(self):return self.debug.copy()

def load_policy(bundle_dir):return Policy(bundle_dir)
