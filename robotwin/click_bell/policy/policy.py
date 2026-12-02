"""Interpretable causal geometric features and four learned motion skills."""
from pathlib import Path
import json
import numpy as np
import cv2

SKILLS = ('approach', 'close_and_settle', 'press', 'lift')

def unit_actions(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for q in (3,11):
        n=np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True)
        a[...,q:q+4]/=np.maximum(n,1e-12)
        a[...,q:q+4]*=np.where(a[...,q:q+1]<0,-1.,1.)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a.astype(np.float32)

def feature_basis(p,arm):
    u=(p[0]-160)/160; v=(p[1]-160)/100; t=p[2]
    return np.array([1,u,v,t,arm,u*v,u*u,v*v,t*u,t*v],float)

def motion_basis(hover,entry,kind,arm,mode='affine',skill=0,short_mode_y=0.):
    o=arm*8
    # Each invocation conditions on its own measured entry, current causal object geometry and appearance.
    d=(hover-entry[o:o+3])*np.array([5,5,20])
    x=np.r_[1,d,kind]
    if skill>=2:x=np.r_[x,float(kind==1 and arm==0 and hover[1]<short_mode_y)]
    if mode=='quadratic':x=np.r_[x,d[0]*d[1],d[0]**2,d[1]**2]
    return x

def patch_descriptor(rgb,u,v):
    # Object-local appearance separates metallic dome + dark base from the robot's dark fingers.
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    patch=cv2.getRectSubPix(gray,(55,55),(float(u),float(v)))
    return cv2.resize(patch,(16,16),interpolation=cv2.INTER_AREA).astype(float).reshape(-1)/255

def descriptor_mask(u,v):
    yy,xx=np.meshgrid(np.linspace(-27,27,16),np.linspace(-27,27,16),indexing='ij')
    return (((xx/27)**2+(yy/27)**2<=1)&(xx+u>=0)&(xx+u<320)&(yy+v>=0)&(yy+v<240)).astype(float).reshape(-1)

def detect_candidates(rgb,method='ellipse'):
    if rgb is None:return []
    rgb=np.asarray(rgb)
    if rgb.dtype!=np.uint8 or rgb.shape!=(240,320,3):raise ValueError('Expected authorized 240x320 uint8 head RGB')
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    candidates=[]
    blue=cv2.inRange(hsv,np.array([85,65,55]),np.array([125,255,255]));blue[:90]=0
    n,labels,stats,cent=cv2.connectedComponentsWithStats(blue)
    for j in range(1,n):
        x,y,w,h,area=stats[j]
        if 70<area<1800 and 8<w<60 and 8<h<60:
            u,v=cent[j]
            if method=='ellipse':
                cs,_=cv2.findContours((labels==j).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                hull=cv2.convexHull(max(cs,key=cv2.contourArea))
                if len(hull)>=5:u,v=cv2.fitEllipse(hull)[0]
            candidates.append(dict(p=np.array([u,v,1.]),shape=np.array([w,h,area]),descriptor=patch_descriptor(rgb,u,v),mask=descriptor_mask(u,v),source='chromatic_dome_convex_ellipse' if method=='ellipse' else 'chromatic_dome_centroid',clipped=bool(x==0 or x+w==320)))
    dark=(gray<110).astype('uint8')*255;dark[:90]=0
    contours,_=cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    for c in contours:
        x,y,w,h=cv2.boundingRect(c);area=cv2.contourArea(c)
        if not (16<w<60 and 12<h<55 and area>180 and .65<w/h<1.9):continue
        u=x+w/2;v=y+h/2
        if method in ('ellipse','ellipse_centroid'):
            hull=cv2.convexHull(c).reshape(-1,2)
            hull=hull[(hull[:,0]>0)&(hull[:,0]<319)&(hull[:,1]>0)&(hull[:,1]<239)]
            if len(hull)<5:continue
            (u,v),axes,angle=cv2.fitEllipse(hull[:,None,:])
            if not (10<min(axes)<65 and 15<max(axes)<75):continue
        if not (25<u<325 and 95<v<235):continue
        candidates.append(dict(p=np.array([u,v,0.]),shape=np.array([w,h,area]),descriptor=patch_descriptor(rgb,u,v),mask=descriptor_mask(u,v),source='dark_base_convex_ellipse' if method in ('ellipse','ellipse_centroid') else 'dark_base_bbox',clipped=bool(x==0 or x+w==320)))
    if method=='hough':
        cs=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1),cv2.HOUGH_GRADIENT,1,24,param1=80,param2=22,minRadius=12,maxRadius=28)
        candidates=[]
        if cs is not None:
            for u,v,r in cs[0]:
                if 35<u<310 and 100<v<228:
                    # Appearance from the visible dome remains explicit.
                    patch=cv2.getRectSubPix(hsv[:,:,1],(19,19),(float(u),float(v)))
                    kind=float(np.mean(patch>65)>.3)
                    candidates.append(dict(p=np.array([u,v,kind]),shape=np.array([r*2,r*2,np.pi*r*r]),descriptor=patch_descriptor(rgb,u,v),mask=descriptor_mask(u,v),source='hough_circle',clipped=False))
    return candidates

class FeatureMemory:
    def __init__(self,assets):self.a=assets;self.reset()
    def reset(self):
        self.p=None;self.descriptor=None;self.age=0;self.source='none';self.confidence=0.;self.pending=None;self.valid=False;self.fresh=False;self.correction_this_update=False;self.events=[]
    def score(self,c):
        k=int(c['p'][2]); bank=self.a['feature_descriptors'][self.a['feature_kinds']==k]
        masks=self.a['feature_masks'][self.a['feature_kinds']==k]*c['mask']
        err=float(np.min(np.sum((bank-c['descriptor'])**2*masks,axis=1)/np.maximum(masks.sum(axis=1),1))) if len(bank) else 1.
        shape=c['shape'];lo=self.a['shape_lo'][k];hi=self.a['shape_hi'][k]
        lower=lo.copy()
        if c['clipped']:lower[0]=0 # Visible width is censored at the camera boundary, not a small-object claim.
        plausible=bool(np.all(shape>=lower)&np.all(shape<=hi))
        return err,plausible
    def update(self,rgb):
        self.age+=1;self.fresh=False;self.correction_this_update=False
        scored=[]
        for c in detect_candidates(rgb):
            err,plausible=self.score(c);k=int(c['p'][2]);limit=float(self.a['descriptor_limit'][k])
            if plausible and err<=limit:scored.append((err,c))
        scored.sort(key=lambda x:x[0])
        if not scored:
            self.source='historical_occluded' if self.p is not None else 'missing';self.confidence=0. if self.p is None else self.confidence*.97
            return None
        # A second distinct equally supported object is explicitly ambiguous.
        err,c=scored[0]
        if len(scored)>1 and np.linalg.norm(c['p'][:2]-scored[1][1]['p'][:2])>self.a['jitter_pixels'] and scored[1][0]<=err+self.a['ambiguity_margin']:
            self.source='historical_ambiguous';self.events.append('ambiguous_detection');return None
        p=c['p'];conf=float(max(0,1-err/max(self.a['descriptor_limit'][int(p[2])],1e-9)))
        if self.p is None:
            self.p=p.copy();self.descriptor=c['descriptor'];self.valid=True
        elif int(p[2])!=int(self.p[2]):
            self.source='historical_identity_conflict';self.events.append('identity_conflict');return None
        elif np.linalg.norm(p[:2]-self.p[:2])<=self.a['jitter_pixels']:
            # A new reliable observation always refreshes the estimate; history reduces centroid jitter.
            self.p[:2]=.5*self.p[:2]+.5*p[:2];self.descriptor=c['descriptor'];self.pending=None
        else:
            # Two independent decisions are needed to replace geometry under substantial contradiction.
            if self.pending is not None and np.linalg.norm(p[:2]-self.pending[:2])<=self.a['jitter_pixels']:
                self.p=p.copy();self.descriptor=c['descriptor'];self.pending=None;self.events.append('geometry_corrected');self.correction_this_update=True
            else:
                self.pending=p.copy();self.source='historical_pending_contradiction';self.events.append('contradiction_pending');return None
        self.age=0;self.fresh=True;self.source=c['source'];self.confidence=conf;self.valid=True
        return c
    def debug(self):return dict(pixel_geometry=None if self.p is None else self.p.tolist(),age_decisions=self.age,source=self.source,confidence=self.confidence,valid=self.valid,fresh=self.fresh,pending=None if self.pending is None else self.pending.tolist())

class Policy:
    def __init__(self,assets,config):self.a=assets;self.config=config;self.features=FeatureMemory(assets);self.reset()
    def reset(self):
        self.features.reset();self.skill=0;self.arm=None;self.plan=None;self.cursor=0;self.attained=0;self.issued=[];self.pending_indices=[];self.callback_cursor=0;self.hover=None;self.skill_hover=None;self.entry=None;self.effects={};self.transitions=[];self.last_state=None;self.terminal=False;self.plan_generation=0;self.replan_reason=None
    def hover_from_feature(self):
        if self.features.p is None:return None
        # Arm selection is learned from demonstrated object-location support, with a shared image-to-robot fit.
        arm=int(self.features.p[0]>self.a['arm_pixel_boundary'])
        return feature_basis(self.features.p,arm)@self.a['geometry_coef'],arm
    def make_plan(self,state):
        self.entry=state.copy();self.skill_hover=self.hover.copy();self.plan_generation+=1
        o=8*self.arm;k=int(self.features.p[2]);mode=self.config['controller'];x=motion_basis(self.hover,state,k,self.arm,mode,self.skill,float(self.a['short_mode_y']))
        coeff=self.a[f'coef_{self.arm}_{self.skill}'];raw=(x@coeff).reshape(65,8)
        duration=int(np.clip(round(float(x@self.a[f'duration_{self.arm}_{self.skill}'])),self.a['duration_lo'][self.arm,self.skill],self.a['duration_hi'][self.arm,self.skill]))
        raw[:,:3]+=state[o:o+3]
        if self.skill==0:
            # The fitted curve is expressed around its straight endpoint interpolation.
            raw[:,:3]+=np.linspace(0,1,65)[:,None]*(self.hover-state[o:o+3])
        else:raw[:,3:7]+=state[o+3:o+7]
        raw[:,7]=np.clip(raw[:,7],0,1)
        raw[0]=state[o:o+8]
        interpolated=np.stack([np.interp(np.linspace(0,64,duration+1),np.arange(65),raw[:,j]) for j in range(8)],axis=1)
        full=np.repeat(state[None,:],duration+1,axis=0);full[:,o:o+8]=interpolated
        self.plan=unit_actions(full);self.cursor=0;self.attained=0
    def _correct_approach_geometry(self,state):
        o=self.arm*8;shift=self.hover-self.skill_hover
        if self.cursor>=len(self.plan)-1:
            # The issued endpoint no longer completes alignment. Reinvoke only the
            # learned terminal approach segment, anchored to the current measurement
            # and corrected target, before allowing closure. Preserve issued history.
            count=max(2,min(16,(len(self.plan)-1+3)//4))
            ref=self.plan[-count-1:].copy();u=np.linspace(0,1,len(ref))[:,None]
            start=ref[0,o:o+3].copy();end=ref[-1,o:o+3].copy()
            residual=ref[:,o:o+3]-((1-u)*start+u*end)
            tail=np.repeat(state[None,:],len(ref),axis=0)
            tail[:,o:o+3]=(1-u)*state[o:o+3]+u*(end+shift)+residual
            tail[:,o+3:o+7]=ref[:,o+3:o+7]+(1-u)*(state[o+3:o+7]-ref[0,o+3:o+7])
            tail[:,o+7]=ref[:,o+7]+(1-u[:,0])*(state[o+7]-ref[0,o+7])
            tail[0]=state;self.plan=unit_actions(tail);self.cursor=0;self.attained=0;self.entry=state.copy()
            self.replan_reason='reliable_target_geometry_changed_terminal_approach_reentry'
        else:
            start=min(self.attained,len(self.plan)-2);tail=len(self.plan)-start
            self.plan[start:,o:o+3]+=np.linspace(0,1,tail)[:,None]*shift
            self.plan[start,o:o+3]=state[o:o+3]
            self.replan_reason='reliable_target_geometry_changed_approach_suffix'
        self.skill_hover=self.hover.copy();self.plan_generation+=1

    def _measure_progress(self,state):
        if self.plan is None:return
        o=self.arm*8;upper=min(self.cursor,len(self.plan)-1)
        # Quaternion distance is sign invariant; gripper disambiguates the stationary closing interval.
        ps=self.plan[:upper+1];dq=1-np.abs(ps[:,o+3:o+7]@state[o+3:o+7])
        cost=np.sum((ps[:,o:o+3]-state[o:o+3])**2,axis=1)+.01*dq+.003*(ps[:,o+7]-state[o+7])**2
        j=int(np.argmin(cost));self.attained=max(self.attained,j)
    def _boundary(self,state):
        o=self.arm*8;end=self.plan[-1];tol=self.a['attainment_position_tolerance'][self.skill]
        pos=float(np.linalg.norm(state[o:o+3]-end[o:o+3]));qd=float(2*np.arccos(np.clip(abs(state[o+3:o+7]@end[o+3:o+7]),0,1)))
        attained=pos<=tol and qd<=self.a['attainment_rotation_tolerance'][self.skill] and abs(state[o+7]-end[o+7])<=self.a['attainment_gripper_tolerance'][self.skill]
        target='unknown' if self.features.p is None or not self.features.fresh else ('consistent' if np.linalg.norm(self.hover[:2]-self.skill_hover[:2])<=self.a['geometry_consistency_m'] else 'changed')
        evidence=dict(measured_endpoint_error_m=pos,measured_rotation_error_rad=qd,measured_attainment=bool(attained),target_observation=target,actual_task_activation='unknown')
        if self.skill==1:evidence['closed_gripper']=bool(state[o+7]<=self.a['closed_threshold'])
        if self.skill==2:
            depth=float(self.skill_hover[2]-state[o+2]);lateral=float(np.linalg.norm(state[o:o+2]-self.skill_hover[:2]))
            evidence.update(measured_depth_m=depth,measured_lateral_offset_m=lateral,contact_opportunity=bool(depth>=self.a['contact_depth_min'] and lateral<=self.a['contact_lateral_max'] and state[o+7]<=self.a['closed_threshold']))
        if self.skill==3:evidence['lifted_after_contact']=bool(self.effects.get('press',{}).get('contact_opportunity',False) and state[o+2]>=self.skill_hover[2]-self.a['lift_height_tolerance'])
        effect_ready=True
        if self.skill==1:effect_ready=evidence['closed_gripper']
        if self.skill==2:effect_ready=evidence['contact_opportunity']
        evidence['geometric_effect_ready']=bool(effect_ready)
        self.effects[SKILLS[self.skill]]=evidence
        if attained and not effect_ready:self.replan_reason='measured_endpoint_attained_but_geometric_effect_unfinished'
        attained=attained and effect_ready
        # Occlusion and unknown activation evidence do not interrupt supported nominal execution.
        if attained:
            if self.skill==3:self.terminal=True;return
            self.transitions.append(dict(from_skill=SKILLS[self.skill],to_skill=SKILLS[self.skill+1],evidence=evidence));self.skill+=1;self.make_plan(state)
        else:
            # Continue the unfinished suffix rather than treating issued targets as attained or restarting the skill.
            self.cursor=min(self.attained,len(self.plan)-2);self.replan_reason='measured_endpoint_unfinished_continue_suffix' if not evidence['measured_attainment'] else 'measured_endpoint_attained_but_geometric_effect_unfinished'
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('Current measured RAW16 is required')
        state=unit_actions(np.asarray(state)[None,:])[0]
        self.last_state=state.copy();previous=None if self.hover is None else self.hover.copy()
        self.features.update(getattr(observation,'rgb',None));found=self.hover_from_feature()
        if found is None:
            self.pending_indices=[None]*horizon;self.callback_cursor=0;return np.repeat(state[None,:],horizon,axis=0)
        self.hover,new_arm=found
        if self.arm is None:self.arm=new_arm
        if self.plan is None:self.make_plan(state)
        self._measure_progress(state)
        if self.skill==0 and previous is not None and self.features.fresh and self.features.correction_this_update:
            self._correct_approach_geometry(state)
        if self.cursor>=len(self.plan)-1 and not self.terminal:self._boundary(state)
        indices=np.minimum(np.arange(self.cursor+1,self.cursor+horizon+1),len(self.plan)-1)
        self.pending_indices=indices.tolist();self.callback_cursor=0
        return unit_actions(self.plan[indices])
    def on_action_issued(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Issued action must be finite RAW16')
        self.issued.append(action.copy());self.issued=self.issued[-256:]
        if self.callback_cursor<len(self.pending_indices):
            idx=self.pending_indices[self.callback_cursor]
            if idx is not None and np.allclose(action,self.plan[int(idx)],atol=2e-5,rtol=0):self.cursor=max(self.cursor,int(idx))
            self.callback_cursor+=1
    def get_debug_state(self):
        return dict(skill=SKILLS[self.skill],arm=self.arm,issued_cursor=self.cursor,measured_attained_cursor=self.attained,plan_length=None if self.plan is None else len(self.plan)-1,plan_generation=self.plan_generation,issued_history_length=len(self.issued),feature_state=self.features.debug(),effects=self.effects,transitions=self.transitions[-8:],terminal=self.terminal,replan_reason=self.replan_reason,task_activation='unknown')

def load_policy(bundle_dir):
    bundle_dir=Path(bundle_dir)
    with np.load(bundle_dir/'parameters.npz',allow_pickle=False) as f:assets={k:f[k] for k in f.files}
    return Policy(assets,json.loads((bundle_dir/'controller_config.json').read_text()))
