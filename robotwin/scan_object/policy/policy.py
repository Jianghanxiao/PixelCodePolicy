"""Interpretable head-RGB/RAW16 policy fitted only to selected source episodes."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

SKILLS=('approach_and_descend','close_and_settle','lift_both','present_package','approach_with_tool')

def unit(q):
    q=np.asarray(q,float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)

def matrix(q):
    q=unit(q);return Rotation.from_quat(q[..., [1,2,3,0]]).as_matrix()

def quaternion(m):
    u,_,v=np.linalg.svd(m);d=np.linalg.det(u@v);u=u.copy();u[..., :,2]*=d[...,None]
    return Rotation.from_matrix(u@v).as_quat()[..., [3,0,1,2]]

def normalize(a):
    a=np.asarray(a,float).copy()
    for b in (0,8):a[...,b+3:b+7]=unit(a[...,b+3:b+7]);a[...,b+7]=np.clip(a[...,b+7],0,1)
    return a

def properties(c,rgb):
    hull=cv2.convexHull(c);mom=cv2.moments(hull)
    if mom['m00']<1:return None
    xy=c.reshape(-1,2).astype(float);mu=xy.mean(0);_,vec=np.linalg.eigh(np.cov(xy.T));axis=vec[:,-1];perp=np.array([-axis[1],axis[0]])
    proj=(xy-mu)@axis;cross=(xy-mu)@perp;lo,hi=proj.min(),proj.max();span=hi-lo
    widths=[]
    for low,high in ((.03,.30),(.70,.97)):
        p=cross[(proj>=lo+span*low)&(proj<=lo+span*high)];widths.append(float(np.ptp(p)) if len(p)>1 else 0.)
    if widths[0]>widths[1]:axis=-axis;widths=widths[::-1]
    # A broad tool head points toward smaller image-y in all FIT/DEV examples.
    confidence=abs(widths[1]-widths[0])/max(max(widths),1.)
    if confidence<.08 and axis[1]>0:axis=-axis
    x,y,w,h=cv2.boundingRect(c);mask=np.zeros(rgb.shape[:2],np.uint8);cv2.drawContours(mask,[c],-1,1,-1)
    pixels=rgb[mask>0];hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hist=cv2.calcHist([hsv],[0,1],mask,[12,4],[0,180,0,256]).ravel();hist/=max(hist.sum(),1)
    rect=cv2.minAreaRect(c);theta=np.deg2rad(rect[2]);crop_hsv=hsv[y:y+h,x:x+w];signature=[float(((crop_hsv[:,:,0]>15)&(crop_hsv[:,:,0]<45)&(crop_hsv[:,:,1]>100)&(crop_hsv[:,:,2]>80)).mean()),float((crop_hsv[:,:,2]>160).mean()),float((crop_hsv[:,:,1]>80).mean())];
    return dict(center=[x+w/2,y+h/2],hull_center=[mom['m10']/mom['m00'],mom['m01']/mom['m00']],bbox=[x,y,w,h],axis=axis.tolist(),area=float(cv2.contourArea(c)),mean=(pixels.mean(0)/255).tolist(),edge=[float(np.cos(4*theta)),float(np.sin(4*theta))],hist=hist.tolist(),head_confidence=float(confidence),signature=signature)

def components(mask):
    return cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]

def initial_features(rgb):
    # Native source profile is RGB; there is no guessed channel reversal.
    im=cv2.resize(np.asarray(rgb),(320,240),interpolation=cv2.INTER_AREA);hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    m=((hsv[:,:,1]>35)&(hsv[:,:,2]>65)).astype(np.uint8)*255;m[:45]=0
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    cs=[c for c in components(m) if cv2.contourArea(c)>30]
    if not cs:return None
    package_total_area=sum(cv2.contourArea(c) for c in cs);box=properties(max(cs,key=cv2.contourArea),im)
    if box is None:return None
    tool=None
    for threshold in (160,185,210,225):
        m=((hsv[:,:,2]<threshold)&(hsv[:,:,1]<160)).astype(np.uint8)*255;m[:65]=0;m[:,:20]=0
        x,y,w,h=box['bbox'];m[max(0,y-6):min(240,y+h+6),max(0,x-6):min(320,x+w+6)]=0
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        cs=[c for c in components(m) if 100<cv2.contourArea(c)<15000]
        if cs:tool=properties(max(cs,key=cv2.contourArea),im);tool['threshold']=threshold;break
    if tool is None:return None
    role=0 if box['center'][0]<tool['hull_center'][0] else 1
    confidence=min(.99,box['area']/max(package_total_area,1))
    return {'box':box,'tool':tool,'box_arm':role,'identity_confidence':float(confidence)}

DEFAULT_TRACKER={'min_area_ratio':.10,'max_area_ratio':2.5,'min_area_pixels':100.,'static_gate_pixels':35.,'pixels_per_metre':1000.,'pixels_per_radian':80.,'appearance_min':.65}

class FeatureState:
    """Causal identity updates require scale and measured-hand motion support."""
    def __init__(self,config=None):
        self.rules=dict(DEFAULT_TRACKER);self.rules.update(config or {})
        self.initial=None;self.box=None;self.age=0;self.source='uninitialized';self.confidence=0.;self.update_count=0;self.reacquisitions=0;self.anchor_state=None;self.rejected=[]
    def update(self,rgb,state,skill):
        self.age+=1;self.update_count+=1;self.rejected=[]
        if rgb is None:return
        state=normalize(state)
        if self.initial is None:
            f=initial_features(rgb)
            if f is not None:
                self.initial=f;self.box=dict(f['box']);self.age=0;self.source='current_rgb_initial';self.confidence=f['identity_confidence'];self.anchor_state=state.copy()
            return
        im=cv2.resize(np.asarray(rgb),(320,240),interpolation=cv2.INTER_AREA);hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
        m=((hsv[:,:,1]>35)&(hsv[:,:,2]>65)).astype(np.uint8)*255;m[:12]=0
        cs=[c for c in components(m) if 20<cv2.contourArea(c)<14000];hist0=np.asarray(self.initial['box']['hist']);candidates=[];arm=8*self.initial['box_arm']
        anchor=state if self.anchor_state is None else self.anchor_state
        displacement=float(np.linalg.norm(state[arm:arm+3]-anchor[arm:arm+3]));angle=float(2*np.arccos(np.clip(abs(unit(state[arm+3:arm+7])@unit(anchor[arm+3:arm+7])),0,1)))
        gate=self.rules['static_gate_pixels']+self.rules['pixels_per_metre']*displacement+self.rules['pixels_per_radian']*angle
        for c in cs:
            f=properties(c,im)
            if f is None:continue
            sim=float(np.sqrt(np.asarray(f['hist'])*hist0).sum());dist=float(np.linalg.norm(np.array(f['center'])-np.array(self.box['center'])));ratio=f['area']/max(self.initial['box']['area'],1)
            supported_scale=self.rules['min_area_ratio']<=ratio<=self.rules['max_area_ratio'] and f['area']>=self.rules['min_area_pixels']
            supported_motion=dist<=gate
            if sim>=self.rules['appearance_min'] and supported_scale and supported_motion:
                score=sim-.001*dist+.12*min(ratio,1);candidates.append((score,sim,f))
            elif sim>=self.rules['appearance_min']:
                self.rejected.append(dict(area=float(f['area']),area_ratio=float(ratio),distance_pixels=dist,measured_motion_gate_pixels=float(gate),scale_supported=bool(supported_scale),motion_supported=bool(supported_motion)))
        if not candidates:
            self.source='historical_rgb_identity_unverified' if self.rejected else 'historical_rgb_occluded';self.confidence*=.98;return
        _,sim,f=max(candidates,key=lambda t:t[0])
        if self.age>1:self.reacquisitions+=1
        self.box=f;self.age=0;self.source='current_rgb';self.confidence=sim;self.anchor_state=state.copy()
    def snapshot(self):
        return dict(initial=self.initial,box=self.box,age=self.age,source=self.source,confidence=self.confidence,valid=self.box is not None and self.age==0)
    def debug(self):
        return dict(source=self.source,age=self.age,confidence=float(self.confidence),valid=self.box is not None and self.age==0,historical_available=self.box is not None,fresh=self.age==0,reacquisitions=self.reacquisitions,rejected_identity_candidates=self.rejected,tool_source='initial_rgb_memory_after_robot_occlusion',tool_head_confidence=None if self.initial is None else self.initial['tool']['head_confidence'])

def own_object(f,arm):
    return f['initial']['box'] if arm==f['initial']['box_arm'] else f['initial']['tool']

def shape(o):
    return np.r_[np.array(o['bbox'][2:])/np.array([320,240]),o['area']/76800,np.asarray(o['mean'])]


def appearance_mode(o,kind):
    yellow,bright,_=o.get('signature',[0.,.6,0.])
    if kind=='tool':return 1 if yellow>.02 else 2 if bright>.9 else 0
    return 0 if yellow<.03 and bright>.95 else 1 if yellow<.03 else 2 if yellow<.3 else 3

def mode_vector(stage,f):
    kind='box' if stage==3 else 'tool';m=appearance_mode(f['initial'][kind],kind);n=4 if stage==3 else 3
    return np.eye(n)[m,1:]

def input_vector_base(stage,arm,f,state,styles=None,reference=None):
    style=(styles or {}).get(str(stage),'shape')
    o=own_object(f,arm);kind=float(arm==f['initial']['box_arm']);b=8*arm
    c=np.array(o['center'] if kind else o['hull_center'])/np.array([320,240]);ax=np.array(o['axis']);sh=shape(o)
    if stage==0:
        u,v=c
        return np.r_[u,v,u*u,u*v,v*v,kind,kind*u,kind*v,(1-kind)*ax,kind*np.array(o['edge']),sh[:2],kind*sh[3:]]
    if stage==2:
        return np.r_[state[b:b+3],matrix(state[b+3:b+7]).ravel(),kind,sh[:2],sh[3:]]
    if stage in (3,4) and style in ('entry','entry_shape','entry_matrix_shape'):
        xyz=state[[0,1,2,8,9,10]]
        if stage==3 and style!='entry_matrix_shape':
            ref=np.repeat(np.eye(3)[None],2,axis=0) if reference is None else reference
            ori=np.r_[Rotation.from_matrix(ref[0].T@matrix(state[3:7])).as_rotvec(),Rotation.from_matrix(ref[1].T@matrix(state[11:15])).as_rotvec()]
        else:ori=np.r_[matrix(state[3:7]).ravel(),matrix(state[11:15]).ravel()]
        return np.r_[xyz,ori,sh] if style!='entry' else np.r_[xyz,ori]
    if stage==3:
        return np.r_[state[b:b+3],matrix(state[b+3:b+7]).ravel(),sh,ax]
    if stage==4:
        other=8*(1-arm);delta=state[other:other+3]-state[b:b+3]
        return np.r_[state[b:b+3],delta,matrix(state[b+3:b+7]).ravel(),matrix(state[other+3:other+7]).ravel(),sh[:3],sh[3:]]
    return np.zeros(1)

def input_vector(stage,arm,f,state,styles=None,reference=None):
    style=(styles or {}).get(str(stage),'shape');base=input_vector_base(stage,arm,f,state,styles,reference)
    if stage not in (3,4) or 'mode' not in style:return base
    if 'current' in style:
        fresh=f.get('age',1)==0 and f.get('box') is not None
        current=np.r_[np.array(f['box']['center'])/np.array([320,240]),f['box']['area']/max(f['initial']['box']['area'],1),1.] if fresh else np.zeros(4)
        base=np.r_[base,current]
    return np.r_[base,mode_vector(stage,f)]

def encode(states,entry,relative=False,matrix_output=False):
    out=[]
    for b in (0,8):
        xyz=states[:,b:b+3].copy();rot=matrix(states[:,b+3:b+7])
        if relative:xyz-=entry[b:b+3];rot=matrix(entry[b+3:b+7]).T@rot
        out.extend((xyz,rot.reshape(len(states),9) if matrix_output else quaternion(rot),states[:,b+7:b+8]))
    return np.concatenate(out,axis=1)

def decode(y,entry,relative=False,matrix_output=False):
    a=np.empty((len(y),16));width=13 if matrix_output else 8
    for arm,b in enumerate((0,8)):
        p=arm*width;xyz=y[:,p:p+3];q=quaternion(y[:,p+3:p+12].reshape(-1,3,3)) if matrix_output else unit(y[:,p+3:p+7]);rot=matrix(q)
        if relative:xyz=xyz+entry[b:b+3];rot=matrix(entry[b+3:b+7])@rot
        a[:,b:b+3]=xyz;a[:,b+3:b+7]=quaternion(rot);a[:,b+7]=y[:,p+width-1]
    return normalize(a)

def resample(states,n):
    states=normalize(states);old=np.linspace(0,1,len(states));new=np.linspace(0,1,n);out=np.empty((n,16))
    for j in range(16):out[:,j]=np.interp(new,old,states[:,j])
    for b in (0,8):
        q=states[:,b+3:b+7].copy()
        for t in range(1,len(q)):
            if q[t]@q[t-1]<0:q[t]*=-1
        for j in range(4):out[:,b+3+j]=np.interp(new,old,q[:,j])
    return normalize(out)

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir);self.config=json.loads((self.root/'choices.json').read_text());self.params=np.load(self.root/'parameters.npz',allow_pickle=False);self.reset()
    def reset(self):
        self.features=FeatureState(self.config.get('tracker'));self.stage=0;self.plan=None;self.cursor=0;self.issued_count=0;self.issued_history=[];self.last_issued=None;self.entry=None;self.transitions=[];self.effects={};self.terminal=False;self.pending=None;self.support={};self.debug={};self.measurements=[];self.home_state=None;self.reentry_count=0;self.disposition='active';self.pending_plan_indices=None;self.pending_offset=0;self.stall_issued=0;self.last_measured_progress=None;self.best_tracking_error=None;self.retention_failed=False
    def _model(self,stage,arm,role):
        prefix=f's{stage}_a{arm}_r{role}'
        return {k:self.params[prefix+'_'+k] for k in ('mu','scale','coef','duration','support_min','support_max','qref','reference')}
    def plan_skill(self,stage,feature,state):
        state=normalize(state);role=int(feature['initial']['box_arm']);duration=[];pred=[]
        if stage==1:
            profile=self.params['close_profile'];n=len(profile);a=np.repeat(state[None],n,axis=0);a[:,[7,15]]=profile[:,None];return a
        for arm in (0,1):
            if stage==3 and arm!=role or stage==4 and arm==role:pred.append(None);continue
            model=self._model(stage,arm,role if stage>=3 else -1);x=input_vector(stage,arm,feature,state,self.config.get('input_styles'),model['reference']);z=(x-model['mu'])/model['scale'];xx=np.r_[1.,z]
            y=(xx@model['coef']).reshape(self.config['knots'],-1)
            duration.append(float(xx@model['duration']))
            # Quaternion outputs are aligned to a fixed training reference per knot.
            relative=stage==2;matout=stage==4
            a=decode(y,state,relative=relative,matrix_output=matout);pred.append(a)
            excess=np.maximum(model['support_min']-x,0)+np.maximum(x-model['support_max'],0)
            self.support[f'{stage}:{arm}']=float(np.linalg.norm(excess/model['scale']))
        n=int(np.rint(np.mean(duration)));lo,hi=self.params[f's{stage}_duration_bounds'];n=int(np.clip(n,int(lo),int(hi)))
        a=np.repeat(state[None],self.config['knots'],axis=0)
        for arm,b in enumerate((0,8)):
            if pred[arm] is not None:a[:,b:b+8]=pred[arm][:,b:b+8]
        # Start at actual measured entry. The correction decays smoothly, preserving the fitted destination.
        u=np.linspace(0,1,len(a));blend=self.config.get('entry_blend','linear');blend=blend.get(str(stage),'linear') if isinstance(blend,dict) else blend;fade=1-3*u*u+2*u*u*u if blend=='cubic' else np.maximum(1-u*3,0)
        for b in (0,8):
            a[:,b:b+3]+=fade[:,None]*(state[b:b+3]-a[0,b:b+3])
            rot=matrix(a[:,b+3:b+7]);corr=matrix(state[b+3:b+7])@rot[0].T;rv=Rotation.from_matrix(corr).as_rotvec()
            rot=Rotation.from_rotvec(fade[:,None]*rv).as_matrix()@rot;a[:,b+3:b+7]=quaternion(rot)
        a[:,[7,15]]=1. if stage==0 else 0.
        result=resample(a,n+1)[1:]
        if stage==4:
            mode=appearance_mode(feature['initial']['tool'],'tool');mask=(self.params['interaction_roles']==role)&(self.params['interaction_tool_modes']==mode);bank=self.params['interaction_terminal_states'][mask];self.support['interaction_same_role_tool_mode_count']=int(mask.sum());joint_mask=mask&(self.params['interaction_box_modes']==appearance_mode(feature['initial']['box'],'box'));self.support['interaction_joint_appearance_count']=int(joint_mask.sum())
            if len(bank):self.support['interaction_nearest_relative_wrist_m']=float(np.linalg.norm((bank[:,8:11]-bank[:,:3])-(result[-1,8:11]-result[-1,:3]),axis=1).min())
        return result
    def verify(self,state):
        if self.plan is None:return {'attainment':'unknown','task_effect':'unknown'}
        pos=max(float(np.linalg.norm(state[b:b+3]-self.plan[-1,b:b+3])) for b in (0,8));ang=max(float(2*np.arccos(np.clip(abs(unit(state[b+3:b+7])@unit(self.plan[-1,b+3:b+7])),0,1))) for b in (0,8))
        f=self.features;effect='unknown';evidence={}
        if self.stage==0:effect='objects_localized' if f.initial is not None else 'unknown'
        elif self.stage==1:effect='grippers_closed_object_retention_unknown' if max(state[[7,15]])<.1 else 'unknown'
        elif self.stage>=2 and f.box is not None and f.age==0:
            movement=float(np.linalg.norm(np.array(f.box['center'])-np.array(f.initial['box']['center'])));evidence['package_image_displacement_px']=movement
            if movement>self.config['package_motion_min_px']:effect='package_moved_visible'
            elif self.stage==2 and f.confidence>=.90 and min(state[[2,10]]-self.entry[[2,10]])>.07:effect='positive_retention_contradiction'
            if self.stage==4:effect='package_visible_tool_interaction_unknown'
        return dict(attainment='attained' if pos<self.config['attainment_position_m'] and ang<self.config['attainment_angle_rad'] else 'unfinished',position_error_m=pos,angle_error_rad=ang,task_effect=effect,visual_evidence=evidence)
    def _hold(self,state,horizon,reason):
        self.disposition=reason;self.pending=np.repeat(state[None],horizon,axis=0);self.pending_plan_indices=[-1]*horizon;self.pending_offset=0
        self.debug=dict(skill=SKILLS[self.stage],stage=self.stage,disposition=reason,issued_count=self.issued_count,issued_progress=self.cursor,reentry_count=self.reentry_count,features=self.features.debug(),measured_attainment=self.verify(state),stall_issued=self.stall_issued,task_effect=self.effects.get(str(self.stage),{'task_effect':'unknown'}))
        return self.pending.astype(np.float32)
    def _home_pose_supported(self,state):
        if self.home_state is None:return False
        dp=max(np.linalg.norm(state[b:b+3]-self.home_state[b:b+3]) for b in (0,8));da=max(2*np.arccos(np.clip(abs(unit(state[b+3:b+7])@unit(self.home_state[b+3:b+7])),0,1)) for b in (0,8))
        return bool(dp<=self.config['invocation_position_m'] and da<=self.config['invocation_angle_rad'])
    def _valid_initial_invocation(self,rgb,state):
        if rgb is None or min(state[[7,15]])<.9 or not self._home_pose_supported(state):return None
        f=initial_features(rgb)
        if f is None or f['identity_confidence']<.7:return None
        support=self.params['initial_object_support']
        for k,obj in enumerate(('box','tool')):
            size=np.r_[f[obj]['area'],f[obj]['bbox'][2:]]
            if np.any(size<support[k,0]) or np.any(size>support[k,1]):return None
        return f
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be a positive integer')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('current measured RAW16 state is required')
        state=normalize(np.asarray(state,float));self.measurements.append(state.copy());self.measurements=self.measurements[-4:]
        if self.home_state is None:self.home_state=self.params['invocation_home_state'].copy()
        self.features.update(observation.rgb,state,self.stage)
        # A return to a demonstrated open-hand/home invocation invalidates later skills.
        if self.stage>0:
            invocation=self._valid_initial_invocation(observation.rgb,state)
            if invocation is not None:
                previous=self.stage;self.features=FeatureState(self.config.get('tracker'));self.features.update(observation.rgb,state,0);self.stage=0;self.plan=None;self.cursor=0;self.entry=None;self.terminal=False;self.effects={};self.stall_issued=0;self.best_tracking_error=None;self.last_measured_progress=None;self.reentry_count+=1;self.retention_failed=False
                self.transitions.append(dict(from_skill=SKILLS[previous],to_skill=SKILLS[0],evidence='current open-hand measured state and RGB support a new demonstrated initial invocation',issued_count=self.issued_count))
        if self.features.initial is None:return self._hold(state,horizon,'await_visual_localization')
        if self.stage>=2 and max(state[[7,15]])>.5:return self._hold(state,horizon,'unsupported_open_gripper_applicability')
        if self.plan is not None:
            check=self.verify(state)
            # Position/orientation proximity to the already-issued part of this skill.
            issued=min(max(self.cursor,1),len(self.plan));path=np.r_[self.entry[None],self.plan[:issued]]
            distances=np.array([max(np.linalg.norm(q[b:b+3]-state[b:b+3]) for b in (0,8)) for q in path]);angles=np.array([max(2*np.arccos(np.clip(abs(unit(q[b+3:b+7])@unit(state[b+3:b+7])),0,1)) for b in (0,8)) for q in path]);scores=np.maximum(distances/self.config['applicability_corridor_m'],angles/self.config['applicability_angle_rad']);nearest=int(np.argmin(scores));corridor=float(distances[nearest])
            if scores[nearest]>1:return self._hold(state,horizon,'unsupported_measured_state_outside_active_skill')
            error=check['position_error_m']+.05*check['angle_error_rad']
            if self.best_tracking_error is None or error<self.best_tracking_error-self.config['tracking_progress_m'] or self.last_measured_progress is None or nearest>self.last_measured_progress:
                self.stall_issued=0;self.best_tracking_error=error;self.last_measured_progress=nearest
            budget=int(self.params[f's{self.stage}_duration_bounds'][-1])+16 if self.stage!=1 else len(self.params['close_profile'])+16
            if self.stall_issued>=budget and (check['attainment']!='attained' or self.stage==1 and max(state[[7,15]])>self.config['closed_gripper_max']):return self._hold(state,horizon,'stalled_tracking_no_supported_progress')
            if self.cursor>=len(self.plan):
                self.effects[str(self.stage)]=check
                if check['task_effect']=='positive_retention_contradiction':self.retention_failed=True
                if self.stage==2 and self.retention_failed:
                    if check['task_effect']=='package_moved_visible':self.retention_failed=False
                    else:return self._hold(state,horizon,'unsupported_retention_contradiction')
                ready=check['attainment']=='attained'
                if self.stage==1 and max(state[[7,15]])>self.config.get('closed_gripper_max',.05):ready=False
                if ready:
                    if self.stage<4:
                        self.transitions.append(dict(from_skill=SKILLS[self.stage],to_skill=SKILLS[self.stage+1],evidence=check,issued_count=self.issued_count));self.stage+=1;self.plan=None;self.cursor=0;self.stall_issued=0;self.best_tracking_error=None;self.last_measured_progress=None
                    else:self.terminal=True
        if self.plan is None and self.stage==0 and min(state[[7,15]])<.9:return self._hold(state,horizon,'await_open_gripper_precondition')
        if self.plan is None and self.stage==0 and not self._home_pose_supported(state):return self._hold(state,horizon,'unsupported_initial_measured_state')
        if self.plan is None:
            self.entry=state.copy();self.plan=self.plan_skill(self.stage,self.features.snapshot(),state);self.cursor=0;self.disposition='active'
        start=self.cursor
        if not self.terminal and self.cursor>0:
            path=np.r_[self.entry[None],self.plan[:min(self.cursor,len(self.plan))]];distances=np.array([max(np.linalg.norm(q[b:b+3]-state[b:b+3]) for b in (0,8)) for q in path]);angles=np.array([max(2*np.arccos(np.clip(abs(unit(q[b+3:b+7])@unit(state[b+3:b+7])),0,1)) for b in (0,8)) for q in path]);scores=np.maximum(distances/self.config['applicability_corridor_m'],angles/self.config['applicability_angle_rad']);nearest=int(np.argmin(scores))
            proposed=self.plan[min(self.cursor,len(self.plan)-1)];gap=max(np.linalg.norm(proposed[b:b+3]-state[b:b+3]) for b in (0,8))
            step=self.params['source_step_bounds'][self.stage];angular_gap=max(2*np.arccos(np.clip(abs(unit(proposed[b+3:b+7])@unit(state[b+3:b+7])),0,1)) for b in (0,8))
            if (gap>2*step or angular_gap>2*self.params['source_angle_step_bounds'][self.stage]) and scores[nearest]<=1:
                # Resend only a supported unfinished suffix; issued progress stays monotonic.
                start=min(nearest,len(self.plan)-1);self.disposition='continue_unfinished_measured_suffix'
            else:self.disposition='terminal_source_sequence' if self.terminal else 'active'
        if self.terminal:self.disposition='terminal_source_sequence'
        idx=np.minimum(np.arange(start,start+horizon),len(self.plan)-1);a=self.plan[idx].copy();self.pending=a.copy();self.pending_plan_indices=idx.tolist();self.pending_offset=0
        self.debug=dict(skill=SKILLS[self.stage],stage=self.stage,disposition=self.disposition,issued_progress=min(self.cursor,len(self.plan)),dispatch_start=int(start),planned_length=len(self.plan),issued_count=self.issued_count,terminal=self.terminal,reentry_count=self.reentry_count,stall_issued=self.stall_issued,task_effect=self.effects.get(str(self.stage),{'task_effect':'unknown'}),features=self.features.debug(),support_excess=self.support,transitions=self.transitions[-4:],measured_attainment=self.verify(state))
        return normalize(a).astype(np.float32)
    def on_action_issued(self,action):
        a=normalize(np.asarray(action,float))
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued action must be finite RAW16')
        self.last_issued=a.copy();self.issued_history.append(a.copy());self.issued_history=self.issued_history[-64:];self.issued_count+=1
        if self.pending_plan_indices is not None and self.pending_offset<len(self.pending_plan_indices):
            index=self.pending_plan_indices[self.pending_offset];self.pending_offset+=1
            if index>=0:self.cursor=max(self.cursor,index+1);self.stall_issued+=1
        elif self.plan is not None:self.cursor+=1;self.stall_issued+=1
    def get_debug_state(self):return self.debug

def load_policy(bundle_dir):return Policy(bundle_dir)
