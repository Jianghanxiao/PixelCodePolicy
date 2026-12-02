"""Interpretable five-skill policy; no task source or learned neural perception."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

SKILLS = ('align_above', 'descend', 'secure', 'displace', 'release')

def unit(q):
    q = np.asarray(q, dtype=float)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)

def qm(a, b):
    a, b = np.broadcast_arrays(a, b)
    w,x,y,z = np.moveaxis(a,-1,0); v,i,j,k=np.moveaxis(b,-1,0)
    return np.stack((w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v),axis=-1)

def qi(q):
    r=np.array(q,copy=True);r[...,1:]*=-1;return r

def qangle(a,b):
    return 2*np.arccos(np.clip(np.abs(np.sum(unit(a)*unit(b),axis=-1)),0,1))

def continuous(q):
    q=unit(q).copy()
    for i in range(1,len(q)):
        if np.dot(q[i-1],q[i])<0:q[i]*=-1
    return q

def qz(angle):
    angle=np.asarray(angle);return np.stack((np.cos(angle/2),angle*0,angle*0,np.sin(angle/2)),axis=-1)

def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi

def features_xy(uv, variant='poly'):
    u,v=(np.asarray(uv)-160)/100
    if variant=='linear':return np.array([1,u,v])
    return np.array([1,u,v,u*u,u*v,v*v])

def detect(rgb, method='appearance'):
    """Contrast/shape proposal. Confidence is separate from temporal acceptance."""
    if rgb is None:return None
    h,w=rgb.shape[:2]
    image=cv2.resize(np.asarray(rgb,dtype=np.uint8),(320,240)) if (h,w)!=(240,320) else rgb
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    roi=np.zeros((240,320),np.uint8);roi[45:239,55:280]=1
    if method=='appearance':
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
        mask=(((gray<175)|((hsv[:,:,1]>55)&(hsv[:,:,2]<250)))&roi.astype(bool)).astype('uint8')*255
    else:mask=cv2.Canny(gray,45,110)*roi
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    options=[]
    for c in cs:
        (u,v),(a,b),ang=cv2.minAreaRect(c)
        if a<b:a,b=b,a;ang+=90
        if not (400<a*b<3000 and 1.05<a/b<2.4 and 16<b<52 and 24<a<85):continue
        fill=cv2.contourArea(c)/(a*b)
        options.append((fill*np.sqrt(a*b),np.array([u,v,a,b,np.deg2rad(ang)%np.pi,fill])))
    if not options:return None
    options.sort(key=lambda x:x[0],reverse=True)
    f=options[0][1]
    return {'value':f,'proposal_score':float(options[0][0]),'alternatives':len(options),
            'score_margin':float(options[0][0]/max(options[1][0],1e-8)) if len(options)>1 else 10.}

class FeatureState:
    """Causal observation memory. Stale and kinematically propagated poses are named."""
    def __init__(self,p):
        self.p=p;self.geometry=None;self.initial=None;self.age=0;self.source='missing'
        self.valid=False;self.confidence=0.;self.accepted=0;self.rejected=0
        self.measured=None;self.last_issue=0;self.pending=None;self.last_detection=None
        self.grasp_anchor=None;self.grasp_world=None
        self.motion_evidence='unknown';self.stationary_contradictions=0
    def world(self,geometry=None):
        g=self.geometry if geometry is None else geometry
        if g is None:return None
        x=features_xy(g[:2])
        if len(self.p['xy_coef'])==7:
            x=np.r_[x,float(g[0]>=self.p['pixel_arm_threshold'])]
        return x@self.p['xy_coef']
    def heading(self,arm,geometry=None):
        g=self.geometry if geometry is None else geometry
        if g is None:return 0.
        theta=g[4]
        # Branch thresholds are fitted from demonstrated endpoint wrist rotations.
        a=(theta<self.p['branch_threshold'][arm])
        branch=(not a) if arm==0 else a
        basis=np.array([1,(g[0]-160)/100,(g[1]-160)/100,np.sin(2*theta),np.cos(2*theta)])
        return wrap(-theta+float(basis@self.p['heading_coef'][arm])+np.pi*branch)
    def observe(self,rgb,measured,stage,arm,issued):
        self.measured=np.asarray(measured,float).copy()
        self.age+=max(0,issued-self.last_issue);self.last_issue=issued
        proposal=detect(rgb);self.last_detection=None if proposal is None else proposal['value'].tolist()
        accept=False;g=None if proposal is None else proposal['value']
        self.motion_evidence='unknown'
        if g is not None:
            reliable=(g[5]>=float(self.p['min_fill']) and proposal['score_margin']>=float(self.p['min_margin']))
            accept=reliable
            if self.geometry is not None:
                center=np.linalg.norm(g[:2]-self.geometry[:2]);angle=abs((g[4]-self.geometry[4]+np.pi/2)%np.pi-np.pi/2)
                ratio=g[2]*g[3]/max(self.geometry[2]*self.geometry[3],1)
                identity=reliable and angle<=float(self.p['angle_gate']) and .9<=ratio<=1.1
                accept=identity and center<=float(self.p['center_gate'])
                if stage>=3 and self.grasp_anchor is not None:
                    expected=self.grasp_world+(measured[arm*8:arm*8+2]-self.grasp_anchor[:2])
                    observed=self.world(g)
                    if np.linalg.norm(expected-self.grasp_world)>.1:
                        accept=accept and np.linalg.norm(observed-expected)<float(self.p['moving_gate_m'])
                        if identity and np.linalg.norm(observed-self.grasp_world)<.015:
                            self.stationary_contradictions+=1
                            if self.stationary_contradictions>=2:self.motion_evidence='visible_object_remains_at_origin'
                        elif identity and np.linalg.norm(observed-expected)<float(self.p['moving_gate_m']):
                            self.stationary_contradictions=0
                            self.motion_evidence='visual_displacement_consistent_with_gripper'
                        else:
                            self.stationary_contradictions=0
                # After interaction a distant full proposal needs repeated agreement AND
                # measured displacement consistent with its mapped location.
                if not accept and stage>=3 and identity:
                    w=self.world(g)
                    expected=self.world()
                    if self.grasp_anchor is not None:
                        expected=self.grasp_world+(measured[arm*8:arm*8+2]-self.grasp_anchor[:2])
                    consistent=np.linalg.norm(w-expected)<float(self.p['moving_gate_m'])
                    repeat=self.pending is not None and np.linalg.norm(g[:2]-self.pending[:2])<float(self.p['center_gate'])
                    accept=bool(consistent and repeat)
                    self.pending=g.copy() if consistent else None
                elif not identity:
                    self.pending=None
                    self.stationary_contradictions=0
            if accept:
                self.geometry=g.copy();self.valid=True;self.confidence=float(g[5]);self.age=0
                self.source='current_rgb';self.accepted+=1;self.pending=None
                if self.initial is None:self.initial=g.copy()
            else:self.rejected+=1
        else:
            self.rejected+=1;self.pending=None;self.stationary_contradictions=0
        if not accept and self.geometry is not None:
            self.source='historical_rgb';self.confidence=float(self.geometry[5])/(1+self.age/64)
        # Geometry is retained, but interaction makes current object pose uncertain.
        # Robot motion is a hypothesis and never overwritten into detected geometry.
        if stage>=2 and self.grasp_anchor is None and self.geometry is not None:
            self.grasp_anchor=measured[arm*8:arm*8+3].copy();self.grasp_world=self.world().copy()
        return accept
    def descriptor(self,arm,measured):
        w=self.world()
        if w is None:w=self.p['fallback_xy'][arm]
        current=w.copy()
        if self.grasp_anchor is not None:
            current=self.grasp_world+(measured[arm*8:arm*8+2]-self.grasp_anchor[:2])
        q=unit(measured[arm*8+3:arm*8+7]);q=q if q[0]>=0 else -q
        return np.r_[current,np.cos(self.heading(arm)),np.sin(self.heading(arm)),measured[arm*8:arm*8+3],q]
    def debug(self):
        return {'valid':bool(self.valid),'source':self.source,'age_issued_actions':int(self.age),
                'confidence':float(self.confidence),'accepted_updates':self.accepted,'rejected_updates':self.rejected,
                'geometry':None if self.geometry is None else self.geometry.tolist(),
                'current_geometry_valid':bool(self.source=='current_rgb' and self.age==0),
                'motion_evidence':self.motion_evidence,
                'object_motion': 'measured_gripper_assumption' if self.grasp_anchor is not None else 'static_until_interaction'}

def begin_skill(features,stage,measured,arm):
    """Shared transition bookkeeping, after the old skill's boundary observation."""
    if stage==2 and features.grasp_anchor is None and features.geometry is not None:
        features.grasp_anchor=measured[arm*8:arm*8+3].copy()
        features.grasp_world=features.world().copy()

def replay_entry_states(states,rgb,boundaries,arm,parameters,horizon=16):
    """Causal teacher forcing with deployment's padded chunk/boundary schedule.

    Native measured segments supply labels. Each accepted chunk consumes horizon
    callbacks, even when it ends by holding the segment endpoint. The observation
    at the endpoint is processed under the outgoing skill before entering the
    next skill, exactly as Policy.predict does. No later RGB enters a snapshot.
    """
    fs=FeatureState(parameters);issued=0;result=[]
    fs.observe(rgb[0],states[0],0,arm,issued)
    for stage,(lo,hi) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        begin_skill(fs,stage,states[lo],arm)
        snapshot=FeatureState(parameters)
        for key,value in fs.__dict__.items():
            setattr(snapshot,key,value.copy() if isinstance(value,np.ndarray) else value)
        result.append(snapshot)
        native=lo
        while native<hi:
            native=min(native+horizon,hi);issued+=horizon
            fs.observe(rgb[min(native,len(rgb)-1)],states[native],stage,arm,issued)
    return result

def interpolate(values,n):
    xp=np.linspace(0,1,len(values));x=np.linspace(0,1,n)
    return np.column_stack([np.interp(x,xp,values[:,j]) for j in range(values.shape[1])])

def plan_skill(p,stage,arm,measured,feature,neighbors=None):
    if neighbors is None:neighbors=int(p.get('neighbors',3))
    key=feature.descriptor(arm,measured)
    rows=np.flatnonzero((p['bank_stage']==stage)&(p['bank_arm']==arm))
    delta=(p['bank_entry'][rows]-key)/p['entry_scale'][stage]
    # Orientation uses a sign-invariant angular component and branch-aware endpoint.
    distance=np.mean(delta[:,:7]**2,axis=1)
    if stage==0:
        heading=feature.heading(arm)
        dh=np.abs(wrap(p['bank_heading'][rows]-heading))
        distance=((p['bank_entry'][rows,0]-key[0])/.067)**2+((p['bank_entry'][rows,1]-key[1])/.1)**2+(.3*dh)**2
        supported=dh<np.pi/2
        if supported.any():rows=rows[supported];distance=distance[supported]
    ix=np.argsort(distance)[:min(neighbors,len(rows))];rows=rows[ix];distance=distance[ix]
    weights=1/np.maximum(distance,.01);weights/=weights.sum()
    duration=max(1,int(round(weights@p['bank_duration'][rows])))
    off=arm*8;start=np.asarray(measured[off:off+8],float);q0=unit(start[3:7])
    paths=[]
    for r in rows:
        v=p['bank_path'][r].copy(); xyz=v[:,:3]+start[:3]
        qs=qm(q0,v[:,3:7])
        if stage==0 and feature.geometry is not None:
            target=feature.world()+p['above_offset'][arm]
            endpoint=np.r_[target,p['above_z'][arm]]
            for axis in range(3):
                span=v[-1,axis]
                blend=v[:,axis]/span if abs(span)>.01 else np.linspace(0,1,len(v))
                xyz[:,axis]+=(endpoint[axis]-xyz[-1,axis])*blend
            correction=wrap(feature.heading(arm)-p['bank_heading'][r])
            target_q=qm(qz(correction),qs[-1])
            rotations=Rotation.from_quat(qs[:,[1,2,3,0]])
            initial=Rotation.from_quat(q0[[1,2,3,0]])
            old=(initial.inv()*rotations[-1]).as_rotvec()
            steps=(initial.inv()*rotations).as_rotvec()
            fraction=steps@old/max(float(old@old),1e-8)
            target_rot=Rotation.from_quat(target_q[[1,2,3,0]])
            new=(initial.inv()*target_rot).as_rotvec()
            qs=(initial*Rotation.from_rotvec(steps-fraction[:,None]*old+fraction[:,None]*new)).as_quat()[:,[3,0,1,2]]
        elif stage==1 and feature.geometry is not None:
            target=np.r_[feature.world(),p['contact_z'][arm]]
            u=np.linspace(0,1,len(v));xyz+=(target-xyz[-1])*(u*u*(3-2*u))[:,None]
        paths.append(np.c_[xyz,unit(qs),v[:,7]])
    stack=np.stack(paths);ref=stack[0,:,3:7]
    for j in range(1,len(stack)):
        signs=np.where(np.sum(stack[j,:,3:7]*ref,axis=1)<0,-1,1)
        stack[j,:,3:7]*=signs[:,None]
    path=np.tensordot(weights,stack,axes=(0,0));path[:,3:7]=unit(path[:,3:7])
    # The first knot is the actual measured skill-entry state, not an issued target.
    path[0]=start
    sampled=interpolate(path,duration+1)[1:];sampled[:,3:7]=unit(sampled[:,3:7]);sampled[:,7]=np.clip(sampled[:,7],0,1)
    raw=np.tile(measured,(duration,1)).astype(float);raw[:,off:off+8]=sampled
    for k in (3,11):raw[:,k:k+4]=unit(raw[:,k:k+4])
    return raw,{'neighbor_rows':rows.tolist(),'weights':weights.tolist(),'distance':distance.tolist(),
                'duration':duration,'entry':key.tolist(),'support_distance':float(distance[0])}

class Policy:
    def __init__(self,p):self.p=p;self.reset()
    def reset(self):
        self.features=FeatureState(self.p);self.arm=None;self.stage=0;self.plan=None;self.progress=0
        self.issued_count=0;self.last_issued=None;self.measured=None;self.plan_info={};self.transitions=[]
        self.status='uninitialized';self.evidence={};self.entry_measured=None;self.boundary_attempts=0
        self.stage_issued_start=0;self.best_boundary_error=float('inf');self.last_progress_issued=0
    def verify(self):
        off=self.arm*8;s=self.measured[off:off+8];target=self.plan[-1,off:off+8]
        pos=float(np.linalg.norm(s[:3]-target[:3]));angle=float(qangle(s[3:7],target[3:7]))
        attained=pos<float(self.p['attainment_pos'][self.stage]) and angle<float(self.p['attainment_angle'][self.stage])
        grip=bool(s[7]<.15) if self.stage==2 else bool(s[7]>.85) if self.stage==4 else True
        effect='unknown'
        if self.stage==0 and self.features.world() is not None:
            effect='aligned_geometry' if np.linalg.norm(s[:2]-self.features.world())<.025 else 'uncertain_geometry'
        elif self.stage==1:effect='contact_height' if abs(s[2]-self.p['contact_z'][self.arm])<.012 else 'uncertain_height'
        elif self.stage==2:effect='closed_gripper_contact_unknown' if grip else 'gripper_not_closed'
        elif self.stage>=3:
            dx=(s[0]-self.features.grasp_anchor[0]) if self.features.grasp_anchor is not None else 0.
            sign=-1 if self.arm==0 else 1
            moved=sign*dx>float(self.p['effect_displacement'][self.arm])
            effect='measured_outward_motion_visual_unknown' if moved else 'insufficient_measured_displacement'
            if self.features.age==0 and self.features.grasp_world is not None:
                visual=float(np.linalg.norm(self.features.world()-self.features.grasp_world))
                if visual>.15:effect='visually_displaced'
            if self.stage==4 and grip:effect+=';gripper_open'
            if self.features.motion_evidence=='visible_object_remains_at_origin':
                effect='visible_object_remains_at_origin';attained=False
            attained=attained and moved
        self.evidence={'trajectory_issued':True,'measured_position_error_m':pos,'measured_orientation_error_rad':angle,
                       'measured_attainment':bool(attained),'task_effect':effect,'gripper_attainment':grip}
        if pos<self.best_boundary_error-.001:
            self.best_boundary_error=pos;self.last_progress_issued=self.issued_count
        return bool(attained and grip)
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('current measured RAW16 state required')
        state=np.array(state,float,copy=True)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('invalid measured state')
        for k in (3,11):state[k:k+4]=unit(state[k:k+4])
        state[[7,15]]=np.clip(state[[7,15]],0,1);self.measured=state
        self.features.observe(observation.rgb,state,self.stage,self.arm or 0,self.issued_count)
        if self.arm is None:
            if self.features.geometry is None:
                self.status='awaiting_reliable_object';return np.tile(state,(horizon,1)).astype(np.float32)
            self.arm=int(self.features.world()[0]>=float(self.p['arm_threshold']))
        if self.plan is not None and self.progress>=len(self.plan) and self.status!='complete':
            if self.verify():
                self.transitions.append({'skill':SKILLS[self.stage],'issued':self.issued_count,'evidence':dict(self.evidence)})
                if self.stage==4:self.status='complete'
                else:
                    self.stage+=1;self.plan=None;self.progress=0;self.boundary_attempts=0
                    self.best_boundary_error=float('inf');self.last_progress_issued=self.issued_count
                    begin_skill(self.features,self.stage,state,self.arm)
            else:
                self.boundary_attempts+=1;self.status='awaiting_measured_attainment'
                budget=2*int(np.max(self.p['bank_duration'][self.p['bank_stage']==self.stage]))+16
                if self.issued_count-self.last_progress_issued>budget:
                    self.status='stalled_outside_demonstrated_tracking'
                self.evidence['no_progress_budget_issued_actions']=budget
        if self.plan is None:
            self.entry_measured=state.copy()
            self.stage_issued_start=self.issued_count
            self.plan,self.plan_info=plan_skill(self.p,self.stage,self.arm,state,self.features)
            self.progress=0;self.status='executing'
        indices=np.minimum(self.progress+np.arange(horizon),len(self.plan)-1)
        return self.plan[indices].astype(np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('invalid issued action')
        self.last_issued=a.copy();self.issued_count+=1
        if self.plan is not None:self.progress=min(self.progress+1,len(self.plan))
    def get_debug_state(self):
        return {'skill':SKILLS[self.stage],'arm':self.arm,'status':self.status,'progress':self.progress,
                'plan_length':0 if self.plan is None else len(self.plan),'issued_actions':self.issued_count,
                'feature_state':self.features.debug(),'planning':self.plan_info,'verification':self.evidence,
                'transitions':self.transitions,'boundary_observations':self.boundary_attempts,
                'task_outcome':'unknown_unless_visually_verified',
                'physical_recovery_claim':False}

def load_policy(bundle_dir):
    path=Path(bundle_dir)
    with np.load(path/'parameters.npz',allow_pickle=False) as f:p={k:f[k].copy() for k in f.files}
    return Policy(p)
