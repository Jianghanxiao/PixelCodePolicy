"""Interpretable geometric feature memory and measured-entry skill templates.

No data paths, image templates, networks, task implementation or robot imports.
Only on_action_issued advances execution; predict is a side-effect-free plan read
apart from observing, measuring and verified skill-boundary decisions.
"""
from pathlib import Path
import json
import cv2
import numpy as np

SKILLS = ('approach', 'descend', 'close_and_settle', 'lift')
XYZ = np.array([0,1,2,8,9,10])

def unit(q):
    q=np.asarray(q,dtype=float)
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)

def qmul(a,b):
    a,b=np.broadcast_arrays(np.asarray(a),np.asarray(b))
    w=a[...,0]*b[...,0]-np.sum(a[...,1:]*b[...,1:],axis=-1)
    v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:])
    return np.concatenate([w[...,None],v],axis=-1)

def qinv(q):
    q=np.array(q,copy=True);q[...,1:]*=-1;return q

def qblend(a,b,t):
    a=unit(a);b=unit(b)
    b=np.where((np.sum(a*b,axis=-1)<0)[...,None],-b,b)
    t=np.asarray(t)
    if t.ndim: t=t[...,None]
    return unit((1-t)*a+t*b)

def normalize(a):
    a=np.asarray(a,dtype=float).copy()
    for j in (3,11):a[...,j:j+4]=unit(a[...,j:j+4])
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    if not np.isfinite(a).all():raise ValueError('Nonfinite RAW16')
    return a.astype(np.float32)

def sample(path,n):
    """Interpolate complete trajectories, including their measured entry row."""
    path=normalize(path); x=np.linspace(0,len(path)-1,n)
    lo=np.floor(x).astype(int);hi=np.minimum(lo+1,len(path)-1);w=x-lo
    out=path[lo]*(1-w[:,None])+path[hi]*w[:,None]
    for j in (3,11):out[:,j:j+4]=qblend(path[lo,j:j+4],path[hi,j:j+4],w)
    return normalize(out)

def extract(rgb,variant='lab'):
    """Orange/pale wood connected component, robust line and visible endpoints.

    Thresholds compare RGB-derived HSV, Lab and channel ratios. Components must
    be elongated; red robot lettering fails hue and elongation. Return None for
    missing/ambiguous observations, never a zero-valued fabricated detection.
    """
    if rgb is None:return None
    rgb=np.asarray(rgb)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('Expected uint8 HWC RGB')
    rect=variant.endswith('_rect');variant=variant.replace('_rect','')
    h,w=rgb.shape[:2]; hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    if variant=='hsv':mask=(hsv[:,:,0]>3)&(hsv[:,:,0]<30)&(hsv[:,:,1]>32)&(hsv[:,:,2]>65)
    elif variant=='ratio':
        f=rgb.astype(float);mask=(f[:,:,0]>1.1*f[:,:,1])&(f[:,:,1]>1.1*f[:,:,2])&(f[:,:,0]>80)
    elif variant=='narrow_hsv':mask=(hsv[:,:,0]>3)&(hsv[:,:,0]<30)&(hsv[:,:,1]>90)&(hsv[:,:,2]>65)
    else:mask=(lab[:,:,1]>130)&(lab[:,:,2]>136)&(hsv[:,:,1]>25)
    mask[:int(h*.2)]=False
    # Closing joins JPEG/color gaps along the same surface without filling robot occlusion.
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for k in range(1,n):
        if stats[k,4]<45:continue
        yy,xx=np.where(labels==k);pts=np.column_stack([xx,yy]).astype(float)
        center=pts.mean(0);val,vec=np.linalg.eigh(np.cov(pts.T));u=vec[:,-1]
        if u[0]<0:u=-u
        z=(pts-center)@u; low,high=np.percentile(z,[1,99]);length=high-low
        width=3.46*np.sqrt(max(val[0],0));ratio=length/max(width,1)
        if ratio<2.5 or length<15:continue
        p=center+low*u;r=center+high*u
        center=.5*(p+r)
        if rect:
            box=cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(float)
            edges=np.roll(box,-1,axis=0)-box;lens=np.linalg.norm(edges,axis=1);u=edges[int(np.argmax(lens))]/max(lens.max(),1e-9)
            if u[0]<0:u=-u
            center=box.mean(0);length=float(lens.max());width=float(lens.min());ratio=length/max(width,1)
            z=(pts-center)@u
        # Actual component bounds detect clipping even when PCA endpoints are inset.
        border_low=bool(np.any(pts[z<np.percentile(z,8)]<1.5) or np.any(pts[z<np.percentile(z,8)]>np.array([w-2.5,h-2.5])))
        border_high=bool(np.any(pts[z>np.percentile(z,92)]<1.5) or np.any(pts[z>np.percentile(z,92)]>np.array([w-2.5,h-2.5])))
        f=np.r_[center,u,length,width,len(pts),float(border_low),float(border_high)]
        candidates.append((len(pts)*min(ratio,12),f))
    if not candidates:return None
    candidates.sort(key=lambda item:item[0],reverse=True)
    if len(candidates)>1 and candidates[1][0]>.7*candidates[0][0]:return None
    return candidates[0][1]

def length_basis(f):
    f=np.asarray(f);y=(f[...,1]-180)/60;v=f[...,3]
    return np.stack([np.ones_like(y),y,v*v,y*v*v],axis=-1)

def correct_feature(f,coef):
    """Recover a border-cropped center from the visible end and fitted extent."""
    f=np.array(f,copy=True,dtype=float)
    expected=float(length_basis(f)@coef)
    if f[7]+f[8]==1 and expected>f[4]:
        sign=1 if f[8] else -1
        f[:2]+=sign*.5*(expected-f[4])*f[2:4]
        f[4]=expected
    return f

def geometry(f):
    return np.array([(f[0]-190)/80,(f[1]-180)/60,f[2],f[3]],dtype=float)

def basis(g,degree=2):
    g=np.asarray(g);x,y,u,v=np.moveaxis(g,-1,0)
    parts=[np.ones_like(x),x,y,u,v]
    if degree==2:parts.extend([x*y,x*v,y*v,v*v,x*x,y*y,u*v])
    return np.stack(parts,axis=-1)

def endpoint(params,f):
    g=geometry(f);value=basis(g,int(params['degree']))@params['endpoint_coef']
    if 'endpoint_residuals' in params:
        distance=np.sum(((params['endpoint_geometry']-g)/params['geometry_scale'])**2,axis=1)
        idx=np.argsort(distance)[:int(params['endpoint_neighbors'])];weights=1/(distance[idx]+1e-9);weights/=weights.sum()
        value+=float(params['endpoint_residual_weight'])*(weights@params['endpoint_residuals'][idx])
    return normalize(value)

def state_distance(a,b):
    a=np.asarray(a);b=np.asarray(b)
    d=np.mean(((a[...,XYZ]-b[...,XYZ])/.04)**2,axis=-1)
    for j in (3,11):d+=3*(1-np.abs(np.sum(unit(a[...,j:j+4])*unit(b[...,j:j+4]),axis=-1)))
    d+=np.sum((a[...,[7,15]]-b[...,[7,15]])**2,axis=-1)
    return d

class FeatureMemory:
    def __init__(self,params):self.p=params;self.clear()
    def clear(self):
        self.anchor=None;self.fresh=None;self.component=None;self.reference_visible_extent=None;self.reference_border=None;self.last_seen=None;self.age=0;self.source='unobserved';self.pending=None;self.pending_issued=None;self.reason='unobserved';self.changed=False
    def update(self,rgb,issued,allow_change=True):
        raw=extract(rgb,str(self.p['feature_variant'].item()));self.component=raw;self.fresh=None;self.changed=False
        self.age=issued-(self.last_seen or 0)
        if raw is None:self.reason='missing_or_ambiguous';return
        f=correct_feature(raw,self.p['length_coef']);ratio=raw[4]/max(f[4],1)
        valid=(self.p['feature_length_range'][0]<=f[4]<=self.p['feature_length_range'][1] and raw[5]>=self.p['feature_width_min'] and ratio>=self.p['visible_ratio_min'])
        if not valid:self.reason='insufficient_extent';return
        if self.anchor is None:
            self.anchor=f;self.reference_visible_extent=raw[4];self.reference_border=raw[7:9].copy();self.fresh=f;self.last_seen=issued;self.age=0;self.source='current_rgb';self.reason='accepted_bootstrap';return
        angular=float(abs(np.dot(f[2:4],self.anchor[2:4])))
        full=(raw[4]>=self.anchor[4]*self.p['full_extent_ratio']) or bool(raw[7]+raw[8]==1 and np.array_equal(raw[7:9],self.reference_border) and raw[4]>=self.reference_visible_extent*self.p['full_extent_ratio'])
        if not full:
            self.reason='occluded_or_geometrically_inconsistent';return
        displacement=np.linalg.norm(f[:2]-self.anchor[:2])
        if not allow_change:
            self.fresh=f;self.last_seen=issued;self.age=0;self.reason='interaction_geometry_observed';return
        if displacement>self.p['update_pixel_tolerance'] or angular<self.p['axis_consistency']:
            # A second causal observation is required before replacing contradictory geometry.
            if self.pending is None or np.linalg.norm(self.pending[:2]-f[:2])>self.p['update_pixel_tolerance'] or abs(np.dot(self.pending[2:4],f[2:4]))<self.p['axis_consistency']:
                self.pending=f;self.pending_issued=issued;self.reason='contradiction_pending';return
            if issued<=self.pending_issued:
                self.reason='contradiction_awaiting_distinct_issuance';return
            if allow_change:
                self.changed=True;self.anchor=f;self.reference_visible_extent=raw[4];self.reference_border=raw[7:9].copy();self.source='confirmed_current_rgb';self.reason='confirmed_geometry_change'
            else:self.reason='interaction_geometry_observed';self.fresh=f
        else:
            # Replace using current pixels; do not permanently freeze the initial observation.
            if allow_change:self.anchor=.7*self.anchor+.3*f;self.anchor[2:4]/=np.linalg.norm(self.anchor[2:4])
            self.fresh=f;self.reason='consistent_current_rgb';self.source='current_rgb'
        self.fresh=f;self.last_seen=issued;self.age=0;self.pending=None;self.pending_issued=None
    def debug(self):
        return {'valid':self.anchor is not None,'fresh_detection':self.fresh is not None,'age_issued_actions':int(self.age),'source':self.source,'reason':self.reason,'center':None if self.anchor is None else self.anchor[:2].tolist()}

class Policy:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir)
        with np.load(self.bundle_dir/'parameters.npz',allow_pickle=False) as p:self.p={k:p[k] for k in p.files}
        self.feature=FeatureMemory(self.p);self.reset()
    def reset(self):
        self.feature.clear();self.skill=None;self.plan=None;self.cursor=0;self.total_issued=0;self.history=[];self.pending=[];self.transitions=[];self.measured=None;self.measured_progress=0;self.verification={};self.stalled=0;self.last_error=None;self.closed_entry=None;self.closed_visual_reference=None;self.done=False;self.last_selected=None
    def _nearest(self,skill,state,f):
        g=geometry(f); dg=np.sum(((self.p['entry_geometry'][:,skill]-g)/self.p['geometry_scale'])**2,axis=1)
        ds=state_distance(self.p['entries'][:,skill],state)
        score=dg+(0 if skill==0 else .25)*ds
        return int(np.argmin(score)),float(np.min(score))
    def make_plan(self,skill,state,f):
        """Each call is conditioned on this invocation's measured entry state."""
        state=normalize(state);idx,support=self._nearest(skill,state,f);self.last_selected={'episode_id':int(self.p['episode_ids'][idx]),'support_distance':support}
        template=self.p['paths'][idx,skill].copy();duration=int(self.p['durations'][idx,skill])
        if skill==2 and np.max(state[[7,15]])<.95:
            profile=np.mean(template[:,[7,15]],axis=1);start=int(np.argmin(np.abs(profile-np.mean(state[[7,15]]))))
            duration=max(1,int(np.ceil(duration*(len(template)-1-start)/(len(template)-1))));template=template[start:].copy();template[0,[7,15]]=state[[7,15]]
        out=sample(template,duration+1)
        phase=np.linspace(0,1,len(out));smooth=phase*phase*(3-2*phase)
        if skill==0:
            target=endpoint(self.p,f)
            # First adapt the full demonstrated path to current object geometry.
            # Then retrieve a causal measured suffix, before correcting its entry.
            for xyz,q in ((0,3),(8,11)):
                end_delta=target[xyz:xyz+3]-out[-1,xyz:xyz+3]
                out[:,xyz:xyz+3]+=smooth[:,None]*end_delta
                end_q=qmul(target[q:q+4],qinv(template[-1,q:q+4]))
                for t in range(len(out)):
                    out[t,q:q+4]=qmul(qblend(np.array([1.,0,0,0]),end_q,smooth[t]),out[t,q:q+4])
            distances=state_distance(out,state)
            begin=min(int(np.argmin(distances)),len(out)-2)
            if distances[begin]>=distances[0]:begin=0
            out=out[begin:].copy()
            phase=np.linspace(0,1,len(out));smooth=phase*phase*(3-2*phase)
            for xyz,q in ((0,3),(8,11)):
                out[:,xyz:xyz+3]+=(1-smooth[:,None])*(state[xyz:xyz+3]-out[0,xyz:xyz+3])
                delta=qmul(state[q:q+4],qinv(out[0,q:q+4]))
                for t in range(len(out)):
                    out[t,q:q+4]=qmul(qblend(delta,np.array([1.,0,0,0]),smooth[t]),out[t,q:q+4])
            out[:,[7,15]]=1
        else:
            for xyz,q in ((0,3),(8,11)):
                out[:,xyz:xyz+3]+=state[xyz:xyz+3]-out[0,xyz:xyz+3]
                relative=qmul(qinv(template[0,q:q+4]),out[:,q:q+4]);out[:,q:q+4]=qmul(state[q:q+4],relative)
            if skill==1:
                for zcol in (2,10):
                    denom=float(out[-1,zcol]-out[0,zcol]);fraction=(out[:,zcol]-out[0,zcol])/(denom if abs(denom)>1e-9 else -1e-9)
                    target_z=float(self.p['contact_height'])
                    out[:,zcol]=state[zcol]+fraction*(target_z-state[zcol])
            if skill==3:
                # The grasped object remains rigid between wrists: use a common translation.
                delta=.5*((out[:,0:3]-state[0:3])+(out[:,8:11]-state[8:11]))
                if delta[-1,2]>1e-6:delta[:,2]*=max(0.,float(self.p['terminal_height'])-float(np.mean(state[[2,10]])))/delta[-1,2]
                out[:,0:3]=state[0:3]+delta;out[:,8:11]=state[8:11]+delta
                out[:,3:7]=state[3:7];out[:,11:15]=state[11:15];out[:,[7,15]]=0
            if skill==1:out[:,[7,15]]=1
        return normalize(out[1:])
    def _begin(self,skill,state,reason):
        _,support=self._nearest(0,state,self.feature.anchor)
        if support>float(self.p['geometry_support_max']):
            self.skill=None;self.plan=None;self.cursor=0
            self.verification={'effect':'unknown','reason':'visual_configuration_outside_demonstrated_support','support_distance':support,'requested_invocation':reason}
            return False
        self.skill=skill;self.plan=self.make_plan(skill,state,self.feature.anchor);self.cursor=0;self.measured_progress=0;self.stalled=0;self.last_error=None
        if skill==3:
            self.closed_entry=state.copy();self.closed_visual_reference=None if self.feature.component is None else self.feature.component.copy()
        self.transitions.append({'skill':SKILLS[skill],'reason':reason,'issued':self.total_issued,'entry_measured':state.tolist()})
        return True
    def _hold(self,state,horizon):
        self.pending=[state.copy() for _ in range(horizon)]
        return np.tile(state,(horizon,1))
    def _attainment(self,state):
        end=self.plan[-1];pos=np.linalg.norm((state[XYZ]-end[XYZ]).reshape(2,3),axis=1).max();angles=[]
        for q in (3,11):angles.append(float(2*np.arccos(np.clip(abs(np.dot(state[q:q+4],end[q:q+4])),0,1))))
        grip=float(np.max(np.abs(state[[7,15]]-end[[7,15]])))
        return bool(pos<float(self.p['attainment_position']) and max(angles)<float(self.p['attainment_angle']) and grip<float(self.p['attainment_gripper'])),float(pos)
    def _verify(self,state):
        attained,error=self._attainment(state);effect='unknown';evidence={}
        if self.skill in (0,1):
            if self.feature.fresh is not None:
                center_error=float(np.linalg.norm(self.feature.fresh[:2]-self.feature.anchor[:2]));axis_dot=float(abs(np.dot(self.feature.fresh[2:4],self.feature.anchor[2:4])))
                center_ok=center_error<=float(self.p['update_pixel_tolerance']);axis_ok=axis_dot>=float(self.p['axis_consistency'])
                effect='supported' if center_ok and axis_ok else 'contradictory_precontact_object_relocation'
                evidence.update(object_center_error_pixels=center_error,object_axis_abs_dot=axis_dot,object_axis_consistent=bool(axis_ok))
        elif self.skill==2:
            evidence['measured_closed']=bool(np.max(state[[7,15]])<.15)
            evidence['object_contact_not_certified']=True
        elif self.skill==3:
            rigid=np.linalg.norm((state[8:11]-state[:3])-(self.closed_entry[8:11]-self.closed_entry[:3]));rise=float(np.mean(state[[2,10]]-self.closed_entry[[2,10]]));evidence.update({'measured_rise_m':rise,'inter_wrist_vector_change_m':float(rigid),'grasp_contact':'unknown'})
            # Task-effect evidence combines visible object motion with measured coordinated lift.
            component=self.feature.component;reference=self.closed_visual_reference
            fragment_supported=component is not None and reference is not None and .85<component[4]/reference[4]<1.18 and abs(np.dot(component[2:4],reference[2:4]))>float(self.p['axis_consistency'])
            if fragment_supported or self.feature.fresh is not None:
                dy=float(reference[1]-component[1]) if fragment_supported else float(self.feature.anchor[1]-self.feature.fresh[1]);evidence['object_image_rise_pixels']=dy;evidence['visual_source']='causal_postclosure_fragment' if fragment_supported else 'full_geometry'
                if dy>float(self.p['effect_rise_pixels']) and rise>float(self.p['effect_rise_m']) and rigid<float(self.p['rigid_tolerance']):effect='supported_visual_lift'
                elif rise>float(self.p['effect_rise_m']) and abs(dy)<=float(self.p['update_pixel_tolerance']):effect='contradictory_object_not_lifted'
                elif dy< -float(self.p['update_pixel_tolerance']):effect='contradictory_visible_motion'
        self.verification={'skill':SKILLS[self.skill],'issued_trajectory_complete':self.cursor>=len(self.plan),'measured_attained':attained,'position_error_m':error,'effect':effect,'evidence':evidence}
        return attained
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be a positive integer')
        state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        if state is None:raise ValueError('Current measured RAW16 state is required')
        state=normalize(state)
        if state.shape!=(16,):raise ValueError('Expected measured RAW16[16]')
        self.measured=state.copy()
        self.feature.update(getattr(observation,'rgb',None),self.total_issued,self.skill in (None,0))
        if self.feature.anchor is None:
            self.verification={'effect':'unknown','reason':'awaiting_supported_visual_geometry'};self.pending=[state.copy() for _ in range(horizon)];return np.tile(state,(horizon,1))
        if self.skill is None:
            _,support=self._nearest(0,state,self.feature.anchor)
            if support>float(self.p['geometry_support_max']):
                self.verification={'effect':'unknown','reason':'visual_configuration_outside_demonstrated_support','support_distance':support};self.pending=[state.copy() for _ in range(horizon)];return np.tile(state,(horizon,1))
            # Reentry uses only current state and current causal geometry, never an episode clock.
            if np.max(state[[7,15]])<.15:
                skill=3
                if abs(np.mean(state[[2,10]])-float(self.p['terminal_height']))<float(self.p['attainment_position'])*.5:self.done=True
            elif np.max(state[[7,15]])<.95:skill=2
            else:
                target=endpoint(self.p,self.feature.anchor)
                xy=np.linalg.norm((state[XYZ]-target[XYZ]).reshape(2,3)[:,:2],axis=1).max()
                spans=np.linalg.norm(self.p['entries'][:,1,8:11]-self.p['entries'][:,1,:3],axis=1);span=float(np.linalg.norm(state[8:11]-state[:3]));spread=2*float(np.std(spans))
                home=self.p['entries'][0,0,3:7];dots=np.abs(self.p['entries'][:,1,3:7]@home);rotated=abs(float(np.dot(state[3:7],home)))<float(dots.max()+2*dots.std())
                measured_pregrasp=spans.min()-spread<=span<=spans.max()+spread and rotated
                skill=1 if measured_pregrasp and xy<float(self.p['reentry_xy_tolerance']) else 0
                if skill==1 and np.mean(state[[2,10]])<float(self.p['contact_height_max']):skill=2
            if not self._begin(skill,state,'causal_measured_reentry' if skill else 'initial_visual_plan'):return self._hold(state,horizon)
            if self.done:self.plan=state[None].copy();self.verification={'effect':'unknown','reason':'terminal_height_measured_on_reentry'}
        if self.feature.changed and self.skill==0 and np.min(state[[7,15]])>.95:
            if not self._begin(0,state,'confirmed_precontact_object_relocation'):return self._hold(state,horizon)
        if self.plan is not None:
            upper=min(self.cursor,len(self.plan)-1);lower=max(0,upper-32)
            distances=state_distance(self.plan[lower:upper+1],state);self.measured_progress=lower+int(np.argmin(distances))
            if self.cursor>=len(self.plan) and not self.done:
                attained=self._verify(state)
                if attained:
                    if self.skill<2 and self.verification['effect']=='contradictory_precontact_object_relocation':
                        self.feature.update(getattr(observation,'rgb',None),self.total_issued,True)
                        if self.feature.changed:
                            if not self._begin(0,state,'confirmed_boundary_object_relocation'):return self._hold(state,horizon)
                    elif self.skill<3:
                        if not self._begin(self.skill+1,state,'measured_boundary_with_task_evidence_'+self.verification['effect']):return self._hold(state,horizon)
                    else:self.done=True
                else:
                    error=self.verification['position_error_m'];self.stalled=self.stalled+1 if self.last_error is not None and error>=self.last_error-.001 else 0;self.last_error=error
                    self.verification['continuation']='remaining_terminal_target';self.verification['stall_observations']=self.stalled
        # A skill boundary is synchronized to the next normal observation. Padding is a
        # stationary endpoint, not a fictitious measured entry for an unobserved skill.
        indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
        out=self.plan[indices].copy()
        if self.done:out[:]=self.plan[-1]
        elif self.stalled>=int(self.p['no_progress_decision_budget']):
            out[:]=state;self.verification['continuation']='measured_hold_after_demonstrated_motion_budget_without_progress'
        self.pending=[row.copy() for row in out]
        return normalize(out)
    def on_action_issued(self,action):
        a=normalize(action)
        if a.shape!=(16,):raise ValueError('Issued action must be RAW16')
        # Only commands matching the returned sequence count toward this plan.
        if self.pending:
            expected=self.pending.pop(0)
            if not np.allclose(a,expected,atol=2e-5,rtol=0):raise ValueError('Issued action differs from predicted sequence')
            if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
        self.total_issued+=1;self.history.append(a.copy());self.history=self.history[-128:]
    def get_debug_state(self):
        return {'skill':None if self.skill is None else SKILLS[self.skill],'issued_in_skill':self.cursor,'measured_progress':self.measured_progress,'skill_length':None if self.plan is None else len(self.plan),'issued_total':self.total_issued,'feature_state':self.feature.debug(),'verification':self.verification,'selected_template':self.last_selected,'transition_count':len(self.transitions),'terminal_trajectory_attained':self.done,'task_success':('failure_evidence' if str(self.verification.get('effect','')).startswith('contradictory') else ('supported_not_certified' if self.verification.get('effect')=='supported_visual_lift' else 'unknown')),'stall_observations':self.stalled}

def load_policy(bundle_dir):return Policy(bundle_dir)
