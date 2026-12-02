"""Classical appearance correspondence and measured-progress skill execution."""
from pathlib import Path
import json
import numpy as np
import cv2

QBLOCKS=(3,11)
POS=np.array([0,1,2,8,9,10]); GRIP=np.array([7,15])
SKILLS=('right_pick','right_place','right_retreat','left_pick_direct','left_pick_middle','left_lift','left_tip','left_settle')

def normalize(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for q in QBLOCKS:
        v=a[...,q:q+4]; n=np.linalg.norm(v,axis=-1,keepdims=True)
        a[...,q:q+4]=v/np.maximum(n,1e-12)
    a[...,GRIP]=np.clip(a[...,GRIP],0,1)
    return a

def canonical_state(a):
    """Deterministic wxyz hemisphere; q and -q produce identical physical inputs."""
    a=normalize(a)
    for q in QBLOCKS:
        v=a[...,q:q+4]; pivot=np.argmax(np.abs(v)>1e-12,axis=-1)
        sign=np.take_along_axis(v,pivot[...,None],axis=-1)[...,0]
        a[...,q:q+4]*=np.where(sign<0,-1.,1.)[...,None]
    return a

def align_state(a,reference):
    a=normalize(a)
    for q in QBLOCKS:
        dot=np.sum(a[...,q:q+4]*reference[...,q:q+4],axis=-1)
        a[...,q:q+4]*=np.where(dot<0,-1.,1.)[...,None]
    return a

def continuous_curve(a):
    a=normalize(a);a[0]=canonical_state(a[0])
    for i in range(1,len(a)):a[i]=align_state(a[i],a[i-1])
    return a

def rotation_errors(a,b):
    return np.stack([2*np.arccos(np.clip(np.abs(np.sum(a[...,q:q+4]*b[...,q:q+4],axis=-1)),0,1)) for q in QBLOCKS],axis=-1)

def deform_curve(a,state,fade):
    a=continuous_curve(a);entry=align_state(state,a[0]);delta=entry-a[0]
    return normalize(a+fade[:,None]*delta)

def crop_rgb(im,xy,w=80,h=96):
    x,y=np.round(xy).astype(int)
    p=cv2.copyMakeBorder(im,h,h,w,w,cv2.BORDER_CONSTANT,value=(255,255,255))
    return p[y+h-h//2:y+h+h//2,x+w-w//2:x+w+w//2].copy()

def appearance(im,xy):
    patch=crop_rgb(im,xy)
    small=cv2.resize(patch,(12,14),interpolation=cv2.INTER_AREA).astype(float).reshape(-1)/255
    x,y=np.round(xy).astype(int);x=int(np.clip(x,7,im.shape[1]-8));y=int(np.clip(y,7,im.shape[0]-8))
    med=np.median(im[y-7:y+8,x-7:x+8].reshape(-1,3),axis=0)/255
    return small,med

class Vision:
    def __init__(self,p):
        self.templates=p['templates'];self.template_types=p['template_types'];self.template_ids=p['template_ids']
        self.gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('float32')/255 for x in self.templates]
        self.colors=p['class_colors'];self.color_scale=p['class_color_scale'];self.color_support=p['class_color_support']
        self.threshold=float(p['vision_threshold']);self.pca_mean=p['pca_mean'];self.pca_basis=p['pca_basis']
    def detect(self,rgb,known_type=None,region=None,exclude_id=None):
        if rgb is None:return None
        im=np.asarray(rgb)
        if im.dtype!=np.uint8 or im.ndim!=3 or im.shape[-1]!=3:raise ValueError('uint8 HWC RGB required')
        if im.shape[:2]!=(240,320):raise ValueError('Demonstrated head RGB resolution is 320x240')
        g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('float32')/255
        pad=cv2.copyMakeBorder(g,48,48,40,40,cv2.BORDER_CONSTANT,value=1)
        best=(-1,None,None);second=-1
        for j,t in enumerate(self.gray):
            if exclude_id is not None and int(self.template_ids[j])==exclude_id:continue
            if known_type is not None and int(self.template_types[j])!=known_type:continue
            m=cv2.matchTemplate(pad,t,cv2.TM_CCOEFF_NORMED)
            x0,y0,x1,y1=(30,78,316,201) if region is None else region
            m[:y0]=-1;m[y1:]=-1;m[:,:x0]=-1;m[:,x1:]=-1
            _,score,_,xy=cv2.minMaxLoc(m)
            if score>best[0]:best=(score,xy,j)
        score,xy,j=best
        if xy is None:return None
        # A remote peak estimates spatial ambiguity, separately from alternative shapes.
        m=cv2.matchTemplate(pad,self.gray[j],cv2.TM_CCOEFF_NORMED)
        x0,y0,x1,y1=(30,78,316,201) if region is None else region
        m[:y0]=-1;m[y1:]=-1;m[:,:x0]=-1;m[:,x1:]=-1
        x,y=xy;m[max(0,y-22):y+23,max(0,x-22):x+23]=-1
        second=float(m.max());small,med=appearance(im,xy)
        chroma=np.array([med[0]-med[1],med[0]-med[2],med.mean()]);dist=np.sum(((self.colors-chroma)/self.color_scale)**2,axis=1)
        typ=int(np.argmin(dist));order=np.sort(dist);color_margin=float(order[1]-order[0])
        pca=(small-self.pca_mean)@self.pca_basis.T
        feat=np.r_[np.array(xy)/[320,240],np.eye(4)[typ],med,pca]
        return {'xy':np.array(xy,dtype=float),'type':typ,'score':float(score),'margin':float(score-second),'color_margin':color_margin,'descriptor':feat,'template_id':int(self.template_ids[j]),'accepted':bool(score>=self.threshold and score-second>.035 and dist[typ]<=self.color_support[typ] and (known_type is None or typ==known_type))}

class FeatureState:
    """Current evidence plus aged geometry; no future image or issued-state substitution."""
    def __init__(self,vision,max_static_jump=10.):
        self.vision=vision;self.max_static_jump=float(max_static_jump);self.reset()
    def reset(self):
        self.value=None;self.age=0;self.valid=False;self.fresh=False;self.source='none';self.contradiction=None;self.last=None;self.pending=None;self.pending_count=0
    def update(self,rgb,free=True,relocated=False,exclude_id=None):
        self.age+=1;self.fresh=False;self.contradiction=None
        known=None if self.value is None else self.value['type']
        region=None
        if relocated:region=(135,88,226,177)
        d=self.vision.detect(rgb,known,region,exclude_id);self.last=d
        if not free:
            self.valid=False;self.source='historical_before_grasp';return self.value
        if d is not None and d['accepted']:
            jump=0 if self.value is None else np.linalg.norm(d['xy']-self.value['xy'])
            if self.value is not None and not relocated and jump>self.max_static_jump:
                self.contradiction='inconsistent_static_displacement'
                if self.pending is not None and np.linalg.norm(d['xy']-self.pending['xy'])<=self.max_static_jump:self.pending_count+=1
                else:self.pending_count=1
                self.pending=d;self.valid=False;self.source='historical_contested_geometry'
                if self.pending_count<2:return self.value
                self.contradiction='confirmed_new_geometry'
            self.pending=None;self.pending_count=0
            self.value=d;self.age=0;self.valid=True;self.fresh=True;self.source='head_template_and_color';return d
        self.source='historical_occlusion' if self.value is not None else 'missing'
        return self.value
    def debug(self):
        d=self.value
        return {'xy':None if d is None else d['xy'].tolist(),'type':None if d is None else int(d['type']),'valid_free_geometry':self.valid,'fresh':self.fresh,'age_decisions':self.age,'source':self.source,'score':None if d is None else float(d['score']),'last_score':None if self.last is None else float(self.last['score']),'contradiction':self.contradiction}

def model_input(feature,state):
    # Full current robot pose supplies each skill's own physical entry state.
    s=canonical_state(state);kin=[]
    for arm in (0,8):
        w,x,y,z=s[arm+3:arm+7]
        kin.extend([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)])
        px,py,pz=s[arm:arm+3];kin.extend([px*px,py*py,pz*pz,px*py])
    return np.r_[feature,np.array(kin),s]

def resample(a,n):
    a=continuous_curve(a);grid=np.linspace(0,len(a)-1,n);lo=np.floor(grid).astype(int);hi=np.minimum(lo+1,len(a)-1);u=grid-lo
    return normalize(a[lo]*(1-u[:,None])+a[hi]*u[:,None])

def model_plan(p,skill,x,method=None):
    mu=p[skill+'_mean'];sd=p[skill+'_scale'];z=(x-mu)/sd
    mode=str(p[skill+'_method']) if method is None else method
    if mode=='ridge':
        row=np.r_[1,z]@p[skill+'_coef'];a=row[:-1].reshape(65,16);duration=float(row[-1])
    else:
        zx=p[skill+'_x'];dist=np.mean((zx-z)**2,axis=1);j=int(np.argmin(dist));a=p[skill+'_curves'][j].copy();duration=float(p[skill+'_durations'][j])
        if mode=='deformed_retrieval':
            fade=1-np.linspace(0,1,len(a));a=deform_curve(a,x[-16:],fade)
    # Duration bounds are observed support, not motion clipping or a visit budget.
    duration=int(np.round(np.clip(duration,*p[skill+'_duration_support'])))
    return resample(a,max(2,duration+1)),float(np.min(np.mean((p[skill+'_x']-z)**2,axis=1)))

class Policy:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir)
        with np.load(self.bundle_dir/'parameters.npz',allow_pickle=False) as z:self.p={k:z[k] for k in z.files}
        self.vision=Vision(self.p);self.features=FeatureState(self.vision,float(self.p['max_static_jump']));self.reset()
    def reset(self):
        self.features.reset();self.skill=None;self.plan=None;self.issued=0;self.total_issued=0;self.attained=0;self.cursor=0;self.history=[];self.transitions=[];self.effects={};self.route=None;self.last_measured=None;self.support_distance=None;self.terminal=False;self.reentries=0;self.reentry_candidate=None;self.replan_anchor=None;self.replan_since_issued=0;self.replanning_status=None;self.rotation_tracking=None;self.rotation_endpoint=None
    def _begin(self,skill,state,feature):
        self.skill=skill;self.issued=0;self.attained=0;self.cursor=0
        if skill=='right_pick' and self.replan_anchor is None:self.replan_anchor=feature['xy'].copy();self.replan_since_issued=self.total_issued
        state=canonical_state(state);x=model_input(feature['descriptor'],state);plan,self.support_distance=model_plan(self.p,skill,x)
        # Anchor each new motion to the physical entry. Correction fades over the approach.
        delta=np.asarray(state)-plan[0];fade=np.maximum(0,1-np.arange(len(plan))/max(16,len(plan)*.25))
        for cols in ([0,1,2],[8,9,10]):plan[:,cols]+=fade[:,None]*delta[cols]
        plan[0]=state;self.plan=normalize(plan)
        self.transitions.append({'skill':skill,'at_issued':self.total_issued,'feature_source':self.features.source,'feature_age':self.features.age})
    def _effect(self,state):
        f=self.features;d=f.last;visible=d is not None and d['accepted'];closed_left=state[7]<.15;closed_right=state[15]<.15
        if self.skill=='right_pick':return 'unknown'
        if self.skill=='right_place':
            return 'supported' if state[15]>.85 and visible and 140<d['xy'][0]<225 else 'unknown'
        if self.skill=='right_retreat':return 'supported' if visible and 140<d['xy'][0]<225 and state[15]>.85 else 'unknown'
        if self.skill.startswith('left_pick'):return 'unknown'
        # The demonstrated final container and contents leave the head image. Missing pixels
        # cannot certify emptied contents; report unknown even after measured tipping motion.
        return 'unknown'
    def _next(self,state):
        if self.skill=='right_pick':return 'right_place'
        if self.skill=='right_place':return 'right_retreat'
        if self.skill=='right_retreat':
            # A fresh resting container at its original right-side position plus both open
            # grippers supports the demonstrated initial invocation, with a new plan.
            d=self.features.last
            if d is not None and d['accepted'] and d['xy'][0]>float(self.p['retry_pixel_threshold']) and state[7]>.85 and state[15]>.85:
                if not self._home_supported(state):
                    self.replanning_status='right_container_visible_but_new_invocation_entry_unsupported';return 'supported_evidence_wait'
                if self.replan_anchor is None or np.linalg.norm(d['xy']-self.replan_anchor)>self.features.max_static_jump:
                    self.replan_anchor=d['xy'].copy();self.replan_since_issued=self.total_issued
                if self.total_issued-self.replan_since_issued>int(self.p['stagnation_command_budget']):
                    self.replanning_status='no_object_progress_within_demonstrated_command_budget';return 'supported_evidence_wait'
                self.replanning_status='fresh_supported_right_pick_invocation';self.reentries+=1;return 'right_pick'
            return 'left_pick_middle'
        if self.skill.startswith('left_pick'):return 'left_lift'
        if self.skill=='left_lift':return 'left_tip'
        if self.skill=='left_tip':return 'left_settle'
        return None
    def _home_supported(self,state):
        home=self.p['home_state']
        return (np.linalg.norm(state[POS]-home[POS])<=float(self.p['reentry_home_tolerance'])
                and np.max(np.abs(state[GRIP]-home[GRIP]))<.2
                and np.all(rotation_errors(state,home)<=self.p['reentry_rotation_scale']))
    def _progress(self,state):
        end=len(self.plan)-1
        upper=min(end,max(self.issued,self.attained)+1)
        inds=np.arange(self.attained,upper+1)
        pos=((self.plan[inds][:,POS]-state[POS])/self.p['progress_xyz_scale'])**2
        grip=((self.plan[inds][:,GRIP]-state[GRIP])/.25)**2
        ori=[]
        for q in QBLOCKS:
            dot=np.abs(self.plan[inds,q:q+4]@state[q:q+4]);ori.append((1-np.clip(dot,0,1))/.04)
        err=pos.mean(1)+grip.mean(1)+np.mean(ori,axis=0)
        candidate=int(inds[int(np.argmin(err))]);self.attained=max(self.attained,candidate)
        tracking=float(np.linalg.norm(self.plan[min(self.issued,end),POS]-state[POS]))
        # With substantial lag, continue the remaining motion from measured attainment.
        # Issued history remains intact and is never rewritten as measured attainment.
        self.rotation_tracking=rotation_errors(self.plan[min(self.issued,end)],state)
        self.cursor=min(self.issued,end) if tracking<=float(self.p['tracking_tolerance']) and np.all(self.rotation_tracking<=self.p['boundary_rotation_tolerance']) else self.attained
        if np.any(self.rotation_tracking>self.p['boundary_rotation_tolerance']):
            # A composite xyz score can prefer the endpoint while its rotation is
            # still unmeasured. Continue from the latest orientation-compatible
            # issued prefix, preserving the original complete trajectory/history.
            oi=np.arange(upper+1);angles=rotation_errors(self.plan[oi],state)
            compatible=np.all(angles<=self.p['boundary_rotation_tolerance'],axis=1)
            rotation_index=int(oi[compatible][-1]) if np.any(compatible) else int(np.argmin(np.mean((angles/self.p['boundary_rotation_tolerance'])**2,axis=1)))
            self.cursor=min(self.cursor,rotation_index)
        endpoint=float(np.linalg.norm(self.plan[-1,POS]-state[POS]))
        griperr=float(np.max(np.abs(self.plan[-1,GRIP]-state[GRIP])))
        self.rotation_endpoint=rotation_errors(self.plan[-1],state)
        done=self.issued>=end and endpoint<=float(self.p['boundary_tolerance']) and griperr<.2 and np.all(self.rotation_endpoint<=self.p['boundary_rotation_tolerance'])
        return done,tracking,endpoint
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive integer')
        s=getattr(observation,'robot_state',None)
        if s is None:s=getattr(observation,'initial_state',None)
        if s is None:raise ValueError('current measured RAW16 is required')
        s=canonical_state(np.asarray(s,dtype=float))
        if s.shape!=(16,) or not np.isfinite(s).all():raise ValueError('finite measured RAW16 required')
        free=self.skill not in ('right_pick','right_place','left_pick_direct','left_pick_middle','left_lift','left_tip','left_settle')
        if self.skill=='right_pick' or (self.skill is not None and self.skill.startswith('left_pick')):free=s[15 if self.skill=='right_pick' else 7]>.85
        relocated=self.skill=='right_retreat'
        f=self.features.update(getattr(observation,'rgb',None),free=free,relocated=relocated)
        self.last_measured=s.copy()
        if self.skill is None:
            home=self.p['home_state'];homeerr=np.linalg.norm(s[POS]-home[POS])
            candidate=(float('inf'),None,None,None)
            if not self._home_supported(s):
                for name in SKILLS:
                    for jj,curve in enumerate(self.p[name+'_curves']):
                        raw=self.p[name+'_x'][jj]*self.p[name+'_scale']+self.p[name+'_mean']
                        if f is not None and self.features.fresh and int(np.argmax(raw[2:6]))!=f['type']:continue
                        e=np.mean(((curve[:,POS]-s[POS])/.03)**2,axis=1)+np.mean(((curve[:,GRIP]-s[GRIP])/.2)**2,axis=1)+np.mean((rotation_errors(curve,s)/self.p['reentry_rotation_scale'])**2,axis=1)
                        ii=int(np.argmin(e))
                        if e[ii]<candidate[0]:candidate=(float(e[ii]),name,jj,ii)
                self.reentry_candidate=candidate
                if f is None and candidate[0]<float(self.p['reentry_support_error']):
                    _,name,jj,ii=candidate
                    raw=self.p[name+'_x'][jj]*self.p[name+'_scale']+self.p[name+'_mean'];desc=raw[:9+len(self.p['pca_basis'])].copy()
                    f={'descriptor':desc,'xy':desc[:2]*[320,240],'type':int(np.argmax(desc[2:6])),'score':0.,'accepted':False}
                    self.features.value=f;self.features.valid=False;self.features.fresh=False;self.features.source='measured_reentry_library_prior'
            if f is None:
                # A missing first observation is an explicit unknown; request no new motion.
                self.effects['initial_perception']='unknown';return np.repeat(s[None],horizon,axis=0).astype('float32')
            self.route='right_then_left' if f['xy'][0]>float(self.p['route_pixel_threshold']) else 'left_direct'
            first='right_pick' if self.route=='right_then_left' else 'left_pick_direct'
            # Source-supported reentry chooses a recorded partial skill and continues its suffix.
            home=self.p['home_state'];homeerr=np.linalg.norm(s[POS]-home[POS])
            if not self._home_supported(s):
                best=candidate
                if best[0]<float(self.p['reentry_support_error']):
                    _,first,j,idx=best;curve=self.p[first+'_curves'][j];dur=int(self.p[first+'_durations'][j]);full=resample(curve,dur+1);cut=int(round(idx/64*dur));self.skill=first;self.issued=0;self.attained=0;self.cursor=0;self.support_distance=best[0];self.plan=deform_curve(full[cut:],s,1-np.linspace(0,1,len(full[cut:])));self.plan[0]=align_state(s,self.plan[0]);self.transitions.append({'skill':first,'at_issued':self.total_issued,'feature_source':self.features.source,'feature_age':self.features.age,'entry':'source_supported_partial_suffix'});self.reentries+=1;self.replanning_status='source_supported_partial_suffix_without_visual_deformation'
                else:
                    self.effects['initial_applicability']='unsupported';self.replanning_status='unsupported_entry_recheck_current_evidence';return np.repeat(s[None],horizon,axis=0).astype('float32')
            else:self._begin(first,s,f)
        else:
            done,tracking,endpoint=self._progress(s)
            self.effects[self.skill]={'task_effect':self._effect(s),'tracking_error_m':tracking,'endpoint_error_m':endpoint,'endpoint_rotation_error_deg':np.degrees(self.rotation_endpoint).tolist(),'tracking_rotation_error_deg':np.degrees(self.rotation_tracking).tolist(),'measured_attained_index':self.attained,'issued_count':self.issued}
            if done and not self.terminal:
                if self.skill=='right_retreat' and (self.features.last is None or not self.features.last['accepted']):
                    d=self.vision.detect(getattr(observation,'rgb',None),None if f is None else f['type'])
                    if d is not None and d['accepted']:
                        self.features.value=d;self.features.last=d;self.features.valid=True;self.features.fresh=True;self.features.age=0;self.features.source='boundary_global_reacquisition';f=d
                nxt=self._next(s)
                if nxt is None:self.terminal=True
                elif nxt=='supported_evidence_wait':pass
                elif f is not None:self._begin(nxt,s,f)
        idx=np.minimum(self.cursor+1+np.arange(horizon),len(self.plan)-1)
        return normalize(self.plan[idx]).astype('float32')
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued RAW16 required')
        self.history.append(a.copy());self.total_issued+=1
        if self.plan is not None:self.issued+=1
    def get_debug_state(self):
        return {'skill':self.skill,'route':self.route,'issued_in_skill':self.issued,'total_issued':self.total_issued,'attained_index':self.attained,'plan_cursor':self.cursor,'plan_length':None if self.plan is None else len(self.plan),'terminal_motion_complete':self.terminal,'task_success':'unknown','feature_state':self.features.debug(),'effects':self.effects,'transitions':self.transitions[-8:],'support_distance':self.support_distance,'reentries':self.reentries,'replanning_status':self.replanning_status,'stagnation_command_budget':int(self.p['stagnation_command_budget'])}

def load_policy(bundle_dir):return Policy(bundle_dir)
