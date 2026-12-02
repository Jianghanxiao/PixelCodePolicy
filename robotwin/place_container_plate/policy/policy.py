"""Non-neural causal feature memory and eight fitted, entry-conditioned skills."""
from pathlib import Path
import json
import cv2
import numpy as np

PHASES = ['approach','descend','close','lift','carry','lower','open','retract']
Q0 = np.array([.5,-.5,.5,.5])

def unit(q):
    q=np.asarray(q,dtype=float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)

def mul(a,b):
    a=np.asarray(a);b=np.asarray(b);w=a[...,0]*b[...,0]-np.sum(a[...,1:]*b[...,1:],axis=-1)
    xyz=a[...,0,None]*b[...,1:]+b[...,0,None]*a[...,1:]+np.cross(a[...,1:],b[...,1:])
    return np.concatenate([w[...,None],xyz],axis=-1)

def reflect_q(q):
    r=mul(unit(q),Q0*np.array([1,-1,-1,-1]));r=r*np.array([1,1,-1,-1]);return unit(mul(r,Q0))

def canonical_pose(p,arm):
    r=np.asarray(p,dtype=float).copy();r[...,0]*=(2*arm-1)
    if arm==0:r[...,3:7]=reflect_q(r[...,3:7])
    r[...,3:7]=unit(r[...,3:7]);r[...,3:7]*=np.where(np.sum(r[...,3:7]*Q0,axis=-1,keepdims=True)<0,-1,1)
    return r

def target_detection(im):
    r,g,b=np.moveaxis(im.astype(float),-1,0);m=((g-r>3)&(g-b>1)).astype('uint8');m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,l,s,c=cv2.connectedComponentsWithStats(m);valid=[k for k in range(1,n) if 75<s[k,2]<205 and 45<s[k,3]<140 and 80<c[k,0]<260 and 105<c[k,1]<220]
    if not valid:return None,0.
    k=max(valid,key=lambda k:s[k,4]);x,y,w,h,a=s[k];p=np.array([x+w/2,y+h/2,w,h],float)
    # Circle proposal plus ellipse fitting retains the pale lower rim.
    circles=cv2.HoughCircles(m*255,cv2.HOUGH_GRADIENT,1,70,param1=100,param2=8,minRadius=40,maxRadius=60)
    if circles is not None:
        circles=[v for v in circles[0] if 90<v[0]<250 and 120<v[1]<215]
        if circles:
            cx,cy,rr=circles[0];contours=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
            pts=np.concatenate(contours,axis=0).reshape(-1,2).astype('float32');dist=np.linalg.norm(pts-[cx,cy],axis=1);pts=pts[(dist>rr*.75)&(dist<rr*1.2)]
            if len(pts)>25:
                (cx,cy),(ww,hh),ang=cv2.fitEllipse(pts)
                if 75<max(ww,hh)<135 and 45<min(ww,hh)<115:p=np.array([cx,cy,max(ww,hh),min(ww,hh)])
    return p,float(a/max(1,w*h))

def source_components(im,bg,target,threshold):
    dif=np.max(np.abs(im.astype(float)-bg),axis=-1);m=(dif>threshold).astype('uint8');m[:50]=0;m[225:]=0
    x,y,w,h=target;cv2.rectangle(m,(int(x-w/2-4),int(y-h/2-4)),(int(x+w/2+4),int(y+h/2+4)),0,-1)
    m[im.max(-1)<60]=0;m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8));n,l,s,c=cv2.connectedComponentsWithStats(m)
    cs=[]
    for k in range(1,n):
        x,y,w,h,a=s[k]
        if a>=70 and w>=8 and h>=8 and w<=130 and h<=125 and y>=55 and y+h<=224:cs.append((int(k),s[k].copy()))
    cs.sort(key=lambda v:v[1][4],reverse=True);return cs,l,dif

def source_features(im,bg,target):
    strong,sl,dif=source_components(im,bg,target,40);weak,wl,_=source_components(im,bg,target,18)
    if not strong or not weak:return None,None
    _,(sx,sy,sw,sh,sa)=strong[0]
    def overlap(v):
        _,(x,y,w,h,a)=v;return max(0,min(x+w,sx+sw)-max(x,sx))*max(0,min(y+h,sy+sh)-max(y,sy))/max(1,sw*sh)
    k,(wx,wy,ww,wh,wa)=max(weak,key=overlap);mask=wl==k;wei=dif**2*mask;yy,xx=np.indices(mask.shape);den=max(1,wei.sum());cx=float((wei*xx).sum()/den);cy=float((wei*yy).sum()/den)
    rgb=im[mask].astype(float);hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)[mask].astype(float)
    f=np.array([cx,cy,sx+sw/2,sy+sh/2,sw,sh,wx+ww/2,wy+wh/2,ww,wh,wy,sa/max(1,wa),*rgb.mean(0),*rgb.std(0),*np.quantile(hsv[:,1],[.25,.5,.75]),*np.quantile(hsv[:,2],[.25,.5,.75])])
    return f,{'bbox':[int(sx),int(sy),int(sw),int(sh)],'area':int(sa),'weak_area':int(wa),'mask':mask}

def patch(im,center,size=64):
    x,y=np.round(center).astype(int);p=cv2.copyMakeBorder(im,size,size,size,size,cv2.BORDER_CONSTANT,value=(255,255,255));return p[y+size-size//2:y+size+size//2,x+size-size//2:x+size+size//2].copy()

class FeatureState:
    def __init__(self,bg,config):
        self.bg=bg;self.cfg=config;self.f=None;self.target=None;self.source_age=0;self.target_age=0;self.frame=0;self.arm=None;self.source_geometry_valid=False;self.target_valid=False;self.pending_target=None;self.pending_source=None;self.last_effect=None;self.current_target_detected=False;self.current_target_supported=False
    def update(self,im,state,phase):
        self.frame+=1;self.source_age+=1;self.target_age+=1;p,confidence=target_detection(im);self.current_target_detected=p is not None;self.current_target_supported=False
        if self.target is None:
            if p is None:raise ValueError('No demonstrated destination support detected at entry')
            self.target=p;self.target_valid=True;self.target_age=0;self.target_confidence=confidence;self.current_target_supported=True
        elif p is not None:
            size=np.max(np.abs(p[2:]/self.target[2:]-1));jump=np.linalg.norm(p[:2]-self.target[:2])
            plausible=size<self.cfg['target_size_fraction'] and confidence>self.cfg['target_min_fill']
            accept=plausible and jump<self.cfg['target_update_px']
            if plausible and not accept:
                if self.pending_target is not None and np.linalg.norm(p[:2]-self.pending_target[:2])<self.cfg['target_update_px']:accept=True
                self.pending_target=p.copy()
            if accept:self.target=p;self.target_age=0;self.target_confidence=confidence;self.pending_target=None;self.current_target_supported=True
        if self.f is None:
            f,meta=source_features(im,self.bg,self.target)
            if f is None:raise ValueError('No demonstrated movable entity detected at entry')
            self.f=f;self.arm=int(f[0]>self.target[0]);self.source_age=0;self.source_geometry_valid=True;self.source_center=f[:2].copy();self.source_template=patch(im,f[:2]);self.initial_rgb=im.copy();self.source_mask=meta['mask'];self.source_bbox=meta['bbox'];self.source_confidence=1.;self.source_updates=1
        elif phase<2:
            # Appearance correspondence guards against the approaching arm's shadows.
            f,meta=source_features(im,self.bg,self.target)
            if f is not None:
                delta=f[:2]-self.source_center;d=np.linalg.norm(delta);query=patch(im,f[:2]);score=float(cv2.matchTemplate(query,self.source_template,cv2.TM_CCOEFF_NORMED)[0,0]);self.source_confidence=max(0,score)
                accept=score>=self.cfg['source_match_min'] and d<=self.cfg['source_update_px']
                if score>=self.cfg['source_match_min'] and not accept:
                    if self.pending_source is not None and np.linalg.norm(f[:2]-self.pending_source)<self.cfg['source_update_px']:accept=True
                    self.pending_source=f[:2].copy()
                if accept:
                    # Update geometric coordinates while retaining the established identity descriptor.
                    self.f[[0,2,6]]+=delta[0];self.f[[1,3,7,10]]+=delta[1];self.source_center=f[:2].copy();self.source_age=0;self.source_updates+=1;self.pending_source=None
        if phase>=2:self.source_geometry_valid=False
        self.robot_state=np.asarray(state,float).copy();self.current_rgb=im
    def design(self,state,arm):
        f=self.f.copy();side=2*arm-1;f[[0,2,6]]-=285 if arm else 45;f[[0,2,6]]*=side
        t=self.target.copy();t[0]=(t[0]-160)*side;t[1]-=160
        p=canonical_pose(np.asarray(state)[arm*8:arm*8+8],arm)
        return np.r_[f,t,p,float(side)]
    def effect(self,phase,state):
        im=self.current_rgb;initial=self.initial_rgb;p=self.target;yy,xx=np.indices(im.shape[:2]);ellipse=((xx-p[0])/(p[2]*.36))**2+((yy-p[1])/(p[3]*.36))**2<1
        nonblack=im.max(-1)>=self.cfg['black_threshold'];valid=ellipse&nonblack;diff=np.max(np.abs(im.astype(float)-initial.astype(float)),axis=-1)
        occupancy=float(np.mean(diff[valid]>20)) if valid.sum()>30 else None
        mask=self.source_mask;black=float(np.mean(~nonblack[mask]));den=np.mean(np.max(np.abs(initial.astype(float)-self.bg),axis=-1)[mask]);ratio=float(np.mean(np.max(np.abs(im.astype(float)-self.bg),axis=-1)[mask])/max(1,den))
        vacancy='observed' if black<self.cfg['vacancy_max_black_fraction'] and ratio<self.cfg['vacancy_ratio_max'] else 'unknown'
        # Generic change/vacancy never establishes object-specific containment.
        # Historical target geometry is planning memory, separate from current evidence.
        old_score=float(cv2.matchTemplate(patch(im,self.f[:2]),self.source_template,cv2.TM_CCOEFF_NORMED)[0,0])
        outcome='unknown'
        if self.current_target_supported and phase>=4 and black<self.cfg['vacancy_max_black_fraction'] and ratio>.70 and old_score>=self.cfg['source_match_min'] and occupancy is not None and occupancy<.10:outcome='contradicted'
        self.last_effect={'outcome':outcome,'current_destination_detected':self.current_target_detected,'current_destination_supported':self.current_target_supported,'object_specific_containment':'unknown; no validated detector','old_source_appearance_score':old_score,'destination_changed_fraction':occupancy,'source_vacancy':vacancy,'source_background_ratio':ratio,'source_black_fraction':black,'evidence_limit':'No contact or negative-demonstration labels'};return self.last_effect
    def debug(self):
        return {'source_age_decisions':self.source_age,'source_geometry_valid':self.source_geometry_valid,'source_identity_retained':self.f is not None,'source_updates':getattr(self,'source_updates',0),'source_match_confidence':getattr(self,'source_confidence',None),'target_age_decisions':self.target_age,'target_valid':self.target_valid,'current_target_detected':self.current_target_detected,'current_target_supported':self.current_target_supported,'target_geometry':None if self.target is None else self.target.tolist(),'source_pending_contradiction':self.pending_source is not None,'target_pending_contradiction':self.pending_target is not None}

class Policy:
    def __init__(self,bundle_dir):
        self.path=Path(bundle_dir);self.a=dict(np.load(self.path/'parameters.npz',allow_pickle=False));self.config=json.loads((self.path/'task_structure.json').read_text());self.reset()
    def reset(self):
        self.features=FeatureState(self.a['background'],self.config['feature_config']);self.phase=0;self.plan=None;self.cursor=0;self.issued=[];self.active_arm=None;self.passive=None;self.last_command=None;self.last_attainment=None;self.last_transition=None;self.terminal='running';self.settle_decisions=0;self._pending=None;self.measured_progress=None;self.support=None;self.stagnation_best=None;self.stagnant_issued_rows=0;self.budget_history_count=0;self.stalled_state=None;self.reentry_count=0
    def _make_plan(self,state):
        arm=self.active_arm;x=self.features.design(state,arm);mu=self.a['x_mean'][self.phase];sd=self.a['x_scale'][self.phase];z=(x-mu)/sd
        profile=(self.a['y_mean'][self.phase]+z@self.a['weights'][self.phase]).reshape(33,8)
        duration=int(np.rint(self.a['duration_mean'][self.phase]+z@self.a['duration_weights'][self.phase]));duration=int(np.clip(duration,*self.a['duration_range'][self.phase]))
        self.support={'outside_training_dimensions':int(np.sum((x<self.a['x_min'][self.phase])|(x>self.a['x_max'][self.phase]))),'max_standardized_distance':float(np.max(np.abs(z)))}
        current=canonical_pose(state[arm*8:arm*8+8],arm);u=np.linspace(0,1,33);fade=np.maximum(0,1-u*2)
        profile[:,:3]+=(current[:3]-profile[0,:3])[None]*fade[:,None]
        q=unit(profile[:,3:7]);q*=np.where(np.sum(q*current[3:7],axis=1,keepdims=True)<0,-1,1);q=unit(q+(current[3:7]-q[0])[None]*fade[:,None]);profile[:,3:7]=q
        ts=np.arange(1,duration+1)/duration;out=np.column_stack([np.interp(ts,u,profile[:,k]) for k in range(8)]);out[:,3:7]=unit(out[:,3:7]);out[:,7]=np.clip(out[:,7],0,1)
        if arm==0:out[:,3:7]=reflect_q(out[:,3:7])
        out[:,0]*=2*arm-1
        full=np.repeat(np.asarray(state,float)[None],duration,axis=0);full[:,arm*8:arm*8+8]=out;full[:,(1-arm)*8:(1-arm)*8+8]=self.passive
        self.plan=full;self.cursor=0;self.settle_decisions=0;self.entry_design=x.copy();self.entry_state=state.copy();self.stagnation_best=None;self.stagnant_issued_rows=0;self.budget_history_count=len(self.issued);self.stalled_state=None
    def _attainment(self,state):
        s=self.active_arm*8;end=self.plan[-1,s:s+8];now=state[s:s+8];pos=float(np.linalg.norm(end[:3]-now[:3]));ang=float(2*np.arccos(np.clip(abs(unit(end[3:7])@unit(now[3:7])),0,1)));grip=float(abs(end[7]-now[7]));cfg=self.config['attainment']
        attained=pos<=cfg['position_m'] and ang<=cfg['orientation_rad'] and grip<=cfg['gripper']
        self.last_attainment={'position_error_m':pos,'orientation_error_rad':ang,'gripper_error':grip,'measured_attained':bool(attained),'issued_complete':self.cursor>=len(self.plan)};return attained
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive integer')
        im=observation.rgb;state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        if im is None or state is None:raise ValueError('Current head RGB and measured RAW16 are required')
        state=np.asarray(state,float);assert state.shape==(16,) and np.isfinite(state).all()
        update_phase=self.phase
        if self.plan is not None and self.cursor>=len(self.plan) and self.phase<7 and self._attainment(state):update_phase=self.phase+1
        self.features.update(im,state,update_phase)
        if self.active_arm is None:self.active_arm=self.features.arm;self.passive=state[(1-self.active_arm)*8:(1-self.active_arm)*8+8].copy()
        if self.plan is not None and self.cursor>0:
            s=self.active_arm*8;lo=max(0,self.cursor-32);hi=min(len(self.plan),self.cursor);prefix=self.plan[lo:hi,s:s+8];position=np.linalg.norm(prefix[:,:3]-state[s:s+3],axis=1);angle=2*np.arccos(np.clip(np.abs(np.sum(unit(prefix[:,3:7])*unit(state[s+3:s+7]),axis=1)),0,1));score=position+.01*angle+.02*np.abs(prefix[:,7]-state[s+7]);k=int(np.argmin(score));self.measured_progress={'nearest_issued_prefix_row':int(lo+k),'position_error_m':float(position[k]),'orientation_error_rad':float(angle[k]),'scope':'local projection inside issued prefix, separate from issued cursor'}
        if self.plan is not None and self.cursor>=len(self.plan):
            attained=self._attainment(state);effect=self.features.effect(self.phase,state)
            # Gripper attainment genuinely controls contact-stage transitions. Missing visual evidence stays unknown.
            if attained and effect['outcome']=='contradicted':
                self.terminal='unsupported_effect_failure';self.settle_decisions+=1
            elif attained:
                if self.terminal.startswith('unsupported_'):self.terminal='running'
                self.last_transition={'from':PHASES[self.phase],'measured_attainment':self.last_attainment.copy(),'task_effect':effect.copy()}
                if self.phase<7:self.phase+=1;self.plan=None
                else:self.terminal='completed_effect_unknown'
            else:
                self.settle_decisions+=1
                error=self.last_attainment['position_error_m']+.01*self.last_attainment['orientation_error_rad']+.02*self.last_attainment['gripper_error']
                issued_delta=len(self.issued)-self.budget_history_count;self.budget_history_count=len(self.issued)
                cfg=self.config.get('execution_budget',{'settle_extra_rows':8,'progress_epsilon_m':.001})
                if self.stagnation_best is None or error<self.stagnation_best-cfg['progress_epsilon_m']:
                    self.stagnation_best=error;self.stagnant_issued_rows=0
                    if self.terminal=='unsupported_stagnation':self.terminal='running'
                else:self.stagnant_issued_rows+=issued_delta
                budget=int(max(len(self.plan),self.a['duration_range'][self.phase,1])+cfg['settle_extra_rows'])
                if self.stagnant_issued_rows>=budget:
                    self.terminal='unsupported_stagnation';self.stalled_state=state.copy()
        if self.plan is None:self._make_plan(state)
        start=min(self.cursor,len(self.plan));idx=np.minimum(np.arange(start,start+horizon),len(self.plan)-1);out=self.plan[idx].copy();out[:,[7,15]]=np.clip(out[:,[7,15]],0,1)
        for s in (3,11):out[:,s:s+4]=unit(out[:,s:s+4])
        self._pending=out.copy();return out.astype('float32')
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Issued action must be finite RAW16')
        # Only native-accepted callbacks advance this cursor. Prediction itself is pure with respect to issuance.
        if self.plan is None:raise RuntimeError('No plan has been predicted')
        self.cursor=min(self.cursor+1,len(self.plan));self.last_command=a.copy();self.issued.append(a.tolist())
    def reenter_current_skill(self,observation):
        """Explicit supported reentry after new evidence; keep phase and all issued history."""
        if self.terminal!='unsupported_stagnation' or self.stalled_state is None:return False
        state=np.asarray(observation.robot_state,float)
        if observation.rgb is None or state.shape!=(16,) or not np.isfinite(state).all():return False
        self.features.update(observation.rgb,state,self.phase)
        if np.linalg.norm(state[self.active_arm*8:self.active_arm*8+3]-self.stalled_state[self.active_arm*8:self.active_arm*8+3])<self.config['execution_budget']['progress_epsilon_m']:return False
        x=self.features.design(state,self.active_arm);tol=self.config['attainment'];margin=np.r_[np.repeat(tol['position_m'],3),np.repeat(np.sin(tol['orientation_rad']/2),4),tol['gripper']]
        supported=np.all(x[28:36]>=self.a['x_min'][self.phase,28:36]-margin) and np.all(x[28:36]<=self.a['x_max'][self.phase,28:36]+margin)
        if not supported or not self.features.current_target_supported:return False
        if self.phase<2 and not self.features.source_geometry_valid:return False
        self.plan=None;self.cursor=0;self.terminal='running';self.reentry_count+=1;self._make_plan(state);return True
    def get_debug_state(self):
        return {'skill':PHASES[self.phase],'skill_index':self.phase,'issued_cursor':self.cursor,'planned_rows':0 if self.plan is None else len(self.plan),'issued_command_count':len(self.issued),'active_arm':self.active_arm,'terminal_status':self.terminal,'settle_decisions':self.settle_decisions,'stagnant_issued_rows':self.stagnant_issued_rows,'stagnation_budget_rows':None if self.plan is None else int(max(len(self.plan),self.a['duration_range'][self.phase,1])+self.config.get('execution_budget',{'settle_extra_rows':8})['settle_extra_rows']),'reentry_count':self.reentry_count,'measured_progress':self.measured_progress,'model_support':self.support,'attainment':self.last_attainment,'last_transition':self.last_transition,'features':self.features.debug(),'effect':self.features.last_effect,'recovery_support':'continue unfinished phase or measured endpoint settling; no invented physical recovery'}

def load_policy(bundle_dir):return Policy(bundle_dir)
