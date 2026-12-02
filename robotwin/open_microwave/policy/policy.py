"""Interpretable causal three-skill policy; fitted exclusively from RGB/RAW16."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np


def normalize(q):
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def qmul(a, b):
    a, b = np.broadcast_arrays(a, b)
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return np.concatenate((aw*bw-np.sum(av*bv,axis=-1,keepdims=True), aw*bv+bw*av+np.cross(av,bv)),axis=-1)


def qinv(q):
    out=q.copy(); out[...,1:]*=-1
    return out


def continuous(a):
    a=np.asarray(a,dtype=float).copy()
    for s in (3,11):
        a[:,s:s+4]=normalize(a[:,s:s+4])
        for t in range(1,len(a)):
            if a[t-1,s:s+4]@a[t,s:s+4]<0: a[t,s:s+4]*=-1
    return a


def detect(rgb, threshold=210):
    """Body silhouette plus its lower edge and interpretable appearance statistics."""
    im=np.asarray(rgb); gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    mask=((gray<threshold)&(np.max(im,axis=2)-np.min(im,axis=2)<55)).astype(np.uint8)
    mask[int(h*.46):]=0; mask[:,:int(w*.12)]=0; mask[:,int(w*.86):]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    good=[]
    for c in cs:
        x,y,bw,bh=cv2.boundingRect(c); area=cv2.contourArea(c)
        if bw>45 and 22<bh<115 and area>1000:
            good.append((area,c,(x,y,bw,bh)))
    if not good: return None
    area,c,(x,y,bw,bh)=max(good,key=lambda row:row[0])
    local=np.zeros_like(mask);cv2.drawContours(local,[c],-1,1,-1)
    xs=np.arange(x+int(.12*bw),x+int(.88*bw))
    ys=np.array([np.where(local[:,u])[0].max() for u in xs])
    line=np.polyfit(xs,ys,1); bottom=float(np.median(ys)); cx=x+(bw-1)/2
    patch=gray[max(y+int(.3*bh),0):y+int(.75*bh),x+int(.16*bw):x+int(.65*bw)]
    texture=float(np.mean(np.abs(cv2.Laplacian(patch,cv2.CV_32F)))) if patch.size else 0.
    feat=np.array([cx,bottom,bw,line[0],texture,float(np.mean(patch))],float)
    confidence=float(min(1,area/(bw*bh)) * min(1,bw/80))
    return {'feature':feat,'box':np.array([x,y,bw,bh],float),'confidence':confidence}


def effect_features(rgb, box):
    """Interior texture loss / smooth dark cavity; coordinates discovered on fit images."""
    x,y,w,h=box;dark=w<115
    ya,yb=(.25,.55) if dark else (.15,.40)
    x0,x1=int(x)+int(.35*w),int(x)+int(.65*w)
    y0,y1=int(y)+int(ya*h),int(y)+int(yb*h)
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)[max(0,y0):max(y0+1,y1),max(0,x0):max(x0+1,x1)].astype(float)
    if g.size<20:return np.zeros(4),False
    residual=np.abs(g-cv2.GaussianBlur(g,(0,0),1.));visible=(g>100)&(g<225)
    texture=float(residual[visible].mean()) if np.any(visible) else 0.
    f=np.array([np.median(g),texture,np.mean(visible),np.mean((g>40)&(g<115)&(residual<4))])
    return f,bool(dark or f[2]>.90)


def effect_evidence(current,initial,box,config):
    ratio=float(current[1]/max(.01,initial[1]));darkening=float(initial[0]-current[0])
    if box[2]<115:
        support=darkening>config['darkening_cutoff'] and current[3]>config['smooth_dark_cutoff']
        visible=support or (current[0]>120 and current[2]>.9)
    else:
        visible=current[2]>config['visible_cutoff']
        support=visible and ratio<config['texture_ratio_cutoff'] and 3<darkening<20
    return {'status':'supported' if support else ('contradicted' if visible and abs(darkening)<3 else 'unknown'),
            'texture_ratio':ratio,'median_darkening':darkening,'visible_fraction':float(current[2]),'smooth_dark_fraction':float(current[3])}


class FeatureState:
    def __init__(self, config):
        self.config=config;self.feature=None;self.box=None;self.age=0;self.source='missing'
        self.confidence=0.;self.patch=None;self.patch_xy=None;self.effect=None;self.effect_valid=False
        self.pending=None;self.pending_count=0;self.events=[];self.initial_effect=None

    def update(self,rgb):
        self.age+=1
        if rgb is None:
            self.effect=None;self.effect_valid=False
            return
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        candidate=detect(rgb,self.config['threshold'])
        if self.feature is None:
            if candidate is None: return
            self.feature=candidate['feature'];self.box=candidate['box'];self.confidence=candidate['confidence']
            self.source='body_silhouette';self.age=0
            x,y,w,h=self.box.astype(int);px=x+int(.83*w);py=y+int(.25*h)
            self.patch=gray[py:y+int(.84*h),px:x+w-2].copy();self.patch_xy=np.array([px,py],float)
        elif self.patch is not None and self.patch.size>=40 and np.std(self.patch)>4:
            # The stationary control-side strip is tracked, not the rotating panel.
            ph,pw=self.patch.shape;search=gray[:min(gray.shape[0],120),:]
            scores=cv2.matchTemplate(search,self.patch,cv2.TM_CCOEFF_NORMED)
            _,score,_,loc=cv2.minMaxLoc(scores)
            second=scores.copy();u,v=loc;second[max(0,v-4):v+5,max(0,u-4):u+5]=-1
            margin=float(score-np.max(second));shift=np.array(loc)-self.patch_xy
            valid=score>=self.config['track_ncc'] and margin>=self.config['track_margin']
            if valid and np.linalg.norm(shift)<=self.config['track_step']:
                self.feature[:2]+=shift;self.box[:2]+=shift;self.patch_xy+=shift
                self.age=0;self.source='stationary_strip_ncc';self.confidence=float(score)
                self.pending=None;self.pending_count=0
            elif valid:
                # Require repeated independently visible evidence before a large relocation.
                if self.pending is not None and np.linalg.norm(shift-self.pending)<2:self.pending_count+=1
                else:self.pending=shift;self.pending_count=1
                if self.pending_count>=3:
                    self.feature[:2]+=shift;self.box[:2]+=shift;self.patch_xy+=shift
                    self.age=0;self.source='corroborated_strip_relocation';self.confidence=float(score)
                    self.events.append('body_frame_relocated');self.pending=None;self.pending_count=0
            else:self.source='historical_geometry';self.confidence*=.995
        else:
            self.source='historical_geometry';self.confidence*=.995
        self.effect,self.effect_valid=effect_features(rgb,self.box)
        if self.initial_effect is None:self.initial_effect=self.effect.copy()


def resample(a,n=513):
    t=np.linspace(0,len(a)-1,n)
    return np.stack([np.interp(t,np.arange(len(a)),a[:,j]) for j in range(a.shape[1])],axis=1)


def relative_segment(actions,entry):
    a=continuous(actions);e=np.asarray(entry)
    for p,q in ((0,3),(8,11)):
        a[:,p:p+3]-=e[p:p+3]
        a[:,q:q+4]=qmul(qinv(normalize(e[q:q+4])),a[:,q:q+4])
        if a[0,q]<0:a[:,q:q+4]*=-1
    return a


def entry_vector(feature, measured):
    q=normalize(np.asarray(measured[3:7]))
    if q[0]<0:q=-q
    return np.r_[feature,measured[:3],q,measured[7]]


class Policy:
    def __init__(self,bundle):
        self.root=Path(bundle)
        self.config=json.loads((self.root/'structure.json').read_text())
        self.data=dict(np.load(self.root/'parameters.npz',allow_pickle=False))
        self.reset()

    def reset(self):
        self.features=FeatureState(self.config);self.stage=0;self.plan=None;self.cursor=0
        self.mode=None;self.issued_count=0;self.last_issued=None;self.entry=None
        self.completed=[];self.verification={};self.done=False;self.support_distance=None
        self.unsupported=False;self.unsupported_reason=None

    def _initialize_plan(self,measured):
        d=self.data;f=self.features.feature
        if f is None:
            self.plan=np.repeat(measured[None],16,axis=0);self.verification={'status':'unknown','reason':'body_not_identified'}
            return
        visual_z=(f-d['visual_mean'])/d['visual_scale']
        z=(entry_vector(f,measured)-d['feature_mean'][self.stage])/d['feature_scale'][self.stage]
        if self.mode is None:
            ds=np.sum((d['visual_features']-visual_z)**2,axis=1)
            nearest=np.argsort(ds)[:self.config['mode_neighbors']]
            weights=1/(.1+ds[nearest]);votes=np.bincount(d['modes'][nearest],weights=weights,minlength=3)
            self.mode=int(np.argmax(votes))
        idx=np.where(d['modes']==self.mode)[0]
        distances=np.sum((d['entry_features'][idx,self.stage]-z)**2,axis=1)
        self.support_distance=float(np.sqrt(np.min(distances)))
        model=self.config['controllers'][str(self.mode)][self.stage]
        if self.support_distance>d['support_radius'][self.mode,self.stage]:model='nearest'
        if model=='ridge':
            curve=(np.r_[1.,z]@d[f'coef_{self.mode}_{self.stage}']).reshape(513,16)
        else:
            k=min(1 if model=='nearest' else self.config['neighbors'],len(idx));ii=np.argsort(distances)[:k]
            w=1/(.15+distances[ii]);w/=w.sum()
            curve=np.einsum('n,ntj->tj',w,d['curves'][idx[ii],self.stage])
        nearest=idx[np.argmin(distances)]
        duration=int(d['durations'][nearest,self.stage])
        a=resample(curve,max(2,duration))
        for p,q in ((0,3),(8,11)):
            a[:,p:p+3]+=measured[p:p+3]
            a[:,q:q+4]=qmul(normalize(measured[q:q+4]),normalize(a[:,q:q+4]))
        a[:,[7,15]]=np.clip(a[:,[7,15]],0,1)
        # Unused arm follows its measured entry pose, not averaged demonstration noise.
        a[:,8:]=measured[8:]
        self.plan=continuous(a).astype(np.float32);self.cursor=0;self.entry=measured.copy()
        self.unsupported=False;self.unsupported_reason=None
        self.verification={'status':'running','support_distance':self.support_distance}

    def _verify(self,measured):
        error=float(np.linalg.norm(measured[:3]-self.plan[-1,:3]))
        qerror=float(2*np.arccos(np.clip(abs(normalize(measured[3:7])@normalize(self.plan[-1,3:7])),0,1)))
        evidence={'position_error_m':error,'orientation_error_rad':qerror,'measured_gripper':float(measured[7])}
        if self.stage==0:
            evidence['effect']='precontact_pose';evidence['status']='supported' if error<self.config['attainment_m'] else 'unknown'
        elif self.stage==1:
            evidence['effect']='contact_candidate';evidence['status']='supported' if measured[7]<.2 and error<self.config['attainment_m'] else 'unknown'
            evidence['contact']='unobserved; gripper closure is not proof of grasp'
        else:
            ef=self.features.effect
            if ef is not None and self.features.initial_effect is not None:
                evidence.update(effect_evidence(ef,self.features.initial_effect,self.features.box,self.config))
                if error>self.config['attainment_m'] or qerror>self.config['attainment_rad']:
                    evidence['status']='unknown';evidence['reason']='robot_attainment_not_established'
            else:evidence['status']='unknown'
            evidence['effect']='changed_visible_interior'
        return evidence

    def predict(self,observation,horizon=16):
        if not isinstance(horizon,int) or horizon<1:raise ValueError('positive horizon required')
        if observation.robot_state is None:raise ValueError('current measured RAW16 is required')
        measured=np.asarray(observation.robot_state,dtype=float).copy()
        if measured.shape!=(16,) or not np.isfinite(measured).all():raise ValueError('invalid measured RAW16')
        for s in (3,11):measured[s:s+4]=normalize(measured[s:s+4])
        self.features.update(observation.rgb)
        if self.features.feature is None:
            self.verification={'status':'unknown','reason':'body_not_identified'}
            return np.repeat(measured[None,:],horizon,axis=0).astype(np.float32)
        if self.plan is not None and self.cursor>=len(self.plan):
            evidence=self._verify(measured);self.verification=evidence
            unattained=(evidence['position_error_m']>self.config['attainment_m'] or
                        evidence['orientation_error_rad']>self.config['attainment_rad'] or
                        (self.stage==1 and measured[7]>.2))
            if self.stage<2 and unattained:
                if self.cursor<len(self.plan)+self.config['attainment_wait_commands']:
                    self.verification['reason']='continuing_unattained_endpoint'
                else:
                    self.unsupported=True;self.unsupported_reason='attainment_budget_exhausted'
                    self.verification.update(status='unsupported',reason=self.unsupported_reason)
                    return np.repeat(measured[None,:],horizon,axis=0).astype(np.float32)
            if self.stage<2:
                if not unattained:
                    self.completed.append({'skill':self.stage,**evidence});self.stage+=1;self.plan=None
                    self.unsupported=False;self.unsupported_reason=None
            else:
                # No blind retry is demonstrated. Keep the achieved pose and report unknown/contradiction.
                self.done=evidence['status']=='supported'
                if self.done:self.unsupported=False;self.unsupported_reason=None
                elif self.cursor>=len(self.plan)+self.config['attainment_wait_commands']:
                    self.unsupported=True;self.unsupported_reason='outcome_verification_budget_exhausted'
                    self.verification.update(status='unsupported',effect_evidence=evidence['status'],reason=self.unsupported_reason)
                    return np.repeat(measured[None,:],horizon,axis=0).astype(np.float32)
        if self.plan is None:self._initialize_plan(measured)
        if self.done:return np.repeat(self.plan[-1:,:],horizon,axis=0)
        ix=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1)
        result=self.plan[ix].copy()
        cap=len(self.plan)+self.config['attainment_wait_commands']
        result[self.cursor+np.arange(horizon)>=cap]=measured
        return result

    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('invalid issued action')
        self.last_issued=a.copy();self.issued_count+=1
        if self.plan is not None and not self.done and not self.unsupported:
            cap=len(self.plan)+self.config['attainment_wait_commands']
            self.cursor=min(self.cursor+1,cap)

    def get_debug_state(self):
        return {'skill':['approach','engage','swing'][self.stage],'mode':self.mode,'issued_count':self.issued_count,
                'skill_issued':self.cursor,'skill_length':None if self.plan is None else len(self.plan),
                'geometry_age_decisions':self.features.age,'geometry_source':self.features.source,
                'geometry_confidence':self.features.confidence,'verification':self.verification,
                'completed':self.completed,'terminal':self.done,
                'execution_status':'complete' if self.done else ('unsupported' if self.unsupported else 'active'),
                'unsupported_reason':self.unsupported_reason,
                'active_endpoint_retry_issued':0 if self.plan is None else max(0,self.cursor-len(self.plan)),
                'motion_complete':self.stage==2 and self.plan is not None and self.cursor>=len(self.plan),
                'retry':'unsupported by fitted repeated examples'}


def load_policy(bundle_dir):
    root=Path(bundle_dir);manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact digest mismatch: '+name)
    return Policy(root)
