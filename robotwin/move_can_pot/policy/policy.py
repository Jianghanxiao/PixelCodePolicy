"""Classical, causal, event-aligned bimanual manipulation policy.
Only RGB, measured RAW16, and actual issued-command callbacks are consumed.
"""
from pathlib import Path
import json
import cv2
import numpy as np

NODES=('acquire','carry_place','release')

def canonical_quaternion(q):
    q=np.asarray(q,dtype=np.float64).copy()
    norm=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(norm<1e-12):raise ValueError('zero quaternion')
    q/=norm
    pivot=np.argmax(np.abs(q),axis=-1)
    sign=np.take_along_axis(q,np.asarray(pivot)[...,None],axis=-1)
    return q*np.where(sign<0,-1.,1.)

def align_quaternions(values,reference=None):
    q=np.asarray(values,dtype=np.float64).copy()
    q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
    ref=canonical_quaternion(q[0]) if reference is None else canonical_quaternion(reference)
    for i in range(len(q)):
        dot=float(q[i]@ref)
        if dot< -1e-12:q[i]*=-1
        elif abs(dot)<=1e-12:q[i]=canonical_quaternion(q[i])
        ref=q[i]
    return q

def resample_segment(segment,count,reference):
    segment=unit_actions(segment);t=np.linspace(0,len(segment)-1,count)
    for offset in (3,11):segment[:,offset:offset+4]=align_quaternions(segment[:,offset:offset+4],reference[offset:offset+4])
    out=np.stack([np.interp(t,np.arange(len(segment)),segment[:,k])for k in range(16)],axis=1)
    return unit_actions(out)

def unit_actions(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for k in (3,11):
        q=a[...,k:k+4];norm=np.linalg.norm(q,axis=-1,keepdims=True)
        a[...,k:k+4]=q/np.maximum(norm,1e-10)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a

def extract_features(rgb):
    """Warm can components and central vessel silhouette; native RGB decoding."""
    im=np.asarray(rgb);h,w=im.shape[:2];hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    warm=((hsv[:,:,1]>65)&(hsv[:,:,2]>40)&((hsv[:,:,0]<43)|(hsv[:,:,0]>170))).astype(np.uint8)
    warm[:int(h*.06)]=0;warm[int(h*.84):]=0
    # Broad closing reunites printed bands without bridging to the vessel.
    warm=cv2.morphologyEx(warm,cv2.MORPH_CLOSE,np.ones((9,7),np.uint8))
    n,lab,stats,cent=cv2.connectedComponentsWithStats(warm)
    groups=[]
    for i in range(1,n):
        if stats[i,4]<50:continue
        near=[j for j in range(1,n) if stats[j,4]>=25 and abs(cent[j,0]-cent[i,0])<24 and abs(cent[j,1]-cent[i,1])<58]
        mask=np.isin(lab,near);ys,xs=np.nonzero(mask)
        if len(xs)<70:continue
        bw=xs.max()-xs.min()+1;bh=ys.max()-ys.min()+1
        if bw>80 or bh>115:continue
        groups.append((len(xs),xs,ys))
    can=None;quality=0.;aux=np.zeros(12)
    if groups:
        area,xs,ys=max(groups,key=lambda z:z[0]);x=xs.min();y=ys.min();bw=xs.max()-x+1;bh=ys.max()-y+1
        cov=np.cov(np.array([xs,ys]));eig,vec=np.linalg.eigh(cov);v=vec[:,-1];v*=1 if v[1]>=0 else -1
        can=np.array([(x+bw/2)/w,(y+bh/2)/h,bw/w,bh/h,v[0],v[1],xs[ys>=np.percentile(ys,80)].mean()/w])
        quality=float(area/(bw*bh))
        boxes=[[x,y,bw,bh]]
        x0=max(0,x-14);x1=min(w,x+bw+14);y0=max(int(h*.075),y-28);y1=min(h,y+bh+13)
        local=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY)
        expected=np.array([x+bw/2-x0,y+bh/2-y0])
        for threshold in (170,218):
            mask=cv2.morphologyEx((local<threshold).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            nn,ll,ss,cc=cv2.connectedComponentsWithStats(mask);possible=[i for i in range(1,nn)if ss[i,4]>=15]
            if possible:
                kk=min(possible,key=lambda i:np.linalg.norm(cc[i]-expected));xx,yy,ww,hh,_=ss[kk];boxes.append([x0+xx,y0+yy,ww,hh])
            else:boxes.append(boxes[0])
        aux=np.array([v for xx,yy,ww,hh in boxes for v in ((xx+ww/2)/w,(yy+hh/2)/h,ww/w,hh/h)])
    crop=im[int(h*.1875):int(h*.75),int(w*.359375):int(w*.74375)]
    hsv2=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV);fg=((hsv2[:,:,2]<225)|(hsv2[:,:,1]>35)).astype(np.uint8)
    pot=np.r_[fg.mean(),cv2.resize(fg.astype(float),(4,4),interpolation=cv2.INTER_AREA).ravel(),np.mean(crop,axis=(0,1))/255]
    yy,xx=np.nonzero(fg);center=np.array([(.359375+(xx.mean()/w)) if len(xx) else .55,(.1875+(yy.mean()/h)) if len(yy) else .45])
    return {'can':can,'quality':quality,'pot':pot,'pot_center':center,'aux':aux}

class FeatureState:
    def __init__(self,calibration):
        self.cal=calibration;self.tick=0;self.can=None;self.anchor=None;self.anchor_aux=None;self.can_aux=None;self.can_age=None;self.can_source='missing';self.pot=None;self.pot_center=None;self.pot_age=None;self.confidence=0.;self.pending_pot=None;self.pending_can=None;self.pending_count=0;self.robot_state=None
    def update(self,rgb,state):
        self.tick+=1;self.robot_state=unit_actions(state)
        if self.can_age is not None:self.can_age+=1
        if self.pot_age is not None:self.pot_age+=1
        if rgb is None:return
        d=extract_features(rgb)
        # Central vessel is stationary in all supplied fit traces, yet refresh it
        # on consistent observations; a repeated contradiction replaces it.
        valid_pot=self.cal['pot_fraction_range'][0]<=d['pot'][0]<=self.cal['pot_fraction_range'][1]
        if valid_pot and (self.pot is None or np.linalg.norm(d['pot']-self.pot)<self.cal['pot_refresh_distance']):
            self.pot=d['pot'];self.pot_center=d['pot_center'];self.pot_age=0
        elif valid_pot:
            if self.pending_pot is not None and np.linalg.norm(d['pot']-self.pending_pot)<self.cal['pot_refresh_distance']:
                self.pending_count+=1
            else:self.pending_pot=d['pot'];self.pending_count=1
            if self.pending_count>=2:
                self.pot=d['pot'];self.pot_center=d['pot_center'];self.pot_age=0;self.pending_pot=None;self.pending_count=0
        c=d['can'];q=d['quality'];lo,hi=self.cal['can_area_fraction_range']
        valid=c is not None and lo<=c[2]*c[3]<=hi and q>=self.cal['can_fill_min']
        if valid:
            # During transport large displacement is supported; a geometric
            # jump gets one-frame confirmation instead of becoming fresh truth.
            jump=self.can is not None and np.linalg.norm(c[:2]-self.can[:2])>self.cal['can_jump_distance']
            if jump and (self.pending_can is None or np.linalg.norm(c[:2]-self.pending_can[:2])>.04):
                self.pending_can=c.copy();self.can_source='held_unconfirmed_jump'
            else:
                self.can=c.copy();self.can_aux=d['aux'].copy();self.can_age=0;self.can_source='current_rgb';self.confidence=float(q)
                if self.anchor is None:self.anchor=c.copy();self.anchor_aux=d['aux'].copy()
                self.pending_can=None
        else:
            self.can_source='held_occlusion' if self.can is not None else 'missing';self.confidence*=.95
    def vector(self,arm,acquisition=False):
        if self.anchor is None or self.pot is None:raise ValueError('No reliable visual initialization')
        st=self.robot_state[arm*8:arm*8+7].copy()
        st[3:7]=canonical_quaternion(st[3:7])
        can=self.can if acquisition else self.anchor
        aux=self.can_aux if acquisition else self.anchor_aux
        return np.r_[can,self.pot,aux,st]
    def debug(self):
        return {'can_source':self.can_source,'can_age_decisions':self.can_age,'can_confidence':self.confidence,'can':None if self.can is None else self.can.tolist(),'anchor':None if self.anchor is None else self.anchor.tolist(),'pot_age_decisions':self.pot_age,'measured_state':None if self.robot_state is None else self.robot_state.tolist()}

class Policy:
    def __init__(self,bundle):
        bundle=Path(bundle);self.p=np.load(bundle/'parameters.npz',allow_pickle=False);self.config=json.loads((bundle/'structure.json').read_text());self.reset()
    def reset(self):
        self.fs=FeatureState(self.config['calibration']);self.arm=None;self.mode=None;self.stage=0;self.plan=None;self.cursor=0;self.issued_count=0;self.history=[];self.last_issued=None;self.entry=None;self.evidence=[];self.done=False;self.support_distance=None;self.predictions=0;self.settlement_issued=0;self.waiting_reason=None;self.outcome='pending';self.invocation_anchor=None
    def _select_mode(self):
        self.arm=int(self.fs.can[0]>.5)
        pool=np.flatnonzero(self.p['bank_arm']==self.arm);v=np.r_[self.fs.pot,self.fs.can_aux];d=np.mean(((self.p['bank_select'][pool]-v)/self.p['select_scale'])**2,axis=1)
        self.mode=int(self.p['bank_mode'][pool[np.argmin(d)]])
    def _make_plan(self,state):
        if self.stage==0:
            self._select_mode();self.invocation_anchor=self.fs.can.copy()
        key=f'm{self.mode}_s{self.stage}_';x=self.fs.vector(self.arm,acquisition=self.stage==0);mu=self.p[key+'mu'];sd=self.p[key+'sd'];x=x[self.p[key+'feature_indices']];z=(x-mu)/sd
        self.support_distance=float(np.sqrt(np.mean(z*z)))
        out=self.p[key+'ym']+z@self.p[key+'coef'];curve=out[:-1].reshape(-1,8);duration=float(out[-1]);bounds=self.p[key+'length_range'];duration=int(np.clip(np.rint(duration/16)*16 if self.stage<2 else np.rint(duration),bounds[0],bounds[1]));duration=max(1,duration)
        curve=curve.copy();curve[:,3:7]=align_quaternions(curve[:,3:7]);native=np.linspace(0,len(curve)-1,duration+1);curve=np.stack([np.interp(native,np.arange(len(curve)),curve[:,i])for i in range(8)],axis=1)
        a=state[self.arm*8:self.arm*8+8].copy();a[3:7]=canonical_quaternion(a[3:7]);q=curve[:,3:7];q*=np.where((q@a[3:7])[:,None]<0,-1,1);q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9)
        decay=(1-np.linspace(0,1,len(curve)))**2
        curve[:,:3]+=(a[:3]-curve[0,:3])*decay[:,None]
        q+=(a[3:7]-q[0])*decay[:,None];q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9);curve[:,3:7]=q
        # The inactive arm remains at its current measured pose, as demonstrated.
        full=np.tile(state,(duration,1));full[:,self.arm*8:self.arm*8+8]=curve[1:];self.plan=unit_actions(full).astype(np.float32);self.cursor=0;self.entry=state.copy()
    def _verify(self,state):
        grip=float(state[self.arm*8+7]);fresh=self.fs.can is not None and self.fs.can_age==0
        status='unknown';reason='visual evidence unavailable or occluded'
        if self.stage==0:
            if grip<=self.config['calibration']['closed_grip_max']:
                if fresh and np.linalg.norm(self.fs.can[:2]-(self.invocation_anchor if self.invocation_anchor is not None else self.fs.anchor)[:2])>=self.config['calibration']['acquire_motion_min']:
                    status='supported';reason='measured grip closed and associated can image displacement observed'
                else:status='unknown';reason='measured grip closed; grasp effect remains visually unknown'
            else:status='contradicted';reason='measured gripper did not close'
        elif self.stage>=1 and fresh and self.fs.pot_age==0:
            rel=self.fs.can[:2]-self.fs.pot_center;goal=self.p[f'm{self.mode}_effect_s{self.stage}_goal'];error=float(np.linalg.norm(rel-goal))
            if error<=float(self.p[f'm{self.mode}_effect_s{self.stage}_tolerance']):
                status='supported';reason='can-to-vessel image relation matches placement demonstrations'
            else:status='contradicted';reason=f'visible placement relation residual {error:.4f}'
            if self.stage==2 and grip<self.config['calibration']['open_grip_min']:status='contradicted';reason='measured gripper remains closed'
        self.evidence.append({'skill':NODES[self.stage],'status':status,'reason':reason,'issued_count':self.issued_count})
        return status
    def _attainment(self,state):
        key=f'm{self.mode}_s{self.stage}_';a=state[self.arm*8:self.arm*8+8];target=self.plan[-1,self.arm*8:self.arm*8+8]
        position=float(np.linalg.norm(a[:3]-target[:3]));angle=float(2*np.arccos(np.clip(abs(a[3:7]@target[3:7]),0,1)))
        grip_ok=abs(float(a[7]-target[7]))<=.15
        return position<=float(self.p[key+'attain_position']) and angle<=float(self.p[key+'attain_angle']) and grip_ok,position,angle
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('current measured RAW16 robot_state required')
        state=unit_actions(np.asarray(state));self.fs.update(observation.rgb,state);self.predictions+=1
        if self.arm is None:
            if self.fs.anchor is None or self.fs.pot is None or self.fs.can is None or self.fs.can_aux is None:
                self.waiting_reason='missing_initial_geometry'
                return np.tile(state,(horizon,1)).astype(np.float32)
            self._select_mode()
        if self.plan is None:self._make_plan(state)
        if self.cursor>=len(self.plan) and not self.done:
            status=self._verify(state);attained,position,angle=self._attainment(state)
            self.evidence[-1].update(measured_attained=bool(attained),position_error_m=position,orientation_error_rad=angle)
            if not attained or status=='contradicted':
                self.waiting_reason='task_effect_contradicted' if status=='contradicted' else 'measured_endpoint_unattained'
                self.outcome='unsupported' if self.settlement_issued>=self.config['calibration']['close_settlement_budget'] else 'pending'
                # Continue the already-issued endpoint only for a small measured
                # tracking lag. No new skill, release or invented recovery is selected.
                key=f'm{self.mode}_s{self.stage}_'
                near=position<=2*float(self.p[key+'attain_position']) and status!='contradicted'
                hold=self.plan[-1] if near and self.outcome=='pending' else state
                return np.tile(hold,(horizon,1)).astype(np.float32)
            self.waiting_reason=None;self.outcome=status
            if self.stage<2:
                self.stage+=1;self.settlement_issued=0;self._make_plan(state)
            else:self.done=True
        idx=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
        return unit_actions(self.plan[idx]).astype(np.float32)
    def on_action_issued(self,action):
        a=unit_actions(np.asarray(action));self.issued_count+=1
        if self.plan is not None and self.cursor>=len(self.plan):self.settlement_issued+=1
        self.last_issued=a.copy();self.history.append(a.copy());self.history=self.history[-32:]
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
    def get_debug_state(self):
        return {'skill':NODES[self.stage],'mode':self.mode,'arm':self.arm,'issued_count':self.issued_count,'skill_issued':self.cursor,'skill_length':None if self.plan is None else len(self.plan),'terminal_motion_complete':self.done,'waiting_reason':self.waiting_reason,'outcome':self.outcome,'task_effect':self.evidence[-1] if self.evidence else None,'support_rms_standardized':self.support_distance,'feature_state':self.fs.debug(),'prediction_count':self.predictions}

def load_policy(bundle_dir):return Policy(bundle_dir)
