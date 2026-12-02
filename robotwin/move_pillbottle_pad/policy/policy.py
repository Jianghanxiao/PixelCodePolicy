"""Interpretable visual memory and entry-conditioned, event-aligned motion skills."""
from pathlib import Path
import json
import numpy as np
import cv2
cv2.setNumThreads(2)

SKILLS=('approach_acquire','lift_clear','carry','settle_release')

def unit(q):
    q=np.asarray(q,float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)

def mul(a,b):
    a=np.asarray(a);b=np.asarray(b);aw,av=a[...,0:1],a[...,1:];bw,bv=b[...,0:1],b[...,1:]
    return np.concatenate([aw*bw-np.sum(av*bv,axis=-1,keepdims=True),aw*bv+bw*av+np.cross(av,bv)],axis=-1)

def inv(q):
    q=np.asarray(q).copy();q[...,1:]*=-1;return q

def logq(q):
    q=unit(q);q=np.where(q[...,0:1]<0,-q,q);n=np.linalg.norm(q[...,1:],axis=-1,keepdims=True)
    return q[...,1:]*np.where(n>1e-8,2*np.arctan2(n,q[...,0:1])/np.maximum(n,1e-12),2.)

def expq(r):
    r=np.asarray(r);n=np.linalg.norm(r,axis=-1,keepdims=True)
    return np.concatenate([np.cos(n/2),r*np.where(n>1e-8,np.sin(n/2)/np.maximum(n,1e-12),.5)],axis=-1)

def interpq(q0,q1,u):
    q0=unit(q0);q1=unit(q1);return mul(expq(np.asarray(u)[...,None]*logq(mul(q1,inv(q0)))),q0)

def qerr(a,b):return np.linalg.norm(logq(mul(unit(a),inv(unit(b)))),axis=-1)

def rotation(q):
    w,x,y,z=unit(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def placement_point(coeff,pad_xy,q):
    u,v=pad_xy;f=np.array([1.,u,v,u*u,u*v,v*v]);return coeff[:18].reshape(3,6)@f+rotation(q)@coeff[18:]

def normalize(a):
    a=np.asarray(a,float).copy()
    for s in (3,11):a[...,s:s+4]=unit(a[...,s:s+4])
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a

def blue_mask(rgb):
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    return ((b>100)&(b-r>70)&(b-g>70)).astype(np.uint8)

def detect_pad(rgb):
    mask=blue_mask(rgb);n,lab,st,cent=cv2.connectedComponentsWithStats(mask)
    ids=[i for i in range(1,n) if st[i,4]>60]
    if not ids:return None
    i=max(ids,key=lambda k:st[k,4]);x,y,w,h,area=st[i].astype(float)
    contour=max(cv2.findContours((lab==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    hull=cv2.convexHull(contour);poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)
    return {'xy':np.array([x+(w-1)/2,y+(h-1)/2]),'area':float(area),'bbox':np.array([x,y,w,h]),'corners':len(poly),'solidity':float(cv2.contourArea(contour)/max(1,cv2.contourArea(hull)))}

def detect_source(rgb,bg,method='residual'):
    h,w=rgb.shape[:2];yy,xx=np.indices((h,w));roi=(xx>=5)&(xx<w-4)&(yy>=23)&(yy<200)
    if method=='residual':mask=np.max(np.abs(rgb.astype(float)-bg.astype(float)),axis=2)>35
    elif method=='gray':mask=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)<225
    elif method=='saturation':mask=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[:,:,1]>55
    else:raise ValueError(method)
    mask=(mask&roi&~cv2.dilate(blue_mask(rgb),np.ones((3,3),np.uint8)).astype(bool)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((11,7),np.uint8))
    n,lab,st,cent=cv2.connectedComponentsWithStats(mask);cand=[]
    for i in range(1,n):
        x,y,bw,bh,area=st[i]
        if area<130 or not(15<=bw<=80 and 35<=bh<=110 and bh/bw>.8):continue
        yv,xv=np.where(lab==i);top=yv<=y+max(4,.13*bh);bottom=yv>=y+bh-1-max(4,.1*bh)
        slope=np.cov(xv,yv,bias=True)[0,1]/max(1,np.var(yv));cap=np.median(rgb[yv[top],xv[top]],axis=0)
        f=np.array([np.median(xv[top])/w,np.median(yv[top])/h,np.median(xv[bottom])/w,np.median(yv[bottom])/h,bw/w,bh/h,slope,*list(cap/255)])
        score=area*min(1,bh/(bw+1))*min(1,55/(bw+1))
        cand.append({'feature':f,'bbox':np.array([x,y,bw,bh]),'area':float(area),'fill':float(area/(bw*bh)),'score':float(score)})
    return max(cand,key=lambda c:c['score']) if cand else None

class FeatureState:
    """Causal anchors remain explicit historical estimates, never fresh detections."""
    def __init__(self,background,config):
        self.bg=background;self.cfg=config;self.tick=0;self.source=None;self.pad=None;self.source_age=0;self.pad_age=0
        self.source_status='missing';self.pad_status='missing';self.live=None;self.template=None;self.last_live=None
        self.source_updates=0;self.pad_updates=0;self.rejections=0;self.measured=None;self.trusted_live_history=[]
    def update(self,rgb,measured,phase,issued):
        self.tick+=1;self.measured=normalize(measured);self.source_age+=1;self.pad_age+=1;self.live=None
        if rgb is None:
            if self.source is not None:self.source_status='historical_missing_observation'
            if self.pad is not None:self.pad_status='historical_missing_observation'
            return
        rgb=np.asarray(rgb)
        if rgb.shape!=self.bg.shape or rgb.dtype!=np.uint8:raise ValueError('Expected native uint8 head RGB matching fitted camera')
        pd=detect_pad(rgb);sd=detect_source(rgb,self.bg)
        if pd is not None:
            expected_width=max(1.,self.cfg['pad_width_height'][0]+self.cfg['pad_width_height'][1]*pd['bbox'][3])
            geometric_full=pd['bbox'][2]>=.82*expected_width and pd['solidity']>=self.cfg['pad_solidity_min']
            if self.pad is None:
                pd['quality']='observed_full' if geometric_full else 'inferred_partial'
                if not geometric_full and sd is not None and pd['bbox'][2]<.82*expected_width:
                    # Complete a partly covered planar marker with fit-only extent support.
                    direction=np.sign(sd['bbox'][0]+sd['bbox'][2]/2-pd['xy'][0])
                    pd['xy'][0]+=direction*(expected_width-pd['bbox'][2])/2
                self.pad=pd;self.pad_age=0;self.pad_status=pd['quality'];self.pad_updates+=1
            else:
                shift=np.linalg.norm(pd['xy']-self.pad['xy']);ratio=pd['area']/max(self.pad['area'],1)
                stronger=self.pad.get('quality')=='inferred_partial' and geometric_full
                valid=geometric_full and shift<=self.cfg['pad_update_px'] and (stronger or self.cfg['pad_area_ratio_min']<=ratio<=self.cfg['pad_area_ratio_max'])
                if valid:
                    pd['quality']='observed_full';self.pad=pd;self.pad_age=0;self.pad_status='current';self.pad_updates+=1
                else:self.pad_status='occluded_or_inconsistent';self.rejections+=1
        elif self.pad is not None:self.pad_status='historical_occluded'
        if sd is not None and self.source is None:
            self.source=sd;self.source_age=0;self.source_status='current';self.source_updates+=1
            x,y,w,h=sd['bbox'].astype(int);x=max(0,x-3);w=min(rgb.shape[1]-x,w+6);off=int(.45*h)
            templ=cv2.cvtColor(rgb[y+off:y+h,x:x+w],cv2.COLOR_RGB2GRAY)
            self.template={'image':templ,'origin':np.array([x,y+off]),'bottom':sd['feature'][2:4]*np.array([rgb.shape[1],rgb.shape[0]])}
            self.last_live=self.template['bottom'].copy()
        elif self.source is not None:
            # A raw connected component can merge with the arm. Only accept stable,
            # associated geometry before interaction; a new conflicting object is rejected.
            self.source_status='historical_acquired_reference' if phase>=1 or np.min(self.measured[[7,15]])<.95 else 'historical_occluded'
            if phase==0 and sd is not None and np.min(self.measured[[7,15]])>.95:
                old=self.source;shift=np.linalg.norm((sd['feature'][:4]-old['feature'][:4])*np.array([320,240,320,240]))
                ratio=sd['area']/max(old['area'],1)
                if shift<=self.cfg['source_update_px'] and .85<=ratio<=1.15:
                    self.source=sd;self.source_age=0;self.source_status='current';self.source_updates+=1
                else:self.rejections+=1
        # The fresh per-episode lower-body template supplies conservative effect evidence.
        # A low or ambiguous score remains unknown and never overwrites the source anchor.
        if self.template is not None:
            tr=self.template;templ=tr['image'];th,tw=templ.shape;loc0=tr['origin']+(self.last_live-tr['bottom']);radius=self.cfg['tracking_radius_px']
            x0=max(0,int(loc0[0]-radius));x1=min(rgb.shape[1],int(loc0[0]+tw+radius));y0=max(20,int(loc0[1]-radius));y1=min(210,int(loc0[1]+th+radius))
            if x1-x0>=tw and y1-y0>=th:
                gray=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY);scores=cv2.matchTemplate(gray,templ,cv2.TM_CCOEFF_NORMED)
                _,score,_,loc=cv2.minMaxLoc(scores);copy=scores.copy();copy[max(0,loc[1]-8):loc[1]+9,max(0,loc[0]-8):loc[0]+9]=-1
                gap=score-float(copy.max());bottom=tr['bottom']+np.array([x0+loc[0],y0+loc[1]])-tr['origin']
                if score>=self.cfg['tracking_score_min'] and gap>=self.cfg['tracking_gap_min'] and np.linalg.norm(bottom-self.last_live)<=radius:
                    corroborated=False
                    if sd is not None and self.source is not None:
                        f=sd['feature'];old=self.source['feature'];near=np.linalg.norm(f[2:4]*np.array([320,240])-bottom)<=5.;shape=np.all((f[4:6]/np.maximum(old[4:6],1e-6)>.75)&(f[4:6]/np.maximum(old[4:6],1e-6)<1.25));color=np.linalg.norm(f[7:]-old[7:])<.18
                        corroborated=bool(near and shape and color)
                    self.live={'bottom':bottom,'score':float(score),'gap':float(gap),'corroborated':corroborated,'issued_observation':int(issued),'source':'causal_lower_body_template'};self.last_live=bottom
                    if corroborated:
                        self.trusted_live_history.append({'bottom':bottom.copy(),'measured':self.measured.copy(),'issued':int(issued)})
                        self.trusted_live_history=self.trusted_live_history[-4:]
    def vector(self,phase,arm):
        if self.source is None or self.pad is None:raise ValueError('Initial source and marker geometry unavailable')
        s=self.source['feature'];p=self.pad['xy']/np.array([320.,240.]);a=self.measured[8*arm:8*arm+8]
        if phase==0:return np.r_[s[:7],s[7:]]
        if phase==1:return np.r_[s[:7],s[7:],a[:3],logq(a[3:7]),p]
        return np.r_[p,a[:3],logq(a[3:7]),s[4:7],s[7:]]
    def debug(self):
        return {'source_status':self.source_status,'source_tabletop_location_valid':self.source_status=='current','source_confidence_basis':'fit/development shape and identity checks','source_age_observations':self.source_age,'source_updates':self.source_updates,'pad_status':self.pad_status,'pad_age_observations':self.pad_age,'pad_updates':self.pad_updates,'rejected_updates':self.rejections,'live_object':None if self.live is None else {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in self.live.items()}}

def resample_path(path,n=65):
    path=normalize(path);u=np.linspace(0,len(path)-1,n);j=np.floor(u).astype(int);k=np.minimum(j+1,len(path)-1);v=u-j
    out=path[j]*(1-v[:,None])+path[k]*v[:,None]
    for q in (3,11):out[:,q:q+4]=np.array([interpq(path[i,q:q+4],path[l,q:q+4],t) for i,l,t in zip(j,k,v)])
    return normalize(out)

def make_plan(model,x,state,arm,phase,k=3,grasp_reference=None):
    state=normalize(state);off=arm*8;a=state[off:off+8];z=(x-model['mean'])/model['scale'];d=np.mean((model['x']-z)**2,axis=1)
    ids=np.argsort(d)[:min(k,len(d))];w=1/np.maximum(d[ids],.04);w=w/w.sum()
    # Endpoint regression and a template residual are separate interpretable components.
    end=np.r_[1.,z]@model['coef'];endq=unit(end[3:7]);u=np.linspace(0,1,65)
    paths=model['paths'][ids];res=[];qres=[]
    refq=paths[0,0,3:7]
    for path in paths:
        base=(1-u[:,None])*path[0,:3]+u[:,None]*path[-1,:3];res.append(path[:,:3]-base)
        qb=interpq(path[0,3:7],path[-1,3:7],u);qres.append(logq(mul(path[:,3:7],inv(qb))))
    if phase>=1:
        reference=a[3:7] if grasp_reference is None else grasp_reference
        finalq=mul(expq(model['goal_rotation']),reference)
        endpoint_offsets=np.array([logq(mul(path[-1,3:7],inv(q))) for path,q in zip(paths,model['finals'][ids,3:7])])
        endq=mul(expq(w@endpoint_offsets),finalq)
        if phase==1:
            desired=placement_point(model['placement_geometry'],x[-2:],finalq)
            fractions=[]
            for path,fin in zip(paths,model['finals'][ids]):
                delta=fin[:2]-path[0,:2];fractions.append(np.dot(path[-1,:2]-path[0,:2],delta)/max(1e-6,np.dot(delta,delta)))
            end[:2]=a[:2]+float(w@np.array(fractions))*(desired[:2]-a[:2])
            end[2]=a[2]+float(w@np.array([path[-1,2]-path[0,2] for path in paths]))
        else:
            end[:3]=placement_point(model['placement_geometry'],x[:2],finalq)+w@model['place_offsets'][ids]

    if int(model['residual_mode'])==1 and float(d[ids[0]])<=float(model['support_radius']):
        rp=(np.r_[1.,z]@model['rcoef']).reshape(65,3);rq=(np.r_[1.,z]@model['qcoef']).reshape(65,3)
    else:
        rp=np.tensordot(w,np.array(res),axes=1);rq=np.tensordot(w,np.array(qres),axes=1)
    pos=(1-u[:,None])*a[:3]+u[:,None]*end[:3]+rp*model['residual_gain']
    quat=mul(expq(rq*model['residual_gain']),interpq(a[3:7],endq,u))
    grip=np.tensordot(w,paths[:,:,7],axes=1);grip=np.clip(grip+(1-u)*(a[7]-grip[0]),0,1)
    # Duration follows matched demonstrated entries. The native observation horizon stays16.
    duration=int(np.round(float(w@model['durations'][ids])))
    if phase<3:duration=max(16,int(np.round(duration/16))*16)
    else:duration=max(1,duration)
    active=np.c_[pos,quat,grip];raw=np.tile(state,(65,1));raw[:,off:off+8]=active
    raw=resample_path(raw,duration+1)[1:]
    if phase==0:
        onset=max(0,duration-14-int(np.round(w@model['postclose_gap'][ids])));target=raw[-1].copy()
        if onset:
            t=(np.arange(onset)+1)/onset;weight=t**3;dp=target[off:off+3]-raw[onset-1,off:off+3];dq=logq(mul(target[off+3:off+7],inv(raw[onset-1,off+3:off+7])))
            raw[:onset,off:off+3]+=weight[:,None]*dp;raw[:onset,off+3:off+7]=mul(expq(weight[:,None]*dq),raw[:onset,off+3:off+7])
        raw[onset:,off:off+7]=target[off:off+7];raw[:,off+7]=0;raw[:onset,off+7]=1.;endgrip=min(duration,onset+14);raw[onset:endgrip,off+7]=model['close_profile'][:endgrip-onset]
    elif phase==3:
        target=raw[-1].copy();distance=np.linalg.norm(target[off:off+3]-a[:3]);angle=float(qerr(target[off+3:off+7],a[3:7]))
        descent=max(duration-20,int(np.ceil(1.5*distance/float(model['release_descent_step']))),int(np.ceil(1.5*angle/float(model['release_angle_step']))));duration=descent+20
        raw=np.tile(state,(duration,1))
        if descent:
            t=(np.arange(descent)+1)/descent;smooth=t*t*(3-2*t);raw[:descent,off:off+3]=(1-smooth[:,None])*a[:3]+smooth[:,None]*target[off:off+3];raw[:descent,off+3:off+7]=interpq(a[3:7],target[off+3:off+7],smooth)
        raw[descent:,off:off+7]=target[off:off+7];raw[:,off+7]=1.;raw[:descent,off+7]=0.;raw[descent:descent+14,off+7]=model['open_profile']
    return raw,{'nearest_episode_ids':model['ids'][ids].astype(int).tolist(),'distance':float(d[ids[0]]),'support_radius':float(model['support_radius']),'duration':duration,'endpoint':end[:3].tolist()}

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir);self.cfg=json.loads((self.root/'structure.json').read_text());self.a=np.load(self.root/'parameters.npz',allow_pickle=False)
        self.models={}
        for arm in (0,1):
            for phase in range(4):
                key=f'a{arm}s{phase}_';self.models[arm,phase]={name:self.a[key+name] for name in ('mean','scale','x','coef','paths','durations','ids','support_radius','residual_gain','residual_mode','rcoef','qcoef','neighbors','finals','place_offsets','placement_geometry','goal_rotation','postclose_gap','close_profile','open_profile','release_descent_step','release_angle_step')}
        self.reset()
    def reset(self):
        self.fs=FeatureState(self.a['background'],self.cfg['feature_config']);self.arm=None;self.grasp_reference=None;self.grasp_position=None;self.phase=0;self.plan=None;self.progress=0;self.issued=0;self.last_issued=None;self.entry=None;self.transitions=[];self.effects={};self.terminal=False;self.stop_reason=None;self.pending_hold=0;self.plan_info={};self.goal='unknown';self.last_observed_issued=-1;self._prediction_mode='plan'
    def _effect(self):
        live=self.fs.live
        if live is None or not live.get('corroborated',False):return 'unknown'
        if self.phase==3:
            if self.fs.pad is None:return 'unknown'
            distance=float(np.linalg.norm(live['bottom']-self.fs.pad['xy']));self.effects['object_marker_distance_px']=distance
            return 'supported' if distance<=self.cfg['goal_distance_px'] else 'contradicted'
        if self.fs.template is None:return 'unknown'
        displacement=float(np.linalg.norm(live['bottom']-self.fs.template['bottom']));self.effects['object_displacement_px']=displacement
        if self.phase==0:
            # This only corroborates the acquisition location, not physical attachment.
            return 'supported' if displacement<=self.cfg['feature_config']['source_update_px'] else 'unknown'
        if self.grasp_position is None:return 'unknown'
        off=8*self.arm;motion=float(np.linalg.norm(self.fs.measured[off:off+3]-self.grasp_position));self.effects['measured_postgrasp_motion_m']=motion
        minimum=self.cfg.get('interaction_motion_min_m',.015)
        if motion<minimum:return 'unknown'
        if displacement>self.cfg['feature_config']['source_update_px']:return 'supported'
        # Two associated fresh views must independently show an unmoved source
        # despite measured translation. Occlusion alone never contradicts attachment.
        history=self.fs.trusted_live_history[-2:]
        distant=self.fs.pad is not None and np.linalg.norm(self.fs.template['bottom']-self.fs.pad['xy'])>2*self.cfg['goal_distance_px']
        if distant and len(history)==2 and history[0]['issued']<history[1]['issued'] and all(np.linalg.norm(h['bottom']-self.fs.template['bottom'])<=2. and np.linalg.norm(h['measured'][off:off+3]-self.grasp_position)>=minimum for h in history):return 'contradicted'
        return 'unknown'
    def _start(self,state):
        x=self.fs.vector(self.phase,self.arm);self.plan,self.plan_info=make_plan(self.models[self.arm,self.phase],x,state,self.arm,self.phase,int(self.models[self.arm,self.phase]['neighbors']),self.grasp_reference)
        self.progress=0;self.entry=state.copy();self.pending_hold=0;self._prediction_mode='plan'
    def _stop(self,state,reason,goal='contradicted'):
        self.effects['failure']=reason;self.stop_reason=reason;self.goal=goal;self.terminal=True;self.plan=np.tile(state,(1,1));self.progress=1;self._prediction_mode='stopped'
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive int')
        state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        if state is None:raise ValueError('Current measured RAW16 state required')
        state=normalize(state);self.fs.measured=state.copy()
        if self.last_observed_issued!=self.issued:
            self.fs.update(getattr(observation,'rgb',None),state,self.phase,self.issued);self.last_observed_issued=self.issued
        if self.arm is None:
            if self.fs.source is None or self.fs.pad is None:
                self._prediction_mode='waiting_geometry';return np.tile(state,(horizon,1)).astype(np.float32)
            self.arm=int(self.fs.source['feature'][0]>self.cfg['arm_split_u']);self._start(state)
        if self.terminal:return np.tile(self.plan[-1],(horizon,1)).astype(np.float32)
        off=self.arm*8;grip=float(state[off+7])
        # A measured fully open gripper after acquisition contradicts retention.
        # Keep the actual open state; never synthesize an unobserved regrasp.
        if self.phase in (1,2) and grip>=self.cfg['open_threshold']:
            self._stop(state,'retained_grasp_contradicted');return np.tile(state,(horizon,1)).astype(np.float32)
        if self.progress>=len(self.plan):
            position=float(np.linalg.norm(state[off:off+3]-self.plan[-1,off:off+3]));angle=float(qerr(state[off+3:off+7],self.plan[-1,off+3:off+7]));effect=self._effect()
            self.effects.update({'measured_position_error_m':position,'measured_angle_error_rad':angle,'skill_effect':effect,'effect_kind':('acquisition_location','lift_attachment','carry_retention','placement')[self.phase],'commanded_plan_finished':True})
            if effect=='contradicted':
                self._stop(state,('acquisition_effect_contradicted','lift_effect_contradicted','carry_effect_contradicted','placement_effect_contradicted')[self.phase]);return np.tile(state,(horizon,1)).astype(np.float32)
            close_ok=grip<=self.cfg['closed_threshold'] if self.phase<3 else grip>=self.cfg['open_threshold']
            attained=position<=self.cfg['boundary_position_m'][self.phase] and angle<=self.cfg['boundary_angle_rad'][self.phase] and close_ok
            if not attained:
                if self.pending_hold>=self.cfg['continuation_budget_commands'][self.phase]:
                    self._stop(state,'unsupported_measured_execution','unknown');return np.tile(state,(horizon,1)).astype(np.float32)
                self._prediction_mode='continuation'
                hold=self.plan[-1].copy()
                if self.phase in (1,2) and not close_ok:hold=state.copy()
                return np.tile(hold,(horizon,1)).astype(np.float32)
            self.transitions.append({'from':SKILLS[self.phase],'issued':self.issued,'measured_attainment':True,'effect':effect,'evidence':dict(self.effects)})
            if self.phase==3:
                self.goal=effect;self.terminal=True;self._prediction_mode='stopped';return np.tile(self.plan[-1],(horizon,1)).astype(np.float32)
            if self.phase==0:
                self.grasp_reference=state[off+3:off+7].copy();self.grasp_position=state[off:off+3].copy()
            self.phase+=1;self._start(state)
        self._prediction_mode='plan';idx=np.minimum(np.arange(self.progress,self.progress+horizon),len(self.plan)-1)
        return normalize(self.plan[idx]).astype(np.float32)
    def on_action_issued(self,action):
        a=normalize(action)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued action must be finite RAW16')
        self.last_issued=a.copy();self.issued+=1
        if not self.terminal and self._prediction_mode=='continuation':self.pending_hold+=1
        elif self.plan is not None and not self.terminal and self._prediction_mode=='plan':self.progress=min(self.progress+1,len(self.plan))
    def get_debug_state(self):
        terminal=('stopped_unsupported' if self.stop_reason else ('done_verified' if self.goal=='supported' else 'done_unverified'))
        return {'skill':terminal if self.terminal else SKILLS[self.phase],'arm':self.arm,'issued_commands':self.issued,'plan_progress':self.progress,'plan_length':None if self.plan is None else len(self.plan),'continuation_issued_commands':self.pending_hold,'prediction_mode':self._prediction_mode,'goal_evidence':self.goal,'stop_reason':self.stop_reason,'feature_state':self.fs.debug(),'entry_plan':self.plan_info,'effects':self.effects,'transitions':self.transitions[-4:]}

def load_policy(bundle_dir):return Policy(bundle_dir)
