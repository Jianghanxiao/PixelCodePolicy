"""Causal classical-vision skill policy. All task parameters are fitted locally."""
from pathlib import Path
import json
import cv2
import numpy as np

XYZ=np.array([0,1,2,8,9,10]); QS=(3,11)

def normalized(a):
    a=np.asarray(a,dtype=float).copy()
    for q in QS:
        v=a[...,q:q+4];n=np.linalg.norm(v,axis=-1,keepdims=True)
        a[...,q:q+4]=v/np.maximum(n,1e-12)
        a[...,q:q+4]*=np.where(a[...,q:q+1]<0,-1,1)
    a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
    return a

def physical_state(a):
    a=normalized(a)
    # Quaternion hemisphere is physically equivalent on this fitted rotation support.
    return a

def detect(rgb, variant='geometry'):
    """FIT-discovered HSV components plus planar-edge fallback for pale targets."""
    im=cv2.resize(np.asarray(rgb),(320,240));hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,1]>25)&(hsv[:,:,2]>50)).astype(np.uint8)
    mask[:65]=0;mask[175:]=0;mask[:,:30]=0;mask[:,310:]=0
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask);cs=[]
    for k in range(1,n):
        x,y,w,h,area=stats[k]
        if area>150:cs.append({'box':(x,y,w,h),'area':area,'xy':centers[k],'rgb':np.median(im[labels==k],axis=0)/255})
    target_mask=((hsv[:,:,1]>15)&(hsv[:,:,2]>50)).astype(np.uint8)
    target_mask[:65]=0;target_mask[175:]=0;target_mask[:,:30]=0;target_mask[:,310:]=0
    tn,tl,ts,tc=cv2.connectedComponentsWithStats(target_mask);target_cs=[]
    for k in range(1,tn):
        x,y,w,h,area=ts[k]
        if area>150:target_cs.append({'box':(x,y,w,h),'area':area,'xy':tc[k],'rgb':np.median(im[tl==k],axis=0)/255})
    good=[c for c in target_cs if 32<=c['box'][2]<=45 and 23<=c['box'][3]<=34 and 1.1<=c['box'][2]/c['box'][3]<=1.8 and 650<=c['area']<=1450]
    target=max(good,key=lambda c:c['area']) if good else None
    if target is None and variant=='geometry':
        edge=np.zeros(im.shape[:2],np.uint8)
        for ch in [im[:,:,0],im[:,:,1],im[:,:,2],hsv[:,:,1]]:edge|=cv2.Canny(ch,10,30)
        edge[:65]=0;edge[170:]=0;edge[:,:30]=0;edge[:,310:]=0
        contours,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);ec=[]
        for c in contours:
            x,y,w,h=cv2.boundingRect(c);area=cv2.contourArea(c)
            if 32<=w<=45 and 23<=h<=34 and 1.1<=w/h<=1.8 and area>650:
                crop=im[y+h//4:y+3*h//4,x+w//4:x+3*w//4].reshape(-1,3)
                ec.append({'box':(x,y,w,h),'area':area,'xy':np.array([x+(w-1)/2,y+(h-1)/2]),'rgb':np.median(crop,axis=0)/255,'std':float(crop.std(0).mean())})
        if ec:target=min(ec,key=lambda c:c['std'])
    objcs=[]
    for c in cs:
        x,y,w,h=c['box'];area=c['area']
        if target is not None:
            tx,ty,tw,th=target['box'];inter=max(0,min(x+w,tx+tw)-max(x,tx))*max(0,min(y+h,ty+th)-max(y,ty))
            if inter/(w*h)>=.4:continue
        if 12<=w<=45 and 20<=h<=55 and area>=250:objcs.append(c)
    obj=None
    if objcs:
        c=max(objcs,key=lambda c:c['area']);x,y,w,h=c['box'];desc=np.r_[c['xy'],w,h,c['area'],c['rgb']]
        obj={'descriptor':desc,'xy':c['xy'].copy(),'bottom':np.array([c['xy'][0],y+h-1]),'confidence':1.0}
    if target is not None:
        x,y,w,h=target['box'];target={'xy':target['xy'].copy(),'poly':np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],float),'area':float(target['area']),'confidence':1.0}
    return {'object':obj,'target':target,'target_candidates':len(good),'object_candidates':len(objcs)}

class FeatureState:
    """Same update code runs at recorded and deployed decision boundaries."""
    def __init__(self,config,variant='geometry'):
        self.cfg=config;self.variant=variant;self.object=None;self.target=None;self.tick=0;self.events=[];self.last_detection=None;self.morphology=None
    def update(self,rgb,state,issued,stage):
        d=detect(rgb,self.variant);self.last_detection=d;self.tick+=1
        for name in ('target','object'):
            new=d[name];old=getattr(self,name)
            if old is not None:old['age']+=1
            if new is None:continue
            val=new['xy']; valid=True
            if name=='object' and old is not None:
                # Exclude hand merges and changes of appearance from identity memory.
                z=new['descriptor'];ref=old['descriptor'];rat=z[2:5]/np.maximum(ref[2:5],1)
                valid=bool(np.all((rat>self.cfg['object_ratio_min'])&(rat<self.cfg['object_ratio_max'])))
                valid=valid and np.linalg.norm(z[5:8]-ref[5:8])<self.cfg['color_distance_max']
                valid=valid and (stage==0 or np.linalg.norm(val-old['xy'])<self.cfg['object_step_max'])
            if name=='target' and old is not None:
                delta=np.linalg.norm(val-old['xy']);valid=delta<self.cfg['target_step_max']
                if not valid:
                    # A contradictory full quadrilateral needs two consistent decisions.
                    prior=old.get('challenger');old['challenger']=val.copy()
                    valid=prior is not None and np.linalg.norm(val-prior)<self.cfg['target_step_max']
            if valid:
                value={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in new.items()}
                value.update(age=0,source='current_head_rgb',valid=True,observed_issued=int(issued));setattr(self,name,value)
        if self.morphology is None and self.object is not None:self.morphology=self.object['descriptor'].copy()
        if self.object is not None and stage>0:
            self.object['absolute_geometry_valid']=self.object['age']==0
        self.state=physical_state(state);self.issued=int(issued)
        return self
    def vector(self,stage,arm):
        obj=self.object;tar=self.target
        # A missing detection is explicitly unsupported; callers retain a nominal plan.
        if obj is None or tar is None:raise ValueError('No supported initial object/target feature')
        desc=self.morphology;side=8*arm
        rgb=desc[5:8];typ=0 if rgb[1]<80/255 else (1 if rgb[0]>205/255 else (2 if desc[3]>=40 else (4 if rgb[1]/max(rgb[0],1e-6)>.73 else 3)))
        identity=np.eye(5)[typ]
        shape=np.r_[desc[2:4],identity]
        if self.cfg.get('feature_encoding')=='centroid':shape=np.empty(0)
        if stage==0:
            xy=obj['xy'] if obj['age']==0 else desc[:2]
            return np.r_[xy,shape,arm] if self.cfg.get('pool_arms') else np.r_[xy,shape]
        # Every later skill uses its own current measured entry and causal target memory.
        # Morphology/color memory identifies the held shape; object absolute xy is omitted.
        return np.r_[tar['xy'],shape,self.state[side:side+3],arm] if self.cfg.get('pool_arms') else np.r_[tar['xy'],shape,self.state[side:side+3]]
    def evidence(self,stage,arm):
        d=self.last_detection;obj=d['object'];tar=self.target
        relation='unknown';distance=None
        if obj is not None and tar is not None:
            distance=float(np.linalg.norm(obj['bottom']-tar['xy']))
            if self.object is not None and self.object['age']==0:
                relation='supported_overlap' if distance<=self.cfg['overlap_px'] else 'separated'
        return {'task_effect':relation,'object_target_pixel_distance':distance,'target_age':None if tar is None else tar['age'],'object_age':None if self.object is None else self.object['age'],'measured_gripper':float(self.state[arm*8+7]),'physical_success':'unknown'}

class Policy:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.meta=json.loads((self.bundle/'model.json').read_text());self.data=np.load(self.bundle/'parameters.npz',allow_pickle=False);self.reset()
    def reset(self):
        self.issued=0;self.issued_grip_min=np.ones(2);self.closed_gripper_reference=None;self.stage=0;self.arm=None;self.stage_start=0;self.plan=None;self.last_issued=None;self.entry_log=[];self.transitions=[];self.features=FeatureState(self.meta['feature_config'],self.meta['variant']);self.done=False;self.terminal_reason=None;self.hold_state=None;self.replans=0;self.debug={}
    def _model(self,stage,arm,x):
        key=f's{stage}a{arm}_';mean=self.data[key+'mean'];scale=self.data[key+'scale'];z=(x-mean)/scale
        support=float(np.min(np.linalg.norm((self.data[key+'x']-mean)/scale-z,axis=1)))
        kind=self.meta['method'];coef=self.data[key+'coef'];v=np.r_[1,z]@coef
        if kind in ('nearest','hybrid'):
            dist=np.linalg.norm(((self.data[key+'x']-mean)/scale-z),axis=1);idx=int(np.argmin(dist));near=self.data[key+'y'][idx]
            if kind=='nearest':v=near.copy()
            else:v=(1-self.meta['blend'])*v+self.meta['blend']*near
        duration=int(np.clip(np.round(v[4]/16)*16,self.meta['duration_min'][stage],self.meta['duration_max'][stage]))
        anchors=np.maximum.accumulate(np.maximum(v[:5],0));anchors[0]=0;anchors*=duration/max(anchors[-1],1);self.anchor_times=anchors
        path=normalized(v[5:].reshape(self.meta['knots'],16))
        if self.meta['feature_config'].get('pool_arms') and arm==0:path=path[:,np.r_[np.arange(8,16),np.arange(8)]]
        return path,duration,support
    def _enter(self,state):
        x=self.features.vector(self.stage,self.arm);path,duration,support=self._model(self.stage,self.arm,x)
        side=self.arm*8
        # Preserve the object-to-gripper transform by starting later skills at the
        # actual entry pose, then fading only the small demonstrated entry residual.
        delta=state[XYZ]-path[0,XYZ]
        for j in range(len(path)):
            path[j,XYZ]+=delta*max(0,1-j/(len(path)-1))
        if self.stage==1:self.closed_gripper_reference=float(min(state[side+7],self.issued_grip_min[self.arm]))
        self.plan=path;self.duration=duration;self.support=support;self.stage_start=self.issued
        if support>self.meta['support_radius'][f's{self.stage}a{self.arm}_']:
            self.done=True;self.terminal_reason='unsupported_causal_entry';self.hold_state=state.copy()
        self.entry_log.append({'stage':self.stage,'issued':self.issued,'feature':x.tolist(),'target_age':self.features.target['age'],'object_age':self.features.object['age'],'support_distance':support})
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive horizon required')
        rgb=observation.rgb;state=physical_state(observation.robot_state)
        if rgb is None or state.shape!=(16,):raise ValueError('Current RGB and measured RAW16 are required')
        self.features.update(rgb,state,self.issued,self.stage)
        if self.arm is None and (self.features.object is None or self.features.target is None):
            self.debug={'skill':'await_initial_evidence','issued_count':self.issued,'task_effect':'unknown','physical_success':'unknown'}
            return np.repeat(state[None],horizon,axis=0).astype(np.float32)
        if self.arm is None:
            ox=self.features.object['xy'][0] if self.features.object else 160
            self.arm=int(ox>=self.meta['arm_pixel_threshold'])
        effect=self.features.evidence(self.stage,self.arm)
        if self.terminal_reason=='unsupported_causal_entry':
            # No skill motion was issued from this entry. Reliable reacquisition
            # may make the same invocation applicable; never restart executed work.
            x=self.features.vector(self.stage,self.arm);_,_,support=self._model(self.stage,self.arm,x)
            at_entry=np.linalg.norm(state[XYZ]-self.hold_state[XYZ])<=self.meta['attainment_m'][self.stage]
            applicable=self.stage!=1 or state[self.arm*8+7]<=self.meta['grip_closed_max']
            if at_entry and applicable and support<=self.meta['support_radius'][f's{self.stage}a{self.arm}_']:
                self.done=False;self.terminal_reason=None;self.hold_state=None;self.replans+=1;self._enter(state)

        if not self.done and self.plan is not None and self.issued-self.stage_start>=self.duration:
            side=self.arm*8;end=self.plan[-1];error=float(np.linalg.norm(state[side:side+3]-end[side:side+3]));grip=float(state[side+7]);attained=error<=self.meta['attainment_m'][self.stage]
            # Reliable contrary evidence changes the boundary decision. Missing
            # visual evidence remains unknown and permits supported nominal flow.
            failure=(self.stage==1 and effect['task_effect']=='separated' and effect['object_age']==0 and effect['object_target_pixel_distance']>self.meta['feature_config']['failure_separation_px'])
            # The transfer boundary overlaps reopening at the fixed observation
            # cadence, so FIT spans the full gripper range here.
            grip_expected=(grip<=self.meta['grip_closed_max']) if self.stage==0 else (True if self.stage==1 else (grip>=self.meta['grip_open_min']))
            budget_used=self.issued-self.stage_start>=self.duration+self.meta['attainment_budget']
            if failure or (budget_used and not grip_expected):
                self.done=True;self.terminal_reason='unsupported_visible_separation' if failure else 'measured_gripper_effect_not_attained';self.hold_state=state.copy()
                if failure:self.hold_state[side+7]=self.closed_gripper_reference
                self.transitions.append({'stage':self.stage,'issued':self.issued,'outcome':self.terminal_reason,'task_effect':effect['task_effect']})
            elif grip_expected and (attained or budget_used):
                self.transitions.append({'stage':self.stage,'issued':self.issued,'attainment':attained,'gripper_effect':True,'task_effect':effect['task_effect'],'measured_position_error_m':error})
                if self.stage<2:self.stage+=1;self.plan=None
                else:self.done=True;self.terminal_reason='nominal_release_finished_task_success_unknown'
        if self.plan is None:self._enter(state)
        offset=self.issued-self.stage_start
        times=np.interp(np.clip(np.arange(horizon)+offset+1,0,self.duration),self.anchor_times,np.linspace(0,1,5))*(len(self.plan)-1)
        out=np.stack([np.interp(times,np.arange(len(self.plan)),self.plan[:,j]) for j in range(16)],axis=1)
        # The transfer template includes reopening before its snapped boundary.
        # Decide on reliable contrary placement evidence before issuing ANY such
        # prefix. Unfinished supported motion may continue with the prior closed
        # target; unknown/occluded evidence leaves the nominal template unchanged.
        failure=(self.stage==1 and effect['task_effect']=='separated' and effect['object_age']==0 and effect['object_target_pixel_distance']>self.meta['feature_config']['failure_separation_px'])
        if failure and self.hold_state is None:
            side=self.arm*8;closed=self.closed_gripper_reference
            opening=bool(np.any(out[:,side+7]>np.nextafter(np.float32(closed),np.float32(np.inf))))
            if opening:
                out[:,side+7]=np.minimum(out[:,side+7],closed)
                self.transitions.append({'stage':1,'issued':self.issued,'outcome':'reopening_veto_before_issue','task_effect':effect['task_effect'],'held_gripper_target':closed})
                error=float(np.linalg.norm(state[side:side+3]-self.plan[-1,side:side+3]))
                if error<=self.meta['attainment_m'][1]:
                    self.done=True;self.terminal_reason='unsupported_visible_separation';self.hold_state=state.copy();self.hold_state[side+7]=closed
        # Unused arm remains at its measured entry pose; fitted paths already do so.
        if self.hold_state is not None:out=np.repeat(self.hold_state[None],horizon,axis=0)
        out=normalized(out).astype(np.float32)
        self.debug={'skill':self.stage,'arm':self.arm,'issued_count':self.issued,'skill_issued_count':offset,'planned_duration':self.duration,'supported_distance':self.support,'terminal':self.done,'terminal_reason':self.terminal_reason,'replans':self.replans,'evidence':effect,'entry_provenance':self.entry_log[-1],'transitions':self.transitions[-3:]}
        return out
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued RAW16 required')
        self.last_issued=normalized(a);self.issued_grip_min=np.minimum(self.issued_grip_min,self.last_issued[[7,15]]);self.issued+=1
    def get_debug_state(self):return dict(self.debug)

def load_policy(bundle_dir):return Policy(bundle_dir)
