"""Interpretable, causal bimanual object acquisition and transport policy."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SKILLS = ('approach', 'insert', 'close', 'lift', 'transport', 'settle')

def unit_raw(a):
    a = np.array(a, dtype=float, copy=True)
    for q in (3,11):
        a[...,q:q+4] /= np.maximum(np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True),1e-12)
    a[...,[7,15]] = np.clip(a[...,[7,15]],0,1)
    return a

def qrot(q):
    return Rotation.from_quat(np.asarray(q)[...,[1,2,3,0]])

def rawq(r):
    return r.as_quat()[...,[3,0,1,2]]

def state_features(state,side):
    x=unit_raw(state)[side*8:side*8+8]
    q=x[3:7].copy()
    if q[0]<0: q=-q
    return np.r_[x[:3],q]

def relative_targets(actions,entry,side):
    off=side*8
    rel=(qrot(entry[off+3:off+7]).inv()*qrot(actions[:,off+3:off+7])).as_rotvec()
    return np.c_[actions[:,off:off+3]-entry[off:off+3],rel,actions[:,off+7]]

def absolute_targets(values,entry,side):
    off=side*8
    return np.c_[values[:,:3]+entry[off:off+3],rawq(qrot(entry[off+3:off+7])*Rotation.from_rotvec(values[:,3:6])),np.clip(values[:,6],0,1)]

def resample(values,length):
    values=np.asarray(values)
    old=np.linspace(0,1,len(values)); new=np.linspace(0,1,int(length))
    return np.stack([np.interp(new,old,values[:,j]) for j in range(values.shape[1])],axis=1)

def ridge_predict(params,prefix,x):
    x=np.asarray(x)
    z=(x-params[prefix+'_mean'])/params[prefix+'_scale']
    return np.r_[1.,z]@params[prefix+'_coef']

def detect_objects(rgb,variant='residual'):
    """Two spatial identities, connected silhouettes and explicit crop descriptors."""
    if rgb is None: return [None,None]
    if variant=='hybrid':
        high=detect_objects(rgb,'residual14');low=detect_objects(rgb,'residual7')
        return [a if a is not None else b for a,b in zip(high,low)]
    rgb=np.asarray(rgb)
    h,w=rgb.shape[:2]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    if variant=='saturation':
        mask=((hsv[:,:,1]>42)&(hsv[:,:,2]<250))|((hsv[:,:,2]<145)&(hsv[:,:,1]>12))
    else:
        f=rgb.astype(float);ch=f-f.mean(2,keepdims=True)
        bg=np.median(ch[:,int(w*.1):int(w*.9)],axis=1,keepdims=True)
        residual=np.linalg.norm(ch-bg,axis=2)
        gray=f.mean(2);dark=np.median(gray[:,int(w*.1):int(w*.9)],axis=1,keepdims=True)-gray
        threshold=7 if variant=='residual7' else 14
        mask=(residual>threshold)|(dark>55)
    mask[:, :int(w*.06)]=False; mask[:,int(w*.995):]=False
    mask[int(h*.55):]=False;mask[:10]=False
    mask[:,int(w*.48):int(w*.52)]=False;mask[:,int(w*.94):]=False
    mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
    n,lab,stats,cent=cv2.connectedComponentsWithStats(mask)
    out=[]
    for side in (0,1):
        candidates=[]
        for k in range(1,n):
            x,y,bw,bh,area=stats[k];cx,cy=cent[k]
            if area<100 or bh<20 or bw<7 or bw>95 or (cx<w*.5)!=(side==0):continue
            if bh<bw*.85:continue
            yy,xx=np.where(lab==k)
            bottom=yy>=np.percentile(yy,90)
            base=np.array([np.median(xx[bottom]),np.percentile(yy,98)])
            hist=np.histogram(hsv[yy,xx,0],bins=8,range=(0,180),weights=hsv[yy,xx,1]/255)[0]
            hist=hist/max(hist.sum(),1e-12)
            color=np.mean(rgb[yy,xx],axis=0)/255
            geometry=np.r_[base,cent[k],bw,bh,area/(bw*bh),np.mean(xx)-base[0]]
            patch=cv2.resize(rgb[y:y+bh,x:x+bw],(12,20),interpolation=cv2.INTER_AREA).astype(float)/255
            coarse=cv2.resize(patch,(3,5),interpolation=cv2.INTER_AREA).ravel()
            feature=np.r_[geometry,color,hist,coarse]
            candidates.append(dict(box=[int(x),int(y),int(bw),int(bh)],base=base,feature=feature,hist=hist,area=int(area),confidence=float(min(1.,area/300))))
        out.append(max(candidates,key=lambda ob:ob['area'],default=None))
    return out

class FeatureState:
    def __init__(self,calibration):
        self.calibration=calibration
        self.objects=[None,None]; self.current=[None,None]
        self.age=[0,0]; self.source_valid=[False,False]
        self.decisions=0; self.rejected=[0,0]; self.effects=['unknown','unknown']
        self.grasp_height=[None,None]
        self.effect_age=[None,None]
        self.pending=[None,None];self.sources=[None,None]

    def update(self,rgb,state,skill):
        self.decisions+=1
        self.effect_age=[None if age is None else age+1 for age in self.effect_age]
        if skill>=3:self.source_valid=[False,False]
        if skill in (2,3):
            for side in (0,1):
                if self.grasp_height[side] is None:self.grasp_height[side]=float(state[side*8+2])
        detected=detect_objects(rgb,self.calibration['detector'])
        for side,ob in enumerate(detected):
            self.age[side]+=1; self.current[side]=None
            old=self.objects[side]
            if ob is None:continue
            if old is None:
                self.objects[side]=ob;self.age[side]=0;self.source_valid[side]=True;self.current[side]=ob
                self.sources[side]='current_detection'
                continue
            hist_distance=float(np.linalg.norm(ob['hist']-old['hist']))
            if hist_distance>self.calibration['hist_threshold']:
                self.rejected[side]+=1;continue
            self.current[side]=ob
            movement=float(np.linalg.norm(ob['base']-old['base']))
            size_ratio=ob['area']/max(old['area'],1)
            shape_consistent=self.calibration['area_ratio_min']<=size_ratio<=self.calibration['area_ratio_max']
            if skill<2 and movement<=self.calibration['stationary_update_px'] and shape_consistent:
                # Refresh reliable unchanged table geometry, including actual new image evidence.
                self.objects[side]=ob;self.age[side]=0;self.source_valid[side]=True
                self.pending[side]=None;self.sources[side]='current_consistent_detection'
            elif skill<2 and shape_consistent:
                pending=self.pending[side]
                if pending is not None and np.linalg.norm(pending['base']-ob['base'])<=self.calibration['stationary_update_px']:
                    # Two consistent observations can supersede a formerly reliable
                    # location. Active trajectories are not blindly restarted.
                    self.objects[side]=ob;self.age[side]=0;self.source_valid[side]=True
                    self.pending[side]=None;self.sources[side]='repeated_contradictory_detection'
                else:self.pending[side]=ob
            elif skill>=3:
                self.source_valid[side]=False
                lifted=self.grasp_height[side] is not None and state[side*8+2]-self.grasp_height[side]>=self.calibration['effect_lift_m']
                if movement>self.calibration['effect_motion_px'] and state[side*8+7]<.15 and lifted:
                    self.effects[side]='source_region_movement_observed';self.effect_age[side]=0
                elif movement<self.calibration['stationary_update_px']:
                    self.effects[side]='unknown_occlusion_or_stationary';self.effect_age[side]=0
        return self

    def summary(self):
        return dict(age_decisions=self.age,source_geometry_valid=self.source_valid,rejected=self.rejected,
                    current_detection=[ob is not None for ob in self.current],effects=self.effects,effect_age_decisions=self.effect_age,sources=self.sources)

class Policy:
    def __init__(self,params,structure):
        self.params=params;self.structure=structure;self.reset()

    def reset(self):
        self.features=FeatureState(self.structure['feature_calibration'])
        self.skill=0;self.plan=None;self.progress=0;self.issued_count=0
        self.history=[];self.entry=None;self.contact=None;self.debug={}
        self.transitions=[];self.wait_reason=None;self.predictions=0
        self.support=[]
        self.status='active';self.unsupported_reason=None;self.unsupported_hold=None
        self.invocation_start_issued=0;self.last_progress_issued=0;self.best_attainment_metric=None
        self.advance_issued=True

    def _contact(self):
        contacts=[]
        for side,ob in enumerate(self.features.objects):
            prefix=f'vision_{side}'
            indices=self.params[prefix+'_indices'].astype(int)
            x=ob['feature'][indices]
            pose=ridge_predict(self.params,prefix,x)
            z=(x-self.params[prefix+'_mean'])/self.params[prefix+'_scale']
            nearest=float(np.min(np.linalg.norm(self.params[prefix+'_training_z']-z,axis=1)))
            self.support.append(dict(side=side,nearest_standardized_feature_distance=nearest,
                outside_fit_support=nearest>float(self.params[prefix+'_support_radius'])))
            q=pose[3:7];q/=max(np.linalg.norm(q),1e-12)
            contacts.append(np.r_[pose[:3],q])
        return contacts

    def _duration(self,state):
        if self.skill==0:
            d=np.r_[self.contact[0][:3],self.contact[1][:3]]
            length=ridge_predict(self.params,'duration_0',d)[0]
        elif self.skill==4:
            goal=self.params['terminal_xyz']
            dist=[np.linalg.norm(state[i*8:i*8+3]-goal[i]) for i in (0,1)]
            length=ridge_predict(self.params,'duration_4',np.r_[dist,max(dist)])[0]
        else:length=float(self.params['duration_fixed'][self.skill])
        limits=self.params['duration_bounds'][self.skill]
        return int(np.clip(round(float(length)),limits[0],limits[1]))

    def _make_plan(self,state):
        self.entry=state.copy()
        if self.contact is None or self.skill==1:
            # Valid new insertion invocation consumes accepted current/memorized
            # geometry; no in-flight trajectory is regenerated for image jitter.
            self.support=[];self.contact=self._contact()
        length=self._duration(state)
        parts=[]
        for side in (0,1):
            x=self.contact[side] if self.skill==0 else state_features(state,side)
            values=ridge_predict(self.params,f'motion_{self.skill}_{side}',x).reshape(-1,7)
            values=resample(values,length)
            # A causal entry anchor eliminates discontinuous first targets after a boundary.
            anchor=np.r_[np.zeros(6),state[side*8+7]]
            delta=values[0]-anchor
            taper=np.maximum(0,1-np.arange(length)/max(1,min(4,length-1)))[:,None]
            values=values-taper*delta
            parts.append(absolute_targets(values,state,side))
        self.plan=unit_raw(np.c_[parts[0],parts[1]])
        if self.skill in (0,1):
            for side in (0,1):
                off=side*8;contact=self.contact[side];cr=qrot(contact[3:7])
                if self.skill==0:
                    target=contact.copy()
                    target[:3]-=cr.apply(self.params['pregrasp_local_offset'][side])
                    target[3:7]=rawq(cr*Rotation.from_rotvec(self.params['pregrasp_relative_rotation'][side]))
                    weight=np.linspace(0,1,length);weight=weight*weight*(3-2*weight)
                    self.plan[:,off:off+3]+=weight[:,None]*(target[:3]-self.plan[-1,off:off+3])
                    r=qrot(self.plan[:,off+3:off+7]);delta=(r[-1].inv()*qrot(target[3:7])).as_rotvec()
                    self.plan[:,off+3:off+7]=rawq(r*Rotation.from_rotvec(weight[:,None]*delta))
                else:
                    er=qrot(state[off+3:off+7]);target=er.inv().apply(contact[:3]-state[off:off+3])
                    rv=(er.inv()*cr).as_rotvec();profile=resample(self.params['insert_profile'][side,:,None],length)[:,0]
                    residual=resample(self.params['insert_xyz_residual'][side],length)
                    rres=resample(self.params['insert_rot_residual'][side],length)
                    self.plan[:,off:off+3]=state[off:off+3]+er.apply(profile[:,None]*target+residual)
                    self.plan[:,off+3:off+7]=rawq(er*Rotation.from_rotvec(profile[:,None]*rv+rres))
                    self.plan[:,off+7]=1.
            self.plan=unit_raw(self.plan)
        self.progress=0
        self.invocation_start_issued=self.issued_count
        self.last_progress_issued=self.issued_count;self.best_attainment_metric=None

    def _unsupported(self,state,reason):
        self.status='unsupported';self.unsupported_reason=reason
        self.unsupported_hold=state.copy();self.wait_reason=reason

    def _debug(self,state):
        exhausted=self.plan is not None and self.progress>=len(self.plan)
        pos,angle=self._attainment(state) if self.plan is not None else (None,None)
        closed=bool(np.max(state[[7,15]])<self.structure['completion']['closed_gripper_threshold'])
        measured=bool(exhausted and pos<=self.structure['completion']['position_tolerance_m'] and angle<=self.structure['completion']['rotation_tolerance_rad'])
        final_hold=bool(self.status=='active' and self.skill==5 and measured and closed)
        return dict(skill=SKILLS[self.skill] if self.plan is not None else 'observe',skill_index=self.skill,
            progress=self.progress,planned_actions=len(self.plan) if self.plan is not None else 0,
            issued_count=self.issued_count,predictions=self.predictions,status=self.status,
            unsupported_reason=self.unsupported_reason,wait_reason=self.wait_reason,
            measured_position_error_m=pos,measured_rotation_error_rad=angle,
            trajectory_exhausted=bool(exhausted),measured_pose_attained=measured,
            measured_closed_grippers=closed,measured_final_hold_attained=final_hold,terminal=final_hold,
            task_completion='unknown',task_effect='unknown',
            source_region_movement=list(self.features.effects),features=self.features.summary(),
            transition_count=len(self.transitions),visual_support=self.support,
            invocation_issued=self.issued_count-self.invocation_start_issued,
            native_actions_since_measured_progress=self.issued_count-self.last_progress_issued)

    def _attainment(self,state):
        target=self.plan[-1]
        pos=max(float(np.linalg.norm(state[i:i+3]-target[i:i+3])) for i in (0,8))
        angle=max(float((qrot(target[i:i+4]).inv()*qrot(state[i:i+4])).magnitude()) for i in (3,11))
        return pos,angle

    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        current=getattr(observation,'robot_state',None)
        if current is None:raise ValueError('current measured RAW16 is required')
        state=unit_raw(current)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('invalid measured RAW16')
        self.predictions+=1
        self.advance_issued=True
        self.features.update(observation.rgb,state,self.skill)
        if self.status=='unsupported':
            self.advance_issued=False
            self.debug=self._debug(state)
            return np.repeat(self.unsupported_hold[None],horizon,axis=0).astype('float32')
        # Strong opening invalidates the demonstrated post-close invocation.
        # Hold the current measured configuration; never transport then reclose.
        if self.skill>=3 and np.max(state[[7,15]])>=self.structure['completion']['strong_open_threshold']:
            self._unsupported(state,'measured_gripper_open_after_acquisition')
            self.advance_issued=False
            self.debug=self._debug(state)
            return np.repeat(self.unsupported_hold[None],horizon,axis=0).astype('float32')
        if self.skill>=3 and np.max(state[[7,15]])>=self.structure['completion']['closed_gripper_threshold']:
            self.wait_reason='measured_hold_ambiguous';self.advance_issued=False
            if self.issued_count-self.invocation_start_issued>=self.structure['execution_budgets']['phase_total_native'][self.skill]:
                self._unsupported(state,'bounded_unconfirmed_hold')
            self.debug=self._debug(state)
            return np.repeat(state[None],horizon,axis=0).astype('float32')
        if self.plan is None:
            if any(x is None for x in self.features.objects):
                self.wait_reason='awaiting_two_reliable_object_detections'
                if self.issued_count>=self.structure['execution_budgets']['initial_missing_native']:
                    self._unsupported(state,'initial_visual_evidence_unavailable')
                self.debug=self._debug(state)
                return np.repeat(state[None],horizon,axis=0).astype('float32')
            self._make_plan(state)
        elif self.progress>=len(self.plan):
            pos,angle=self._attainment(state)
            pos_tol=self.structure['completion']['position_tolerance_m']
            angle_tol=self.structure['completion']['rotation_tolerance_rad']
            grip_ok=self.skill<2 or bool(np.max(state[[7,15]])<self.structure['completion']['closed_gripper_threshold'])
            if pos<=pos_tol and angle<=angle_tol and grip_ok:
                if self.skill<len(SKILLS)-1:
                    self.transitions.append(dict(from_skill=SKILLS[self.skill],issued=self.issued_count,
                        position_error_m=pos,rotation_error_rad=angle,source_region_movement=list(self.features.effects)))
                    self.skill+=1;self._make_plan(state)
                self.wait_reason=None
            else:
                self.wait_reason='continue_unfinished_attainment' if grip_ok else 'continue_gripper_closure'
                metric=pos+.1*angle
                if self.best_attainment_metric is None or metric<self.best_attainment_metric-.002:
                    self.best_attainment_metric=metric;self.last_progress_issued=self.issued_count
                limits=self.structure['execution_budgets']
                total=self.issued_count-self.invocation_start_issued
                stale=self.issued_count-self.last_progress_issued
                if total>=limits['phase_total_native'][self.skill] or stale>=limits['phase_no_progress_native'][self.skill]:
                    self._unsupported(state,'bounded_nonattainment_'+SKILLS[self.skill])
        ix=np.minimum(self.progress+np.arange(horizon),len(self.plan)-1)
        actions=unit_raw(self.plan[ix]).astype('float32') if self.status=='active' else np.repeat(self.unsupported_hold[None],horizon,axis=0).astype('float32')
        self.debug=self._debug(state)
        return actions

    def on_action_issued(self,action):
        action=unit_raw(action)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('invalid issued action')
        self.history.append(action.copy())
        if len(self.history)>64:self.history.pop(0)
        self.issued_count+=1
        if self.plan is not None and self.advance_issued and self.status=='active':self.progress=min(self.progress+1,len(self.plan))

    def get_debug_state(self):return dict(self.debug)

def load_policy(bundle_dir):
    root=Path(bundle_dir)
    manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch: '+name)
    data=np.load(root/'parameters.npz',allow_pickle=False)
    return Policy({k:data[k] for k in data.files},json.loads((root/'task_structure.json').read_text()))
