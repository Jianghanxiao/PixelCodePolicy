"""Causal color-geometry skill policy, fitted only from authorized demonstrations."""
from pathlib import Path
import json
import numpy as np
import cv2

COLORS = ('red','green','blue')

def canonical(state):
    a = np.asarray(state, dtype=np.float64).copy()
    if a.shape != (16,) or not np.isfinite(a).all():
        raise ValueError('Current measured RAW16 state is required')
    for q in (3,11):
        n=np.linalg.norm(a[q:q+4])
        if n<1e-9: raise ValueError('Zero measured quaternion')
        a[q:q+4]/=n
        if a[q]<0:a[q:q+4]*=-1
    a[[7,15]]=np.clip(a[[7,15]],0,1)
    return a

def normalize_actions(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for q in (3,11):
        n=np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True)
        a[...,q:q+4]/=np.maximum(n,1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a.astype(np.float32)

def quaternion_slerp(start, end, fractions):
    start=np.asarray(start,float);end=np.asarray(end,float)
    start=start/np.linalg.norm(start);end=end/np.linalg.norm(end)
    dot=float(np.dot(start,end))
    if dot<0:end=-end;dot=-dot
    t=np.asarray(fractions,float)[:,None]
    if dot>.9995:out=start[None]*(1-t)+end[None]*t
    else:
        angle=np.arccos(np.clip(dot,-1,1));out=(np.sin((1-t)*angle)*start+np.sin(t*angle)*end)/np.sin(angle)
    return out/np.linalg.norm(out,axis=1,keepdims=True)

def adapt_entry(plan, state, approach_samples):
    """Only empty-hand approach changes; grasp/carry/release remain one reference."""
    out=np.asarray(plan,float).copy();n=min(max(2,int(approach_samples)),len(out))
    out[:n,[0,1,2,8,9,10]]+=np.linspace(1,0,n)[:,None]*(state[[0,1,2,8,9,10]]-out[0,[0,1,2,8,9,10]])
    for q in (3,11):out[:n,q:q+4]=quaternion_slerp(state[q:q+4],out[n-1,q:q+4],np.linspace(0,1,n))
    return normalize_actions(out)

def extract(rgb, mode='shape'):
    """Use declared RGB order. Dominant saturated color and component geometry."""
    a=np.asarray(rgb)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8:raise ValueError('Current uint8 HWC RGB is required')
    h,w=a.shape[:2]; f=a.astype(np.float32)
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV);hh,ss,vv=cv2.split(hsv)
    hues=[(hh<12)|(hh>168),(hh>=40)&(hh<=90),(hh>=100)&(hh<=140)]
    detections=[]
    for color in range(3):
        others=np.max(f[:,:,[j for j in range(3) if j!=color]],axis=2)
        mask=(hues[color]&(ss>145)&(vv>85)).astype(np.uint8)
        n,lab,stats,cent=cv2.connectedComponentsWithStats(mask,8)
        candidates=[]
        for j in range(1,n):
            x,y,bw,bh,area=stats[j]
            if area>=8 and y>h*.22:
                candidates.append((int(area),j))
        if not candidates:detections.append(None);continue
        candidates.sort(reverse=True);area,j=candidates[0]
        m=(lab==j).astype(np.uint8); yy,xx=np.nonzero(m);u,v=cent[j]
        x,y,bw,bh,_=stats[j]; moments=cv2.moments(m)
        scale=max(area,1.)
        geom=[u/w,v/h,bw/w,bh/h,area/(w*h),moments['mu20']/scale**2,moments['mu02']/scale**2,moments['mu11']/scale**2]
        contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv2.contourArea)
        dense=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        points=max(dense,key=cv2.contourArea).reshape(-1,2).astype(float)
        hull=cv2.convexHull(contour);polygon=cv2.approxPolyDP(hull,1.,True).reshape(-1,2)
        edge=np.roll(polygon,-1,axis=0)-polygon;length=np.linalg.norm(edge,axis=1)
        valid=(np.abs(edge[:,0])>1)&~((polygon[:,0]>=w-2)&(np.roll(polygon[:,0],-1)>=w-2))&~((polygon[:,0]<=1)&(np.roll(polygon[:,0],-1)<=1))
        choices=np.flatnonzero(valid);jj=int(max(choices,key=lambda x:length[x])) if len(choices) else int(np.argmax(length))
        tangent=edge[jj].astype(float);relative=points-polygon[jj]
        den=max(length[jj],1e-8);projection=(relative@tangent)/den**2
        distance=np.abs(relative[:,0]*tangent[1]-relative[:,1]*tangent[0])/den
        support=(projection>.05)&(projection<.95)&(distance<1.4)
        if support.sum()>=8:
            vx,vy,_,_=cv2.fitLine(points[support].astype(np.float32),cv2.DIST_L2,0,.01,.01).reshape(-1);tangent=np.array([vx,vy],float)
        tangent/=max(np.linalg.norm(tangent),1e-8)
        rect=cv2.minAreaRect(contour)
        angle=np.deg2rad(rect[2]); geom.extend([np.cos(4*angle),np.sin(4*angle)])
        for q in (.12,.25,.5,.75,.88):
            row=int(round(np.quantile(yy,q))); xs=xx[yy==row]
            if len(xs):geom.extend([(float(xs.min())-u)/max(bw,1),(float(xs.max())-u)/max(bw,1)])
            else:geom.extend([0.,0.])
        geom[-2:]=tangent.tolist()
        purity=float(np.mean((f[:,:,color][m>0]-others[m>0])/255))
        detections.append({'value':np.asarray(geom,dtype=float),'area':float(area),'purity':purity,'second_ratio':candidates[1][0]/area if len(candidates)>1 else 0.,'center':[float(u/w),float(v/h)]})
    return detections

class FeatureState:
    def __init__(self,config):self.config=config;self.reset()
    def reset(self):
        self.items=[None,None,None];self.tick=0;self.pending=[None,None,None];self.observed=[None,None,None];self.reference_area=[None,None,None];self.source_invalid=[False]*3
    def update(self,rgb,issued,active=None):
        dets=extract(rgb)
        self.observed=[None,None,None]
        for k,d in enumerate(dets):
            old=self.items[k]
            if old is not None:
                old['age']=int(issued-old['issued']);old['fresh']=False
            if d is None:continue
            cfg=self.config
            if d['area']>=cfg['layer_min_area'][k] and d['purity']>=cfg['min_layer_purity'][k] and d['second_ratio']<=cfg['max_second_ratio']:
                self.observed[k]=dict(value=d['value'].copy(),fresh=True,confidence=d['purity'],area=d['area'],purity=d['purity'],second_ratio=d['second_ratio'])
            source_geometry=active is None or k>=active
            reference=self.reference_area[k]
            source_ok=(not source_geometry or reference is None or d['area']>=.9*reference)
            valid=source_ok and (d['area']>=cfg['min_area'][k] and d['area']<=cfg['max_area'][k] and d['purity']>=cfg['min_purity'][k] and d['second_ratio']<=cfg['max_second_ratio'])
            if not valid:continue
            value=d['value'].copy()
            if 'pixel_to_grasp' in cfg:
                u,v=value[:2];b=np.asarray(cfg['pixel_to_grasp']);J=np.array([b[1]+2*u*b[3]+v*b[4],b[2]+u*b[4]+2*v*b[5]]).T
                direction=J@(value[18:20]/np.array([320.,240.]));theta=np.arctan2(direction[1],direction[0])+cfg['angle_offset_rad'];value[8:10]=[np.cos(4*theta),np.sin(4*theta)]
            if source_geometry and reference is None:self.reference_area[k]=d['area']
            delta=0 if old is None else float(np.linalg.norm(value[:2]-old['value'][:2]))
            stationary= k!=active
            if old is not None and stationary and delta>cfg['stationary_jump']:
                pending=self.pending[k]
                if pending is None or np.linalg.norm(value[:2]-pending[:2])>cfg['stationary_jump']:
                    self.pending[k]=value.copy();old['contradiction']='new_geometry_pending';continue
            self.items[k]={'value':value.copy(),'issued':int(issued),'age':0,'fresh':True,'valid':True,'source':'current_head_rgb','confidence':float(min(1,d['area']/max(cfg['reference_area'][k],1))*d['purity']),'contradiction':None,'source_valid':bool(source_geometry and not self.source_invalid[k]),'geometry_role':('interaction_observation' if self.source_invalid[k] else 'source_observation') if source_geometry else 'placed_layer_observation'}
            self.pending[k]=None
        self.tick+=1
        return self
    def vector(self,k,state,mode):
        own=self.items[k]
        if own is None:raise ValueError('Unsupported invocation: source geometry is absent')
        v=own['value']
        base=self.items[0]
        target=np.asarray(self.config['expected_centers'][max(0,k-1)],float) if base is None else base['value'][:2]
        n={'center':2,'box':8,'shape':20}[mode]
        return np.r_[v[:n],target,state[[0,1,2,8,9,10]]]
    def debug(self):
        return [None if x is None else {'center':x['value'][:2].tolist(),'age_issued':x['age'],'fresh':x['fresh'],'valid':x['valid'],'source':x['source'],'confidence':x['confidence'],'contradiction':x['contradiction'],'source_valid':x.get('source_valid',True),'geometry_role':x.get('geometry_role','source_observation')} for x in self.items]

def interpolate_curve(curve,durations):
    # Curves contain 17 samples per aligned interval, sharing boundary samples.
    rows=[]
    for j,d in enumerate(durations):
        local=curve[j*16:j*16+17]
        d=max(1,int(round(float(d))))
        grid=np.arange(d)/d*16
        lo=np.minimum(grid.astype(int),15);frac=grid-lo
        rows.append(local[lo]*(1-frac[:,None])+local[lo+1]*frac[:,None])
    return normalize_actions(np.vstack(rows))

class Policy:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir)
        self.config=json.loads((self.bundle_dir/'task_model.json').read_text())
        self.params=np.load(self.bundle_dir/'parameters.npz',allow_pickle=False)
        self.reset()
    def reset(self):
        self.features=FeatureState(self.config['features']);self.issued=0;self.skill=0;self.local_issued=0
        self.plan=None;self.last_issued=None;self.pending=[];self.effect_log=[];self.current_state=None;self.entry=None;self.last_retrieval=None
        self.history=[];self.terminal=False;self.last_transition='reset';self.verified=[False]*3;self.release_attained=[False]*3;self.plan_generation=0
        self.applicability_reason=None;self.measured_progress=0;self.attained=False;self.goal_status='in_progress';self.boundary_wait=False;self.attainment_latched=False;self.effect_latched='unknown'
    def _source_supported(self,k):
        item=self.features.items[k]
        if item is None:return False,'missing_source_geometry'
        if not item.get('source_valid',True):return False,'source_geometry_invalidated_by_interaction'
        bounds=np.asarray(self.config['source_support'][k])
        if np.any(item['value'][:2]<bounds[0]) or np.any(item['value'][:2]>bounds[1]):return False,'source_outside_demonstrated_support'
        return True,'supported_current_or_historical_source'
    def _applicable(self,k,state):
        ok,reason=self._source_supported(k)
        if not ok:return False,reason
        for prior in range(k):
            if self._effect(prior,state)=='contradicted':return False,'reliable_prior_effect_contradiction'
            if not self.release_attained[prior] and not self.verified[prior]:return False,'prior_placement_not_yet_executed'
        return True,reason
    def _role(self,k):
        item=self.features.items[k]
        if item is None:raise ValueError('No source geometry for arm selection')
        return int(item['value'][0]>=self.config['role_u_threshold'])
    def _make_plan(self,state):
        k=self.skill
        supported,reason=self._source_supported(k)
        if not supported:raise ValueError(reason)
        role=self._role(k); key=f's{k}_r{role}'
        mode=self.config['controller']['feature_mode'];x=self.features.vector(k,state,mode)
        center=self.params[key+'_xmean'];scale=self.params[key+'_xscale'];z=(x-center)/scale
        b=np.r_[1,z]; curve=(b@self.params[key+'_coef']).reshape(-1,16)
        durations=b@self.params[key+'_duration_coef']
        # Duration support is observed segment support, not an episode command cap.
        durations=np.maximum(1,np.minimum(np.maximum(durations,self.params[key+'_duration_min']),self.params[key+'_duration_max']))
        durations=np.maximum(1,np.round(durations)).astype(int)
        rounded=max(16,int(np.ceil(np.sum(durations)/16))*16)
        if durations[-1]+rounded-int(np.sum(durations))<1:rounded+=16
        durations[-1]+=rounded-int(np.sum(durations))
        if self.config['controller']['method']=='hybrid':
            item=self.features.items[k]
            raw=item['value']
            f=raw[[0,1,8,9]];bank=self.params[key+'_shape_raw']
            dist=np.sum((bank[:,2:]-f[2:])**2,axis=1)+.1*np.sum(((bank[:,:2]-f[:2])/.3)**2,axis=1)
            j=int(np.argmin(dist));q=3+role*8
            curve[:,q:q+4]=self.params[key+'_train_y'][j,:,q:q+4]
            self.last_retrieval=int(self.params[key+'_ids'][j])
        if self.config['controller']['method']=='nearest':
            dist=np.mean((self.params[key+'_train_x']-z)**2,axis=1);j=int(np.argmin(dist))
            curve=self.params[key+'_train_y'][j].copy();durations=self.params[key+'_train_duration'][j];self.last_retrieval=int(self.params[key+'_ids'][j])
        self.plan=interpolate_curve(curve,durations)
        self.plan=adapt_entry(self.plan,state,durations[0])
        self.plan=normalize_actions(self.plan);self.entry={'issued':self.issued,'features':x.tolist(),'role':role,'source_ages':[None if f is None else f['age'] for f in self.features.items]}
        self.local_issued=0;self.plan_generation+=1;self.attainment_latched=False;self.effect_latched='unknown'
    def _visible_for_phase(self,k,phase):
        item=self.features.observed[k]
        if item is None:return None
        model=self.config['effect_models'][phase]['colors'][str(k)]
        if item['area']<model['min_area'] or item['purity']<model['min_purity']:return None
        return item
    def _scene_phase(self):
        for phase in (2,1,0):
            scene=self.config['effect_models'][phase];matched=True
            for k in range(phase+1):
                item=self._visible_for_phase(k,phase);m=scene['colors'][str(k)]
                if item is None or np.any(np.abs(item['value'][:2]-m['center'])>np.asarray(m['tolerance'])):matched=False;break
            if matched:return phase
        return None
    def _effect(self,k,state,phase=None):
        if phase is None:
            visible_phase=self._scene_phase()
            phase=visible_phase if visible_phase is not None and visible_phase>=k else max(k,self.skill-1)
        model=self.config['effect_models'][phase];item=self._visible_for_phase(k,phase)
        if item is None:return 'unknown'
        role=0 if self.entry is None else self.entry['role']
        released=(k<self.skill and self.release_attained[k]) or state[7+role*8]>.8
        if not released:return 'unknown'
        calibration=model['colors'][str(k)];ratio=np.abs(item['value'][:2]-calibration['center'])/np.asarray(calibration['tolerance'])
        if np.any(ratio>2):return 'contradicted'
        if np.any(ratio>1):return 'unknown'
        if k>0:
            lower=self._visible_for_phase(k-1,phase)
            if lower is None:return 'unknown'
            delta=lower['value'][:2]-item['value'][:2];relation=model['relations'][str(k)]
            lo=np.asarray(relation['minimum']);hi=np.asarray(relation['maximum']);margin=np.asarray(relation['measurement_margin'])
            if np.any(delta<lo-margin) or np.any(delta>hi+margin):return 'contradicted'
            if np.any(delta<lo) or np.any(delta>hi):return 'unknown'
        return 'verified'
    def _boundary(self,state):
        effect=self._effect(self.skill,state)
        if effect=='unknown' and self.effect_latched=='verified':effect='verified'
        if effect=='contradicted':
            self.verified[self.skill]=False;self.boundary_wait=True;self.applicability_reason='reliable_task_effect_contradiction';self.last_transition='unsupported_dependent_invocation';return False
        if self.skill<2:
            self.release_attained[self.skill]=bool(state[7+self.entry['role']*8]>.8)
            ok,reason=self._applicable(self.skill+1,state)
            if not ok:self.boundary_wait=True;self.applicability_reason=reason;self.last_transition='unsupported_dependent_invocation';return False
        self.applicability_reason=None
        self.effect_log.append({'skill':self.skill,'issued':self.issued,'effect':effect,'measured_grippers':state[[7,15]].tolist()})
        self.verified[self.skill]=effect=='verified'
        self.release_attained[self.skill]=bool(state[7+self.entry['role']*8]>.8)
        # Demonstrations show one successful invocation per object. No unsupported
        # failure-recovery motion is synthesized. Unknown visibility never gates it.
        self.last_transition='advance_'+effect
        if self.skill<2:
            self.skill+=1;self.plan=None;self._make_plan(state)
        else:
            self.terminal=True
            self.goal_status='verified' if all(self.verified) else ('contradicted' if effect=='contradicted' else 'unknown')
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        rgb=observation.rgb;state=canonical(observation.robot_state);self.current_state=state.copy()
        self.features.update(rgb,self.issued,self.skill)
        if self.entry is not None:
            for k in range(self.skill):
                evidence=self._effect(k,state)
                if evidence=='verified':self.verified[k]=True
                elif evidence=='contradicted':self.verified[k]=False
        if self.plan is None:
            ok,reason=self._applicable(self.skill,state)
            if not ok:
                self.applicability_reason=reason;self.last_transition='unsupported_invocation';self.boundary_wait=True;self.pending=[state.copy() for _ in range(horizon)]
                return normalize_actions(np.repeat(state[None],horizon,axis=0))
            self.applicability_reason=None;self._make_plan(state)
        delta=np.linalg.norm(self.plan[:,[0,1,2,8,9,10]]-state[[0,1,2,8,9,10]],axis=1)
        self.measured_progress=int(np.argmin(delta))
        enderr=float(delta[-1]);self.attained=enderr<=self.config['attainment_xyz_tolerance']
        self.boundary_wait=False
        current_effect=self._effect(self.skill,state)
        if self.local_issued>=max(0,len(self.plan)-32) and state[7+self.entry['role']*8]>.8:
            self.attainment_latched=self.attainment_latched or self.attained
            if current_effect!='unknown':self.effect_latched=current_effect
        if self.local_issued>=len(self.plan) and not self.terminal:
            effect=self._effect(self.skill,state)
            if effect=='contradicted':self.boundary_wait=True;self.applicability_reason='reliable_task_effect_contradiction';self.last_transition='unsupported_dependent_invocation'
            elif self.attainment_latched or (self.attained and state[7+self.entry['role']*8]>.8) or effect=='verified' or self.effect_latched=='verified':self._boundary(state)
            else:self.boundary_wait=True;self.last_transition='continue_unattained_withdrawal'
        if self.terminal:
            final_effect=self._effect(2,state)
            for k in range(3):
                evidence=self._effect(k,state)
                if evidence=='verified':self.verified[k]=True
                elif evidence=='contradicted':self.verified[k]=False
            self.goal_status='verified' if all(self.verified) else ('contradicted' if final_effect=='contradicted' else 'unknown')
        if self.terminal:
            final=self.plan[-1];out=np.repeat(final[None],horizon,axis=0)
        else:
            indices=np.minimum(np.arange(self.local_issued,self.local_issued+horizon),len(self.plan)-1);out=self.plan[indices].copy()
        self.pending=[r.copy() for r in out]
        return normalize_actions(out)
    def on_action_issued(self,action):
        a=canonical(action).astype(np.float32)
        self.last_issued=a.copy();self.issued+=1
        if self.plan is not None:self.local_issued+=1
        if self.entry is not None and a[7+self.entry['role']*8]<.2:
            self.features.source_invalid[self.skill]=True
            item=self.features.items[self.skill]
            if item is not None:item['source_valid']=False;item['geometry_role']='interaction_expected_from_issued_closure'
        self.history.append(a.tolist())
        if len(self.history)>32:self.history=self.history[-32:]
        if self.pending:self.pending.pop(0)
    def get_debug_state(self):
        measured_error=None
        if self.last_issued is not None and self.current_state is not None:measured_error=float(np.linalg.norm(self.current_state[[0,1,2,8,9,10]]-self.last_issued[[0,1,2,8,9,10]]))
        return {'applicability_reason':self.applicability_reason,'visible_scene_phase':self._scene_phase(),'skill':self.skill,'subgoal':self.config['skills'][self.skill]['name'],'issued':self.issued,'local_issued':self.local_issued,'planned_length':None if self.plan is None else len(self.plan),'terminal':self.terminal,'task_success':all(self.verified),'effect_status':list(self.effect_log),'last_transition':self.last_transition,'features':self.features.debug(),'entry':self.entry,'measured_to_last_issued_xyz':measured_error,'plan_generation':self.plan_generation,'measured_progress':self.measured_progress,'endpoint_attained':self.attained,'attainment_latched':self.attainment_latched,'effect_latched':self.effect_latched,'boundary_wait':self.boundary_wait,'goal_status':self.goal_status,'history_length':len(self.history),'retrieved_episode':self.last_retrieval}

def load_policy(bundle_dir):return Policy(bundle_dir)
