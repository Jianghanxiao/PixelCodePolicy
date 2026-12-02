"""Source-fitted classical visual, causal skill policy. No simulator dependencies."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation


def unit_q(q):
    q=np.asarray(q,dtype=float); return q/max(float(np.linalg.norm(q)),1e-12)

def qrot(q):
    q=unit_q(q);return Rotation.from_quat(q[[1,2,3,0]])

def quat(r):
    q=r.as_quat();return q[[3,0,1,2]]

def observation_features(rgb):
    """HSV connected components chosen by cross-demonstration geometry comparison.
    Vessel control coordinates are left silhouette edge and centroid y; this
    remains usable under demonstrated right-image clipping. Centroids remain
    separate visual outcome coordinates.
    """
    hsv=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2HSV);H,S,V=cv2.split(hsv);lab=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2LAB)
    yy=np.arange(rgb.shape[0])[:,None];roi=(yy>=40)&(yy<rgb.shape[0]-10)
    masks=[(H>=92)&(H<=118)&(S>=55)&(V>=65)&roi,
           (H>=12)&(H<=38)&(S>=12)&(S<=75)&(V>=80)&(V<=230)&roi]
    out={}
    for name,mask in zip(('vessel','target'),masks):
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(np.uint8(mask),8)
        if n<=1:
            out[name]={'valid':False,'xy':None,'confidence':0.,'area':0.};continue
        j=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));x,y,w,h,area=stats[j]
        if area<20:
            out[name]={'valid':False,'xy':None,'confidence':0.,'area':float(area)};continue
        cx,cy=centroids[j];clipped=bool(x==0 or x+w==rgb.shape[1])
        out[name]={'valid':True,'xy':np.array([cx,cy],float),'control_xy':np.array([x,cy],float) if name=='vessel' else np.array([cx,cy],float),'confidence':.7 if clipped else 1.,'area':float(area),'box':[int(x),int(y),int(w),int(h)],'clipped':clipped}
    lm=np.uint8((lab[:,:,2]>=132)&(lab[:,:,0]>=80)&(lab[:,:,0]<=230)&(lab[:,:,1]<=134)&roi);ln,_,ls,lc=cv2.connectedComponentsWithStats(lm,8)
    agreement=None
    if ln>1 and out['target']['valid']:
        lj=1+int(np.argmax(ls[1:,cv2.CC_STAT_AREA]));agreement=float(np.linalg.norm(lc[lj]-out['target']['xy']))
    out['target']['color_agreement_px']=agreement
    if out['target']['valid']:
        targetmask=np.uint8(masks[1]);nn,ll,ss,cc=cv2.connectedComponentsWithStats(targetmask,8);jj=1+int(np.argmax(ss[1:,4]));contours,_=cv2.findContours(np.uint8(ll==jj),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);c=max(contours,key=cv2.contourArea);circ=4*np.pi*cv2.contourArea(c)/max(cv2.arcLength(c,True)**2,1.);out['target']['circularity']=float(circ);out['target']['shape_supported']=bool(circ>=.75)
    return out


class FeatureMemory:
    """Current/historical geometry with native-observation confirmation windows."""
    def __init__(self,config):
        self.config=config;self.source_free_valid=True;self.tick=0;self.records={};self.source_anchor=None;self.source_center=None;self.source_age=0;self.last_raw={};self.changes={};self.initial_area={};self.contradictions={};self.target_reference_status='unacquired'
    def _confirmation(self,key,xy,area):
        old=self.contradictions.get(key)
        consecutive=old is not None and old['tick']==self.tick-1 and np.linalg.norm(xy-old['xy'])<=.75 and .8<=area/old['area']<=1.2
        count=old['count']+1 if consecutive else 1
        self.contradictions[key]={'xy':xy.copy(),'area':float(area),'count':count,'tick':self.tick}
        return count>=2
    def update(self,rgb,measured,stage):
        self.tick+=1;self.source_free_valid=stage<2;self.changes={}
        raw=observation_features(rgb) if rgb is not None else {k:{'valid':False} for k in ('vessel','target')};self.last_raw=raw
        for key in ('vessel','target'):
            old=self.records.get(key);det=raw[key];available=bool(det.get('valid'));accept=False;status='historical_occlusion'
            if available:
                xy=np.asarray(det['xy'],float);area=float(det['area']);agreement=det.get('color_agreement_px');strong_color=agreement is not None and agreement<=self.config.get('color_agreement_px',.75)
                if old is None:
                    self.initial_area[key]=area;accept=True
                    if key=='target':self.target_reference_status='validated' if strong_color and det.get('shape_supported',False) else 'tentative'
                else:
                    ratio=area/self.initial_area[key];area_supported=.8<=ratio<=1.2;delta=float(np.linalg.norm(xy-old['xy']));limit=self.config.get('target_update_px',2.) if key=='target' else self.config.get('vessel_update_px',45.)
                    if key=='target':
                        # Area gating never prevents stronger later acquisition.
                        # Recalibrate only from consecutive reliable appearances.
                        stronger=strong_color and ratio>1.2
                        tentative=self.target_reference_status!='validated'
                        if stronger or (tentative and strong_color):
                            accept=self._confirmation(key,xy,area)
                            if accept:self.initial_area[key]=area;self.target_reference_status='validated'
                        elif area_supported:
                            if delta<=limit:accept=True;self.contradictions.pop(key,None)
                            elif strong_color:accept=self._confirmation(key,xy,area)
                            else:self.contradictions.pop(key,None)
                        else:self.contradictions.pop(key,None)
                    else:
                        accept=delta<=limit or stage>=2
                        if not accept and stage==0 and area_supported:accept=self._confirmation(key,xy,area)
                        elif accept:self.contradictions.pop(key,None)
                        else:self.contradictions.pop(key,None)
                    self.changes[key]={'distance_px':delta,'accepted':bool(accept),'area_supported':bool(area_supported),'reference_status':self.target_reference_status if key=='target' else 'vessel'}
                    if not accept:status='historical_partial_or_conflict'
                if accept:
                    valid=key!='target' or self.target_reference_status=='validated'
                    self.records[key]={'xy':xy.copy(),'age':0,'confidence':float(det.get('confidence',1.)) if valid else .25,'source':'current_rgb' if valid else 'tentative_rgb','valid':valid,'control_xy':np.asarray(det.get('control_xy',xy),float).copy()}
                    if key in self.contradictions and self.contradictions[key]['count']>=2:self.contradictions.pop(key,None)
            else:
                # Missing or unsupported observations break consecutiveness.
                self.contradictions.pop(key,None)
            if old is not None and not accept:old['age']+=1;old['source']=status;old['confidence']*=.98
        vessel=self.records.get('vessel')
        if stage<=1 and vessel is not None and vessel['age']==0:
            if self.source_anchor is None or (stage==0 and .8<=raw['vessel']['area']/self.initial_area['vessel']<=1.2):self.source_anchor=vessel['control_xy'].copy();self.source_center=vessel['xy'].copy();self.source_age=0
            else:self.source_age+=1
        else:self.source_age+=1
        return self
    def xy(self,key):
        value=self.records.get(key);return None if value is None else value['xy']
    def vector(self,state,arm,reference):
        source=self.source_anchor;target=self.records.get('target')
        if source is None or target is None or not target['valid']:raise ValueError('No validated source/target geometry acquired')
        s=state[8*arm:8*arm+8];rv=(qrot(reference).inv()*qrot(s[3:7])).as_rotvec()
        return np.r_[source/np.array([320.,240.]),target['xy']/np.array([320.,240.]),s[:3],rv,s[7]]
    def debug(self):
        return {'records':{k:{'xy':v['xy'].tolist(),'age_decisions':v['age'],'source':v['source'],'confidence':v['confidence'],'valid':v['valid']} for k,v in self.records.items()},'source_anchor':None if self.source_anchor is None else self.source_anchor.tolist(),'source_anchor_free_geometry_valid':self.source_free_valid,'source_anchor_age_decisions':self.source_age,'source_anchor_semantics':'historical pre-grasp geometry' if self.source_age else 'current free-vessel geometry','target_reference_status':self.target_reference_status,'pending_confirmation':{k:{'count':v['count'],'tick':v['tick']} for k,v in self.contradictions.items()},'updates':self.changes}


def design(x,kind):
    x=np.asarray(x,float)
    if kind=='visual':return x[:4]
    if kind=='entry':return x
    if kind=='quadratic':return np.r_[x,x[0]*x[0],x[1]*x[1],x[2]*x[2],x[3]*x[3],x[0]*x[1],x[2]*x[3]]
    raise ValueError(kind)


def learned_predict(data,prefix,x):
    kind=str(data[prefix+'kind'].item());method=str(data[prefix+'method'].item())
    z=(design(x,kind)-data[prefix+'mean'])/data[prefix+'scale']
    if method=='ridge':
        y=np.r_[1.,z]@data[prefix+'weights'];length=float(np.r_[1.,z]@data[prefix+'length_weights'])
    else:
        distances=np.linalg.norm(data[prefix+'train_x']-z,axis=1)
        k=int(data[prefix+'neighbors'].item());ids=np.argsort(distances)[:k]
        w=1/np.maximum(distances[ids],.15)**2;w/=w.sum()
        y=w@data[prefix+'train_y'][ids];length=float(w@data[prefix+'train_length'][ids])
    # Output remains inside the demonstrated duration support; no motion-value clipping.
    length=int(np.clip(round(length),int(data[prefix+'min_length']),int(data[prefix+'max_length'])))
    support=float(np.min(np.linalg.norm(data[prefix+'support_x']-z,axis=1)))
    return y.reshape(-1,int(data[prefix+'output_dim'].item())),length,support


class Policy:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.data=np.load(self.bundle/'parameters.npz',allow_pickle=False)
        self.config=json.loads((self.bundle/'task_structure.json').read_text());self.reset()
    def reset(self):
        self.memory=FeatureMemory(self.config['memory']);self.stage=0;self.arm=None;self.plan=None;self.cursor=0;self.issued=[];self.pending=[];self.transition_log=[];self.last_measured=None;self.completed=False;self.effect='unknown';self.support=None;self.replans=0;self.evidence={};self.plan_serial=0;self.boundary_due=[];self.last_prediction=[];self.open_support_history=[];self.placement_stability=None;self.invocation_work={};self.stall={};self.aborted=False;self.verified_stage=0
    def _make_plan(self,stage,entry_state,causal_state):
        prefix=f'a{self.arm}_s{stage}_';x=self.memory.vector(causal_state,self.arm,self.data[f'a{self.arm}_reference'])
        values,length,support=learned_predict(self.data,prefix,x)
        times=np.maximum.accumulate(np.clip(values[:,7],0,1));times[0]=0;times[-1]=1;times=times+np.arange(len(times))*1e-9
        y=np.column_stack([np.interp(np.linspace(0,1,length+1),times,values[:,k]) for k in range(7)])
        entry=entry_state[8*self.arm:8*self.arm+8].copy();phase=np.linspace(0,1,length+1)
        active=np.zeros((length+1,8))
        # Absolute learned geometry fixes the goal. Only the entry discrepancy
        # decays along the planned curve, avoiding an erroneous translated goal.
        active[:,:3]=y[:,:3]+(1-phase[:,None])*(entry[:3]-y[0,:3])
        reference=qrot(self.data[f'a{self.arm}_reference'])
        initial_model=reference*Rotation.from_rotvec(y[0,3:6]);correction=initial_model.inv()*qrot(entry[3:7]);delta=correction.as_rotvec()
        active[:,3:7]=np.stack([quat(reference*Rotation.from_rotvec(rv)*Rotation.from_rotvec((1-t)*delta)) for rv,t in zip(y[:,3:6],phase)])
        active[:,7]=np.clip(y[:,6],0,1);active[0]=entry
        plan=np.repeat(entry_state[None],length+1,axis=0);plan[:,8*self.arm:8*self.arm+8]=active
        self.plan_serial+=1
        return {'id':self.plan_serial,'invocation_id':self.plan_serial,'stage':stage,'values':plan,'support':support,'causal_entry_measured':causal_state.copy(),'entry_is_measured':bool(np.array_equal(entry_state,causal_state))}
    def _pose_evidence(self,state,plan=None):
        plan=self.plan if plan is None else plan;b=8*self.arm;goal=plan['values'][-1,b:b+8];current=state[b:b+8]
        pos=float(np.linalg.norm(current[:3]-goal[:3]));angle=float((qrot(goal[3:7]).inv()*qrot(current[3:7])).magnitude());grip=abs(float(current[7]-goal[7]));thresholds=self.config['attainment'][str(plan['stage'])]
        return {'position_m':pos,'orientation_rad':angle,'gripper_error':grip,'attained':pos<=thresholds['position_m'] and angle<=thresholds['orientation_rad'] and grip<=thresholds['gripper_error']}
    def _task_evidence(self,state):
        source=self.memory.source_center;target=self.memory.xy('target');v=self.memory.records.get('vessel');pad=self.memory.records.get('target')
        if v is None or pad is None or not pad['valid'] or v['age']:return {'effect':'unknown','reason':'current vessel relation occluded or ambiguous'}
        model=self.config['placement_relation'];z=(target-np.asarray(model['feature_mean']))/np.asarray(model['feature_scale']);expected=np.r_[1.,z,z*z,z[0]*z[1]]@np.asarray(model['coef_by_arm'][str(self.arm)]);distance=float(np.linalg.norm(v['xy']-expected));placed=distance<=model['radius_px'];closed=float(state[8*self.arm+7])<self.config['gripper']['closed_threshold']
        return {'effect':'placed' if placed else 'away_from_target','relation_px':(v['xy']-target).tolist(),'placement_residual_px':distance,'closed_measured':closed,'open_measured':float(state[8*self.arm+7])>.97,'post_open_support_stability_px':self.placement_stability,'visual_stability_supported':self.placement_stability is not None and self.placement_stability<=self.config.get('placement_stability_px',1.7),'target_geometry_age_decisions':pad['age'],'target_geometry_source':pad['source'],'source_displacement_px':None if source is None else float(np.linalg.norm(v['xy']-source))}
    def _continuation(self,state,unfinished=None):
        if unfinished is not None:self.plan=unfinished;self.stage=unfinished['stage']
        invocation=self.plan['invocation_id']
        goal=self.plan['values'][-1];b=8*self.arm;distance=np.linalg.norm(goal[b:b+3]-state[b:b+3]);fraction=min(1.,self.config['continuation_step_m']*16/max(distance,1e-12));tail=np.repeat(state[None],17,axis=0);r=qrot(state[b+3:b+7]);rv=(r.inv()*qrot(goal[b+3:b+7])).as_rotvec()
        for j,t in enumerate(np.linspace(0,fraction,17)):
            tail[j,b:b+3]=state[b:b+3]+t*(goal[b:b+3]-state[b:b+3]);tail[j,b+3:b+7]=quat(r*Rotation.from_rotvec(t*rv));tail[j,b+7]=state[b+7]+t*(goal[b+7]-state[b+7])
        self.plan_serial+=1;self.plan={'id':self.plan_serial,'invocation_id':invocation,'stage':self.stage,'values':tail,'support':self.support,'causal_entry_measured':state.copy(),'entry_is_measured':True,'continuation':True};self.cursor=0
    def _next_applicable(self,previous,state):
        b=8*self.arm;goal=previous['values'][-1,b:b+8];current=state[b:b+8];limits=self.config['applicability'][str(previous['stage'])]
        geometric=np.linalg.norm(current[:2]-goal[:2])<=limits['xy_m'] and abs(current[2]-goal[2])<=limits['z_m'] and (qrot(goal[3:7]).inv()*qrot(current[3:7])).magnitude()<=limits['orientation_rad']
        grip_ok=current[7]<self.config['gripper']['closed_threshold'] if previous['stage']==1 else (current[7]>.97 if previous['stage']==3 else True)
        return bool(geometric and grip_ok)
    def _boundary_status(self,previous,next_plan,state):
        b=8*self.arm;path=np.vstack([previous['values'][-17:],next_plan['values'][:min(self.cursor+1,len(next_plan['values']))]])
        distances=np.linalg.norm(path[:,b:b+3]-state[b:b+3],axis=1);nearest=int(np.argmin(distances));angular=float((qrot(path[nearest,b+3:b+7]).inv()*qrot(state[b+3:b+7])).magnitude())
        geometry=bool(distances[nearest]<=self.config['execution']['transition_path_tolerance_m'] and angular<=self.config['execution']['transition_orientation_tolerance_rad'])
        stage=previous['stage'];g=float(state[b+7]);grip_ok=(g<self.config['gripper']['closed_threshold']) if stage==1 else (g>.97 if stage==3 else True)
        contradiction=not geometry or not grip_ok
        return {'supported':not contradiction,'reliable_contradiction':contradiction,'path_distance_m':float(distances[nearest]),'orientation_error_rad':angular,'measured_gripper':g,'stage':stage,'effect':self.evidence.get('effect','unknown'),'effect_limit':'visual proximity supports effects; absent contact evidence stays unknown'}
    def _budget(self,state):
        invocation=self.plan['invocation_id'];work=self.invocation_work.get(invocation,0);stage=self.plan['stage'];budget=self.config['execution']['issued_budget_by_stage'][str(stage)]
        distance=float(np.linalg.norm(state[8*self.arm:8*self.arm+3]-self.plan['values'][-1,8*self.arm:8*self.arm+3]));history=self.stall.setdefault(invocation,[])
        if self.plan.get('continuation'):history.append((work,distance))
        history[:]=[r for r in history if work-r[0]<=self.config['execution']['no_progress_window_issued']+16]
        no_progress=False
        if len(history)>=2 and work-history[0][0]>=self.config['execution']['no_progress_window_issued']:no_progress=history[0][1]-distance<self.config['execution']['measured_progress_resolution_m']
        if work>budget or no_progress:
            self.aborted=True;self.completed=True;self.effect='unsupported_nonattainment';self.evidence['execution_budget']={'invocation_id':invocation,'issued_work':work,'budget':budget,'no_progress':no_progress,'outcome':'bounded unsupported-state termination; no success claim or invented recovery'}
            return False
        return True
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        state=np.asarray(observation.robot_state,dtype=float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('current measured RAW16 required')
        state=state.copy()
        for j in (3,11):state[j:j+4]=unit_q(state[j:j+4])
        self.last_measured=state.copy();self.memory.update(observation.rgb,state,self.stage)
        if self.arm is None:
            source=self.memory.source_anchor
            if source is None or self.memory.xy('target') is None:raise ValueError('Initial source/target detection unavailable')
            self.arm=int(float(source[0])>=self.config['arm_split_x'])
            # Before any action, either demonstrated arm's final projection can
            # establish that the visible spatial goal is already satisfied.
            candidates=[]
            for mode in (0,1):
                saved=self.arm;self.arm=mode;candidates.append(self._task_evidence(state));self.arm=saved
            goal_modes=[a for a,e in enumerate(candidates) if e.get('effect')=='placed' and e.get('open_measured')]
            if goal_modes:self.arm=min(goal_modes,key=lambda a:candidates[a]['placement_residual_px'])
        det=self.memory.last_raw.get('vessel',{})
        if det.get('valid') and state[8*self.arm+7]>.97:
            box=det['box'];point=np.array([det['xy'][0],box[1]+box[3]],float);self.open_support_history.append(point)
            self.open_support_history=self.open_support_history[-2:]
            self.placement_stability=None if len(self.open_support_history)<2 else float(np.linalg.norm(self.open_support_history[-1]-self.open_support_history[-2]))
        self.evidence=self._task_evidence(state)
        coupling=self.config.get('held_object_coupling',{}).get('by_arm',{}).get(str(self.arm))
        if coupling and self.stage in (1,2) and det.get('valid') and state[8*self.arm+7]<self.config['gripper']['closed_threshold']:
            xyz=state[8*self.arm:8*self.arm+3];prediction=np.r_[1.,(xyz-np.asarray(coupling['mean_xyz']))/np.asarray(coupling['scale_xyz'])]@np.asarray(coupling['coef']);box=det['box'];residual=float(np.linalg.norm(prediction-np.array([det['xy'][0],box[1]+box[3]])));self.evidence['held_object_coupling']={'residual_px':residual,'nominal_consistent':residual<=coupling['support_radius_px'],'semantics':'nominal projected co-motion; no certified rigid object transform or contact'}
        if self.boundary_due:
            receipts=[]
            for previous,next_plan in self.boundary_due:
                receipt=self._boundary_status(previous,next_plan,state);receipts.append(receipt)
                if receipt['reliable_contradiction']:
                    # Issued future rows remain history. Finish the earlier
                    # supported invocation from actual measured state; never
                    # silently commit an unverified interaction.
                    self._continuation(state,previous);self.evidence['boundary_repair']='continue contradicted unfinished invocation';break
                self.verified_stage=max(self.verified_stage,next_plan['stage'])
            self.evidence['deferred_boundaries']=receipts;self.boundary_due=[]
        if self.plan is not None:self._budget(state)
        # Already achieved visible geometry and an open measured hand make the
        # manipulation inapplicable; no acquisition motion is issued.
        if not self.issued and self.evidence['effect']=='placed' and self.evidence.get('open_measured') and self.evidence.get('visual_stability_supported'):
            self.completed=True;self.effect='verified_visual_relationship';self.transition_log.append({'from':'initial','to':'terminal','reason':'goal already supported by current RGB and measured open hand'})
        if self.completed:
            if self.aborted:self.pending=[None]*horizon;return np.repeat(state[None],horizon,axis=0).astype(np.float32)
            if self.evidence['effect']=='placed' and self.evidence.get('open_measured') and self.evidence.get('visual_stability_supported'):self.effect='verified_visual_relationship'
            elif self.evidence['effect']!='placed':self.effect=self.evidence['effect']
            self.pending=[None]*horizon;return np.repeat(state[None],horizon,axis=0).astype(np.float32)
        if self.plan is None:self.plan=self._make_plan(self.stage,state,state);self.cursor=0
        # Reinvocation is supported only while the object is still free and the
        # updated geometry contradicts the old approach by a calibrated amount.
        changed=self.memory.changes.get('vessel',{})
        if self.stage==0 and changed.get('accepted') and changed.get('area_supported') and changed.get('distance_px',0)>self.config['replan_source_shift_px'] and state[8*self.arm+7]>.45:
            self.plan=self._make_plan(0,state,state);self.cursor=0;self.replans+=1;self.transition_log.append({'from':0,'to':0,'reason':'new reliable free-object geometry'})
        if self.cursor>=len(self.plan['values'])-1:
            attained=self._pose_evidence(state);self.evidence['attainment']=attained
            if not attained['attained']:self._continuation(state);self.evidence['continuation']='same unfinished invocation from measured pose'
            elif self.stage==4:
                self.completed=True;self.effect='verified_visual_relationship' if self.evidence['effect']=='placed' and self.evidence.get('open_measured') and self.evidence.get('visual_stability_supported') else self.evidence['effect'];self.pending=[None]*horizon;return np.repeat(state[None],horizon,axis=0).astype(np.float32)
            else:
                old=self.stage;self.stage+=1;self.plan=self._make_plan(self.stage,state,state);self.cursor=0;self.transition_log.append({'from':old,'to':self.stage,'attainment':attained,'effect':self.evidence['effect']})
        # Build a suffix without consuming it. A native chunk can cross exact
        # interaction boundaries: new plans use this decision's actual causal
        # RGB/measured state and the previous plan's predicted entry pose.
        local=self.plan;cursor=self.cursor;result=[];pending=[]
        for _ in range(horizon):
            if cursor>=len(local['values'])-1:
                if local['stage']==4:
                    result.append(local['values'][-1].copy());pending.append(None);continue
                if not self._next_applicable(local,state):
                    result.append(local['values'][-1].copy());pending.append((local,len(local['values'])-1));self.evidence['pending_boundary']='current measured applicability not yet supported; retain achieved prefix until next native observation';continue
                local=self._make_plan(local['stage']+1,local['values'][-1].copy(),state);cursor=0
            cursor+=1;result.append(local['values'][cursor].copy());pending.append((local,cursor))
        self.pending=pending;self.last_prediction=np.asarray(result);self.support=self.plan['support']
        return np.asarray(result,dtype=np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued command must be finite RAW16')
        self.issued.append(a.copy())
        if self.pending:
            entry=self.pending.pop(0)
            if entry is not None:
                plan,cursor=entry
                if plan['id']!=self.plan['id']:
                    self.boundary_due.append((self.plan,plan));self.transition_log.append({'from':self.stage,'to':plan['stage'],'effect':'unknown until next observation','entry_is_measured':plan['entry_is_measured']});self.plan=plan;self.stage=plan['stage']
                self.cursor=cursor
                invocation=plan['invocation_id'];self.invocation_work[invocation]=self.invocation_work.get(invocation,0)+1
    def get_debug_state(self):
        return {'skill':self.config['skills'][min(self.stage,4)]['name'],'stage':self.stage,'active_arm':self.arm,'plan_cursor':self.cursor,'plan_length':None if self.plan is None else len(self.plan['values'])-1,'issued_count':len(self.issued),'verified_stage':self.verified_stage,'bounded_abort':self.aborted,'invocation_issued_work':{str(k):v for k,v in self.invocation_work.items()},'completed_motion':self.completed,'task_effect':self.effect,'evidence':self.evidence,'support_nearest_standardized_distance':self.support,'valid_reinvocations':self.replans,'feature_state':self.memory.debug(),'transitions':self.transition_log[-8:]}

def load_policy(bundle_dir):return Policy(bundle_dir)
