"""Causal color geometry, fitted complete motions and evidence-aware skill composition."""
from pathlib import Path
import json, numpy as np, cv2

NAMES=['acquire_red','place_red','acquire_green','stack_green','withdraw']

def qmatrix(q):
    q=np.asarray(q,float); q=q/(np.linalg.norm(q)+1e-15);w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def matrixq(m):
    # Symmetric eigenproblem is sign invariant and stable near 180 degrees.
    m=np.asarray(m);K=np.array([[m[0,0]-m[1,1]-m[2,2],m[1,0]+m[0,1],m[2,0]+m[0,2],m[2,1]-m[1,2]],[m[1,0]+m[0,1],m[1,1]-m[0,0]-m[2,2],m[2,1]+m[1,2],m[0,2]-m[2,0]],[m[2,0]+m[0,2],m[2,1]+m[1,2],m[2,2]-m[0,0]-m[1,1],m[1,0]-m[0,1]],[m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1],m.trace()]])/3
    q=np.linalg.eigh(K)[1][:,-1][[3,0,1,2]]
    return q if q[0]>=0 else -q

def pose9(raw):
    m=qmatrix(raw[3:7]);return np.r_[raw[:3],m[:,0],m[:,1]]

def rawpose(p):
    a=p[3:6];a=a/max(np.linalg.norm(a),1e-12);b=p[6:9]-a*np.dot(a,p[6:9]);b=b/max(np.linalg.norm(b),1e-12);c=np.cross(a,b)
    return np.r_[p[:3],matrixq(np.column_stack([a,b,c]))]

def detect(rgb,config):
    if rgb is None:return [None,None]
    hsv=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2HSV);out=[]
    for k in range(2):
        hue=((hsv[:,:,0]<10)|(hsv[:,:,0]>170)) if k==0 else ((hsv[:,:,0]>40)&(hsv[:,:,0]<85))
        mask=((hsv[:,:,1]>config.get('saturation_min',115))&(hsv[:,:,2]>80)&hue).astype('uint8')
        n,l,stats,cent=cv2.connectedComponentsWithStats(mask);ids=[i for i in range(1,n) if stats[i,4]>=config.get('minimum_area',25)]
        if not ids:out.append(None);continue
        ids.sort(key=lambda i:stats[i,4],reverse=True);i=ids[0];area=float(stats[i,4]);ys,xs=np.where(l==i);p=np.c_[xs,ys].astype('float32');rect=cv2.minAreaRect(p);angle=((rect[2]+45)%90-45)*np.pi/180
        hull=cv2.convexHull(p);solidity=area/max(cv2.contourArea(hull),1)
        covariance=np.cov(np.array([xs-cent[i,0],ys-cent[i,1]]));vals,vecs=np.linalg.eigh(covariance);pca=np.arctan2(*vecs[:,np.argmax(vals)][::-1]);ecc=(vals[1]-vals[0])/max(vals.sum(),1e-9)
        mask_i=(l==i).astype('uint8');contour=max(cv2.findContours(mask_i,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea);poly=cv2.approxPolyDP(cv2.convexHull(contour),2,True).reshape(-1,2);edge=np.roll(poly,-1,axis=0)-poly;ell=np.linalg.norm(edge,axis=1);angles=np.arctan2(edge[:,1],edge[:,0]);edge4=np.sum(ell*np.exp(4j*angles))/max(sum(ell),1e-9)
        rect_angle=np.deg2rad(cv2.minAreaRect(contour)[2]);top=mask_i&(hsv[:,:,2]>=np.percentile(hsv[:,:,2][mask_i>0],65)).astype('uint8');topcontours=cv2.findContours(top,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0];tt=np.deg2rad(cv2.minAreaRect(max(topcontours,key=cv2.contourArea))[2]);descriptor=np.array([np.cos(4*rect_angle),np.sin(4*rect_angle),ecc*np.cos(2*pca),ecc*np.sin(2*pca),edge4.real,edge4.imag,np.cos(4*tt),np.sin(4*tt)])
        ambiguity=stats[ids[1],4]/area if len(ids)>1 else 0.
        out.append({'xy':cent[i].astype(float),'area':area,'angle':float(angle),'shape':np.array([np.sin(2*angle),np.cos(2*angle)]),'confidence':float(min(1,solidity)*(1-ambiguity)),'solidity':float(solidity),'ambiguity':float(ambiguity),'descriptor':descriptor})
    return out


def object_heading(obj,arm,config):
    model=config.get('orientation_model')
    if model is None:return float(obj['angle'])
    raw=np.r_[obj.get('orientation_descriptor',obj['descriptor']),(obj.get('orientation_xy',obj['xy'])-np.array([160,120]))/100.]
    x=(raw-np.asarray(model['mean']))/np.asarray(model['scale']);train=np.asarray(model['train_x']);k=np.exp(-model['gamma']*np.mean((train-x)**2,axis=1));pred=k@np.asarray(model['coef']);theta=np.arctan2(pred[1],pred[0])/4
    center=model['branch_centers'][arm];theta+=np.round((center-theta)/(np.pi/2))*np.pi/2
    return float(theta)

def grasp_matrix(theta,arm,config):
    c=np.cos(theta);s=np.sin(theta);rz=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    canonical=config.get('orientation_model',{}).get('canonical_matrix')
    if canonical is not None:return rz@np.asarray(canonical[arm])
    return np.array([[0,-s,c],[0,c,s],[-1,0,0]])

def source_contact_adjust(trajectory,context,arm,config):
    values=trajectory.copy();u=np.linspace(0,1,len(values));blend=np.clip((u-.55)/.45,0,1);blend=blend*blend*(3-2*blend)
    if 'contact_calibration' in config:
        model=config['contact_calibration'];xy=(context[:2]*100-np.asarray(model['mean']))/np.asarray(model['scale']);a,b=xy;basis=np.array([1,a,b,arm,a*a,a*b,b*b]);target=basis@np.asarray(model['coef']);values[:,:2]+=(target-values[-1,:2])*blend[:,None]
    if 'orientation_model' in config:
        theta=np.arctan2(context[3],context[2]);c=np.cos(theta);s=np.sin(theta);target=grasp_matrix(theta,arm,config);rot=np.r_[target[:,0],target[:,1]];values[:,3:]+=(rot-values[-1,3:])*blend[:,None]
    return values


def slerp(q0,q1,alpha):
    q0=np.asarray(q0,float);q1=np.asarray(q1,float);dot=float(np.dot(q0,q1))
    if dot<0:q1=-q1;dot=-dot
    dot=min(1.,max(-1.,dot));angle=np.arccos(dot)
    if angle<1e-6:q=(1-alpha)*q0+alpha*q1
    else:q=(np.sin((1-alpha)*angle)*q0+np.sin(alpha*angle)*q1)/np.sin(angle)
    return q/np.linalg.norm(q)

def apply_rotation_profile(values,context,stage,arm,config):
    key=f's{stage}_a{arm}_same{int(context[15]) if stage==2 else 0}'
    profiles=config.get('rotation_profiles',{})
    if key not in profiles:return values
    values=values.copy();theta=np.arctan2(context[3],context[2]);q1=matrixq(grasp_matrix(theta,arm,config))
    initial=rawpose(np.r_[np.zeros(3),context[9:15]])[3:];profile=np.interp(np.linspace(0,1,len(values)),np.linspace(0,1,len(profiles[key])),profiles[key])
    for i,t in enumerate(profile):values[i,3:]=pose9(np.r_[np.zeros(3),slerp(initial,q1,float(t))])[3:]
    return values

class FeatureState:
    """Identical causal source qualification and interaction memory in fit/runtime."""
    def __init__(self,config):
        self.config=config
        self.objects=[None,None];self.initial=[None,None];self.pickup=[None,None]
        self.last_detection=[None,None];self.pending_contradictions=[None,None]
        self.clock=0;self.measured=None;self.executed=0;self.roles=None;self.release_pose=None

    def source_available(self,k):
        obj=self.objects[k]
        return bool(obj is not None and obj.get('valid',False)
                    and obj.get('phase')=='stationary_source'
                    and self.config.get('source_initial_area_min',[350.,300.])[k]<=obj['area']<=self.config.get('source_initial_area_max',[3000.,3000.])[k]
                    and self.executed-obj.get('observed_issued_count',self.executed)<=self.config.get('source_memory_max_commands',384))

    def invalidate_attachment(self,k):
        obj=self.objects[k]
        if obj is not None:
            obj['valid']=False;obj['fresh']=False
            obj['phase']='attached';obj['source']='pickup_memory_attached'
        self.pending_contradictions[k]=None

    def update(self,rgb,measured,stage,issued_count):
        self.clock+=1;self.executed=int(issued_count);self.measured=np.asarray(measured,float).copy()
        for k,d in enumerate(detect(rgb,self.config)):
            self.last_detection[k]=d;old=self.objects[k]
            stationary=(k==0 and stage==0) or (k==1 and stage<=2)
            attached=(k==0 and stage==1) or (k==1 and stage==3)
            if old is not None:
                old['age']+=1;old['fresh']=False
                old['command_age']=max(0,self.executed-old.get('observed_issued_count',self.executed))
                if stationary and old['command_age']>self.config.get('source_memory_max_commands',384):
                    old['valid']=False;old['source']='expired_stationary_source'
            # Interaction invalidation is independent of whether a new component exists.
            if attached:
                self.invalidate_attachment(k)
                continue
            if d is None:
                self.pending_contradictions[k]=None
                continue
            minimum=self.config.get('source_initial_area_min',[350.,300.])[k]
            maximum=self.config.get('source_initial_area_max',[3000.,3000.])[k]
            initial_area=self.initial[k]['area'] if self.initial[k] is not None else d['area']
            old_area=old.get('reference_area',0) if old is not None else 0
            baseline=max(initial_area if minimum<=initial_area<=maximum else d['area'],old_area if minimum<=old_area<=maximum else 0)
            ratio=self.config.get('stationary_area_ratio',.95) if stationary else self.config.get('released_area_ratio',.60)
            if k==0 and stage>=2:
                baseline=float(self.config.get('red_clear_area',1047));ratio=.95
            quality=(d['confidence']>=self.config.get('confidence_min',.70)
                     and d['area']>=baseline*ratio
                     and (not stationary or minimum<=d['area']<=maximum))
            if not quality:
                self.pending_contradictions[k]=None
                continue
            contradicted=False
            if old is not None and stationary and np.linalg.norm(d['xy']-old['xy'])>self.config.get('stationary_jump_px',10):
                old['valid']=False;old['source']='contradicted_stationary_source'
                full_min=self.config.get('source_full_area_min',[700.,600.])[k]
                stronger=(old['area']<full_min and d['area']>=full_min)
                pending=self.pending_contradictions[k]
                count=1
                if pending is not None and np.linalg.norm(d['xy']-pending['xy'])<=self.config.get('stationary_jump_px',10):
                    count=pending['count']+1
                self.pending_contradictions[k]={'xy':d['xy'].copy(),'count':count}
                if not stronger and count<self.config.get('source_contradiction_confirmations',2):
                    continue
                contradicted=True
            self.pending_contradictions[k]=None
            phase='stationary_source' if stationary else ('released_red' if k==0 else 'released_green')
            record={**d,'xy':d['xy'].copy(),'shape':d['shape'].copy(),'age':0,'fresh':True,
                    'valid':True,'source':'current_stronger_contradiction' if contradicted else 'current_component',
                    'phase':phase,'observed_clock':self.clock,'observed_issued_count':self.executed,'command_age':0,'reference_area':max(baseline,d['area'])}
            if stationary and old is not None and not contradicted and old.get('orientation_area',old['area'])>d['area']:
                record['orientation_descriptor']=old.get('orientation_descriptor',old['descriptor']).copy()
                record['orientation_xy']=old.get('orientation_xy',old['xy']).copy()
                record['orientation_area']=old.get('orientation_area',old['area'])
                record['orientation_age']=old.get('orientation_age',0)+1
                record['orientation_source']='fullest_causal_memory'
            else:
                record['orientation_descriptor']=d['descriptor'].copy();record['orientation_xy']=d['xy'].copy()
                record['orientation_area']=d['area'];record['orientation_age']=0
                record['orientation_source']='current_fuller_component'
            self.objects[k]=record
            if self.initial[k] is None:
                self.initial[k]={**record,'xy':record['xy'].copy(),'shape':record['shape'].copy()}
        return self

    def mark_pickup(self,k):
        if not self.source_available(k):
            raise ValueError('Acquisition requires supported causal source geometry')
        obj=self.objects[k]
        self.pickup[k]={**obj,'xy':obj['xy'].copy(),'shape':obj['shape'].copy()}

    def object(self,k,attached=False):
        # A superseded initial record is never a fallback for invalid current geometry.
        return self.pickup[k] if attached else self.objects[k]

    def context(self,stage,arm,returning=False):
        k=0 if stage<2 else 1;obj=self.object(k,attached=stage in [1,3])
        if stage in [0,2] and not returning and not self.source_available(k):
            raise ValueError('No valid unexpired stationary source for a new acquisition')
        if obj is None and not returning and stage!=4:
            raise ValueError('No supported causal pickup geometry available')
        red=self.object(0);target=np.asarray(self.config['target_pixel'],float)
        if stage==3 and red is not None and red['valid'] and red.get('phase')=='released_red' and red['age']<=self.config.get('target_max_age',12):
            target=red['xy']
        p=self.measured[arm*8:arm*8+3];orientation=pose9(self.measured[arm*8:arm*8+7])[3:]
        same=float(self.roles is not None and self.roles[0]==self.roles[1])
        release=np.asarray(self.release_pose if self.release_pose is not None else self.config.get('release_pose',[0,-.13,.907]),float)
        # Return controllers consume only measured xyz/orientation; source placeholders are unselected columns.
        xy=np.zeros(2) if returning or stage==4 else obj['xy']/100.
        heading=0. if returning or stage==4 else object_heading(obj,arm,self.config)
        return np.r_[xy,np.cos(heading),np.sin(heading),p,target/100.,orientation,same,release]

    def summary(self):
        return [{key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in obj.items()}
                if obj is not None else None for obj in self.objects]

def event_segments(actions):
    events=[]
    for arm in [0,1]:
        j=arm*8+7;ids=np.flatnonzero(np.abs(np.diff(actions[:,j]))>.001)+1
        for group in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
            if len(group)>2:events.append((int(group[0]),int(group[-1]+1),arm,float(actions[group[-1],j]-actions[group[0]-1,j])))
    events.sort()
    if len(events)!=4:raise ValueError('Expected four demonstrated interaction ramps')
    starts=[0]+[e[1] for e in events]
    stops=[e[0] for e in events]+[len(actions)]
    ends=[e[1] for e in events]+[len(actions)]
    roles=[events[0][2],events[0][2],events[2][2],events[2][2],events[2][2]]
    return starts,stops,ends,roles,events

COLS={0:[0,1,2,3],1:[4,5,6,9,10,11,12,13,14],2:[0,1,2,3,4,5,6,9,10,11,12,13,14,15],3:[4,5,6,7,8,9,10,11,12,13,14,16,17,18],4:[4,5,6,9,10,11,12,13,14]}

def regress(bank,key,context,method,ridge):
    x=bank[key+'_x'];ys=bank[key+'_y'];cols=bank[key+'_cols'].astype(int);scale=bank[key+'_scale'];mean=bank[key+'_mean'];z=(context[cols]-mean)/scale;xx=(x-mean)/scale
    distance=np.mean((xx-z)**2,axis=1);nearest=int(np.argmin(distance));support=float(np.sqrt(distance[nearest]))
    if method=='nearest':pred=ys[nearest].copy()
    elif method=='kernel':
        ids=np.argsort(distance)[:min(5,len(x))];w=1/(distance[ids]+.15);w/=w.sum();pred=np.tensordot(w,ys[ids],axes=1)
    else:
        X=np.c_[np.ones(len(xx)),xx];Z=np.r_[1.,z];pen=np.eye(X.shape[1])*ridge;pen[0,0]=1e-9
        pred=Z@np.linalg.solve(X.T@X+pen,X.T@ys.reshape(len(x),-1));pred=pred.reshape(ys.shape[1:])
    return pred,support,nearest

class Policy:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.config=json.loads((self.bundle/'model_config.json').read_text());self.bank=dict(np.load(self.bundle/'parameters.npz',allow_pickle=False));self.reset()
    def reset(self):
        self.feature_state=FeatureState(self.config);self.stage=0;self.roles=None;self.plan=None;self.cursor=0;self.total_issued=0;self.history=[];self.plan_generation=0;self.transition_evidence=[];self.task_effects={};self.last_state=None;self.last_support={};self.recovery_reason=None;self.last_prediction=None;self.awaiting_attainment=False;self.recovery_mode=None;self.unsupported_failure=None;self.last_task_progress_issued=0;self.awaiting_pose_attainment=False;self.awaiting_gripper_attainment=False;self.awaiting_source_geometry=False;self.boundary_feedback={}
    def choose_roles(self):
        roles=[]
        for k in [0,1]:
            obj=self.feature_state.object(k)
            if obj is None or not self.feature_state.source_available(k):return None
            threshold=self.config['arm_threshold_pixel'][k];roles.append(int(obj['xy'][0]>=threshold))
        return roles
    def _effect(self,stage):
        fs=self.feature_state;red=fs.objects[0];green=fs.objects[1];target=np.asarray(self.config['target_pixel'])
        def fresh(o):return o is not None and o['valid'] and o['age']<=self.config.get('effect_max_age',12)
        if stage in [0,2]:
            k=stage//2;obj=fs.last_detection[k];pickup=fs.pickup[k]
            if obj is None or pickup is None:return 'unknown'
            # Closure occlusion is not proof of a grasp. Movement evidence is assessed later.
            return 'unknown'
        if stage==1:
            detected=fs.last_detection[0]
            if detected is not None and detected['confidence']>=self.config['confidence_min'] and detected['area']>=self.config.get('red_release_min_area',740):
                return 'supported' if np.linalg.norm(detected['xy']-target)<=self.config['placement_radius_px'] else 'contradicted'
            if fresh(red) and red.get('phase')=='released_red':return 'supported' if np.linalg.norm(red['xy']-target)<=self.config['placement_radius_px'] else 'contradicted'
            return 'unknown'
        if stage>=3:
            if fresh(red) and fresh(green) and red.get('phase')=='released_red' and green.get('phase')=='released_green':
                delta=green['xy']-red['xy'];good=abs(delta[0])<=self.config['stack_dx_px'] and self.config['stack_dy_range'][0]<=delta[1]<=self.config['stack_dy_range'][1]
                return 'supported' if good else 'contradicted'
            return 'unknown'
    def _advance(self,state):
        if self.plan is None or self.cursor<len(self.plan):return
        endpoint=self.plan[-1];poserr=max(np.linalg.norm(state[a:a+3]-endpoint[a:a+3]) for a in [0,8]);qerr=max(2*np.arccos(min(1,abs(np.dot(state[a:a+4],endpoint[a:a+4])))) for a in [3,11]);pose_attained=poserr<=self.config['attainment_position_m'] and qerr<=self.config['attainment_angle_rad']
        active=self.roles[0 if self.stage<2 else 1];gi=active*8+7;expected=float(endpoint[gi]);measured=float(state[gi]);boundary=float(self.config.get('gripper_compatibility_midpoint',.5));gripper_attained=(measured<=boundary if expected<boundary else measured>=boundary)
        self.awaiting_pose_attainment=not pose_attained;self.awaiting_gripper_attainment=not gripper_attained
        self.boundary_feedback={'pose_attained':bool(pose_attained),'position_error_m':float(poserr),'orientation_error_rad':float(qerr),'active_arm':active,'expected_gripper':expected,'measured_gripper':measured,'gripper_compatible':bool(gripper_attained),'grasp_success_certified':False}
        attained=pose_attained and gripper_attained
        effect=self._effect(self.stage);self.task_effects[NAMES[min(self.stage,4)]]=effect
        if not attained:
            self.awaiting_attainment=True;return
        self.awaiting_attainment=False
        if self.recovery_mode=='return_before_red_retry':
            self.recovery_mode=None;self.stage=0;self.plan=None;self.cursor=0;self.feature_state.pickup[0]=None
            return
        if effect=='supported':self.last_task_progress_issued=self.total_issued
        if effect=='contradicted' and self.stage in [1,4]:
            k=0 if self.stage==1 else 1;detected=self.feature_state.last_detection[k]
            supported=detected is not None and detected['confidence']>=self.config['confidence_min']
            if supported and self.stage==1 and state[self.roles[0]*8+7]>.7:
                bounds=np.asarray(self.config.get('source_pixel_bounds',[[0,320,0,240],[0,320,0,240]]))[0];xy=detected['xy'];supported=bounds[0]<=xy[0]<=bounds[1] and bounds[2]<=xy[1]<=bounds[3]
                if supported:
                    obj={**detected,'age':0,'fresh':True,'valid':True,'source':'current_released_failure','phase':'stationary_source','observed_issued_count':self.total_issued,'command_age':0,'reference_area':detected['area'],'orientation_descriptor':detected['descriptor'].copy(),'orientation_xy':xy.copy(),'orientation_area':detected['area'],'orientation_age':0,'orientation_source':'current_released_failure'}
                    self.feature_state.objects[0]=obj;self.feature_state.pickup[0]=None;self.recovery_reason='visible_red_outside_goal_return_then_reacquire';self._make_red_retry_return(state)
                    return
            self.unsupported_failure='verified_task_effect_contradiction_without_demonstrated_retry_entry';return
        self.transition_evidence.append({'skill':NAMES[self.stage],'issued':self.total_issued,'measured_position_error_m':float(poserr),'measured_orientation_error_rad':float(qerr),'effect':effect})
        if self.stage in [0,2]:self.feature_state.invalidate_attachment(self.stage//2)
        if self.stage==1:self.feature_state.release_pose=state[self.roles[0]*8:self.roles[0]*8+3].copy()
        self.stage+=1;self.plan=None;self.cursor=0
    def _make_red_retry_return(self,state):
        arm=self.roles[0];key=f's2_a{arm}_return';context=self.feature_state.context(2,arm,True);pred,support,_=regress(self.bank,key,context,self.config['method'],self.config['ridge']);trajectory=pred[:-1];length=max(4,int(round(pred[-1,0])));u=np.linspace(0,1,length);values=np.stack([np.interp(u,np.linspace(0,1,len(trajectory)),trajectory[:,j]) for j in range(9)],axis=1);start=pose9(state[arm*8:arm*8+7]);values+=(start-values[0])*np.maximum(0,1-u/.22)[:,None];plan=np.tile(state,(length,1))
        for t,v in enumerate(values):plan[t,arm*8:arm*8+7]=rawpose(v)
        self.plan=plan;self.cursor=0;self.plan_generation+=1;self.recovery_mode='return_before_red_retry'
    def _make_plan(self,state):
        s=self.stage;active=self.roles[0 if s<2 else 1];prev=self.roles[0];npts=int(self.config['trajectory_knots']);parts=[];durations=[];self.last_support={}
        for arm in [0,1]:
            returning=(s==2 and arm==prev and arm!=active);isactive=(arm==active)
            if not (isactive or returning):parts.append(None);continue
            kind='return' if returning else 'active';key=f's{s}_a{arm}_{kind}'
            context=self.feature_state.context(s,arm,returning);pred,support,nearest=regress(self.bank,key,context,self.config['method'],self.config['ridge'])
            trajectory=pred[:-1].reshape(npts,9)
            if s in [0,2] and isactive:
                trajectory=source_contact_adjust(trajectory,context,arm,self.config)
                trajectory=apply_rotation_profile(trajectory,context,s,arm,self.config)
            duration=float(pred[-1,0]);durations.append(duration);parts.append(trajectory);self.last_support[str(arm)]={'distance':support,'nearest_fit_episode':int(self.bank[key+'_ids'][nearest])}
        length=max(4,int(round(float(np.median(durations)))));ramp=0 if s==4 else int(self.config['gripper_ramp_steps']);plan=np.tile(state,(length+ramp,1)).astype(float)
        if self.history:plan[:,[7,15]]=self.history[-1][[7,15]]
        # Preserve the demonstrated interaction command through the whole motion, separately from sensor compatibility.
        closed=float(self.config.get('gripper_prototypes',{}).get('closed',0.));opened=float(self.config.get('gripper_prototypes',{}).get('open',1.))
        plan[:,active*8+7]=closed if s in [1,3] else opened
        if s==2 and prev!=active:plan[:,prev*8+7]=opened
        u=np.linspace(0,1,length)
        for arm,traj in enumerate(parts):
            if traj is None:continue
            values=np.stack([np.interp(u,np.linspace(0,1,npts),traj[:,j]) for j in range(9)],axis=1)
            # Correct only the initial model discrepancy; the fitted endpoint geometry remains intact.
            start=pose9(state[arm*8:arm*8+7]);bridge=np.maximum(0,1-u/.22)[:,None];values+=(start-values[0])*bridge
            for t,p in enumerate(values):plan[t,arm*8:arm*8+7]=rawpose(p)
            if ramp:plan[length:,arm*8:arm*8+7]=plan[length-1,arm*8:arm*8+7]
        if ramp:
            gi=active*8+7;target=0. if s in [0,2] else 1.;plan[length:,gi]=(np.asarray(self.config['close_profile']) if target==0 else 1-np.asarray(self.config['close_profile']))
        self.plan=plan;self.cursor=0;self.plan_generation+=1
        if s in [0,2]:self.feature_state.mark_pickup(s//2)
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive')
        state=np.asarray(observation.robot_state if observation.robot_state is not None else observation.initial_state,float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Current measured RAW16 required')
        state=state.copy()
        for a in [3,11]:state[a:a+4]/=np.linalg.norm(state[a:a+4])
        self.last_state=state
        feature_stage=0 if self.recovery_mode=='return_before_red_retry' else min(self.stage,4)
        self.feature_state.update(observation.rgb,state,feature_stage,self.total_issued)
        if self.roles is None:self.roles=self.choose_roles();self.feature_state.roles=self.roles
        if self.roles is None:return np.tile(state,(horizon,1)).astype('float32')
        if self.total_issued-self.last_task_progress_issued>self.config.get('no_progress_budget_commands',1200):self.unsupported_failure='demonstration_derived_no_task_progress_budget_exhausted'
        if self.unsupported_failure is not None:return np.tile(state,(horizon,1)).astype('float32')
        self._advance(state)
        if self.unsupported_failure is not None:return np.tile(state,(horizon,1)).astype('float32')
        if self.stage>=5:
            # Continue confidence-aware final verification while preserving attained terminal pose.
            self.task_effects['final_stack']=self._effect(4);return np.tile(state,(horizon,1)).astype('float32')
        if self.plan is None:
            self.awaiting_source_geometry=self.stage in [0,2] and not self.feature_state.source_available(self.stage//2)
            if self.awaiting_source_geometry:return np.tile(state,(horizon,1)).astype('float32')
            self._make_plan(state)
        ids=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);out=self.plan[ids].copy();self.last_prediction=out.copy()
        return out.astype('float32')
    def on_action_issued(self,action):
        action=np.asarray(action,float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Issued action must be finite RAW16')
        self.history.append(action.copy());self.total_issued+=1
        if self.plan is not None and self.cursor<len(self.plan):self.cursor+=1
    def get_debug_state(self):
        return {'skill':NAMES[self.stage] if self.stage<5 else 'terminal','skill_index':self.stage,'plan_cursor':self.cursor,'plan_length':0 if self.plan is None else len(self.plan),'issued_count':self.total_issued,'plan_generation':self.plan_generation,'roles':self.roles,'features':self.feature_state.summary(),'task_effects':self.task_effects,'transition_evidence':self.transition_evidence[-5:],'motion_support':self.last_support,'awaiting_measured_attainment':self.awaiting_attainment,'awaiting_pose_attainment':self.awaiting_pose_attainment,'awaiting_gripper_attainment':self.awaiting_gripper_attainment,'awaiting_source_geometry':self.awaiting_source_geometry,'boundary_feedback':self.boundary_feedback,'recovery_reason':self.recovery_reason,'recovery_mode':self.recovery_mode,'unsupported_failure':self.unsupported_failure}

def load_policy(bundle_dir):return Policy(bundle_dir)
