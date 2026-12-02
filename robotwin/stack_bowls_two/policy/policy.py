"""Interpretable causal contour memory and four demonstrated manipulation skills."""
from pathlib import Path
import json
import numpy as np
import cv2

POSITION = np.array([0, 1, 2, 8, 9, 10])

def unit(q):
    q=np.asarray(q,dtype=float)
    norm=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(norm<1e-12):raise ValueError('nonzero quaternion required')
    return q/norm

def canonical_quaternions(a):
    a=np.asarray(a,dtype=float).copy()
    for j in (3,11):
        q=unit(a[...,j:j+4])
        # This convention is only numerical; physical distances use abs(dot).
        sign=np.where(q[...,0:1]<0,-1.,1.)
        a[...,j:j+4]=q*sign
    a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
    return a

def rotation6(q):
    w,x,y,z=unit(q)
    return np.array([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),
                     2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)])

def orientation_error(a,b):
    dots=np.abs(np.sum(unit(a)*unit(b),axis=-1))
    return 2*np.arccos(np.clip(dots,0,1))

def detect(rgb, method='chroma', center='centroid'):
    """Color interiors plus directed wall grouping; no isotropic object merging."""
    im=np.asarray(rgb)
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    f=im.astype(np.int16)
    if method=='chroma':
        mask=(f[:,:,2]-f[:,:,0]>12)&(f[:,:,1]-f[:,:,0]>6)&(hsv[:,:,1]>=40)
    elif method=='hsv':
        mask=(hsv[:,:,0]>=85)&(hsv[:,:,0]<=120)&(hsv[:,:,1]>=65)&(hsv[:,:,2]>=28)
    else: raise ValueError(method)
    mask=mask.astype(np.uint8)
    n,labels,stats,cents=cv2.connectedComponentsWithStats(mask)
    comps=[i for i in range(1,n) if stats[i,4]>=65 and stats[i,2]>=5 and stats[i,3]>=4]
    groups=[]
    for i in sorted(comps,key=lambda k:-stats[k,4]):
        x,y,w,h,area=stats[i]
        chosen=None
        for group in groups:
            for j in group:
                xx,yy,ww,hh,_=stats[j]
                overlap=max(0,min(x+w,xx+ww)-max(x,xx))
                gap=max(0,max(y,yy)-min(y+h,yy+hh))
                if overlap>=.6*min(w,ww) and abs(cents[i,0]-cents[j,0])<=.35*max(w,ww) and gap<=10:
                    chosen=group;break
            if chosen is not None:break
        if chosen is None:groups.append([i])
        else: chosen.append(i)
    out=[]
    H,W=mask.shape
    for group in groups:
        gm=np.isin(labels,group).astype(np.uint8)
        ys,xs=np.nonzero(gm); area=len(xs)
        if area<180:continue
        xmin,xmax,ymin,ymax=int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())
        w=xmax-xmin+1;h=ymax-ymin+1
        if w<9 or h<12:continue
        contours=cv2.findContours(gm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        pts=np.concatenate(contours).reshape(-1,2)
        # Remove the image boundary before fitting a cropped silhouette ellipse.
        clean=pts[(pts[:,0]>1)&(pts[:,0]<W-2)&(pts[:,1]>1)&(pts[:,1]<H-2)]
        cx,cy=float(xs.mean()),float(ys.mean());ex,ey=cx,cy;ew,eh=float(w),float(h)
        if len(clean)>=5:
            (ex,ey),(ew,eh),_=cv2.fitEllipse(clean.astype(np.float32).reshape(-1,1,2))
        clipped=bool(xmin<=1 or xmax>=W-2 or ymin<=1 or ymax>=H-2)
        # Do not trust unconstrained extrapolations from tiny partial arcs.
        ellipse_valid=np.isfinite([ex,ey,ew,eh]).all() and max(ew,eh)<130 and abs(ex-cx)<45 and abs(ey-cy)<35
        if not ellipse_valid: ex,ey,ew,eh=cx,cy,float(w),float(h)
        x,y=(ex,ey) if center=='ellipse' else (cx,cy)
        out.append({'xy':np.array([x,y],float),'shape':np.array([cx,cy,ex,ey,w,h],float),
                    'area':float(area),'clipped':clipped,'quality':float(min(1.,area/650.)),
                    'ellipse_valid':bool(ellipse_valid)})
    return sorted(out,key=lambda d:-d['area'])[:5]

class FeatureState:
    """Causal observations, retained source geometry and explicit stale/invalid flags."""
    def __init__(self, config):
        self.config=config;self.tick=-1;self.tracks=[None,None];self.initial=None
        self.candidates=[];self.base=None;self.events=[];self.last_measured=None
        self.pending_source=None
    def _copy(self,d,source='detected'):
        return {**d,'xy':d['xy'].copy(),'shape':d['shape'].copy(),'age':0,'valid':True,'source':source}
    def update(self,rgb,measured,stage,detections=None):
        self.tick+=1;self.last_measured=np.asarray(measured,float).copy()
        ds=detect(rgb,self.config['feature_method'],self.config['feature_center']) if detections is None else detections
        self.candidates=ds
        for t in self.tracks:
            if t is not None:t['age']+=1
        if self.initial is not None:
            for t in self.initial:t['age']+=1
        if self.base is not None:self.base['age']+=1
        if self.initial is None:
            # Two distinct interiors are required; small satellites were grouped.
            chosen=[]
            for d in ds:
                if not any(np.linalg.norm(d['xy']-c['xy'])<38 for c in chosen):chosen.append(d)
                if len(chosen)==2:break
            if len(chosen)==2:
                chosen.sort(key=lambda d:-d['xy'][1])
                self.tracks=[self._copy(d) for d in chosen]
                self.initial=[self._copy(d,'episode_initial_reference') for d in chosen]
            return self.snapshot()
        # The unhandled second object can shift during the first interaction.
        # Prefer its historical correspondence; after base placement, exclude the base.
        if stage<=2 and self.tracks[1] is not None:
            candidates=list(ds)
            if stage>=1:
                goal=np.array(self.config['base_center'])
                candidates=[d for d in ds if np.linalg.norm(d['xy']-goal)>self.config['base_exclusion_radius']]
            if candidates:
                prev=self.tracks[1]
                distances=np.array([np.linalg.norm(d['xy']-prev['xy']) for d in candidates])
                order=np.argsort(distances);d=candidates[int(order[0])]
                gap=float(distances[order[1]]-distances[order[0]]) if len(order)>1 else float('inf')
                if distances[order[0]]<=self.config['source_update_radius'] and gap>=self.config['correspondence_margin']:
                    self.tracks[1]=self._copy(d)
                    self.pending_source=None
                elif stage>=2 and len(candidates)==1:
                    support=self.config['appearance_support']['cropped' if d['clipped'] else 'full']
                    aspect=float(d['shape'][4]/max(d['shape'][5],1))
                    supported=support['area'][0]<=d['area']<=support['area'][1] and support['aspect'][0]<=aspect<=support['aspect'][1]
                    previous=self.pending_source
                    stable=previous is not None and np.linalg.norm(previous['xy']-d['xy'])<=self.config['reacquisition_consistency_radius']
                    count=previous['count']+1 if stable and supported else (1 if supported else 0)
                    historical_match=supported and np.linalg.norm(d['xy']-self.initial[1]['xy'])<=self.config['reacquisition_consistency_radius']
                    self.pending_source={'xy':d['xy'].copy(),'count':count}
                    if historical_match or count>=2:
                        source='historical_correspondence_restored' if historical_match else 'corroborated_unique_nonbase_reacquisition'
                        self.tracks[1]=self._copy(d,source)
                        self.events.append('second_source_reacquired')
                        self.pending_source=None
                    else:self.events.append('unconfirmed_source_displacement_preserved')
                else:
                    self.pending_source=None
                    self.events.append('ambiguous_source_preserved')
            else:self.pending_source=None
        if stage>=1:
            goal=np.array(self.config['base_center'])
            near=sorted(ds,key=lambda d:np.linalg.norm(d['xy']-goal))
            if near and np.linalg.norm(near[0]['xy']-goal)<=self.config['base_detection_radius']:
                self.base=self._copy(near[0])
        # First source becomes an interaction-dependent record, never a fresh static pose.
        if stage>=1 and self.tracks[0] is not None:
            self.tracks[0]['valid']=False;self.tracks[0]['source']='invalidated_after_acquisition'
        if stage>=3 and self.tracks[1] is not None:
            self.tracks[1]['valid']=False;self.tracks[1]['source']='invalidated_after_acquisition'
        return self.snapshot()
    def snapshot(self):
        def enc(d):
            if d is None:return None
            return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in d.items()}
        return {'tick':self.tick,'tracks':[enc(t) for t in self.tracks],
                'initial':None if self.initial is None else [enc(t) for t in self.initial],
                'base':enc(self.base),'candidates':[enc(d) for d in self.candidates],
                'pending_source':enc(self.pending_source),'events':self.events[-8:]}

def entry_vector(feature, measured, skill, arms):
    """Exactly the same entry function is called in fitting and deployment."""
    state=canonical_quaternions(np.asarray(measured,float))
    active=arms[0 if skill<2 else 1];base=active*8;other=(1-active)*8
    source=feature.tracks[0 if skill<2 else 1]
    sh=source['shape']/np.array([320,240,320,240,80,80])
    initial=feature.initial[0 if skill<2 else 1]['xy']/np.array([320,240])
    goal=np.array(feature.config['base_center'])/np.array([320,240])
    if feature.base is not None and feature.base['age']<=2:goal=feature.base['xy']/np.array([320,240])
    # All geometry is causal. Rotation matrices enforce quaternion sign equivalence.
    representation=feature.config.get('entry_representation','full')
    if representation in ('compact','geometric'):
        xyz=state[base:base+3];rot=rotation6(state[base+3:base+7]);inactive=state[other:other+3]
        same=float(arms[0]==arms[1])
        if skill in (0,2):
            xy=source['xy']/np.array([320,240])
            v=np.r_[xy,xyz,rot,inactive,same]
            if representation=='geometric':v=np.r_[v,xy[0]*xy[1],xy**2,xyz[:2]*xy]
        elif skill==1:v=np.r_[xyz,rot,inactive,same]
        else:v=np.r_[xyz,rot,inactive,rotation6(state[other+3:other+7]),goal,same]
        return np.asarray(v,float)
    if skill in (0,2):
        v=np.r_[sh,goal,state[base:base+3],state[other:other+3],rotation6(state[base+3:base+7]),float(arms[0]==arms[1])]
    else:
        v=np.r_[initial,goal,state[base:base+3],rotation6(state[base+3:base+7]),state[other:other+3],rotation6(state[other+3:other+7]),float(arms[0]==arms[1])]
    return np.asarray(v,float)

def resample(a, n):
    a=canonical_quaternions(a)
    # Align adjacent representatives before interpolation, including the w=0
    # boundary. Canonicalizing w alone is not temporal alignment near 180 deg.
    for start in (3,11):
        for t in range(1,len(a)):
            if np.dot(a[t-1,start:start+4],a[t,start:start+4])<0:
                a[t,start:start+4]*=-1
    grid=np.linspace(0,len(a)-1,n)
    out=np.column_stack([np.interp(grid,np.arange(len(a)),a[:,j]) for j in range(16)])
    # Piecewise orientation interpolation follows aligned signs and is normalized.
    return canonical_quaternions(out)

def local_prediction(x, X, Y, kind, ridge):
    mean=X.mean(0);scale=np.maximum(X.std(0),.025)
    z=(X-mean)/scale;zz=(x-mean)/scale
    distance=np.mean((z-zz)**2,axis=1)
    nearest=int(np.argmin(distance))
    if kind=='nearest':return Y[nearest].copy(),float(np.sqrt(distance[nearest])),1.
    weights=np.ones(len(X))
    if kind=='local_ridge':
        width=max(float(np.partition(distance,min(5,len(distance)-1))[min(5,len(distance)-1)]),.3)
        weights=np.exp(-distance/(2*width))
    design=np.column_stack([np.ones(len(X)),z-zz])
    reg=np.eye(design.shape[1])*ridge;reg[0,0]=1e-8
    matrix=design.T@(design*weights[:,None])+reg
    coef=np.linalg.solve(matrix,design.T@(Y.reshape(len(Y),-1)*weights[:,None]))
    # Prediction at the causal entry is the intercept in the centered design.
    return coef[0].reshape(Y.shape[1:]),float(np.sqrt(distance[nearest])),float(np.linalg.cond(matrix))

class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir=Path(bundle_dir)
        self.config=json.loads((self.bundle_dir/'config.json').read_text())
        self.parameters=dict(np.load(self.bundle_dir/'parameters.npz',allow_pickle=False))
        self.reset()
    def reset(self):
        self.features=FeatureState(self.config);self.skill=0;self.arms=None
        self.plan=None;self.cursor=0;self.pending=[];self.issued=[];self.entries=[]
        self.effects=[];self.status='uninitialized';self.measured=None;self.support=None
        self.command_mismatches=0;self.last_action=None;self.terminal_pose=None;self.base_entry_evidence=None
    def _route(self):
        threshold=self.config['arm_split_x']
        return [int(t['xy'][0]>threshold) for t in self.features.initial]
    def _plan(self):
        x=entry_vector(self.features,self.measured,self.skill,self.arms)
        group=f's{self.skill}_a{self.arms[0 if self.skill<2 else 1]}'
        X=self.parameters[group+'_X'];Y=self.parameters[group+'_Y'];dur=self.parameters[group+'_duration']
        out,support,condition=local_prediction(x,X,Y,self.config['controller'],self.config['ridge'])
        predicted_duration,_,_=local_prediction(x,X,dur[:,None],self.config['duration_controller'],self.config['duration_ridge'])
        # Durations stay in demonstrated native-row support and normal skill boundaries are horizon-aligned.
        length=int(np.round(float(predicted_duration[0])/16)*16)
        length=max(16,min(length,int(np.max(dur)+16)))
        plan=resample(out,length+1)
        # Make first pose physically continuous without displacing the eventual contact goal.
        blend=np.maximum(0,1-np.arange(length+1)/max(1,min(24,length//3)))**2
        for start in (0,8):
            delta=self.measured[start:start+3]-plan[0,start:start+3]
            plan[:,start:start+3]+=blend[:,None]*delta
            q=self.measured[start+3:start+7];reference=plan[0,start+3:start+7]
            if np.dot(q,reference)<0:q=-q
            plan[:,start+3:start+7]=unit(plan[:,start+3:start+7]+blend[:,None]*(q-reference))
        if self.skill==2 and self.features.base is not None:
            self.base_entry_evidence={'xy':self.features.base['xy'].copy(),'area':self.features.base['area']}
        self.plan=canonical_quaternions(plan[1:]);self.cursor=0
        self.support={'nearest_standardized_rms':support,'normal_matrix_condition':condition,'group':group}
        self.entries.append({'skill':self.skill,'features':x.tolist(),'measured':self.measured.tolist(),
                             'issued_count':len(self.issued),'feature_state':self.features.snapshot(),'length':length})
        self.status='executing'
    def _verify(self):
        active=self.arms[0 if self.skill<2 else 1];j=active*8
        target=self.plan[-1];distance=float(np.linalg.norm(self.measured[j:j+3]-target[j:j+3]))
        angle=float(orientation_error(self.measured[j+3:j+7],target[j+3:j+7]))
        grip=float(self.measured[j+7]);expected_closed=self.skill in (0,2)
        grip_ok=(grip<self.config['closed_measured_max']) if expected_closed else (grip>self.config['open_measured_min'])
        base=self.features.base;effect='unknown';evidence=[]
        if grip_ok:evidence.append('measured_gripper_consistent')
        if self.skill==1 and grip_ok and base is not None and base['age']==0:
            moved=np.linalg.norm(base['xy']-self.features.initial[0]['xy'])
            if moved>self.config['effect_displacement_min']:
                effect='supported_base_relocation';evidence.append('fresh_interior_at_learned_placement_region')
        if self.skill==3 and grip_ok and base is not None and base['age']==0:
            source=self.features.tracks[1]
            remaining=[d for d in self.features.candidates if np.linalg.norm(d['xy']-source['xy'])<self.config['unchanged_source_radius'] and np.linalg.norm(d['xy']-base['xy'])>self.config['base_exclusion_radius']]
            if remaining and source['quality']>=.8:
                effect='contradicted_top_relocation';evidence.append('separate_interior_remains_at_second_source')
            elif self.base_entry_evidence is not None:
                ratio=base['area']/max(self.base_entry_evidence['area'],1)
                shift=float(np.linalg.norm(base['xy']-self.base_entry_evidence['xy']))
                bounds=self.config['final_to_base_area_ratio_support']
                if bounds[0]<=ratio<=bounds[1] and shift<=self.config['final_to_base_center_shift_support']:
                    effect='supported_co_location_appearance'
                    evidence.extend(['destination_shape_within_demonstrated_relative_support','no_separate_second_source'])
        # A measured open gripper after an acquisition contradicts applicability of carrying.
        contradiction=expected_closed and grip>self.config['acquisition_open_contradiction']
        receipt={'skill':self.skill,'trajectory_consumed':True,'measured_position_error_m':distance,
                 'measured_orientation_error_rad':angle,'measured_gripper':grip,'gripper_consistent':bool(grip_ok),
                 'attainment_supported':bool(distance<=self.config['attainment_position_tolerance'] and angle<=self.config['attainment_angle_tolerance']),
                 'task_effect':effect,'evidence':evidence,'applicability_contradiction':bool(contradiction)}
        self.effects.append(receipt)
        return not contradiction
    def predict(self, observation, horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        measured=getattr(observation,'robot_state',None)
        if measured is None:raise ValueError('current measured RAW16 required')
        self.measured=canonical_quaternions(np.asarray(measured,float))
        if self.measured.shape!=(16,) or not np.isfinite(self.measured).all():raise ValueError('finite measured RAW16 required')
        if getattr(observation,'rgb',None) is None:raise ValueError('current head RGB required')
        # At a finished boundary, refresh geometry in the following skill's context.
        context=min(self.skill+(self.plan is not None and self.cursor>=len(self.plan)),3)
        self.features.update(observation.rgb,self.measured,context)
        self.pending=[]
        if self.features.initial is None:
            self.status='unsupported_initial_detection';return np.repeat(self.measured[None,:],horizon,axis=0).astype(np.float32)
        if self.arms is None:self.arms=self._route()
        if self.status.startswith('terminal'):
            return np.repeat(self.terminal_pose[None,:],horizon,axis=0).astype(np.float32)
        if self.status=='unsupported_carry_applicability':
            # A fresh closed measurement permits continuation, without restarting or replaying progress.
            j=self.arms[0 if self.skill<2 else 1]*8
            if self.measured[j+7]<=self.config['closed_measured_max']:self.status='executing'
            else:return np.repeat(self.measured[None,:],horizon,axis=0).astype(np.float32)
        if self.plan is not None and self.cursor>=len(self.plan):
            if not self._verify():
                self.status='unsupported_carry_applicability';return np.repeat(self.measured[None,:],horizon,axis=0).astype(np.float32)
            if self.skill==3:
                self.status=('terminal_incomplete' if self.effects[-1]['task_effect']=='contradicted_top_relocation' else 'terminal');self.terminal_pose=self.plan[-1].copy()
            else:self.skill+=1;self.plan=None
        if self.status.startswith('terminal'):return np.repeat(self.terminal_pose[None,:],horizon,axis=0).astype(np.float32)
        if self.plan is None:self._plan()
        indices=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1)
        out=self.plan[indices].astype(np.float32)
        self.pending=[(int(i),row.copy()) for i,row in zip(indices,out)]
        return out
    def on_action_issued(self, action):
        raw=np.asarray(action,float).copy()
        if raw.shape!=(16,) or not np.isfinite(raw).all():raise ValueError('finite issued RAW16 required')
        a=canonical_quaternions(raw)
        self.issued.append(raw);self.last_action=raw.copy()
        if self.pending:
            i,expected=self.pending.pop(0)
            same=np.allclose(a[POSITION],expected[POSITION],atol=2e-5,rtol=0)
            same=bool(same and np.allclose(a[[7,15]],expected[[7,15]],atol=2e-5,rtol=0))
            same=bool(same and all(float(orientation_error(a[j:j+4],expected[j:j+4]))<1e-3 for j in (3,11)))
            if same:self.cursor=max(self.cursor,i+1)
            else:self.command_mismatches+=1
    def get_debug_state(self):
        return {'status':self.status,'skill':self.skill,'arms':self.arms,'cursor':self.cursor,
                'planned_length':None if self.plan is None else len(self.plan),'actually_issued_count':len(self.issued),
                'command_mismatches':self.command_mismatches,'feature_state':self.features.snapshot(),
                'support':self.support,'last_effect':self.effects[-1] if self.effects else None,
                'retries':'no demonstrated recovery; no automatic replay'}

def load_policy(bundle_dir):
    return Policy(bundle_dir)
