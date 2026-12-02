"""Classical appearance geometry and measured-feedback skill composition."""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.spatial.transform import Rotation as Rotation


def rotation(q):
    q=np.asarray(q,dtype=float)
    return Rotation.from_quat(q[..., [1,2,3,0]])

def quaternion(r):
    return r.as_quat()[..., [3,0,1,2]]

def normalize(a):
    a=np.asarray(a,dtype=float).copy()
    for k in (3,11):a[...,k:k+4]/=np.maximum(np.linalg.norm(a[...,k:k+4],axis=-1,keepdims=True),1e-12)
    a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
    return a.astype(np.float32)

def interpolate(a,n):
    x=np.linspace(0,1,len(a));t=np.linspace(0,1,n)
    b=np.stack([np.interp(t,x,a[:,k]) for k in range(a.shape[1])],axis=1)
    return b

def canonical_features(target,arm):
    sg=1 if arm==8 else -1
    yaw=float(np.arctan2(rotation(target[3:7]).as_matrix()[1,2],rotation(target[3:7]).as_matrix()[0,2]))
    return np.array([sg*target[0],target[1],target[2],np.sin(yaw),sg*np.cos(yaw)])

def polynomial(f):
    return np.r_[1.,f, f[0]*f[:3],f[1]*f[1:3],f[2]*f[2:3]]

def xy_features(center,direction,appearance):
    u,v=(np.asarray(center)-[160,120])/[100,80]
    c,s=direction
    one=np.array([appearance==x for x in ('red','blue','achromatic')],float)
    return np.r_[1.,u,v,c,s]

def direction_features(center,axis):
    u,v=(np.asarray(center)-[160,120])/[100,80];x,y=axis
    return np.array([x,y,x*u,x*v,y*u,y*v])

def press_features(entry,object_feature):
    r=rotation(entry[3:7]);mat=r.as_matrix();yaw=float(np.arctan2(mat[1,2],mat[0,2]));ideal=Rotation.from_euler('ZYX',[yaw,np.pi/2,0]);tilt=(ideal.inv()*r).as_rotvec()
    one=np.array([object_feature['appearance']==x for x in ('red','blue')],float)
    relative=(entry[:2]-object_feature['target'][:2])/.05
    return np.r_[1,np.sin(yaw),np.cos(yaw),(entry[2]-1.)/.02,one,tilt,relative]

class Geometry:
    def __init__(self,data,extract):self.d=data;self.extract=extract
    def match(self,f,exclude=None):
        patch=f['patch'];kind=f['appearance'];scores=[]
        for j,p in enumerate(self.d['patches']):
            if exclude is not None and int(self.d['ids'][j])==exclude:continue
            if kind=='red':
                opts=[(float(np.mean((patch-p[::sy,::sx])**2)),sx,sy) for sx in (1,-1) for sy in (1,-1)]
            elif kind=='blue':
                a=patch.mean(0);b=p.mean(0);opts=[(float(np.mean((a-b[::sx])**2)),sx,1) for sx in (1,-1)]
            else:
                a=patch.mean((0,2));b=p.mean((0,2));opts=[(float(np.mean((a-b[::sx])**2)),sx,1) for sx in (1,-1)]
            for cost,sx,sy in opts:scores.append((cost,j,int(self.d['signs'][j])*sx,sx,sy))
        scores.sort()
        if not scores:return None
        best=scores[0];opposite=[x[0] for x in scores if x[2]!=best[2]]
        geometry=next((x for x in scores if self.d['appearances'][x[1]]==kind),best)
        margin=(min(opposite)-best[0]) if opposite else 1.
        return {'cost':best[0],'index':best[1],'sign':best[2],'margin':float(margin),'scores':scores,'geometry_index':geometry[1]}
    def estimate(self,rgb,prior=None,exclude=None):
        f=self.extract(rgb,prior)
        if not f.get('valid'):return f
        m=self.match(f,exclude)
        if m is None:return {'valid':False,'reason':'unsupported_appearance'}
        sign=m['sign'];axis=sign*np.array(f['axis']);v=direction_features(f['center'],axis)@self.d['direction_weights'];v/=max(np.linalg.norm(v),1e-9)
        yaw=float(np.arctan2(v[1],v[0]));xyz=np.r_[xy_features(f['center'],v,f['appearance'])@self.d['xy_weights'],0.]
        # A compact appearance match preserves model-dependent device height and tilt.
        j=m['geometry_index'];xyz[2]=self.d['targets'][j,2]
        q=quaternion(Rotation.from_rotvec([0,0,yaw-self.d['yaws'][j]])*rotation(self.d['targets'][j,3:7]))
        bound=float(self.d['direction_cost_bounds'][('red','blue','achromatic').index(f['appearance'])]);f.update(match=m,direction=v,yaw=yaw,target=np.r_[xyz,q,1.],valid=True,direction_within_fit_support=bool(m['cost']<=bound),direction_support_bound=bound)
        return f

class FeatureState:
    def __init__(self,geometry):self.geometry=geometry;self.reset()
    def reset(self):
        self.object=None;self.robot_state=None;self.issued_history=[];self.age=0;self.updates=0;self.rejections=0;self.contradictions=0;self.pending=None;self.last_reason='uninitialized';self.last=None
    def update(self,rgb,measured,tick):
        self.robot_state=np.asarray(measured,dtype=np.float32).copy();self.age+=1
        if rgb is None:self.last_reason='missing_rgb';return
        prior=self.object['center'] if self.object is not None else None
        f=self.geometry.estimate(rgb,prior);self.last=f
        if not f.get('valid'):self.rejections+=1;self.last_reason=f.get('reason','missing');return
        d=self.geometry.d;area=float(f['area']);ratio=float(f['ratio']);cost=float(f['match']['cost'])
        supported=(d['feature_area_bounds'][0]<=area<=d['feature_area_bounds'][1] and ratio>=d['feature_min_ratio'] and cost<=max(float(f['direction_support_bound'])*1.3,.0001))
        if self.object is None:
            if supported:self.object=f;self.age=0;self.updates+=1;self.last_reason='initial_supported_identity'
            else:self.rejections+=1;self.last_reason='initial_appearance_outside_support'
            return
        old=self.object;shift=np.linalg.norm(np.array(f['center'])-old['center']);angle=abs(np.arctan2(np.sin(f['yaw']-old['yaw']),np.cos(f['yaw']-old['yaw'])))
        same=f['appearance']==old['appearance']
        shape=area/max(float(old['area']),1)
        # Robot overlap is observable from dark pixels around the retained device.
        x,y=np.round(old['center']).astype(int);crop=rgb[max(0,y-24):y+25,max(0,x-30):x+31]
        dark_fraction=float(np.mean(crop.max(2)<65)) if crop.size else 1.
        occluded=dark_fraction>d['occlusion_dark_fraction'] or shape<d['feature_area_ratio_bounds'][0] or shape>d['feature_area_ratio_bounds'][1]
        if supported and same and not occluded and shift<=d['update_shift_max'] and angle<=d['update_angle_max']:
            self.object=f;self.age=0;self.updates+=1;self.pending=None;self.last_reason='fresh_consistent_identity'
        elif supported and same and not occluded and shift<=d['contradiction_shift_max']:
            # Two independent decision observations can replace contradicted old geometry.
            if self.pending is not None and np.linalg.norm(np.array(f['center'])-self.pending['center'])<d['update_shift_max'] and abs(np.arctan2(np.sin(f['yaw']-self.pending['yaw']),np.cos(f['yaw']-self.pending['yaw'])))<d['update_angle_max']:
                self.object=f;self.age=0;self.updates+=1;self.contradictions+=1;self.pending=None;self.last_reason='confirmed_geometry_correction'
            else:self.pending=f;self.rejections+=1;self.last_reason='contradiction_pending'
        else:self.rejections+=1;self.last_reason='occluded_or_ambiguous_preserve_history'
    def debug(self):
        o=self.object
        return {'valid':o is not None,'measured_robot_state':self.robot_state.tolist() if self.robot_state is not None else None,'actual_issued_count':len(self.issued_history),'geometry_validity':'retained observation reference; current mechanical outcome unverified after contact','source':'current_head_rgb' if self.age==0 else 'causal_rgb_history','age_decisions':self.age,'updates':self.updates,'rejections':self.rejections,'confirmed_corrections':self.contradictions,'last_update_reason':self.last_reason,'center':o['center'] if o is not None else None,'yaw':float(o['yaw']) if o is not None else None,'appearance':o['appearance'] if o is not None else None,'appearance_cost':float(o['match']['cost']) if o is not None else None,'direction_margin':float(o['match']['margin']) if o is not None else None,'direction_within_fit_support':bool(o['direction_within_fit_support']) if o is not None else None,'confidence_probability_calibrated':False}

class Policy:
    def __init__(self,bundle_dir):
        self.bundle=Path(bundle_dir)
        spec=importlib.util.spec_from_file_location('_press_stapler_features_'+str(id(self)),self.bundle/'features.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with np.load(self.bundle/'parameters.npz',allow_pickle=False) as a:self.d={k:a[k] for k in a.files}
        self.geometry=Geometry(self.d,mod.extract);self.features=FeatureState(self.geometry);self.reset()
    def reset(self):
        self.features.reset();self.plans=[];self.cursor=0;self.issued=[];self.features.issued_history=self.issued;self.decision=0;self.arm=None;self.base=None;self.measured=None;self.pending=[];self.pending_pos=0;self.effects={};self.invocations=[];self.attained=0;self.reentry_count=0;self.status='awaiting_observation';self.boundary_wait=False;self.entry_adjustments=[]
    def _route(self,target,measured):
        arm=self.arm;f=canonical_features(target,arm);z=(f-self.d['route_mu'])/self.d['route_scale'];xyz=(polynomial(z)@self.d['route_weights']).reshape(65,3);sg=1 if arm==8 else -1;xyz[:,0]*=sg
        u=np.linspace(0,1,65);xyz+=(1-u[:,None])*(measured[arm:arm+3]-xyz[0])+u[:,None]*(target[:3]-xyz[-1])
        yaw=float(np.arctan2(rotation(target[3:7]).as_matrix()[1,2],rotation(target[3:7]).as_matrix()[0,2]));allowed=np.flatnonzero(self.d['arms']==arm)
        dist=np.sum(((self.d['targets'][allowed,:3]-target[:3])/[.20,.20,.03])**2,axis=1)+(2*np.sin((self.d['yaws'][allowed]-yaw)/2))**2
        j=int(allowed[np.argmin(dist)]);q=self.d['route_quaternions'][j].copy();rr=rotation(q);delta=(rotation(target[3:7])*rr[-1].inv()).as_rotvec();b=3*u*u-2*u*u*u;q=quaternion(Rotation.from_rotvec(b[:,None]*delta)*rr)
        # Entry anchoring keeps the complete route continuous after a supported open-tool reinvocation.
        start_delta=(rotation(measured[arm+3:arm+7])*rotation(q[0]).inv()).as_rotvec();q=quaternion(Rotation.from_rotvec((1-b)[:,None]*start_delta)*rotation(q))
        n=int(np.rint(np.r_[1,z]@self.d['duration_weights']));n=int(np.clip(n,self.d['route_duration_bounds'][0],self.d['route_duration_bounds'][1]))
        seq=np.c_[xyz,q,np.ones(65)];seq=interpolate(seq,n+1)[1:];seq[:,3:7]/=np.linalg.norm(seq[:,3:7],axis=1)[:,None]
        full=np.tile(self.base,(len(seq),1));full[:,arm:arm+8]=seq
        self.route_neighbor=j;self.route_target=target.copy();self.approach_feedback_applied=False;self.approach_correction=np.zeros(3);return normalize(full)
    def _context(self,name):
        o=self.features.object
        return {'skill':name,'decision':self.decision,'issued_count':len(self.issued),'measured_state':self.measured.tolist(),'feature':self.features.debug(),'source':'current_measured_RAW16_and_causal_head_feature_state'}
    def _append(self,name,actions,context):
        start=sum(len(p['actions']) for p in self.plans);self.plans.append({'name':name,'actions':normalize(actions),'start':start,'context':context});self.invocations.append(context)
    def _build_close(self):
        arm=self.arm;o=self.features.object;context=self._context('form_closed_pusher_and_settle');route=self.plans[0]['actions'];target=route[-1,arm:arm+8].copy()
        # Apply the FIT-calibrated entry residual to the unissued approach suffix.
        # This preserves the route/closure junction instead of jumping on closure.
        ri=min(max(self.cursor-1,0),len(route)-1);expected=route[ri,arm:arm+3];residual=self.measured[arm:arm+3]-expected
        norm=np.linalg.norm(residual);bound=float(self.d['entry_residual_support']);correction=np.zeros(3)
        if not self.approach_feedback_applied and norm<=bound:
            correction=self.d['close_feedback_gain']*residual
            if o is not None and self.features.age==0:
                visual_delta=o['target'][:3]-self.route_target[:3]
                if np.linalg.norm(visual_delta)<=self.d['visual_adjustment_support']:correction+=visual_delta
            remaining=len(route)-self.cursor
            if remaining>0:
                blend=np.linspace(0,1,remaining+1)[1:];blend=3*blend*blend-2*blend*blend*blend
                route[self.cursor:,arm:arm+3]+=blend[:,None]*correction
                self.plans[0]['actions']=normalize(route);target=self.plans[0]['actions'][-1,arm:arm+8].copy()
            self.approach_feedback_applied=True;self.approach_correction=correction.copy()
        self.entry_adjustments.append({'skill':'close','residual_m':float(norm),'applied_to_remaining_approach_m':correction.tolist(),'own_entry_source':'latest_current_measured_RAW16_and_shared_FeatureState'})
        j=int(o['match']['geometry_index']) if o is not None else self.route_neighbor;delta=self.d['close_deltas'][j];seq=np.tile(self.base,(44,1));seq[:,arm:arm+3]=target[:3]+delta[:,:3];seq[:,arm+3:arm+7]=quaternion(rotation(target[3:7])*Rotation.from_rotvec(delta[:,3:6]));seq[:,arm+7]=self.d['close_grippers'];self._append('form_closed_pusher_and_settle',seq,context)
    def _build_press(self):
        arm=self.arm;o=self.features.object;context=self._context('press_and_hold');entry=self.features.robot_state[arm:arm+8].copy()
        # This later skill is anchored in its current measured entry, never an initial-image-only fit.
        if self.cursor<len(self.plans[0]['actions'])+20:entry=self.plans[-1]['actions'][-1,arm:arm+8].copy();context['entry_pose_source']='provisional_expected_entry_no_later_measurement'
        else:context['entry_pose_source']='current_measured_RAW16'
        yaw=float(np.arctan2(rotation(entry[3:7]).as_matrix()[1,2],rotation(entry[3:7]).as_matrix()[0,2]));one=np.array([o['appearance']==x for x in ('red','blue','achromatic')],float);f=press_features(entry,o)
        delta=(f@self.d['press_weights']).reshape(40,6);seq=np.tile(self.base,(40,1));seq[:,arm:arm+3]=entry[:3]+delta[:,:3];seq[:,arm+3:arm+7]=quaternion(rotation(entry[3:7])*Rotation.from_rotvec(delta[:,3:6]));seq[:,arm+7]=0.;self._append('press_and_hold',seq,context)
    def _all(self):return np.concatenate([p['actions'] for p in self.plans])
    def _effect_checks(self):
        arm=self.arm;route_end=len(self.plans[0]['actions']);m=self.measured;target=self.route_target;err=float(np.linalg.norm(m[arm:arm+3]-target[:3]));ang=float((rotation(m[arm+3:arm+7]).inv()*rotation(target[3:7])).magnitude());o=self.features.object
        aligned=bool(o is not None and np.linalg.norm(m[arm:arm+2]-o['target'][:2])<=self.d['effect_xy_tolerance'])
        self.effects['approach']={'measured_target_distance_m':err,'measured_orientation_error_rad':ang,'object_relative_alignment':aligned,'attainment':'supported' if err<=self.d['effect_pose_tolerance'] and aligned else 'not_yet_supported','visual_contact':'unknown'}
        self.effects['closed_pusher']={'measured_closed':bool(m[arm+7]<.1),'object_relative_alignment':aligned,'interaction_effect':'unknown' if self.features.age else 'visible_identity_and_alignment_only'}
        if len(self.plans)>2:
            entry=self.plans[2]['context']['measured_state'];drop=float(entry[arm+2]-m[arm+2]);self.effects['press']={'measured_downward_travel_m':drop,'object_relative_alignment':aligned,'pressure_motion_supported':bool(drop>.04 and aligned and m[arm+7]<.1),'device_compression':'unknown','task_success':'unknown'}
        self.boundary_wait=False
        # Supported continuation uses the same endpoint; it never restarts route progress.
        if self.cursor==route_end and (err>self.d['effect_pose_tolerance'] or not aligned):self.boundary_wait=True;self.status='continue_approach_until_measured_alignment'
        if self.cursor==route_end+44 and m[arm+7]>.25:self.boundary_wait=True;self.status='continue_closure_until_measured_closed'
    def predict(self,observation,horizon=16):
        if not isinstance(horizon,int) or horizon<1:raise ValueError('horizon must be a positive integer')
        measured=getattr(observation,'robot_state',None)
        if measured is None:raise ValueError('Current measured RAW16 is required')
        self.measured=normalize(np.asarray(measured)[None])[0];old_corrections=self.features.contradictions;self.features.update(observation.rgb,self.measured,self.decision);self.decision+=1
        if self.features.contradictions>old_corrections and self.plans and self.arm is not None and self.cursor<len(self.plans[0]['actions']) and self.measured[self.arm+7]>.9:self.reenter()
        # Predictions are provisional. Refresh only plans for skills whose first row was never issued.
        while len(self.plans)>1 and self.plans[-1]['start']>=self.cursor:
            removed=self.plans.pop();self.invocations=[x for x in self.invocations if x is not removed['context']]
        if not self.plans:
            if self.features.object is None:self.status='unsupported_visual_geometry';self.pending=[(self.measured.copy(),None)]*horizon;self.pending_pos=0;return np.tile(self.measured,(horizon,1))
            self.base=self.measured.copy();target=self.features.object['target'];self.arm=0 if self.features.object['center'][0]<self.d['arm_pixel_split'] else 8;self._append('approach_device',self._route(target,self.measured),self._context('approach_device'))
        # A genuine measured displacement can localize progress even if callbacks are missing.
        all_actions=self._all();window=np.arange(max(0,self.cursor-2),min(len(all_actions),self.cursor+65))
        if len(window):
            s=self.arm;cost=np.linalg.norm(all_actions[window,s:s+3]-self.measured[s:s+3],axis=1)+.025*np.abs(all_actions[window,s+7]-self.measured[s+7]);best=int(window[np.argmin(cost)])
            current=all_actions[min(self.cursor,len(all_actions)-1),s:s+3];improvement=np.linalg.norm(current-self.measured[s:s+3])-np.min(cost)
            if best+1>self.cursor and improvement>self.d['measured_progress_improvement'] and np.min(cost)<self.d['measured_progress_tolerance']:self.cursor=best+1;self.attained=max(self.attained,best+1)
        self._effect_checks();self.pending=[];out=[]
        if self.boundary_wait:
            a=self._all()[max(0,self.cursor-1)];self.pending=[(a.copy(),None) for _ in range(horizon)];self.pending_pos=0;return np.tile(a,(horizon,1)).astype(np.float32)
        # Instantiate an imminent skill before collecting the returned route prefix,
        # so its supported entry correction also affects those unissued approach rows.
        if len(self.plans)==1 and self.cursor+horizon>len(self.plans[0]['actions']):
            expected=self.plans[0]['actions'][min(max(self.cursor-1,0),len(self.plans[0]['actions'])-1),self.arm:self.arm+3]
            if np.linalg.norm(self.measured[self.arm:self.arm+3]-expected)<=self.d['entry_residual_support'] and self.features.object is not None:self._build_close()
        for i in range(horizon):
            index=self.cursor+i
            while index>=sum(len(p['actions']) for p in self.plans) and len(self.plans)<3:
                if len(self.plans)==1:
                    expected=self.plans[0]['actions'][min(max(self.cursor-1,0),len(self.plans[0]['actions'])-1),self.arm:self.arm+3]
                    residual=float(np.linalg.norm(self.measured[self.arm:self.arm+3]-expected))
                    if residual>self.d['entry_residual_support'] or self.features.object is None:
                        endpoint=self.plans[0]['actions'][-1].copy();self.pending.extend([(endpoint.copy(),None) for _ in range(horizon-i)]);out.extend([endpoint.copy() for _ in range(horizon-i)]);self.status='continue_approach_measured_deviation';self.pending_pos=0;return normalize(out)
                    self._build_close()
                else:
                    if self.measured[self.arm+7]>.25:
                        endpoint=self.plans[-1]['actions'][-1].copy();self.pending.extend([(endpoint.copy(),None) for _ in range(horizon-i)]);out.extend([endpoint.copy() for _ in range(horizon-i)]);self.status='continue_closure_measured_gripper';self.pending_pos=0;return normalize(out)
                    self._build_press()
            bank=self._all();a=bank[min(index,len(bank)-1)].copy();out.append(a);self.pending.append((a,index if index<len(bank) else None))
        self.pending_pos=0;self.status='terminal_hold_effect_unknown' if self.cursor>=len(self._all()) else next((p['name'] for p in self.plans if p['start']<=self.cursor<p['start']+len(p['actions'])),'press_and_hold');return normalize(out)
    def on_action_issued(self,action):
        a=normalize(np.asarray(action)[None])[0];self.issued.append(a.copy())
        if self.pending_pos<len(self.pending):
            expected,index=self.pending[self.pending_pos]
            matched=a.copy()
            for start in (3,11):
                if np.dot(matched[start:start+4],expected[start:start+4])<0:matched[start:start+4]*=-1
            if np.allclose(matched,expected,atol=3e-5,rtol=0) and index is not None:self.cursor=max(self.cursor,index+1)
            self.pending_pos+=1
    def get_debug_state(self):
        return {'stage':self.status,'progress_rows':self.cursor,'issued_count':len(self.issued),'measured_attained_row':self.attained,'active_arm':self.arm,'feature_state':self.features.debug(),'effects':self.effects,'skill_entries':self.invocations,'entry_adjustments':self.entry_adjustments,'reentry_count':self.reentry_count,'completion':'unknown; source-only proxy checks do not establish physical task success'}
    def reenter(self):
        """Supported invocation only while measured tool is open and prior approach unfinished."""
        if self.measured is None or self.arm is None or self.measured[self.arm+7]<.9 or len(self.plans)>1 and self.cursor>=len(self.plans[0]['actions']):return False
        if self.features.object is None or self.features.age>1:return False
        self.plans=[];self.cursor=0;self.pending=[];self.pending_pos=0;self.reentry_count+=1;self._append('approach_device',self._route(self.features.object['target'],self.measured),self._context('approach_device_reentry'));return True

def load_policy(bundle_dir):return Policy(bundle_dir)
