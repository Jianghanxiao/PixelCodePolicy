"""Classical RGB features and measured-entry, four-skill dual-arm policy.

All numeric assets are fitted by fit.py. No simulator, model service, or data files
are accessed at deployment. Plans are immutable within an invocation.
"""
from pathlib import Path
import json
import numpy as np
import cv2

SKILLS = ('acquire', 'present', 'receive', 'release_withdraw')

def unit(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    out=q / np.maximum(n, 1e-12)
    return np.where(n>1e-12,out,np.array([1.,0.,0.,0.]))

def canonical(q):
    q=np.asarray(q).copy();return q*(1 if q[int(np.argmax(np.abs(q)))]>=0 else -1)

def qmul(a,b):
    a,b=np.broadcast_arrays(a,b); w,x,y,z=np.moveaxis(a,-1,0); v,i,j,k=np.moveaxis(b,-1,0)
    return np.stack((w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v),axis=-1)

def qinv(q):
    return np.asarray(q)*np.array([1.,-1.,-1.,-1.])

def rotate(q,p):
    z=np.zeros(np.asarray(p).shape[:-1]+(1,));return qmul(qmul(q,np.concatenate((z,p),axis=-1)),qinv(q))[...,1:]

def normalize_rows(a):
    a=np.asarray(a,dtype=float).copy()
    for s in (3,11): a[...,s:s+4]=unit(a[...,s:s+4])
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a

def align_quats(a):
    a=np.asarray(a,dtype=float).copy()
    for s in (3,11):
        for t in range(1,len(a)):
            if np.dot(a[t,s:s+4],a[t-1,s:s+4])<0:a[t,s:s+4]*=-1
    return normalize_rows(a)

def candidates(rgb, threshold=210):
    """Dark/colored, elongated connected components in the observed work surface."""
    if rgb is None:return []
    im=np.asarray(rgb)
    if im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3:raise ValueError('RGB must be uint8 HWC')
    h,w=im.shape[:2]; gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    mask=(gray<threshold).astype(np.uint8)
    mask[:int(.2*h)]=0;mask[int(.82*h):]=0;mask[:,:int(.1*w)]=0;mask[:,int(.9*w):]=0
    n,lab,st,_=cv2.connectedComponentsWithStats(mask)
    out=[]
    for k in range(1,n):
        x,y,ww,hh,area=st[k]
        if area<50 or area>3500 or hh<20 or hh>110 or ww>60:continue
        p=np.column_stack(np.where(lab==k))[:,::-1].astype(float)
        vals,v=np.linalg.eigh(np.cov(p.T));axis=v[:,-1]*np.sign(v[1,-1]); center=p.mean(0)
        colors=im[lab==k].astype(float); med=np.median(colors,axis=0);mean=colors.mean(0)
        f=np.r_[center,axis[0],np.sqrt(np.maximum(vals,0)),med,mean,hh,ww]
        # Coordinates refer to the original 320x240 training frame.
        if (h,w)!=(240,320):
            # The adapter's image size is fixed; resize before extraction instead.
            raise ValueError('Expected demonstrated 320x240 head image')
        out.append({'feature':f,'area':int(area),'bbox':[int(x),int(y),int(ww),int(hh)]})
    return out

def type_of(f,p):
    v=np.r_[f[5:11]/255.,f[4]/10.]
    dist=np.sum(((p['type_centers']-v)/p['type_scale'])**2,axis=1)
    return int(np.argmin(dist))

def appearance(f,p):
    c=type_of(f,p);return np.eye(3)[c]

def detect(rgb,p):
    scored=[]
    for c in candidates(rgb,int(p['threshold'])):
        f=c['feature']; typ=type_of(f,p)
        # Shape/color distance excludes the freely varying table position.
        v=f[2:11]; d=np.min(np.sum(((p['shape_bank'][p['shape_types']==typ]-v)/p['shape_scale'])**2,axis=1))
        if d<=float(p['shape_limit']):scored.append((float(d),c))
    if not scored:return {'valid':False,'reason':'no_supported_component'}
    scored.sort(key=lambda x:x[0]);d,c=scored[0]
    if len(scored)>1 and scored[1][0]<float(p['ambiguity_limit']):
        return {'valid':False,'reason':'multiple_supported_components'}
    return {'valid':True,'feature':c['feature'],'type':type_of(c['feature'],p),'distance':d,'bbox':c['bbox'],'reason':'supported_component'}

def update_memory(previous,det,allowed,p):
    """Shared causal memory acceptance; no geometry is manufactured for occlusion."""
    if not allowed or not det['valid']:return previous,False,'unavailable_or_phase_invalid'
    current=det['feature']
    if previous is not None and type_of(current,p)!=type_of(previous,p):return previous,False,'identity_conflict'
    limit=float(p.get('table_position_tolerance',np.inf))
    if previous is not None and np.linalg.norm(current[:2]-previous[:2])>limit:
        return previous,False,'table_geometry_changed'
    return current.copy(),True,'accepted'

def local_state(state,anchor):
    state=normalize_rows(state);q=state[anchor*8+3:anchor*8+7];pos=state[anchor*8:anchor*8+3]
    out=state.copy()
    for arm in (0,1):
        s=8*arm;out[s:s+3]=rotate(qinv(q),state[s:s+3]-pos)
        out[s+3:s+7]=qmul(qinv(q),state[s+3:s+7])
    return out

def local_rows(rows,anchor_state,anchor):
    out=np.asarray(rows).copy();q=anchor_state[anchor*8+3:anchor*8+7];pos=anchor_state[anchor*8:anchor*8+3]
    for arm in (0,1):
        s=8*arm;out[:,s:s+3]=rotate(qinv(q),out[:,s:s+3]-pos);out[:,s+3:s+7]=qmul(qinv(q),out[:,s+3:s+7])
    return normalize_rows(out)

def world_rows(rows,anchor_state,anchor):
    out=np.asarray(rows).copy();q=anchor_state[anchor*8+3:anchor*8+7];pos=anchor_state[anchor*8:anchor*8+3]
    for arm in (0,1):
        s=8*arm;out[:,s:s+3]=rotate(q,out[:,s:s+3])+pos;out[:,s+3:s+7]=qmul(q,out[:,s+3:s+7])
    return normalize_rows(out)

def model_input(stage,role,feature,state,p):
    c=appearance(feature,p);d=8*role;r=8*(1-role)
    if stage==0:return np.r_[feature[:3],c]
    if stage==1:
        q=canonical(state[d+3:d+7])
        return np.r_[state[d:d+3],q,feature[:3],c]
    if stage==2:
        # The measured donor frame anchors the entire receiver trajectory.
        # Regress only residual object geometry in that frame, avoiding noisy
        # near-constant measured pose dimensions as independent predictors.
        return np.r_[feature[:3],c]
    loc=local_state(state,1-role);q=canonical(loc[d+3:d+7])
    return np.r_[loc[d:d+3],q,c]

def evaluate_model(p,stage,role,x):
    key=f'm{stage}_{role}_';z=(x-p[key+'mean'])/p[key+'scale'];
    support=float(np.min(np.linalg.norm(p[key+'train_x']-z,axis=1)))
    kind=int(p[key+'kind'])
    if kind==0:
        y=np.r_[1.,z]@p[key+'beta']
    else:
        ds=np.linalg.norm(p[key+'train_x']-z,axis=1)
        if kind==2:
            # Keep appearance families discrete in local retrieval.
            classes=np.argmax(p[key+'train_x'][:,-3:]*p[key+'scale'][-3:]+p[key+'mean'][-3:],axis=1)
            ds=np.where(classes==int(np.argmax(x[-3:])),ds,np.inf)
        ix=np.argsort(ds)[:min(3,int(np.isfinite(ds).sum()))]
        w=1/np.maximum(ds[ix],.05)**2;w/=w.sum();y=np.tensordot(w,p[key+'train_y'][ix],axes=1)
    return y[:-1].reshape(-1,16),float(y[-1]),support

def finalize_plan(plan,stage,role,state):
    """Apply phase invariants to every normal or resumed plan."""
    plan=normalize_rows(plan);plan[0]=state
    if stage==3:
        g=role*8+7
        plan[:,g]=np.maximum.accumulate(np.maximum(plan[:,g],state[g]))
    return plan

def make_plan(p,stage,role,feature,state):
    state=normalize_rows(state);x=model_input(stage,role,feature,state,p)
    knots,duration,support=evaluate_model(p,stage,role,x)
    # Durations are constrained to observed support, not used as success evidence.
    key=f'm{stage}_{role}_';duration=int(round(np.clip(duration,p[key+'duration_min'],p[key+'duration_max'])))
    anchor=role if stage==2 else 1-role if stage==3 else None
    if anchor is not None:knots=world_rows(knots,state,anchor)
    knots=align_quats(knots)
    mover=role if stage in (0,1,3) else 1-role;other=1-mover;s=8*mover;o=8*other
    # Match the current measured entry exactly, tapering the correction smoothly.
    for arm in (0,1):
        k=8*arm
        if np.dot(knots[0,k+3:k+7],state[k+3:k+7])<0:knots[:,k+3:k+7]*=-1
    alpha=np.linspace(1,0,len(knots))[:,None]
    for arm in ((0,1) if stage==3 else (mover,)):
        k=8*arm
        knots[:,k:k+3]+=alpha*(state[k:k+3]-knots[0,k:k+3])
        knots[:,k+3:k+7]+=alpha*(state[k+3:k+7]-knots[0,k+3:k+7])
    # The other arm demonstrably holds during acquisition/presentation/reception.
    if stage!=3:knots[:,o:o+8]=state[o:o+8]
    t=np.linspace(0,len(knots)-1,duration+1)
    plan=np.stack([np.interp(t,np.arange(len(knots)),knots[:,j]) for j in range(16)],axis=1)
    plan=finalize_plan(plan,stage,role,state)
    return plan,support

def pose_distance(rows,state):
    rows=np.asarray(rows);d=np.zeros(len(rows))
    for s in (0,8):
        d+=np.sum(((rows[:,s:s+3]-state[s:s+3])/.025)**2,axis=1)
        dot=np.clip(np.abs(rows[:,s+3:s+7]@state[s+3:s+7]),0,1)
        d+=(2*np.arccos(dot)/.35)**2+((rows[:,s+7]-state[s+7])/.25)**2
    return d

class Policy:
    def __init__(self,bundle_dir):
        self.directory=Path(bundle_dir)
        with np.load(self.directory/'parameters.npz',allow_pickle=False) as p:self.p={k:p[k] for k in p.files}
        self.reset()
    def reset(self):
        self.feature=None;self.feature_age=0;self.feature_source=None;self.table_valid=False
        self.role=None;self.stage=None;self.plan=None;self.cursor=0;self.attained=0
        self.pending=[];self.pending_at=0;self.total_issued=0;self.last_issued=None
        self.verifications=[];self.invocations=0;self.support=None;self.latest_detection=None
        self.terminal=False;self.last_state=None;self.reentry=None;self.wait_reason=None
        self.no_progress_issued=0;self.progress_issued_mark=0;self.stalled=False;self.memory_update_reason=None
        self.table_contradiction=None
    def _update_feature(self,rgb,state):
        det=detect(rgb,self.p);self.latest_detection={k:v for k,v in det.items() if k!='feature'};self.feature_age+=1
        allowed=self.stage is None or (self.stage==0 and state[self.role*8+7]>.05) or self.table_contradiction is not None
        self.feature,accepted,reason=update_memory(self.feature,det,allowed,self.p)
        self.memory_update_reason=reason
        if accepted:
            self.feature_age=0;self.feature_source='current_rgb';self.table_valid=True
            self.table_contradiction=None
        elif reason in ('identity_conflict','table_geometry_changed'):
            self.table_valid=False
            self.table_contradiction={'reason':reason,'observed_feature':det['feature'].tolist(),'source':'current_supported_rgb','age_decisions':0}
        elif self.table_contradiction is not None:
            self.table_contradiction['age_decisions']+=1
        return det
    def _initialize(self,state,det):
        bank=self.p['reentry_states'];dist=pose_distance(bank,state);idx=int(np.argmin(dist))
        if det['valid'] and np.min(state[[7,15]])>.8 and float(dist[idx])<float(self.p['initial_distance_limit']):
            self.role=int(det['feature'][0]>=float(self.p['role_boundary']));self.stage=0;self.reentry='initial_visual'
        else:
            if float(dist[idx])>float(self.p['reentry_distance_limit']):
                self.wait_reason={'effect':'unsupported_measured_configuration'};return
            if np.min(state[[7,15]])>.8 and float(dist[idx])<float(self.p['initial_distance_limit']) and not det['valid']:
                self.wait_reason={'effect':'initial_object_identity_unknown'};return
            self.role=int(self.p['reentry_roles'][idx]);self.stage=int(self.p['reentry_stages'][idx]);self.reentry='measured_supported_state'
            if self.feature is None:self.feature=self.p['reentry_features'][idx].copy();self.feature_source='measured_state_template_identity';self.table_valid=False
        self._invoke(state)
        if self.reentry=='measured_supported_state':
            knots=self.p['reentry_knots'][int(self.p['reentry_planids'][idx])].copy()
            first=int(round(float(self.p['reentry_progress'][idx])*64))
            suffix=knots[first:].copy()
            if len(suffix)<2:suffix=np.repeat(suffix,2,axis=0)
            blend=np.linspace(1,0,len(suffix))[:,None]
            for arm in (0,1):
                k=arm*8
                if np.dot(suffix[0,k+3:k+7],state[k+3:k+7])<0:suffix[:,k+3:k+7]*=-1
                suffix[:,k:k+3]+=blend*(state[k:k+3]-suffix[0,k:k+3])
                suffix[:,k+3:k+7]+=blend*(state[k+3:k+7]-suffix[0,k+3:k+7])
            n=max(1,int(round((len(self.plan)-1)*(1-float(self.p['reentry_progress'][idx])))))
            t=np.linspace(0,len(suffix)-1,n+1)
            self.plan=finalize_plan(np.stack([np.interp(t,np.arange(len(suffix)),suffix[:,j]) for j in range(16)],axis=1),self.stage,self.role,state)
            self.cursor=0;self.attained=0
    def _invoke(self,state):
        self.plan,self.support=make_plan(self.p,self.stage,self.role,self.feature,state)
        self.cursor=0;self.attained=0;self.invocations+=1;self.pending=[];self.pending_at=0
        self.no_progress_issued=0;self.progress_issued_mark=self.total_issued;self.stalled=False;self.wait_reason=None
        if self.stage>0:self.table_valid=False
    def _verify(self,state,det):
        if self.table_contradiction is not None:
            return False,{'skill':SKILLS[self.stage],'measured_attained':False,'effect':'known_table_geometry_contradiction','effect_condition':False,'contradiction':self.table_contradiction}
        d=8*self.role;r=8*(1-self.role);end=self.plan[-1]
        sides=(d,) if self.stage in (0,1) else (0,8)
        pos=max(np.linalg.norm(state[s:s+3]-end[s:s+3]) for s in sides)
        qerr=max(2*np.arccos(np.clip(abs(np.dot(state[s+3:s+7],end[s+3:s+7])),0,1)) for s in sides)
        attained=pos<=float(self.p['endpoint_position_tolerance'][self.stage]) and qerr<=float(self.p['endpoint_angle_tolerance'][self.stage])
        if self.stage==0:
            effect='gripper_closed_object_attachment_unknown' if state[d+7]<.15 else 'closure_not_measured'
            valid=state[d+7]<.15
        elif self.stage==1:
            # A positively identified object still at its old table location contradicts pickup.
            visible_on_table=bool(det['valid'] and type_of(det['feature'],self.p)==type_of(self.feature,self.p) and np.linalg.norm(det['feature'][:2]-self.feature[:2])<float(self.p['table_position_tolerance']))
            effect='object_still_on_table' if visible_on_table else 'table_empty_or_occluded_attachment_unknown'
            valid=state[d+7]<.15 and not visible_on_table
        elif self.stage==2:
            relative=np.linalg.norm((state[r:r+3]-state[d:d+3])-(end[r:r+3]-end[d:d+3]))
            valid=state[r+7]<.15 and relative<float(self.p['relative_position_tolerance'])
            # The recorded bilateral-closed dwell is shorter than one 16-row
            # observation interval. A receiver-held, donor-releasing state at
            # the same relative geometry is a demonstrated continuation.
            effect=('bilateral_grip_and_relative_pose_object_contact_unknown' if state[d+7]<.2 else 'receiver_closed_donor_release_in_progress_contact_unknown') if valid else 'receiver_grip_or_relative_pose_not_measured'
        else:
            valid=state[d+7]>.8 and state[r+7]<.15;effect='donor_open_receiver_closed_transfer_visually_unknown'
        record={'skill':SKILLS[self.stage],'measured_attained':bool(attained),'position_error_m':float(pos),'angle_error_rad':float(qerr),'effect':effect,'effect_condition':bool(valid),'issued_to_end':self.cursor>=len(self.plan)-1}
        return bool(attained and valid),record
    def predict(self,observation,horizon=16):
        if type(horizon)is not int or horizon<1:raise ValueError('horizon must be a positive int')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('Current measured RAW16 state is required')
        state=np.asarray(state,dtype=float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid measured state')
        state=normalize_rows(state);self.last_state=state.copy();det=self._update_feature(getattr(observation,'rgb',None),state)
        if self.table_contradiction is not None:
            # A positively contradicted table estimate cannot parameterize any
            # subsequent skill. Missing images do not erase known evidence.
            # No demonstrated relocation/missed-grasp recovery is invented.
            self.wait_reason={'effect':'unsupported_table_geometry_contradiction','contradiction':self.table_contradiction}
            out=np.repeat(state[None],horizon,axis=0)
            self.pending=[(None,a.copy()) for a in out];self.pending_at=0
            return out.astype(np.float32)
        if self.plan is None:self._initialize(state,det)
        if self.plan is None:
            out=np.repeat(state[None],horizon,axis=0);self.pending=[(None,a.copy()) for a in out];self.pending_at=0;return out.astype(np.float32)
        if self.terminal:
            out=np.repeat(self.plan[-1:],[horizon],axis=0);self.pending=[(None,a.copy()) for a in out];self.pending_at=0;return out.astype(np.float32)
        end=len(self.plan)-1
        # Search only already issued prefix. Measured attainment cannot be fabricated by prediction.
        lo=max(0,self.attained-2);hi=min(end,self.cursor)
        if hi>=lo:
            ds=pose_distance(self.plan[lo:hi+1],state);nearest=lo+int(np.argmin(ds))
            if float(np.min(ds))<=float(self.p['progress_distance_limit']):
                if nearest>self.attained:self.progress_issued_mark=self.total_issued;self.stalled=False
                self.attained=max(self.attained,nearest)
        self.no_progress_issued=self.total_issued-self.progress_issued_mark
        self.stalled=self.no_progress_issued>int(self.p['no_progress_budget'][self.stage])
        # Measured geometric/effect attainment may precede the issued endpoint.
        # This permits supported continuation when the native controller moves
        # faster than the learned successor-pose timing, without granting
        # command issuance any claim of physical success.
        complete,record=self._verify(state,det)
        if self.cursor>=end or complete:
            if complete:
                self.verifications.append(record)
                if self.stage==3:self.terminal=True
                else:self.stage+=1;self._invoke(state);end=len(self.plan)-1
            else:self.wait_reason=record
        if self.terminal:
            out=np.repeat(self.plan[-1:],[horizon],axis=0);indices=[None]*horizon
        elif self.stalled:
            # No demonstrated recovery from sustained lack of measured progress.
            # Hold the measured pose and recheck every observation; a supported
            # measurement/effect resumes the same invocation, without a visit cap.
            out=np.repeat(state[None],horizon,axis=0);indices=[None]*horizon
            self.wait_reason={'effect':'no_measured_progress_within_demonstrated_skill_budget','budget_actions':int(self.p['no_progress_budget'][self.stage])}
        else:
            # Replay unachieved issued suffix without discarding the current invocation.
            start=min(self.cursor,self.attained)
            indices=[min(end,start+j+1) for j in range(horizon)]
            out=self.plan[indices].copy()
        self.pending=[(i,a.copy()) for i,a in zip(indices,out)];self.pending_at=0
        return normalize_rows(out).astype(np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Invalid issued action')
        self.total_issued+=1;self.last_issued=a.copy()
        if self.pending_at<len(self.pending):
            idx,expected=self.pending[self.pending_at]
            # Equivalent quaternion signs are accepted by pose distance.
            if float(pose_distance(expected[None],normalize_rows(a))[0])<1e-7:
                if idx is not None:self.cursor=max(self.cursor,int(idx))
                self.pending_at+=1
    def get_debug_state(self):
        return {'skill':SKILLS[self.stage] if self.stage is not None else None,'donor':'left' if self.role==0 else 'right' if self.role==1 else None,'issued_cursor':self.cursor,'measured_attained_index':self.attained,'plan_length':len(self.plan) if self.plan is not None else 0,'total_issued':self.total_issued,'feature_age_decisions':self.feature_age,'feature_source':self.feature_source,'table_geometry_valid':self.table_valid,'detection':self.latest_detection,'invocations':self.invocations,'support_distance':self.support,'verification':self.verifications[-1:] if self.verifications else [],'wait_reason':self.wait_reason,'terminal':self.terminal,'reentry':self.reentry,'memory_update_reason':self.memory_update_reason,'no_progress_issued':self.no_progress_issued,'stalled':self.stalled,'table_contradiction':self.table_contradiction}

def load_policy(bundle_dir):return Policy(bundle_dir)
