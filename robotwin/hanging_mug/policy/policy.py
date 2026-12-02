"""Demonstration-fitted classical pixel features and causal, complete skill plans."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

SKILLS = ('acquire_left', 'transfer_and_set', 'acquire_right', 'orient_and_carry', 'seat_release_retreat')

def quat_to_six(q):
    q=np.asarray(q,float)
    m=Rotation.from_quat(q[..., [1,2,3,0]]).as_matrix()
    return np.concatenate((m[..., :,0],m[..., :,1]),axis=-1)

def six_to_quat(x):
    x=np.asarray(x,float);a=x[...,:3];b=x[...,3:6]
    a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
    b=b-(a*b).sum(-1,keepdims=True)*a
    bad=np.linalg.norm(b,axis=-1)<1e-7
    if np.any(bad):
        alt=np.zeros_like(b);alt[...,2]=1;alt[...,1]=np.abs(a[...,2])>.9
        b=np.where(bad[...,None],alt-(alt*a).sum(-1,keepdims=True)*a,b)
    b=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-9)
    m=np.stack((a,b,np.cross(a,b)),axis=-1)
    q=Rotation.from_matrix(m.reshape(-1,3,3)).as_quat()[:,[3,0,1,2]]
    return q.reshape(x.shape[:-1]+(4,))

def encode_state(a):
    a=np.asarray(a,float);parts=[]
    for j in (0,8):parts.extend((a[...,j:j+3],quat_to_six(a[...,j+3:j+7]),a[...,j+7:j+8]))
    return np.concatenate(parts,axis=-1)

def decode_state(a):
    a=np.asarray(a,float);out=np.empty(a.shape[:-1]+(16,),float)
    for j,k in ((0,0),(8,10)):
        out[...,j:j+3]=a[...,k:k+3];out[...,j+3:j+7]=six_to_quat(a[...,k+3:k+9]);out[...,j+7]=np.clip(a[...,k+9],0,1)
    return out.astype(np.float32)

def relative_encode(raw,entry,local=False):
    raw=np.asarray(raw,float);parts=[]
    for o in (0,8):
        re=Rotation.from_quat(entry[o+3:o+7][[1,2,3,0]])
        rt=Rotation.from_quat(raw[:,o+3:o+7][:,[1,2,3,0]])
        q=(re.inv()*rt).as_quat()[:,[3,0,1,2]]
        dp=raw[:,o:o+3]-entry[o:o+3]
        if local:dp=re.inv().apply(dp)
        parts.extend((dp,quat_to_six(q),raw[:,o+7:o+8]))
    return np.concatenate(parts,axis=-1)

def relative_decode(values,entry,local=False):
    raw=decode_state(values).astype(float)
    for o in (0,8):
        if local:
            re=Rotation.from_quat(entry[o+3:o+7][[1,2,3,0]])
            raw[:,o:o+3]=re.apply(raw[:,o:o+3])
        raw[:,o:o+3]+=entry[o:o+3]
        re=Rotation.from_quat(entry[o+3:o+7][[1,2,3,0]])
        rr=Rotation.from_quat(raw[:,o+3:o+7][:,[1,2,3,0]])
        raw[:,o+3:o+7]=(re*rr).as_quat()[:,[3,0,1,2]]
    return raw.astype(np.float32)

def encode_trajectory(raw,entry,stage):
    values=relative_encode(raw,entry,local=stage==4)
    if stage==3:
        absolute=encode_state(raw)
        values[:,3:9]=absolute[:,3:9];values[:,13:19]=absolute[:,13:19]
    return values

def decode_trajectory(values,entry,stage):
    if stage!=3:return relative_decode(values,entry,local=stage==4)
    raw=decode_state(values)
    raw[:,:3]+=entry[:3];raw[:,8:11]+=entry[8:11]
    return raw

def normalized_state(a):
    a=np.asarray(a,float).copy()
    if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Measured RAW16 is required')
    for k in (3,11):a[k:k+4]/=max(np.linalg.norm(a[k:k+4]),1e-12)
    a[[7,15]]=np.clip(a[[7,15]],0,1)
    return a

def _standard_rgb(rgb):
    if rgb is None:return None
    im=np.asarray(rgb)
    if im.ndim!=3 or im.shape[-1]!=3:raise ValueError('Expected head RGB HWC')
    return cv2.resize(im,(320,240)) if im.shape[:2]!=(240,320) else im

def object_candidates(rgb, initial=False):
    im=_standard_rgb(rgb)
    if im is None:return []
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,2]<210)|(hsv[:,:,1]>28)).astype(np.uint8)
    if initial:
        mask[:40]=0;mask[180:]=0;mask[:,175:]=0
    else:
        mask[:22]=0;mask[215:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,stats,cents=cv2.connectedComponentsWithStats(mask,8);out=[]
    for k in range(1,n):
        x,y,w,h,area=stats[k];cx,cy=cents[k]
        if area<70 or area>6000 or w<12 or h<10 or h>=100:continue
        if initial and not(12<cx<150 and 60<cy<170 and y>40 and y+h<180):continue
        m=(lab==k).astype(np.uint8);pts=np.argwhere(m)[:,::-1]
        opened=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
        body=np.argwhere(opened)[:,::-1]
        if len(body)<20:body=pts
        top=pts[pts[:,1]<y+.5*h];bot=pts[pts[:,1]>y+.5*h]
        color=hsv[m>0];rgbcolors=im[m>0]
        geom=np.array([cx,cy,x,y,w,h,area,*body.mean(0),*top.mean(0),*bot.mean(0),*np.quantile(pts[:,0],[.1,.5,.9]),*np.quantile(pts[:,1],[.1,.5,.9])],float)
        colors=np.concatenate((np.quantile(color,[.25,.5,.75],axis=0).ravel(),np.mean(rgbcolors,axis=0)))
        patch=cv2.resize(m[y:y+h,x:x+w].astype(float),(24,24),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(im[y:y+h,x:x+w],cv2.COLOR_RGB2GRAY).astype(float)/255
        gray=cv2.resize(gray,(24,24),interpolation=cv2.INTER_AREA)
        # A small normalized silhouette is a fitted descriptor, not a source frame.
        desc=np.concatenate((geom,colors,patch.ravel(),gray.ravel()))
        out.append({'center':np.array([cx,cy]),'bbox':np.array([x,y,w,h]),'area':float(area),'geometry':geom,'colors':colors,'silhouette':patch.ravel(),'descriptor':desc,'confidence':1.0,'mask':m})
    return sorted(out,key=lambda r:r['area'],reverse=True)

def fixture_feature(rgb):
    im=_standard_rgb(rgb)
    if im is None:return None
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    m=((hsv[:,:,2]<195)&(hsv[:,:,1]<35)).astype(np.uint8);m[:,:190]=0;m[100:]=0
    n,lab,stats,cents=cv2.connectedComponentsWithStats(m,8)
    candidates=[k for k in range(1,n) if stats[k,4]>100]
    if not candidates:return None
    k=max(candidates,key=lambda k:stats[k,4]);pts=np.argwhere(lab==k)[:,::-1];x,y,w,h,area=stats[k]
    base=pts[pts[:,1]>np.quantile(pts[:,1],.75)]
    cov=np.cov(pts.T);_,vec=np.linalg.eigh(cov);a=vec[:,-1]
    return np.array([*cents[k],x,y,w,h,area,*base.mean(0),a[0]*a[1],a[0]**2-a[1]**2],float)

def chromatic_track(rgb,reference,previous=None):
    hh,ss,vv=reference['colors'][3:6]
    typ=0 if ss<15 else 1 if ss<25 else 2 if vv>180 and ss<50 else 3 if vv>170 else 4 if hh>40 else 5 if ss>45 else 6
    if typ not in (3,4,5):return None
    hsv=cv2.cvtColor(_standard_rgb(rgb),cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv)
    d=np.minimum(abs(h.astype(float)-hh),180-abs(h.astype(float)-hh))
    m=((d<12)&(s>max(25,.45*ss))&(s<max(130,2.5*ss))&(v>35)&(v<min(255,2*vv))).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,st,ce=cv2.connectedComponentsWithStats(m,8);cand=[]
    for k in range(1,n):
        x,y,w,h,ar=st[k]
        if not(120<=ar<=5000 and 15<=w<=110 and 18<=h<=115):continue
        dist=0 if previous is None else np.linalg.norm(ce[k]-previous)
        cand.append((np.log(ar)-min(dist,100)/100,k))
    if not cand:return None
    _,k=max(cand);x,y,w,h,ar=st[k]
    return {'center':ce[k].copy(),'bbox':np.array([x,y,w,h]),'area':float(ar),'confidence':1.0,'source':'chromatic_component'}

def fixture_mask(rgb):
    hsv=cv2.cvtColor(_standard_rgb(rgb),cv2.COLOR_RGB2HSV)
    m=((hsv[:,:,2]<195)&(hsv[:,:,1]<35)).astype(np.uint8);m[:,:190]=0;m[100:]=0
    n,l,st,c=cv2.connectedComponentsWithStats(m,8);ks=[k for k in range(1,n) if st[k,4]>100]
    return None if not ks else l==max(ks,key=lambda k:st[k,4])

class FeatureState:
    """Causal head geometry, identity, measurement memory, and observation age."""
    def __init__(self,config=None):
        self.config=config or {};self.tick=0;self.initial_object=None;self.object=None;self.fixture=None
        self.object_tick=None;self.fixture_tick=None;self.object_valid=False;self.fixture_valid=False
        self.left_deposit=None;self.left_grasp=None;self.left_contact=None;self.left_contact_tick=None;self.right_grasp=None;self.deposit_tick=None
        self.fixture_identity=None;self.fixture_identity_mask=None;self.last_update='uninitialized';self.contradictory_fixture=None;self.fixture_contradictions=0
        self.observation_count=0;self.measured=None;self.initial_state=None;self.last_observation_tick=None;self.fixture_proposal_tick=None
    def update(self,rgb,measured,tick,skill=-1,progress=0):
        self.tick=int(tick);self.measured=normalized_state(measured)
        if self.initial_state is None:self.initial_state=self.measured.copy()
        if self.last_observation_tick==self.tick:
            self.last_update='duplicate_causal_observation_ignored';return
        self.last_observation_tick=self.tick;self.observation_count+=1
        if skill==0 and self.measured[7]<.8 and (self.left_contact is None or self.measured[2]<=self.left_contact[2]+.003):
            self.left_contact=self.measured.copy();self.left_contact_tick=self.tick
        if skill==1 and self.left_grasp is None:self.left_grasp=self.measured.copy()
        if skill==1 and progress>.55 and self.measured[7]<.99:
            self.left_deposit=self.measured.copy();self.deposit_tick=self.tick
        if skill==3 and self.right_grasp is None:self.right_grasp=self.measured.copy()
        if rgb is None:
            self.object_valid=False;self.fixture_valid=False;self.last_update='missing_rgb_preserved';return
        initial=self.initial_object is None
        candidates=object_candidates(rgb,initial=initial)
        if initial and candidates:
            self.initial_object=candidates[0];self.object=candidates[0];self.object_tick=self.tick;self.object_valid=True
        elif self.initial_object is not None:
            previous=None if not self.object_valid or self.object is None else self.object['center']
            tracked=chromatic_track(rgb,self.initial_object,previous)
            if tracked is not None:
                self.object=tracked;self.object_tick=self.tick;self.object_valid=True;self.last_update='reliable_chromatic_update'
            elif skill<=0 and candidates:
                c=candidates[0];ref=self.initial_object
                if np.linalg.norm(c['center']-ref['center'])<3 and .85<c['area']/ref['area']<1.15:
                    self.object=c;self.object_tick=self.tick;self.object_valid=True;self.last_update='reliable_static_update'
                else:self.object_valid=False;self.last_update='occluded_preserved'
            else:self.object_valid=False;self.last_update='occluded_or_unsupported_appearance_preserved'
        f=fixture_feature(rgb)
        if f is None:
            if self.fixture is not None:self.fixture_valid=False
            return
        cm=fixture_mask(rgb)
        if self.fixture_identity is None:
            self.fixture_identity=f.copy();self.fixture_identity_mask=cm
        ref=self.fixture_identity;old=self.fixture_identity_mask
        shift=f[:2]-ref[:2]
        aligned=cv2.warpAffine(cm.astype(np.uint8),np.array([[1,0,-shift[0]],[0,1,-shift[1]]]),(320,240),flags=cv2.INTER_NEAREST).astype(bool)
        iou=np.count_nonzero(cm&old)/max(np.count_nonzero(cm|old),1)
        aligned_iou=np.count_nonzero(aligned&old)/max(np.count_nonzero(aligned|old),1)
        identity=(.85<f[6]/ref[6]<1.15 and .85<f[4]/ref[4]<1.15 and .90<f[5]/ref[5]<1.10)
        if identity and iou>=.80 and np.linalg.norm(shift)<=2:
            self.fixture=f;self.fixture_tick=self.tick;self.fixture_valid=True;self.fixture_contradictions=0
        elif identity and aligned_iou>=.90:
            # Strong shape correspondence can correct stale geometry after two
            # consistent observations. It never regenerates an active skill.
            if self.contradictory_fixture is not None and np.linalg.norm(f[:2]-self.contradictory_fixture[:2])<2:self.fixture_contradictions+=1
            else:self.fixture_contradictions=1
            self.contradictory_fixture=f.copy();self.fixture_valid=False
            if self.fixture_contradictions>=2:
                self.fixture=f;self.fixture_tick=self.tick;self.fixture_valid=True;self.last_update='confirmed_fixture_geometry_correction'
        else:
            self.fixture_valid=False;self.fixture_contradictions=0
    def get_debug(self):
        return {'observations':self.observation_count,'object_fresh':self.object_valid,'object_age_actions':None if self.object_tick is None else self.tick-self.object_tick,'fixture_fresh':self.fixture_valid,'fixture_age_actions':None if self.fixture_tick is None else self.tick-self.fixture_tick,'left_deposit_source':'measured_native_observation' if self.left_deposit is not None else None,'left_deposit_tick':self.deposit_tick,'left_contact_tick':self.left_contact_tick,'update':self.last_update}

def image_vector(fs,variant='shape'):
    c=fs.initial_object
    if c is None:return None
    if variant=='silhouette':obj=c['silhouette']
    elif variant=='geometry':obj=c['geometry'][:13]
    elif variant=='typed':
        hh,ss,vv=c['colors'][3:6]
        typ=0 if ss<15 else 1 if ss<25 else 2 if vv>180 and ss<50 else 3 if vv>170 else 4 if hh>40 else 5 if ss>45 else 6
        obj=np.r_[c['geometry'][:13],np.eye(7)[typ]]
    elif variant=='color':obj=np.concatenate((c['geometry'],c['colors']))
    else:obj=c['descriptor']
    return obj

def controller_vector(stage,fs,state,variant='shape'):
    im=image_vector(fs,variant)
    if im is None or fs.fixture is None:return None
    s=encode_state(state);dep=s if fs.left_deposit is None else encode_state(fs.left_deposit)
    original=image_vector(fs,'color')
    lg=s if fs.left_grasp is None else encode_state(fs.left_grasp)
    if variant=='state':
        if stage==1:return s[:9]
        if stage==2:return np.r_[s[:9],lg[:9]]
        if stage==3:return np.r_[s[10:19],dep[:9],lg[:9],fs.fixture]
        if stage==4:return s[10:19]
    if stage==0:return im
    if stage==1:return np.concatenate((s[:10],original,fs.fixture))
    if stage==2:return np.concatenate((s,dep[:10],original,fs.fixture))
    if stage==3:return np.concatenate((s[10:],dep[:10],original,fs.fixture,s[10:13]-dep[:3]))
    return np.concatenate((s[10:],fs.fixture,original))

def model_predict(model,x):
    x=x[model['feature_indices']] if 'feature_indices' in model else x
    z=(x-model['mean'])/model['scale']
    z=z@model['projection']
    if model['kind'].item()=='median':
        d=np.sum((model['train']-z)**2,axis=1)
        return np.median(model['targets'],axis=0),float(np.sqrt(d.min())),None
    if model['kind'].item()=='nearest':
        d=np.sum((model['train']-z)**2,axis=1);weights=np.zeros(len(d));weights[np.argmin(d)]=1
        return weights@model['targets'],float(np.sqrt(d.min())),weights
    if model['kind'].item()=='local':
        d=np.sum((model['train']-z)**2,axis=1);k=min(int(model['neighbors']),len(d));ix=np.argsort(d)[:k]
        tr=model['train'][ix];design=np.column_stack((np.ones(k),tr-z));w=np.exp(-d[ix]/max(d[ix[-1]],1e-6))
        reg=np.eye(design.shape[1])*float(model['regularization']);reg[0,0]=1e-8
        coef=np.linalg.solve(design.T@(w[:,None]*design)+reg,design.T*(w))
        weights=np.zeros(len(d));weights[ix]=coef[0]
        return weights@model['targets'],float(np.sqrt(d.min())),weights
    return np.r_[1,z]@model['coefficients'],float(np.sqrt(np.sum((model['train']-z)**2,axis=1).min())),None

def resample(values,n):
    values=np.asarray(values);u=np.linspace(0,1,len(values));v=np.linspace(0,1,n)
    return np.stack([np.interp(v,u,values[:,j]) for j in range(values.shape[1])],axis=1)

def schedule_durations(predicted,minimum,maximum,fixed=None):
    # Integer source-row durations, jointly constrained. Never scale interaction timing.
    lo=np.maximum(np.rint(minimum).astype(int),0);hi=np.maximum(np.rint(maximum).astype(int),lo)
    if fixed:
        for k,v in fixed.items():lo[k]=hi[k]=max(0,int(v))
    ds=np.clip(np.rint(predicted).astype(int),lo,hi)
    possible=np.arange(int(np.ceil(lo.sum()/16))*16,int(np.floor(hi.sum()/16))*16+1,16)
    if len(possible):
        target=int(possible[np.argmin(abs(possible-ds.sum()))]);delta=target-int(ds.sum())
        # Use variable travel/dwell capacity; fixed ramps remain exactly fixed.
        for k in np.argsort(-(hi-lo)):
            change=int(np.clip(delta,lo[k]-ds[k],hi[k]-ds[k]));ds[k]+=change;delta-=change
        assert delta==0
    return ds,int((-ds.sum())%16)

def apply_gripper_profile(plan,params,stage,durations):
    key=f'grip_{stage}'
    if key not in params:return
    profile=params[key];active=7 if stage<2 else 15
    plan[:,[7,15]]=params[f'grip_constants_{stage}']
    segment={0:3,1:4,2:4,4:1}.get(stage)
    if segment is not None:
        start=int(np.sum(durations[:segment]));end=start+int(durations[segment]);t=np.arange(1,len(plan)+1)
        plan[:,active]=np.interp(t-start,np.arange(len(profile)),profile,left=profile[0],right=profile[-1])

def placement_vector(fs,state,mode):
    c=fs.initial_object;hh,ss,vv=c['colors'][3:6]
    typ=0 if ss<15 else 1 if ss<25 else 2 if vv>180 and ss<50 else 3 if vv>170 else 4 if hh>40 else 5 if ss>45 else 6
    dep=state if fs.left_deposit is None else fs.left_deposit
    contact=fs.left_contact if fs.left_contact is not None else fs.left_grasp
    height=state[10] if contact is None else contact[2]
    return np.r_[fs.fixture,np.eye(3)[mode],height,np.eye(7)[typ],quat_to_six(state[11:15]),state[8:10]-dep[:2]]

def release_plan(params,entry,reference,durations):
    remaining,opening,delay,travel=map(int,durations);release=reference['release'];rq=reference['quat'];mode=reference['mode']
    rr=Rotation.from_quat(rq[[1,2,3,0]]);startq=Rotation.from_quat(entry[11:15][[1,2,3,0]])
    chunks=[]
    if remaining:
        u=np.arange(1,remaining+1)/remaining;part=np.repeat(entry[None,:],remaining,axis=0)
        part[:,8:11]=entry[8:11]+u[:,None]*(release-entry[8:11])
        delta=(rr*startq.inv()).as_rotvec();part[:,11:15]=(Rotation.from_rotvec(u[:,None]*delta)*startq).as_quat()[:,[3,0,1,2]];chunks.append(part)
    held=np.repeat(entry[None,:],opening+delay,axis=0);held[:,8:11]=release;held[:,11:15]=rq;chunks.append(held)
    curve=params['withdraw_curve'][mode];values=resample(curve,max(travel,1));part=np.repeat(entry[None,:],len(values),axis=0)
    part[:,8:11]=release+rr.apply(values[:,:3]);part[:,11:15]=(rr*Rotation.from_quat(six_to_quat(values[:,3:9])[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
    if travel:chunks.append(part)
    return np.vstack(chunks)

class Policy:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir);self.structure=json.loads((self.bundle_dir/'task_structure.json').read_text())
        self.config=json.loads((self.bundle_dir/'controller_config.json').read_text())
        self.params=dict(np.load(self.bundle_dir/'parameters.npz',allow_pickle=False));self.reset()
    def reset(self):
        self.features=FeatureState(self.config.get('feature_update',{}));self.skill=0;self.cursor=0;self.plan=None;self.issued_count=0;self.last_issued=None;self.pending=None;self.pending_cursor=0
        self.state=None;self.entry_state=None;self.entry_tick=0;self.transitions=[];self.effect='unknown';self.status='awaiting_observation';self.support_distance=None;self.plan_mode=None;self.attainment=None;self.retry_reason=None;self.terminal=False;self.settle_count=0;self.image_mode_evidence=None;self.grasp_family=None;self.placement_reference=None;self.motion_durations=None;self.native_padding=0
    def _model(self,stage,mode=0):
        pre=f's{stage}m{mode}_';return {k[len(pre):]:v for k,v in self.params.items() if k.startswith(pre)}
    def _mode(self,stage,state):
        if stage==0:return 0
        if stage<3:
            c=self.features.initial_object
            pre='object_mode_'
            m={k[len(pre):]:v for k,v in self.params.items() if k.startswith(pre)}
            z=(c['silhouette']-m['mean'])/m['scale'];z=z@m['projection']
            scores=np.r_[1,z]@m['coefficients'];order=np.sort(scores)
            self.image_mode_evidence={'scores':scores.tolist(),'margin':float(order[-1]-order[-2]),'source':'historical_initial_binary_silhouette','source_tick':0,'scores_are_probabilities':False}
            self.grasp_family=int(np.argmax(scores))
            return self.grasp_family
        if stage>=3 and self.grasp_family is not None:
            # Preserve the object/gripper family established from reliable shape.
            # Measured wrist drift is not evidence that the held object's topology changed.
            return self.grasp_family
        if stage==4 and self.plan_mode is not None:return self.plan_mode
        # Thresholds were compared on FIT/DEV native16 entry measurements.
        # These three grasp-location families are dataset support, not a universal rule.
        x=state[8]
        lo,hi=self.config['mode_thresholds']
        return 0 if x<lo else (2 if x>hi else 1)
    def _initialize(self):
        if self.skill==1 and self.features.left_grasp is None:self.features.left_grasp=self.state.copy()
        x=controller_vector(self.skill,self.features,self.state,self.config['variants'][self.skill])
        if x is None:self.status='awaiting_reliable_initial_geometry';return False
        mode=self._mode(self.skill,self.state);m=self._model(self.skill,mode)
        if not m:m=self._model(self.skill,0)
        y,dist,_=model_predict(m,x)
        if self.skill>=1:y=y+m['mode_base'][mode]
        self.support_distance=dist;self.plan_mode=mode
        count=self.config['knot_counts'][self.skill]-1
        fixed=None
        if self.skill==4 and self.placement_reference is not None:fixed={0:self.placement_reference['remaining']}
        lo=m['knot_min'].copy();hi=m['knot_max'].copy();raw_durations=y[:count].copy()
        if self.skill==4 and 'withdraw_duration_median' in self.params:
            raw_durations[-1]=self.params['withdraw_duration_median'][mode]
            lo[-1]=self.params['withdraw_duration_min'][mode];hi[-1]=self.params['withdraw_duration_max'][mode]
        ds,padding=schedule_durations(raw_durations,lo,hi,fixed=fixed)
        duration=int(ds.sum());self.motion_durations=ds.tolist();self.native_padding=padding
        traj=y[count:].reshape(-1,20)
        phase=np.interp(np.arange(1,duration+1),np.r_[0,np.cumsum(ds)],np.linspace(0,1,count+1))
        vals=np.stack([np.interp(phase,np.linspace(0,1,len(traj)),traj[:,j]) for j in range(20)],axis=1)
        if self.skill==0 and 'orientation_mean' in self.params:
            om={k[len('orientation_'):]:v for k,v in self.params.items() if k.startswith('orientation_')}
            oy,_,_=model_predict(om,image_vector(self.features,'silhouette'))
            oc=oy[count:].reshape(-1,20)
            for j in range(3,9):vals[:,j]=np.interp(phase,np.linspace(0,1,len(oc)),oc[:,j])
        plan=decode_trajectory(vals,self.state,self.skill)
        if self.skill==3:
            # Blend the measured-entry correction away at the taught common-home landmark.
            for off in (0,8):
                r0=Rotation.from_quat(self.state[off+3:off+7][[1,2,3,0]])
                rp0=Rotation.from_quat(decode_trajectory(traj[:1],self.state,3)[0,off+3:off+7][[1,2,3,0]])
                delta=(r0*rp0.inv()).as_rotvec();u=np.clip(phase/(1/count),0,1);weight=1-3*u*u+2*u*u*u
                plan[:,off+3:off+7]=(Rotation.from_rotvec(weight[:,None]*delta)*Rotation.from_quat(plan[:,off+3:off+7][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
            if 'placement_mean' in self.params:
                hm={k[len('placement_'):]:v for k,v in self.params.items() if k.startswith('placement_')}
                target,_,_=model_predict(hm,placement_vector(self.features,self.state,mode))
                pre=target[:3];release=target[3:6];rq=six_to_quat(target[6:12])
                if 'goal_orientation_mean' in self.params:
                    gm={k[len('goal_orientation_'):]:v for k,v in self.params.items() if k.startswith('goal_orientation_')}
                    g,_,_=model_predict(gm,self.features.fixture);rq=six_to_quat(g+gm['mode_base'][mode])
                n=ds[-1];fraction=min(float(n)/16.,1.)
                endpoint=pre+(release-pre)*fraction
                knotphase=np.linspace(0,1,count+1);samplephase=np.r_[0,np.cumsum(ds)]
                precurrent=np.array([np.interp(samplephase[-2],np.arange(1,duration+1),plan[:,8+j]) for j in range(3)])
                for j in range(3):
                    corrections=np.interp(phase,[0,1/count,(count-1)/count,1],[0,0,pre[j]-precurrent[j],endpoint[j]-plan[-1,8+j]])
                    plan[:,8+j]+=corrections
                # The final orientation is referenced to the fixture/grasp head.
                rp=Rotation.from_quat(plan[-1,11:15][[1,2,3,0]]);rt=Rotation.from_quat(rq[[1,2,3,0]])
                d=(rt*rp.inv()).as_rotvec();w=np.clip((phase-1/count)/(1-1/count),0,1)
                plan[:,11:15]=(Rotation.from_rotvec(w[:,None]*d)*Rotation.from_quat(plan[:,11:15][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
                self.placement_reference={'pre':pre,'release':release,'quat':rq,'remaining':16-int(n),'mode':mode}
        if self.skill==2 and self.features.initial_state is not None:
            # Taught inactive-arm retraction returns to the measured initial home.
            w=np.minimum(phase/(2/count),1.)
            for j in range(3):plan[:,j]+=w*(self.features.initial_state[j]-plan[-1,j])
        if self.skill==4 and self.placement_reference is not None and 'withdraw_curve' in self.params:
            plan=release_plan(self.params,self.state,self.placement_reference,ds)
        apply_gripper_profile(plan,self.params,self.skill,ds)
        if padding:plan=np.vstack((plan,np.repeat(plan[-1:],padding,axis=0)))
        self.plan=plan;self.cursor=0;self.entry_state=self.state.copy();self.entry_tick=self.issued_count;self.status='executing';self.settle_count=0
        if self.skill==3:self.features.right_grasp=self.state.copy()
        return True
    def _effect_check(self):
        fs=self.features;c=fs.object
        if c is None or not fs.object_valid:return 'unknown'
        if self.skill==0:
            # Grasp is visually occluded in the supplied view; do not certify it.
            return 'unknown'
        if self.skill in (1,2):
            p=c['center'];region=self.structure['handoff_pixel_support']
            if region[0]<=p[0]<=region[2] and region[1]<=p[1]<=region[3]:return 'supported'
            if np.linalg.norm(p-fs.initial_object['center'])<self.config.get('static_object_pixels',8):return 'contradicted'
            return 'unknown'
        if self.skill==4 and fs.fixture is not None:
            delta=c['center']-fs.fixture[7:9];region=self.structure['final_object_fixture_delta_support']
            if np.all(delta>=region[0]) and np.all(delta<=region[1]):return 'supported'
            if c['center'][0]<self.structure['handoff_pixel_support'][2]-20:return 'contradicted'
        return 'unknown'
    def _boundary(self):
        end=self.plan[-1];pos=max(np.linalg.norm(self.state[j:j+3]-end[j:j+3]) for j in (0,8));ang=max(2*np.arccos(np.clip(abs(np.dot(self.state[j+3:j+7],end[j+3:j+7])),0,1)) for j in (0,8))
        grip=float(np.max(abs(self.state[[7,15]]-end[[7,15]])));self.attainment={'position_m':float(pos),'orientation_rad':float(ang),'gripper':grip};self.effect=self._effect_check()
        limits=self.config['attainment']
        if pos>limits['position_m'] or ang>limits['orientation_rad'] or grip>limits['gripper']:
            self.status='finishing_unattained_motion';self.retry_reason='Issued endpoint is not measured attainment';return False
        if self.effect=='contradicted' and self.skill in (1,2):
            # Re-entry is permitted only for a detected supported object on the table.
            self.status='task_effect_contradicted';self.retry_reason='Reliable vessel geometry contradicts the expected handoff';return False
        self.transitions.append({'from':SKILLS[self.skill],'issued_tick':self.issued_count,'attainment':self.attainment,'effect':self.effect})
        if self.skill==4:self.terminal=True;self.status='motion_complete_effect_'+self.effect;return False
        self.skill+=1;self.plan=None;self.cursor=0;self.retry_reason=None;return True
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        raw=getattr(observation,'robot_state',None)
        if raw is None:raw=getattr(observation,'initial_state',None)
        if raw is None:raise ValueError('This policy requires current measured RAW16 state')
        self.state=normalized_state(raw)
        progress=0 if self.plan is None else min(self.cursor/len(self.plan),1.)
        self.features.update(getattr(observation,'rgb',None),self.state,self.issued_count,self.skill,progress)
        if self.terminal:
            self.effect=self._effect_check();self.status='motion_complete_effect_'+self.effect
            chunk=np.repeat(self.state[None,:],horizon,axis=0)
        else:
            if self.plan is not None and self.cursor>=len(self.plan):self._boundary()
            if not self.terminal and self.plan is None:self._initialize()
            if self.plan is None:chunk=np.repeat(self.state[None,:],horizon,axis=0)
            elif self.cursor>=len(self.plan):chunk=np.repeat(self.plan[-1:,:],horizon,axis=0)
            else:
                ix=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1);chunk=self.plan[ix].copy()
        self.pending=chunk.astype(np.float32);self.pending_cursor=0
        return self.pending.copy()
    def on_action_issued(self,action):
        a=normalized_state(action);matched=False
        if self.pending is not None and self.pending_cursor<len(self.pending):
            expected=self.pending[self.pending_cursor]
            matched=np.allclose(a[[0,1,2,7,8,9,10,15]],expected[[0,1,2,7,8,9,10,15]],atol=2e-5,rtol=0) and all(abs(np.dot(a[k:k+4],expected[k:k+4]))>1-2e-5 for k in (3,11))
        self.last_issued=a.copy();self.issued_count+=1
        if matched:
            self.pending_cursor+=1
            if self.plan is not None and self.cursor<len(self.plan):self.cursor+=1
            elif self.plan is not None:self.settle_count+=1
        else:self.status='issued_action_differed_from_prediction'
    def get_debug_state(self):
        return {'skill_index':self.skill,'skill':SKILLS[self.skill],'status':self.status,'issued_actions':self.issued_count,'skill_issued_progress':self.cursor,'planned_actions':0 if self.plan is None else len(self.plan),'motion_subphase_durations':self.motion_durations,'native_endpoint_padding':self.native_padding,'plan_mode':self.plan_mode,'image_mode_evidence':self.image_mode_evidence,'support_distance':self.support_distance,'task_effect':self.effect,'measured_attainment':self.attainment,'reason':self.retry_reason,'features':self.features.get_debug(),'transitions':self.transitions[-6:],'terminal':self.terminal}

def load_policy(bundle_dir):return Policy(bundle_dir)
