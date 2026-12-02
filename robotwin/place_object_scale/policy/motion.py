"""Dense demonstration phases, calibrated geometric adaptation and quaternion math."""
import numpy as np

PHASES=['approach_and_orient','source_descent','close_and_hold','lift_clear','transfer','placement_descent','release_and_terminal_hold']

def normalize(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for q in [3,11]:a[...,q:q+4]/=np.maximum(np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True),1e-12)
    a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
    return a

def qmul(a,b):
    w,x,y,z=np.moveaxis(np.asarray(a),-1,0);v,i,j,k=np.moveaxis(np.asarray(b),-1,0)
    return np.stack([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v],-1)

def angle(q,r):return 2*np.arccos(np.clip(np.abs(np.sum(q*r,axis=-1)),0,1))

def resample(a,n):
    a=normalize(a);t=np.linspace(0,len(a)-1,n);ix=np.arange(len(a));r=np.array([np.interp(t,ix,a[:,j]) for j in range(16)]).T
    for q in [3,11]:
        src=a[:,q:q+4].copy()
        for i in range(1,len(src)):
            if src[i-1]@src[i]<0:src[i]*=-1
        r[:,q:q+4]=np.array([np.interp(t,ix,src[:,j]) for j in range(4)]).T
    return normalize(r)

def segment(states):
    arm=0 if np.ptp(states[:,0:3],axis=0).sum()>np.ptp(states[:,8:11],axis=0).sum() else 1;off=8*arm
    moving=np.flatnonzero(np.linalg.norm(np.diff(states[:,off:off+3],axis=0),axis=1)>.001)+1
    groups=[]
    for v in moving:
        if not groups or v-groups[-1][-1]>3:groups.append([int(v)])
        else:groups[-1].append(int(v))
    groups=[g for g in groups if len(g)>=3]
    if len(groups)!=5:raise ValueError('Expected five demonstrated motion bursts; segmentation needs review')
    grip=states[:,off+7];close=np.flatnonzero(grip<.99)[0];opened=np.flatnonzero((np.arange(len(grip))>close+14)&(grip>.01))[0]
    knots=np.array([0,groups[1][0]-1,close-1,groups[2][0]-1,groups[3][0]-1,groups[4][0]-1,opened-1,len(states)-1])
    return arm,knots

def image_design(center,cls,nclass):
    x,y=np.asarray(center)/np.array([320.,240.]);return np.r_[1,x,y,x*x,y*y,x*y,np.eye(nclass)[int(cls)]]

def ridge(x,y,alpha):
    reg=np.eye(x.shape[1])*alpha;reg[0,0]=1e-8
    return np.linalg.solve(x.T@x+reg,x.T@y)

def anchor(d,p):
    source=image_design(d['object']['center'],d['object']['class'],6)@p['source_map']
    target=image_design(d['support']['center'],d['support']['class'],4)@p['target_map']
    return source,target

def select(d,p,arm):
    center=np.r_[d['object']['center']/[320,240],d['support']['center']/[320,240]]
    dist=np.sum((p['image_centers']-center)**2,axis=1)+.25*(p['object_classes']!=d['object']['class'])
    # For elongated entities prefer a compatible demonstrated orientation, modulo pi.
    da=p['object_angles']-d['object'].get('angle',0);dist+=.06*(1-np.cos(2*da))*(d['object']['class'] in [0,3,4,5])
    dist[p['arms']!=arm]=np.inf
    return int(np.argmin(dist)),float(np.min(dist))

def program(d,state,p,kind='geometry',override_index=None):
    arm=int(d['support']['center'][0]>float(p['arm_threshold']));idx,support=select(d,p,arm);idx=idx if override_index is None else int(override_index);off=arm*8
    source,target=anchor(d,p);templates=p['phases'][idx].copy();duration=p['durations'][idx].astype(int);out=[]
    ds=source-p['source_anchors'][idx];dt=target-p['target_anchors'][idx]
    delta=float((d['object'].get('angle',0)-p['object_angles'][idx]+np.pi/2)%np.pi-np.pi/2)
    if d['object']['class'] in [1,2]:delta=0.
    # Pixel/world calibration reverses the image vertical axis; infer direction from fitted source map.
    jac=p['source_map'][1:3,:2].T/np.array([320,240]);yaw_sign=np.sign(np.linalg.det(jac))
    delta*=yaw_sign
    if str(p.get('orientation_mode','pca_long'))=='dense_reference':delta=0.
    orientation_correction=None
    if str(p.get('orientation_mode','pca_long'))=='descriptor_same_arm_long' and d['object']['class'] in [0,3,4,5] and 'orientation_source' in d['object']:
        matches=np.flatnonzero(p['ids']==d['object']['orientation_source'])
        if len(matches) and int(p['arms'][int(matches[0])])==arm:
            ref=int(matches[0]);roff=int(p['arms'][ref])*8;qref=p['phases'][ref,2,0,roff+3:roff+7];dr=d['object']['orientation_rotation']*yaw_sign
            desired=qmul(np.array([np.cos(dr/2),0,0,np.sin(dr/2)]),qref);original=p['phases'][idx,2,0,off+3:off+7];inverse=original*np.array([1,-1,-1,-1]);orientation_correction=qmul(desired,inverse)
            if orientation_correction[0]<0:orientation_correction=-orientation_correction
    for phase,a in enumerate(templates):
        a=resample(a,int(duration[phase])+1);u=np.linspace(0,1,len(a))
        if kind=='geometry':
            if phase==0:w=np.clip(np.linalg.norm(a[:,off:off+3]-a[0,off:off+3],axis=1)/max(np.linalg.norm(a[-1,off:off+3]-a[0,off:off+3]),1e-6),0,1);shift=w[:,None]*ds
            elif phase<=3:shift=np.broadcast_to(ds,(len(a),3)).copy()
            elif phase==4:
                w=np.clip(np.linalg.norm(a[:,off:off+2]-a[0,off:off+2],axis=1)/max(np.linalg.norm(a[-1,off:off+2]-a[0,off:off+2]),1e-6),0,1);shift=(1-w[:,None])*ds+w[:,None]*dt
            else:shift=np.broadcast_to(dt,(len(a),3)).copy()
            a[:,off:off+3]+=shift
            w=u if phase==0 else np.ones(len(a));qz=np.stack([np.cos(delta*w/2),np.zeros(len(a)),np.zeros(len(a)),np.sin(delta*w/2)],1)
            if orientation_correction is not None:
                blend=(1-w[:,None])*np.array([1.,0.,0.,0.])+w[:,None]*orientation_correction;blend/=np.linalg.norm(blend,axis=1,keepdims=True);qz=blend
            a[:,off+3:off+7]=qmul(qz,a[:,off+3:off+7])
        # The other arm is represented in all phases but anchored to measured bootstrap.
        other=8*(1-arm);a[:,other:other+8]=state[other:other+8]
        if phase==0:
            correction=state[off:off+3]-a[0,off:off+3];a[:,off:off+3]+=(1-u)[:,None]*correction
            # Preserve exact initial orientation and blend only the initial discrepancy.
            q0=a[0,off+3:off+7];st=state[off+3:off+7].copy();st*=1 if st@q0>=0 else -1
            a[:,off+3:off+7]+=(1-u)[:,None]*(st-q0)
        out.append(normalize(a))
    return out,{'arm':arm,'template_index':idx,'template_episode':int(p['ids'][idx]),'retrieval_distance':support,'source':source.tolist(),'target':target.tolist(),'yaw_delta':delta}

def skill_plan(d,state,p,phase,grasp_quat):
    arm=int(d['support']['center'][0]>float(p['arm_threshold']));off=arm*8
    cf=np.r_[d['object']['center']/[320,240],d['support']['center']/[320,240]]
    dist=np.sum((p['phase_feature_centers'][:,phase]-cf)**2,axis=1)
    dist+=4*np.sum((p['phase_entry_states'][:,phase,off:off+3]-state[off:off+3])**2,axis=1)
    dist+=.1*(p['object_classes']!=d['object']['class']);dist[p['arms']!=arm]=np.inf;idx=int(np.argmin(dist))
    plans,meta=program(d,state,p,str(p['controller_kind']),override_index=idx);a=plans[phase]
    if phase>=1:
        original=plans[2][0,off+3:off+7];correction=qmul(grasp_quat,original*np.array([1,-1,-1,-1]));a[:,off+3:off+7]=qmul(correction,a[:,off+3:off+7])
    return normalize(a),meta
