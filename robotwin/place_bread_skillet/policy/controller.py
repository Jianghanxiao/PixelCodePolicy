"""Inspectable skill regression, sign-invariant quaternion utilities, and alignment."""
import numpy as np

NAMES=['acquire','secure_grasps','lift','orient_support','transfer','release']
XYZ=np.array([0,1,2,8,9,10]);Q=(slice(3,7),slice(11,15))


def normalized(a):
    a=np.array(a,dtype=float,copy=True)
    for q in Q:a[...,q]/=np.maximum(np.linalg.norm(a[...,q],axis=-1,keepdims=True),1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a


def aligned(a,ref):
    a=normalized(a)
    for q in Q:a[...,q]*=np.where(np.sum(a[...,q]*ref[...,q],axis=-1,keepdims=True)<0,-1,1)
    return a


def angle(a,b):
    a=normalized(a);b=normalized(b)
    return np.stack([2*np.arccos(np.clip(np.abs(np.sum(a[...,q]*b[...,q],axis=-1)),0,1)) for q in Q],-1)


def boundaries(a):
    # Food role is inferred here from the unique late opening, not a fixed arm.
    food=0 if a[-1,7]>a[-1,15] else 1; support=1-food;g=7+food*8;s=support*8
    cs=int(np.flatnonzero(a[:,7]<.98)[0]);ce=int(np.flatnonzero((a[:,7]<.02)&(a[:,15]<.02))[0])+1
    rs=int(np.flatnonzero((np.arange(len(a))>ce)&(a[:,g]>.02))[0])
    # Support reaches its elevated apex before rotation, then converges to final orientation.
    d=angle(a,a[-1])[...,support]
    rot=np.flatnonzero((np.arange(len(a))>=ce)&(np.arange(len(a))<rs)&(d<np.deg2rad(5)))
    re=int(rot[0]) if len(rot) else rs-8
    departure=angle(a,a[ce])[...,support]
    onset=np.flatnonzero((np.arange(len(a))>ce)&(departure>np.deg2rad(3)))
    lift=int(onset[0]) if len(onset) else ce+int(np.argmax(a[ce:max(ce+1,re),s+2]))
    lift=max(ce+2,min(lift,re-2));re=max(lift+2,min(re,rs-2))
    return np.array([0,cs,ce,lift,re,rs,len(a)],int),food


def resample(a,n=41):
    a=aligned(a,a[0]);x=np.linspace(0,1,len(a));z=np.linspace(0,1,n)
    out=np.stack([np.interp(z,x,a[:,i]) for i in range(16)],-1)
    return normalized(out)


def feature(initial,current,state,mode,ref):
    state=aligned(state,ref)
    if mode=='state':return state
    if mode=='state_shape':return np.r_[initial[2:10],state]
    if mode=='centers':f=initial[[0,1,10,11,13,14]]
    elif mode=='geometry':f=initial[:18]
    else:f=initial
    # Current measured entry is always causal. Current visual center displacement is optional
    # when model selection finds it predictive, otherwise tracking still verifies effects.
    return np.r_[f,state] if mode!='current_geometry' else np.r_[initial[:18],current,state]


def regress(X,Y,alpha):
    mean=X.mean(0);std=X.std(0);std[std<1e-5]=1
    z=(X-mean)/std;design=np.c_[np.ones(len(z)),z]
    pen=np.eye(design.shape[1])*alpha;pen[0,0]=0
    weights=np.linalg.solve(design.T@design+pen,design.T@Y.reshape(len(Y),-1))
    return mean,std,weights


def prediction(x,model):
    z=(x-model['mean'])/model['std']
    if model['kind']=='ridge':y=np.r_[1,z]@model['weights']
    else:
        d=np.mean((model['X']-z)**2,axis=1);i=np.argsort(d)[:int(model['k'])]
        w=1/np.maximum(d[i],1e-5);w/=w.sum();y=np.sum(model['Y'][i]*w[:,None],0)
    return y.reshape(41,16)


def plan(x,entry,model,duration):
    p=prediction(x,model);p[:,XYZ]+=entry[XYZ]
    p=aligned(p,entry)
    # Anchor the start continuously; correction vanishes by the end of the skill.
    weight=np.linspace(1,0,len(p))[:,None]
    p[:,XYZ]+=(entry[XYZ]-p[0,XYZ])*weight
    for q in Q:
        p[:,q]+=(entry[q]-p[0,q])*weight
    p=normalized(p)
    return resample(p,max(2,int(duration)+1))[1:]


def qproduct(a,b):
    w,x,y,z=a;W,X,Y,Z=b
    return np.array([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W])


def primitive_plan(entry,initial,bank,stage,food,k=3):
    """Measured-entry anchored skills with demonstrated role invariants.

    Closing/release keep the grasp transform exactly; lift preserves both grasp
    orientations; support rotation holds the food; transfer holds the support.
    Retrieval has bounded support and never extrapolates a learned residual map.
    """
    traces=bank['traces'];starts=bank['entries'];f=food*8;s=(1-food)*8
    shape=bank['features'][:,[2,5,7,8,9,12,15,16,17]]
    query=initial[[2,5,7,8,9,12,15,16,17]]
    scale=np.maximum(np.std(shape,axis=0),.03)
    distance=np.mean(((shape-query)/scale)**2,axis=1)*.15
    active=s if stage==3 else f
    qdist=np.arccos(np.clip(np.abs(np.sum(starts[:,active+3:active+7]*entry[active+3:active+7],axis=1)),0,1))*2
    distance+=qdist**2/(.35**2)
    indices=np.argsort(distance)[:min(k,len(distance))]
    weights=1/np.maximum(distance[indices],.05);weights/=weights.sum()
    selected=aligned(traces[indices],traces[indices[0]])
    trajectory=np.sum(selected*weights[:,None,None],axis=0)
    duration=int(bank['duration']);n=len(trajectory);u=np.linspace(0,1,n);smooth=u*u*(3-2*u)
    result=np.repeat(entry[None],n,axis=0)
    if stage in (1,5):
        # Position/orientation invariance is observed at these contact holds.
        result[:,[7,15]]=trajectory[:,[7,15]]
    elif stage==2:
        # The initial lift is vertical and synchronized; preserve both rigid grasps.
        dz=np.median(traces[:,:,2]-starts[:,None,2],axis=0)
        result[:,2]+=dz;result[:,10]+=dz;result[:,[7,15]]=0
    elif stage==3:
        goal=np.median(traces[:,-1,s:s+3],axis=0)
        result[:,s:s+3]=trajectory[:,s:s+3]+(1-smooth[:,None])*(entry[s:s+3]-trajectory[0,s:s+3])+smooth[:,None]*(goal-trajectory[-1,s:s+3])
        q0=trajectory[0,s+3:s+7];qe=trajectory[-1,s+3:s+7]
        delta=qproduct(entry[s+3:s+7],q0*np.array([1,-1,-1,-1]))
        for j in range(n):result[j,s+3:s+7]=qproduct(delta,trajectory[j,s+3:s+7])
        # End at the demonstrated support orientation; correction is a smooth rotation.
        goalq=aligned(traces[indices[0],-1],result[-1])[s+3:s+7]
        corr=qproduct(goalq,result[-1,s+3:s+7]*np.array([1,-1,-1,-1]));corr*=1 if corr[0]>=0 else -1
        ang=np.arccos(np.clip(corr[0],-1,1));axis=corr[1:]/max(np.sin(ang),1e-9)
        for j,v in enumerate(smooth):result[j,s+3:s+7]=qproduct(np.r_[np.cos(ang*v),axis*np.sin(ang*v)],result[j,s+3:s+7])
        result[:,[7,15]]=0
    elif stage==4:
        # The final relative relationship is retrieved from the same grasp/shape
        # family, while the support's current pose anchors the common target.
        goal=entry[s:s+3]+np.sum((traces[indices,-1,f:f+3]-traces[indices,-1,s:s+3])*weights[:,None],axis=0)
        result[:,f:f+3]=trajectory[:,f:f+3]+(1-smooth[:,None])*(entry[f:f+3]-trajectory[0,f:f+3])+smooth[:,None]*(goal-trajectory[-1,f:f+3])
        delta=qproduct(entry[f+3:f+7],trajectory[0,f+3:f+7]*np.array([1,-1,-1,-1]))
        for j in range(n):result[j,f+3:f+7]=qproduct(delta,trajectory[j,f+3:f+7])
        result[:,[7,15]]=0
    else:raise ValueError('primitive stage must be 1..5')
    result=normalized(result)
    return resample(result,duration+1)[1:],{'nearest_primitive_distance':float(distance[indices[0]]),'retrieved_count':int(len(indices)),'invariant':'stationary_contact' if stage in (1,5) else 'shared_vertical_lift' if stage==2 else 'inactive_arm_hold'}
