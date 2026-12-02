"""Sign-invariant RAW16 geometry and normalized trajectory encoding."""
import numpy as np


def unit(q):
    q=np.asarray(q,dtype=float)
    norm=np.linalg.norm(q,axis=-1,keepdims=True)
    if not np.isfinite(q).all() or np.any(norm<=1e-15):raise ValueError('Finite nonzero quaternion required')
    return q/norm


def quaternion_medoid(quaternions):
    """A deterministic physical rotation statistic invariant to every q/-q encoding."""
    rows=unit(quaternions).copy()
    for row in rows:
        pivot=int(np.argmax(abs(row)))
        if row[pivot]<0:row*=-1
    rows=np.array(sorted(rows.tolist()))
    distances=2*np.arccos(np.clip(abs(rows@rows.T),0,1))
    chosen=rows[int(np.argmin(distances.sum(axis=1)))].copy()
    return unit(chosen)


def multiply(a,b):
    a=np.asarray(a);b=np.asarray(b)
    w=a[...,0]*b[...,0]-np.sum(a[...,1:]*b[...,1:],axis=-1)
    v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:])
    return np.concatenate([w[...,None],v],axis=-1)


def inverse(q):
    q=unit(q).copy();q[...,1:]*=-1
    return q


def rotation_vector(q):
    q=unit(q).copy()
    flat=q.reshape(-1,4)
    for row in flat:
        if row[0]<-1e-12 or (abs(row[0])<=1e-12 and row[1+np.argmax(abs(row[1:]))]<0):
            row*=-1
    v=q[...,1:];n=np.linalg.norm(v,axis=-1,keepdims=True)
    return v*(2*np.arctan2(n,np.maximum(q[...,:1],0))/np.maximum(n,1e-15))


def from_rotation_vector(v):
    v=np.asarray(v);n=np.linalg.norm(v,axis=-1,keepdims=True)
    return unit(np.concatenate([np.cos(n/2),v*np.sin(n/2)/np.maximum(n,1e-15)],axis=-1))


def matrix(q):
    w,x,y,z=np.moveaxis(unit(q),-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1)


def angle(a,b):
    return 2*np.arccos(np.clip(abs(np.sum(unit(a)*unit(b),axis=-1)),0,1))


def state_vector(s):
    s=np.asarray(s)
    return np.concatenate([s[[0,1,2,8,9,10]],matrix(s[3:7]),matrix(s[11:15]),s[[7,15]]])


def resample_quaternions(q,count):
    """Shortest-path SLERP with temporal sign alignment, including pi crossings."""
    q=unit(q).copy()
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0:q[i]*=-1
    at=np.linspace(0,len(q)-1,count);lo=np.floor(at).astype(int);hi=np.minimum(lo+1,len(q)-1)
    u=(at-lo)[:,None];a=q[lo];b=q[hi]
    dot=np.clip(np.sum(a*b,axis=1),-1,1);theta=np.arccos(dot)[:,None]
    sin=np.sin(theta)
    near=abs(sin)<1e-8
    denom=np.where(near,1.,sin)
    result=np.sin((1-u)*theta)/denom*a+np.sin(u*theta)/denom*b
    result=np.where(near,(1-u)*a+u*b,result)
    return unit(result)


def continuous_rotation_vectors(q):
    """Choose physically equivalent log branches nearest the preceding vector."""
    short=rotation_vector(q);result=[];previous=np.zeros(3)
    for v in short:
        length=np.linalg.norm(v)
        axis=v/length if length>1e-10 else previous/max(np.linalg.norm(previous),1e-15)
        options=np.array([v+axis*(2*np.pi*k) for k in range(-2,3)])
        selected=options[np.argmin(np.linalg.norm(options-previous,axis=1))]
        result.append(selected);previous=selected
    return np.array(result)


def normalize_raw(a):
    a=np.asarray(a,dtype=float).copy()
    for k in (3,11):a[...,k:k+4]=unit(a[...,k:k+4])
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a


def encode(actions,entry,knots=65):
    actions=normalize_raw(actions);entry=normalize_raw(entry)
    out=[];src=np.linspace(0,1,len(actions));dst=np.linspace(0,1,knots)
    for start in (0,8):
        pos=actions[:,start:start+3]-entry[start:start+3]
        pos=np.stack([np.interp(dst,src,pos[:,i]) for i in range(3)],axis=-1)
        q=resample_quaternions(actions[:,start+3:start+7],knots)
        rot=continuous_rotation_vectors(multiply(q,inverse(entry[start+3:start+7])))
        grip=np.interp(dst,src,actions[:,start+7])[:,None]
        out.extend([pos,rot,grip])
    return np.concatenate(out,axis=-1)


def decode(encoded,entry,duration):
    encoded=np.asarray(encoded);src=np.linspace(0,1,len(encoded));dst=np.linspace(0,1,duration)
    values=np.stack([np.interp(dst,src,encoded[:,i]) for i in range(14)],axis=-1)
    rows=[]
    for i,start in enumerate((0,8)):
        v=values[:,i*7:i*7+7]
        rows.extend([v[:,:3]+entry[start:start+3],
                     multiply(from_rotation_vector(v[:,3:6]),unit(entry[start+3:start+7])),
                     np.clip(v[:,6:7],0,1)])
    return normalize_raw(np.concatenate(rows,axis=-1)).astype(np.float32)
