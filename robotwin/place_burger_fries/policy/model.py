"""Deterministic event alignment, sign-invariant orientation and ridge helpers."""
import numpy as np
from scipy.spatial.transform import Rotation

POSITION_COLUMNS = [0, 1, 2, 8, 9, 10]
SKILLS = ['approach_sources', 'close_both', 'lift_and_place_left', 'release_left',
          'retreat_left_and_place_right', 'release_right', 'retreat_right']

def normalized(a):
    a = np.asarray(a, dtype=float).copy()
    for j in (3, 11):
        q = a[..., j:j+4]
        q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    a[..., [7, 15]] = np.clip(a[..., [7, 15]], 0., 1.)
    return a

def encode(a):
    a = normalized(a)
    parts = [a[..., :3]]
    for j in (3, 11):
        q = a[..., j:j+4]
        parts.append(Rotation.from_quat(q[..., [1,2,3,0]].reshape(-1,4)).as_rotvec().reshape(q.shape[:-1]+(3,)))
        if j == 3: parts.extend([a[..., 7:8], a[..., 8:11]])
    parts.append(a[..., 15:16])
    return np.concatenate(parts, axis=-1)

def decode(z):
    z = np.asarray(z, dtype=float)
    out = np.zeros(z.shape[:-1]+(16,), dtype=float)
    out[..., :3] = z[..., :3]
    out[..., 7] = z[..., 6]
    out[..., 8:11] = z[..., 7:10]
    out[..., 15] = z[..., 13]
    for dst, src in ((3,3),(11,10)):
        r = z[..., src:src+3]
        q = Rotation.from_rotvec(r.reshape(-1,3)).as_quat().reshape(r.shape[:-1]+(4,))
        out[..., dst:dst+4] = q[..., [3,0,1,2]]
    return normalized(out)

def events(actions):
    """Half-open phases at observed finger transitions; no future features."""
    a=np.asarray(actions)
    changes=[]
    for col in (7,15):
        d=np.diff(a[:,col]); closing=np.flatnonzero(d<-.03); opening=np.flatnonzero(d>.03)
        if not len(closing) or not len(opening): raise ValueError('Missing demonstrated finger transitions')
        changes.append((int(closing[0]+1), int(closing[-1]+2), int(opening[0]+1), int(opening[-1]+2)))
    lc,rc=changes
    if abs(lc[0]-rc[0])>3 or abs(lc[1]-rc[1])>3 or lc[2]>=rc[2]:
        raise ValueError('Episode has an unmodelled event ordering')
    return np.array([0,min(lc[0],rc[0]),max(lc[1],rc[1]),lc[2],lc[3],rc[2],rc[3],len(a)],dtype=int)

def resample(a, length):
    a=encode(a)
    src=np.linspace(0,1,len(a)); dst=np.linspace(0,1,length)
    return np.stack([np.interp(dst,src,a[:,j]) for j in range(a.shape[1])],axis=1)

def state_features(state):
    return encode(np.asarray(state)[None])[0]

def make_design(x, mean, scale):
    return np.c_[np.ones(len(np.atleast_2d(x))), (np.atleast_2d(x)-mean)/scale]

def ridge_fit(x,y,alpha):
    x=np.asarray(x); mean=x.mean(0); scale=x.std(0)
    scale=np.maximum(scale, np.where(np.arange(x.shape[1])<20, .003, .005))
    d=make_design(x,mean,scale)
    pen=np.eye(d.shape[1])*alpha;pen[0,0]=1e-9
    coef=np.linalg.solve(d.T@d+pen,d.T@y.reshape(len(y),-1))
    return mean,scale,coef,float(np.linalg.cond(d.T@d+pen))

def predict_model(x,mean,scale,coef,length):
    return (make_design(x,mean,scale)@coef).reshape(-1,length,14)

def quaternion_errors(a,b):
    errs=[]
    for j in (3,11):
        dot=np.abs(np.sum(normalized(a)[...,j:j+4]*normalized(b)[...,j:j+4],axis=-1))
        errs.append(2*np.arccos(np.clip(dot,0,1)))
    return np.stack(errs,axis=-1)
