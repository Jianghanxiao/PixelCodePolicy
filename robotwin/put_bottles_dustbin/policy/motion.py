"""Event-aligned, regularized full-motion regression. No learned neural model."""
import numpy as np

SAMPLES = 24
XYZ = [0, 1, 2, 8, 9, 10]
QUAT = [3, 11]


def canonical_quaternion(q):
    """A deterministic representation, including qw=0 and exact dot ties."""
    q=np.asarray(q,dtype=float).copy()
    component=np.argmax(np.abs(q),axis=-1)
    chosen=np.take_along_axis(q,component[...,None],axis=-1)[...,0]
    return q*np.where(chosen<0,-1.,1.)[...,None]


def align_quaternion(q,reference):
    q=canonical_quaternion(q)
    dot=np.sum(q*np.asarray(reference),axis=-1)
    return q*np.where(dot<0,-1.,1.)[...,None]


def canonical_entry(entry):
    entry=np.asarray(entry,dtype=float).copy()
    for q in QUAT:entry[q:q+4]=canonical_quaternion(entry[q:q+4])
    return entry


def align_path(path,entry):
    path=path.copy()
    for q in QUAT:
        first=align_quaternion(path[0,q:q+4],entry[q:q+4])
        if np.dot(first,path[0,q:q+4])<0:path[:,q:q+4]*=-1
    return path


def pack_rare(rows):
    max_phases=max(len(r['durations']) for r in rows)
    size=max_phases*SAMPLES+1
    return {'bank_y':np.stack([np.pad(r['trajectory'],((0,size-len(r['trajectory'])),(0,0)),mode='edge') for r in rows]),
            'bank_d':np.stack([np.pad(r['durations'],(0,max_phases-len(r['durations']))) for r in rows]),
            'bank_phases':np.array([len(r['durations']) for r in rows],int),
            'bank_design':np.stack([r['x'] for r in rows]),
            'bank_identity':np.array([r['identity'] for r in rows],int)}


def normalize(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for q in QUAT:
        z=np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True)
        a[...,q:q+4]/=np.maximum(z,1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a


def anchors(states, start, end, left_close, left_open, right_events):
    """The +/-8 samples bound the measured gripper ramps in FIT episodes."""
    if len(right_events):
        rc,ro=right_events
        # Preserve acquisition, lift/transfer, left acquisition, donor release,
        # disposal, and receiver release as distinct variable-duration phases.
        a=[start,rc-8,rc+8,left_close-8,left_close+8,ro+8,left_open-8,left_open+8,end]
    else:
        a=[start,left_close-8,left_close+8,left_open-8,left_open+8,end]
    if any(y<=x for x,y in zip(a,a[1:])):
        raise ValueError(('nonmonotonic demonstrated anchors',a))
    return np.array(a,dtype=int)


def resample(states, a):
    states=np.asarray(states,dtype=float).copy()
    # Recorded quaternion signs may change without any physical rotation.
    # Unwrap each sequence before interpolation, not merely after fitting.
    for q in QUAT:
        values=states[:,q:q+4]
        values[0]=canonical_quaternion(values[0])
        for i in range(1,len(values)):values[i]=align_quaternion(values[i],values[i-1])
    result=[]
    for left,right in zip(a[:-1],a[1:]):
        times=np.linspace(left,right,SAMPLES+1)
        seg=np.stack([np.interp(times,np.arange(len(states)),states[:,j]) for j in range(16)],axis=1)
        result.append(seg[:-1])
    result.append(states[a[-1]][None])
    return normalize(np.concatenate(result))


def design(feature, identity, state):
    """Explicit geometry, morphology, identity and current measured entry pose."""
    f=np.asarray(feature);u=(f[6]-160)/100;v=(f[7]-80)/100
    # Center-to-base displacement captures demonstrated lean; box shape helps
    # discriminate tilted versus occluded appearances without a latent embedding.
    geom=[u,v,(f[0]-f[6])/100,(f[1]-f[7])/100,(f[4]-f[2])/100,(f[5]-f[3])/100]
    ids=[float(identity==k) for k in range(3)]
    s=np.asarray(state)[XYZ]
    return np.array(geom+ids+[u*u,u*v,v*v]+[u*x for x in ids]+[v*x for x in ids]+list(s),float)


def fit_model(samples, regularization, entry_matching=False):
    x=np.stack([s['x'] for s in samples]);y=np.stack([s['trajectory'] for s in samples]);d=np.stack([s['durations'] for s in samples])
    # Quaternion sign is aligned pointwise against the first sample. The data
    # are rotation-close; normalization follows regression and interpolation.
    for q in QUAT:
        for i in range(len(y)):
            y[i,:,q:q+4]=align_quaternion(y[i,:,q:q+4],y[0,:,q:q+4])
    mu=x.mean(0);scale=x.std(0);scale[scale<1e-5]=1
    z=np.c_[np.ones(len(x)),(x-mu)/scale]
    penalty=np.eye(z.shape[1])*regularization;penalty[0,0]=0
    coef=np.linalg.solve(z.T@z+penalty,z.T@y.reshape(len(y),-1))
    durcoef=np.linalg.solve(z.T@z+penalty,z.T@d)
    result=dict(mu=mu,scale=scale,coef=coef,durcoef=durcoef,x=x,y=y,d=d,
                duration_min=d.min(0),duration_max=d.max(0),condition=np.linalg.cond(z.T@z+penalty),
                low=x.min(0),high=x.max(0))
    if entry_matching:
        result['entry_states']=np.stack([row['entry'] for row in samples])
        result['entry_identity']=np.array([row['identity'] for row in samples],dtype=int)
    return result


def predict_regression(model,x,entry,method='ridge',align_boundary=False):
    entry=canonical_entry(entry)
    dist=np.linalg.norm((model['x']-x)/model['scale'],axis=1)
    near=int(np.argmin(dist))
    if method=='retrieval':
        y=model['y'][near].copy();d=model['d'][near].copy()
    else:
        z=np.r_[1,(x-model['mu'])/model['scale']]
        y=(z@model['coef']).reshape(model['y'].shape[1:]);d=z@model['durcoef']
    # Duration support is empirical; no demonstration supports faster ramps or
    # phase reversal. Outside feature support remains visible in debug output.
    d=np.rint(np.clip(d,model['duration_min'],model['duration_max'])).astype(int)
    if align_boundary:
        # Nonterminal entries are observed on native16 boundaries. Preserve that
        # demonstrated scheduling invariant by adjusting only the post-release
        # tail, within its measured phase-duration support.
        prefix=int(np.sum(d[:-1]));lo=int(model['duration_min'][-1]);hi=int(model['duration_max'][-1])
        candidates=[v for v in range(lo,hi+1) if (prefix+v)%16==0]
        if candidates:d[-1]=min(candidates,key=lambda v:abs(v-d[-1]))
    y=normalize(y)
    # Bridge measured state at the true invocation, vanishing at first contact.
    # This correction never resets an unfinished invocation.
    w=np.zeros(len(y));w[:SAMPLES+1]=np.linspace(1,0,SAMPLES+1)
    y=align_path(y,entry)
    y += w[:,None]*(entry-y[0])[None,:]
    y=normalize(y)
    segments=[]
    for k,n in enumerate(d):
        source=y[k*SAMPLES:(k+1)*SAMPLES+1]
        times=np.linspace(0,SAMPLES,n+1)
        part=np.stack([np.interp(times,np.arange(SAMPLES+1),source[:,j]) for j in range(16)],axis=1)
        segments.append(part[:-1])
    native=normalize(np.concatenate(segments+[y[-1][None]]))
    return native,d,{'nearest_distance':float(dist[near]),'nearest_training_row':near,'out_of_support_dimensions':np.flatnonzero((x<model['low'])|(x>model['high'])).tolist()}


def predict_model(model,x,entry,method='ridge',align_boundary=False):
    entry=canonical_entry(entry)
    if method!='ridge' or 'entry_states' not in model:
        return predict_regression(model,x,entry,method,align_boundary)
    # New invocations use an actually demonstrated entry configuration. Current
    # pose is matched only against the initial, unissued pre-contact approach.
    # Active plans never pass through this initialization again.
    identity=int(np.argmax(x[6:9]))
    candidates=np.flatnonzero(model['entry_identity']==identity)
    distance=np.linalg.norm(model['entry_states'][candidates][:,XYZ]-entry[XYZ],axis=1)
    near=int(candidates[np.argmin(distance)])
    canonical=model['entry_states'][near]
    query=x.copy();query[-6:]=canonical[XYZ]
    path,d,debug=predict_regression(model,query,canonical,'ridge',False)
    last=max(0,int(d[0])-1)
    residual=np.linalg.norm(path[:last+1,XYZ]-entry[XYZ],axis=1)
    progress=int(np.argmin(residual))
    path=path[progress:].copy();d=d.copy();d[0]-=progress
    if align_boundary:
        prefix=int(np.sum(d[:-1]));lo=int(model['duration_min'][-1]);hi=int(model['duration_max'][-1])
        choices=[v for v in range(lo,hi+1) if (prefix+v)%16==0]
        if choices:
            old=path[prefix:];count=min(choices,key=lambda v:abs(v-d[-1]))
            times=np.linspace(0,len(old)-1,count+1)
            tail=np.stack([np.interp(times,np.arange(len(old)),old[:,j]) for j in range(16)],axis=1)
            path=np.concatenate([path[:prefix],tail]);d[-1]=count
    path=align_path(path,entry)
    remaining=int(d[0]);weights=np.zeros(len(path));weights[:remaining+1]=np.linspace(1,0,remaining+1)
    path+=weights[:,None]*(entry-path[0])[None]
    debug.update(canonical_entry_bank_row=near,canonical_entry_state_distance_m=float(distance.min()),entry_precontact_progress=progress,entry_precontact_residual_m=float(residual[progress]),entry_rule='supported entry state + measured pre-contact matching; no active-plan restart')
    return normalize(path),d,debug


def errors(pred,target):
    p=normalize(pred);t=normalize(target);n=min(len(p),len(t));p=p[:n];t=t[:n]
    xyz=np.linalg.norm((p[:,XYZ]-t[:,XYZ]).reshape(n,2,3),axis=-1)
    quat=np.stack([2*np.arccos(np.clip(np.abs(np.sum(p[:,q:q+4]*t[:,q:q+4],axis=1)),0,1)) for q in QUAT],axis=1)*180/np.pi
    return {'xyz_mean_m':float(xyz.mean()),'xyz_p95_m':float(np.quantile(xyz,.95)),'xyz_max_m':float(xyz.max()),'orientation_mean_deg':float(quat.mean()),'orientation_p95_deg':float(np.quantile(quat,.95)),'gripper_mae':float(np.abs(p[:,[7,15]]-t[:,[7,15]]).mean())}
