"""Numerical helpers shared by source fitting and the causal runtime."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

STAGES=('approach','descend','close_dwell','lift','transfer','lower','release_dwell')
GEOM_COLS=(0,1,6,7,8,9,10,11)
ROLE_COLS=(0,1,6,7,12,13,14)

def normalize(q):
    q=np.asarray(q,float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
def matrix(q): return Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
def quat(r):
    q=r.as_quat();return q[..., [3,0,1,2]]
def qinterp(a,b,p):
    p=np.clip(np.atleast_1d(p),0,1)
    return quat(Slerp([0,1],Rotation.from_quat(np.stack([a,b])[:,[1,2,3,0]]))(p))
def angle(a,b):
    return np.degrees(2*np.arccos(np.clip(np.abs(np.sum(normalize(a)*normalize(b),axis=-1)),0,1)))
def geom_features(f):
    v=np.asarray(f)[...,list(GEOM_COLS)].copy();u=v[...,0]/320.;w=v[...,1]/240.
    return np.concatenate([v,np.stack([u*w,u*u,w*w],axis=-1)],axis=-1)
def fit_ridge(x,y,alpha):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-7]=1.
    d=np.c_[np.ones(len(x)),(x-mu)/sd];pen=np.eye(d.shape[1])*alpha;pen[0,0]=1e-10
    return mu,sd,np.linalg.solve(d.T@d+pen,d.T@y),float(np.linalg.cond(d.T@d+pen))
def regress(p,prefix,x):
    x=np.atleast_2d(x);d=np.c_[np.ones(len(x)),(x-p[prefix+'_mu'])/p[prefix+'_sd']]
    return (d@p[prefix+'_coef'])[0]
def stage_bounds(a):
    arm=int(np.ptp(a[:,8:11],axis=0).sum()>np.ptp(a[:,:3],axis=0).sum());b=a[:,8*arm:8*arm+8]
    speed=np.linalg.norm(np.diff(b[:,:3],axis=0,prepend=b[:1,:3]),axis=1);rest=speed<.0008
    starts=np.flatnonzero(rest&~np.r_[False,rest[:-1]]);ends=np.flatnonzero(rest&~np.r_[rest[1:],False])+1
    rests=[(int(s),int(e)) for s,e in zip(starts,ends) if e-s>=3 and s>3]
    g=b[:,7];close=int(np.flatnonzero(g<.999)[0]);closed=int(np.flatnonzero(g<.001)[0]);opening=int(np.flatnonzero((np.arange(len(g))>closed)&(g>.001))[0])
    if len(rests)!=5:
        # Explicitly approximate only missing plateau boundaries, using the
        # fit-set native phase lengths. Gripper events remain measured.
        bounds=[0,max(1,close-15),close,min(closed+9,opening-31),opening-15,opening-13,opening,len(a)]
        if not np.all(np.diff(bounds)>0):raise ValueError('Unsupported measured event topology')
        return arm,bounds
    return arm,[0,rests[0][1],close,rests[1][1],rests[2][1],rests[3][1],opening,len(a)]
def choose_source(objects,p):
    x=(objects[1]-objects[0])[list(ROLE_COLS)]
    v=np.r_[1,(x-p['role_mu'])/p['role_sd']]@p['role_coef']
    prob=float(1/(1+np.exp(-np.clip(v,-40,40))))
    return int(prob>=.5),max(prob,1-prob)
def source_descriptor(f):
    return np.asarray(f)[[0,1,6,7,8,9,10,11,12,13,14,15]]
def nearest_source(p,f,arm):
    x=(source_descriptor(f)-p['source_bank_mu'])/p['source_bank_sd']
    d=np.mean((p['source_bank_scaled']-x)**2,axis=1)
    d+=2*(p['arms']!=arm)
    normal=np.asarray([matrix(q)[2,0]<-.7 for q in p['grasp_quats']])
    # Oblique reach geometry is supported only within a demonstrated object's
    # lateral footprint. Appearance alone must not transfer a side grasp across
    # the table. Within that spatial support, preserve the nearest fitted mode.
    lateral_support=np.maximum(p['source_features'][:,6],f[6])/2
    supported=normal|(np.abs(p['source_features'][:,0]-f[0])<=lateral_support)
    winner=int(np.argmin(np.where(supported,d,np.inf)))
    return winner,float(np.sqrt(d[winner]))
def grasp_orientation(p,f,arm):
    idx,dist=nearest_source(p,f,arm);q=p['grasp_quats'][idx].copy()
    if int(p['orientation_method']) in (2,3):
        old_yaw=np.arctan2(matrix(q)[1,1],matrix(q)[0,1])
        if f[9]>.1:
            theta=.5*np.arctan2(f[11],f[10]);period=np.pi
        else:
            theta=.25*np.arctan2(f[17],f[16]);period=np.pi/2
        wanted=np.pi/2-theta
        delta=(wanted-old_yaw+period/2)%period-period/2
        q=quat(Rotation.from_rotvec([0,0,delta])*Rotation.from_quat(q[[1,2,3,0]]))
        if int(p['orientation_method'])==3 and np.linalg.norm(f[12:16]-p['source_features'][idx,12:16])<.05:
            oldq=p['grasp_quats'][idx]
            theta=.5*np.arctan2(f[11],f[10]);oldtheta=.5*np.arctan2(p['source_features'][idx,11],p['source_features'][idx,10])
            delta=(theta-oldtheta+np.pi/2)%np.pi-np.pi/2
            q=quat(Rotation.from_rotvec([0,0,-delta])*Rotation.from_quat(oldq[[1,2,3,0]]))
    if int(p['orientation_method'])==1 and f[9]>.2 and p['source_features'][idx,9]>.2:
        # Principal axes have pi ambiguity; parallel jaws permit the equivalent branch.
        theta=.5*np.arctan2(f[11],f[10]);old=.5*np.arctan2(p['source_features'][idx,11],p['source_features'][idx,10])
        delta=(theta-old+np.pi/2)%np.pi-np.pi/2
        q=quat(Rotation.from_rotvec([0,0,-delta])*Rotation.from_quat(q[[1,2,3,0]]))
    return q,idx,dist

def make_plan(p,stage,state,source_feature,reference_feature,arm,context):
    off=arm*8;cur=state[off:off+8].copy();s=source_feature;r=reference_feature
    if stage==0:
        q,idx,support=grasp_orientation(p,s,arm)
        tip=regress(p,'source',geom_features(s));point=tip-float(p['tip_offset'])*matrix(q)[:,0]
        context.update(grasp=point,grasp_q=q,prototype=idx,support=support)
    qg=np.asarray(context['grasp_q']);pg=np.asarray(context['grasp']);idx=int(context['prototype'])
    if stage==4:
        # Refit only at this causal skill entry using refreshed reference geometry.
        point=regress(p,'place',np.r_[geom_features(r),s[[6,7,8]]])
        qf=p['release_quats'][idx].copy();place=point-float(p['tip_offset'])*matrix(qf)[:,0]
        context.update(place=place,place_q=qf)
    qf=np.asarray(context.get('place_q',p['release_quats'][idx]));pf=np.asarray(context.get('place',pg))
    mode=int(matrix(qg)[2,0]>-.7)
    durations=p.get('mode_durations',np.stack([p['durations']]*2))[mode].copy()
    profiles=p.get('mode_profiles',np.stack([p['profiles']]*2))[mode]
    arcs=p.get('mode_arcs',np.stack([p['arcs']]*2))[mode]
    translation=p.get('mode_translation_progress',np.stack([p['translation_progress']]*2))[mode]
    rotation=p.get('mode_rotation_progress',np.stack([p['rotation_progress']]*2))[mode]
    if stage in (0,4):
        # Duration scales with the endpoint distance, fitted in native accepted target rows.
        target=pg-matrix(qg)@p['descent_vector'] if stage==0 else pf-matrix(qf)@p['lower_vector']
        length=np.linalg.norm(target-cur[:3]);base=float(p.get('mode_reference_length',np.stack([p['motion_reference_length']]*2))[mode,0 if stage==0 else 1]);durations[stage]*=np.clip(length/max(base,1e-6),.65,1.6)
    n=max(1,int(round(durations[stage])));t=np.linspace(0,1,n);grid=np.linspace(0,1,profiles.shape[1]);disp=np.stack([np.interp(t,grid,profiles[stage,:,j]) for j in range(3)],1)
    out=np.repeat(cur[None],n,axis=0)
    if stage in (0,4):
        target=pg-matrix(qg)@p['descent_vector'] if stage==0 else pf-matrix(qf)@p['lower_vector'];qt=qg if stage==0 else qf
        progress=np.interp(t,grid,translation[stage]);arc=np.stack([np.interp(t,grid,arcs[stage,:,j]) for j in range(3)],1)
        # Keep the local offset relationship; entry poses supply continuity.
        out[:,:3]=cur[:3]+progress[:,None]*(target-cur[:3])+arc*np.sin(np.pi*t)[:,None]
        u=np.interp(t,grid,rotation[stage]);out[:,3:7]=qinterp(cur[3:7],qt,u)
    elif stage in (1,5):
        target=pg if stage==1 else pf;local=disp
        total=profiles[stage,-1];progress=(local@total)/max(total@total,1e-10)
        out[:,:3]=cur[:3]+progress[:,None]*(target-cur[:3]);out[:,3:7]=cur[3:7]
    elif stage==3:
        out[:,:3]=cur[:3]+disp@matrix(cur[3:7]).T;out[:,3:7]=cur[3:7]
    else:
        out[:,:3]=cur[:3]+disp@matrix(cur[3:7]).T
    if stage==2:out[:,7]=np.interp(t,grid,p['grip_profiles'][2])
    elif stage==6:out[:,7]=np.interp(t,grid,p['grip_profiles'][6])
    elif stage<=1:out[:,7]=1.
    else:out[:,7]=0.
    out[:,3:7]=normalize(out[:,3:7]);out[:,7]=np.clip(out[:,7],0,1)
    full=np.repeat(state[None],n,axis=0);full[:,off:off+8]=out
    return full
