"""Small, explicit event-aligned trajectory regression/retrieval models."""
import numpy as np

STAGES=['approach_and_descend','close_and_secure','rotate_and_lift','three_oscillations']
K=160

def unit(q):
 q=np.asarray(q,float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-9)
def canonical(q):
 q=unit(q);first=np.argmax(q!=0,axis=-1);leading=np.take_along_axis(q,first[...,None],axis=-1);return q*np.where(leading<0,-1.,1.)
def pose(p):
 p=np.asarray(p,float).copy();p[...,3:7]=canonical(p[...,3:7]);p[...,7]=np.clip(p[...,7],0,1);return p

def vector(feature,state,side,stage,mode):
 f=np.asarray(feature,float);a=pose(np.asarray(state)[side*8:side*8+8]);sgn=2*side-1
 geom=np.r_[sgn,f[:2],f[2:4],f[4:6],f[2:4]*f[4],f[0]**2,f[1]**2,f[0]*f[1]]
 if mode=='entry' and stage>0:return np.r_[sgn,a[:7]]
 if mode=='rich':geom=np.r_[geom,f[6:9],f[:6]*sgn]
 # Later invocations use their own current measured entry, including orientation.
 if stage>0:geom=np.r_[geom,a[:7]]
 return geom

def boundaries(actions):
 a=np.asarray(actions);side=int(np.ptp(a[:,8:11],axis=0).sum()>np.ptp(a[:,:3],axis=0).sum());g=a[:,8*side+7]
 close=int(np.flatnonzero(g<.95)[0]);closed=int(np.flatnonzero(g<.01)[0]);z=a[:,8*side+2]
 # Every invocation begins on an observation boundary at the native cadence.
 b1=max(16,int(np.ceil((close+1)/16))*16)
 b2=max(b1+16,int(np.ceil((closed+1)/16))*16)
 raised=np.flatnonzero((np.arange(len(z))>closed+8)&(z>.992))
 lift=int(raised[0]) if len(raised) else closed+32
 b3=max(b2+16,int(np.ceil((lift+1)/16))*16)
 return side,[0,b1,b2,b3,len(a)]

def resample(values,n):
 values=pose(values)
 for i in range(1,len(values)):
  if np.dot(values[i-1,3:7],values[i,3:7])<0:values[i,3:7]*=-1
 x=np.linspace(0,1,len(values));grid=np.linspace(0,1,n)
 z=np.stack([np.interp(grid,x,values[:,j]) for j in range(8)],axis=1);return pose(z)

def training_target(actions,state,side,start,end):
 entry=pose(state[side*8:side*8+8]);seq=np.vstack([entry,actions[start:end,side*8:side*8+8]])
 z=resample(seq,K);z[:,:3]-=entry[:3];return z

def fit_model(X,Y,D,alpha,controller):
 X=np.asarray(X,float);Y=np.asarray(Y,float);D=np.asarray(D,float)
 mean=X.mean(0);scale=np.maximum(X.std(0),.015);Z=(X-mean)/scale
 out={'mean':mean,'scale':scale,'X':Z,'Y':Y,'D':D,'alpha':np.array(alpha),'controller':np.array(controller)}
 A=np.c_[np.ones(len(X)),Z];reg=np.eye(A.shape[1])*alpha;reg[0,0]=1e-9
 out['coef']=np.linalg.solve(A.T@A+reg,A.T@Y.reshape(len(X),-1));out['dcoef']=np.linalg.solve(A.T@A+reg,A.T@D)
 out['condition']=np.array(np.linalg.cond(A.T@A+reg))
 if controller=='armridge':
  for side in (0,1):
   ix=X[:,0]==2*side-1;aa=A[ix];out['coef'+str(side)]=np.linalg.solve(aa.T@aa+reg,aa.T@Y[ix].reshape(sum(ix),-1));out['dcoef'+str(side)]=np.linalg.solve(aa.T@aa+reg,aa.T@D[ix])
 return out

def predict_model(model,x,entry,stage,side):
 z=(np.asarray(x)-model['mean'])/model['scale'];dist=np.mean((model['X']-z)**2,axis=1);idx=np.argsort(dist)
 # Arm roles are distinct demonstrated modes. Retrieval never crosses arms.
 eligible=np.flatnonzero(np.sign(model['X'][:,0]*model['scale'][0]+model['mean'][0])==2*side-1)
 if len(eligible):idx=eligible[np.argsort(dist[eligible])]
 name=str(model['controller']);
 if name in ('ridge','armridge','endpoint1','endpoint3'):
  a=np.r_[1.,z];suffix=str(side) if name=='armridge' else '';y=(a@model['coef'+suffix]).reshape(K,8);duration=float(a@model['dcoef'+suffix])
  if name.startswith('endpoint'):
   ii=idx[:(1 if name=='endpoint1' else 3)];ww=1./np.maximum(dist[ii],.05);ww/=ww.sum();template=np.einsum('i,ijk->jk',ww,model['Y'][ii]);ee=template[-1,:2];progress=np.clip(template[:,:2]@ee/max(ee@ee,1e-6),0,1);template[:,:3]+=progress[:,None]*(y[-1,:3]-template[-1,:3]);y[:,:3]=template[:,:3];duration=float(ww@model['D'][ii])
 elif name=='mean':
  y=model['Y'][idx].mean(0);duration=float(np.median(model['D'][idx]))
 else:
  ids=idx[:min(3,len(idx))];weights=1./np.maximum(dist[ids],.05);weights/=weights.sum();y=np.einsum('i,ijk->jk',weights,model['Y'][ids]);duration=float(weights@model['D'][ids])
 # Duration support is empirical; cadence-rounded stages 0--2, complete suffix for stage3.
 dmin,dmax=float(model['D'][idx].min()),float(model['D'][idx].max());duration=float(np.clip(duration,dmin,dmax))
 n=max(16,int(round(duration/16))*16) if stage<3 else max(16,int(round(duration)))
 p=resample(y,n+1);p[:,:3]+=entry[:3]
 # A short entry correction ensures a continuous invocation from measured pose.
 corr=np.linspace(1.,0.,min(6,n+1));p[:len(corr),:3]+=(entry[:3]-p[0,:3])[None,:]*corr[:,None]
 q0=canonical(entry[3:7]);previous=q0
 for i in range(len(p)):
  if np.dot(previous,p[i,3:7])<0:p[i,3:7]*=-1
  previous=p[i,3:7]
 q=p[0,3:7];dq=q0-q
 p[:len(corr),3:7]+=corr[:,None]*dq[None,:];p=pose(p)
 if stage<=1:p[:,7]=np.minimum.accumulate(np.minimum(p[:,7],entry[7]))
 return p[1:],{'nearest_distance':float(dist[idx[0]]),'support_max':float(np.quantile(np.mean((model['X'][:,None]-model['X'][None])**2,axis=2),.95)),'duration':n,'neighbor_indices':idx[:3].tolist()}

def errors(pred,true):
 n=len(true);p=resample(np.vstack([pred[0],pred]),n+1)[1:];t=pose(true)
 pos=np.linalg.norm(p[:,:3]-t[:,:3],axis=1);ang=2*np.arccos(np.clip(np.abs(np.sum(unit(p[:,3:7])*unit(t[:,3:7]),axis=1)),0,1))
 return {'position_rmse_m':float(np.sqrt(np.mean(pos**2))),'position_p95_m':float(np.quantile(pos,.95)),'orientation_mean_deg':float(np.rad2deg(ang.mean())),'orientation_p95_deg':float(np.rad2deg(np.quantile(ang,.95))),'gripper_mae':float(np.mean(abs(p[:,7]-t[:,7]))),'duration_error':len(pred)-n}
