"""Local-image contact emissions and temporal motion reconstruction helpers."""
import numpy as np
from scipy.ndimage import binary_closing

def temporal_features(base,events):
 coords=np.array([e['head']['xy'] for e in events],float);vel=np.gradient(coords,axis=0);acc=np.gradient(vel,axis=0)
 extra=[]
 for t,e in enumerate(events):extra.append([e['head']['score'],e['head']['distance'],e['wrist_ink_distance'] if e['wrist_ink_distance'] is not None else 20,*vel[t],*acc[t],np.linalg.norm(vel[t]),np.linalg.norm(acc[t])])
 v=np.c_[base,np.array(extra)/10.];pad=np.pad(v,((4,4),(0,0)),mode='edge');smooth=sum(pad[4+k:4+k+len(v)] for k in [-4,-3,-2,-1,1,2,3,4])/8.
 return np.c_[v,smooth,pad[8:]-pad[:-8]]

def contact_emissions(model,base,events):
 x=temporal_features(base,events) if 'temporal_radius' in model else base
 z=(x-model['mean'])/model['scale'];support=model['support'];dist=np.maximum(np.sum(z*z,axis=1)[:,None]+np.sum(support*support,axis=1)[None]-2*z@support.T,0)
 return np.exp(-float(model['gamma'])*dist)@model['coef']+float(model['intercept'])

def decode_flags(model,margin,mode='close'):
 if mode=='raw':return margin>0
 if mode=='close':return binary_closing(margin>0,structure=np.ones(3))
 # Generic two-state decoder. Its switching probabilities are fitted from
 # source contact boundaries with the same whole-episode exclusions as SVM.
 a=float(model['prob_a']);b=float(model['prob_b']);p=1/(1+np.exp(np.clip(a*margin+b,-40,40)));p=np.clip(p,1e-6,1-1e-6);em=np.c_[np.log(1-p),np.log(p)];trans=np.log(model['transitions']);score=np.array([0.,-10.]);prev=[]
 for e in em:
  v=score[:,None]+trans;who=np.argmax(v,axis=0);score=v[who,np.arange(2)]+e;prev.append(who)
 flag=int(np.argmax(score));out=[]
 for who in prev[::-1]:out.append(flag);flag=int(who[flag])
 return np.asarray(out[::-1],bool)
