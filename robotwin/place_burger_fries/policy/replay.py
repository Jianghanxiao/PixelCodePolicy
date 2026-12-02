"""Shared causal retiming for source fitting and executable diagnostic replay."""
import numpy as np

def observation_index(bounds,skill,cursor,planned_length,frame_count):
    raw=int(bounds[skill]+min(cursor/max(planned_length,1),1)*(bounds[skill+1]-bounds[skill]))
    return raw,min(raw,frame_count-1)

def decision_cursors(length,pattern=(16,)):
    cursor=0;i=0;yield cursor
    while cursor<length:
        accepted=int(pattern[i%len(pattern)])
        if accepted<1 or accepted>16:raise ValueError('Accepted partial chunks must contain1–16 commands')
        cursor=min(cursor+accepted,length);i+=1;yield cursor

def feature_vector(fs,state,model,mode=None):
    x=np.r_[fs.initial,fs.tray,model.state_features(state)]
    return x if mode is None else np.r_[x,np.eye(2)[int(mode)]]

def collect_entries(rgb,actions,initial,bounds,lengths,vision,model,config,pattern=(16,)):
    fs=vision.FeatureState(config,config['method']);fs.update(rgb[0]);observed=[0];vectors=[];records=[]
    for j,length in enumerate(lengths):
        state=initial if bounds[j]==0 else actions[bounds[j]-1]
        vectors.append(feature_vector(fs,state,model));records.append({'skill':j,'latest_rgb_index':observed[-1],'observation_indices':observed.copy(),'feature_state':fs.debug(),'entry_state':state.tolist(),'planned_length':int(length)})
        for cursor in list(decision_cursors(int(length),pattern))[1:]:
            _,image_index=observation_index(bounds,j,cursor,int(length),len(rgb));fs.update(rgb[image_index]);observed.append(image_index)
    return np.stack(vectors),records

def duration_steps(parameters,phase,j,x,mode):
    d=phase['duration'];kind=d['kind']
    if kind=='constant':value=d['value']
    elif kind=='ridge':
        design=np.r_[1.,(x-parameters[f'd{j}_mean'])/parameters[f'd{j}_scale']];value=float((design@parameters[f'd{j}_coef']).ravel()[0])
    else:
        candidates=np.flatnonzero(parameters[f'd{j}_bank_mode']==mode);distance=np.mean(((parameters[f'd{j}_bank_x'][candidates]-x)/parameters[f'd{j}_scale'])**2,axis=1);value=float(parameters[f'd{j}_bank_y'][candidates[np.argmin(distance)]])
    return int(np.rint(np.clip(value,d['minimum'],d['maximum'])))
