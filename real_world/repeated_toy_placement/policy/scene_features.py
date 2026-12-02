"""Classical current-scene descriptors for support evidence, not scene truth labels."""
import cv2
import numpy as np

CAMERAS=('head','wrist_1','wrist_2')


def red_mask(image):
    rgb=np.asarray(image,np.uint8);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    mask=(((hsv[:,:,0]<10)|(hsv[:,:,0]>169))&(hsv[:,:,1]>100)&(r>1.6*g)&(r>1.45*b)).astype(np.uint8)
    mask[:int(.25*len(mask))]=0
    return cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))


def scene_vector(views,initial_head,state):
    """Continuous, interpretable image evidence; all reference pixels are causal."""
    parts=[]
    for name in CAMERAS:
        im=np.asarray(views[name],np.uint8);mask=red_mask(im)
        n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
        feature=np.zeros(10,float)
        if n>1:
            k=1+np.argmax(stats[1:,4]);x,y,w,h,area=stats[k];cx,cy=centers[k]
            feature=np.array([cx/320,cy/240,w/320,h/240,area/(320*240),
                              (y+h)/240,x/320,(x+w)/320,y/240,1.])
            component=(labels==k).astype(np.float32)
        else:component=np.zeros(mask.shape,np.float32)
        parts.extend(feature.tolist())
        # A small occupancy grid preserves silhouette/location without a pretrained model.
        parts.extend((cv2.resize(component[60:],(8,6),interpolation=cv2.INTER_AREA).ravel()/np.sqrt(48)).tolist())
    current=np.asarray(views['head'],np.float32)/255
    initial=np.asarray(initial_head,np.float32)/255
    difference=np.mean(np.abs(current-initial),axis=2)
    red=red_mask(views['head'])
    # Dilating excludes the red object and its immediate antialiased edge from the
    # separate intervention/occlusion evidence. No human identity is inferred here.
    dilated=cv2.dilate(red,np.ones((7,7),np.uint8)).astype(bool)
    nonred=difference.copy();nonred[dilated]=0
    parts.extend((cv2.resize(nonred[60:],(8,6),interpolation=cv2.INTER_AREA).ravel()/np.sqrt(48)).tolist())
    parts.extend((cv2.resize(difference[60:],(8,6),interpolation=cv2.INTER_AREA).ravel()/np.sqrt(48)).tolist())
    parts.extend(np.asarray(state,float).tolist())
    return np.asarray(parts,np.float64)


def support_score(model,vector):
    """Positive/negative nearest-support ratio with training-only normalization."""
    selected=np.asarray(vector)[model['effect_columns']]
    z=(selected-model['effect_mean'])/model['effect_scale']
    d=np.mean((model['effect_bank']-z)**2,axis=1)
    positive=float(np.min(d[model['effect_labels']==1]))
    negative=float(np.min(d[model['effect_labels']==0]))
    score=negative/(positive+negative+1e-12)
    return score,positive,negative


def effect_decision(model,vector):
    score,positive,negative=support_score(model,vector)
    supported=bool(score>=model['effect_threshold'] and positive<=model['effect_positive_support_max'])
    return supported,{'support_score':score,'positive_distance':positive,'negative_distance':negative,
                     'threshold':float(model['effect_threshold']),'positive_support_max':float(model['effect_positive_support_max']),
                     'verdict':'supported_resting_appearance' if supported else 'unknown'}


def table_decision(model,vector):
    branches={};supported=[]
    for name in model['table_components']:
        prefix='table_'+name+'_'
        parameters={k[len(prefix):]:v for k,v in model.items() if k.startswith(prefix)}
        valid,evidence=effect_decision(parameters,vector);branches[name]=evidence
        if valid:supported.append(name)
    return bool(supported),{'verdict':'table_appearance_supported' if supported else 'unknown',
                            'supported_by':supported,'branches':branches}
