"""Classical object moments with calibrated identity and causal feature memory."""
import cv2
import numpy as np

FEATURE_NAMES = ['u','v','axis_x','axis_y','major','minor','red','green','blue']

def extract(rgb, method='chroma', background=None):
    if rgb is None:
        return None
    rgb=np.asarray(rgb,dtype=np.uint8); h,w=rgb.shape[:2]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    roi=np.zeros((h,w),np.uint8);roi[int(.12*h):int(.97*h),int(.055*w):int(.945*w)]=1
    if method.startswith('background'):
        if background is None:raise ValueError('Fitted background required')
        if tuple(background.shape)!=tuple(rgb.shape):raise ValueError('Image resolution differs from demonstrated camera')
        roi[:]=0;roi[int(.125*h):int(.771*h),int(.0625*w):int(.9375*w)]=1
        mask=((np.abs(rgb.astype(float)-background).max(2)>int(method[10:]))&(roi>0)).astype(np.uint8)
    elif method=='chroma':
        mask=((hsv[:,:,1]>45)&(hsv[:,:,2]>35)&(hsv[:,:,2]<253)&(roi>0)).astype(np.uint8)
    elif method=='dark':
        mask=((rgb.mean(2)<180)&(roi>0)).astype(np.uint8)
    else:
        mask=(((hsv[:,:,1]>32)&(hsv[:,:,2]>32)&(hsv[:,:,2]<253))&(roi>0)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,labels,stats,cents=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for k in range(1,n):
        x,y,bw,bh,area=stats[k]
        if area<70 or area>.12*h*w or min(bw,bh)<5:continue
        region=(labels==k).astype(np.uint8)
        if method.startswith('background'):
            ct,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if ct:cv2.drawContours(region,[cv2.convexHull(max(ct,key=cv2.contourArea))],-1,1,-1)
        ys,xs=np.where(region);xy=np.stack([xs,ys],1).astype(float)
        cov=np.cov(xy.T);vals,vecs=np.linalg.eigh(cov);axis=vecs[:,1]
        if axis[1]<0:axis=-axis
        major,minor=np.sqrt(np.maximum(vals[::-1],1))*4
        colors=rgb[ys,xs].mean(0)/255
        f=np.r_[xy.mean(0)/[w,h],axis,major/h,minor/w,colors]
        candidates.append({'feature':f,'area':float(area),'aspect':float(major/minor),'center':xy.mean(0), 'bbox':[int(x),int(y),int(bw),int(bh)],'image_size':[w,h],'mask':region.astype(bool)})
    if not candidates:return None
    candidates.sort(key=lambda x:x['area'],reverse=True)
    z=candidates[0];z['ambiguity']=float(candidates[1]['area']/z['area']) if len(candidates)>1 else 0.
    z['candidate_count']=len(candidates)
    return z

class FeatureMemory:
    def __init__(self, calibration, background=None):
        self.background=background;self.anchor_age=0;self.stage=0;self.c=calibration;self.anchor=None;self.latest=None;self.age=0;self.source='none';self.confidence=0.;self.valid=False;self.fresh=False;self.initial=None;self.conflicts=0;self.pending=None;self.pending_age=0
    def update(self,rgb,stage):
        return self.update_detection(extract(rgb,self.c['method'],self.background),stage)
    def update_detection(self,z,stage):
        self.age+=1;self.anchor_age+=1;self.pending_age+=1;self.stage=stage;self.fresh=False
        if z is None:
            self.source='preserved_missing' if self.anchor is not None else 'missing';self.pending=None;self.conflicts=0;return None
        f=z['feature']; lo=np.asarray(self.c['feature_min']);hi=np.asarray(self.c['feature_max']);
        reliable=(self.c['area_min']<=z['area']<=self.c['area_max'] and z['ambiguity']<=self.c['ambiguity_max'])
        if self.initial is None:
            reliable = reliable and np.all(f[:6]>=lo[:6]) and np.all(f[:6]<=hi[:6])
        else:
            reliable=reliable and np.linalg.norm(f[6:]-self.initial['feature'][6:])<=self.c['color_distance_max']
            if stage<=1:
                ratio=z['area']/self.initial['area'];shape=np.max(abs(f[4:6]/self.initial['feature'][4:6]-1))
                reliable=reliable and self.c['initial_area_ratio_min']<=ratio<=self.c['initial_area_ratio_max'] and shape<=self.c['initial_shape_relative_max']
        if not reliable:
            self.source='preserved_ambiguous' if self.anchor is not None else 'ambiguous';self.confidence=0.;self.pending=None;self.conflicts=0;return z
        self.latest=z;self.age=0;self.fresh=True;self.confidence=1.;self.source='current';self.valid=True
        if self.initial is None:self.initial={**z,'feature':f.copy()}
        # The grasp reference may update only while the object is still on the table.
        # Current tracking remains live throughout held-object motion.
        if stage<=1:
            if self.anchor is None:
                self.anchor=f.copy();self.anchor_age=0;self.pending=None;self.conflicts=0
            elif np.linalg.norm(f[:2]-self.anchor[:2])<=self.c['table_update_radius']:
                self.anchor=f.copy();self.anchor_age=0;self.pending=None;self.conflicts=0
            else:
                consistent=(self.pending is not None and np.linalg.norm(f[:2]-self.pending[:2])<=self.c['table_update_radius'] and np.dot(f[2:4],self.pending[2:4])>=self.c['persistent_axis_min'] and np.linalg.norm(f[6:]-self.pending[6:])<=self.c['color_distance_max'])
                self.conflicts=self.conflicts+1 if consistent else 1;self.pending=f.copy();self.pending_age=0;self.source='pending_contradictory_table_geometry';self.valid=False;self.confidence=0.
                if self.conflicts>=2:
                    self.anchor=f.copy();self.anchor_age=0;self.valid=True;self.confidence=1.;self.source='confirmed_table_geometry_correction';self.conflicts=0;self.pending=None
        return z
    def vector(self,fallback):
        return np.asarray(self.anchor if self.anchor is not None else fallback,float)
    def debug(self):
        return {'source':self.source,'pending_confirmation_count':self.conflicts,'pending_age_decisions':self.pending_age if self.pending is not None else None,'age_decisions':self.age,'confidence':self.confidence,'confidence_interpretation':'empirical_support_indicator_not_probability','identity_evidence':'initial_geometry_supported' if self.stage<=1 else 'appearance_candidate_only','valid':self.valid,'fresh':self.fresh,'anchor_age_decisions':self.anchor_age,'anchor_role':'historical_table_reference','anchor_valid_for_new_grasp':bool(self.valid and self.stage<=1),'center':None if self.latest is None else self.latest['feature'][:2].tolist()}
