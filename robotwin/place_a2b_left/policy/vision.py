"""Classical foreground geometry and appearance; no task labels or learned network."""
import cv2
import numpy as np

def _region(mask, rgb):
    yy,xx=np.where(mask)
    if len(xx)<25:return None
    x0,x1,y0,y1=xx.min(),xx.max()+1,yy.min(),yy.max()+1
    xy=np.c_[xx,yy].astype(float); cov=np.cov(xy.T); val,vec=np.linalg.eigh(cov)
    angle=np.arctan2(vec[1,-1],vec[0,-1]); center=xy.mean(0)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); pixels=hsv[mask]
    hist=np.histogram(pixels[:,0],bins=12,range=(0,180),weights=pixels[:,1]/255.)[0]
    hist=hist/(hist.sum()+1e-6)
    quant=np.quantile(pixels[:,1:]/255.,[.1,.5,.9],axis=0).reshape(-1)
    # The gray patch is a normalized local descriptor, not a neural embedding.
    crop=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY)
    patch=cv2.resize(crop,(12,12),interpolation=cv2.INTER_AREA).astype(float)/255.
    descriptor=np.r_[hist,quant,np.log(max(len(xx),1))/8.,np.log(max(val[-1]/max(val[0],1),1))/3.,np.cos(2*angle),np.sin(2*angle),patch.reshape(-1)]
    return dict(center=center, angle=float(angle), area=int(len(xx)), rect=np.array([x0,y0,x1-x0,y1-y0]), descriptor=descriptor, mask=mask)

def detect(rgb, background):
    """Return foreground components; split touching objects by vertical density."""
    rgb=np.asarray(rgb,np.uint8); diff=np.max(np.abs(rgb.astype(float)-background.astype(float)),axis=2)
    mask=(diff>22).astype(np.uint8);mask[:65]=0;mask[:,:20]=0;mask[:,310:]=0;mask[239:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask)
    masks=[lab==i for i in range(1,n) if stats[i,4]>=35]
    # Merge small fragments belonging to one pale or reflective object.
    changed=True
    while changed:
        changed=False
        for i in range(len(masks)):
            yi,xi=np.where(masks[i]);ci=np.array([xi.mean(),yi.mean()])
            for j in range(i+1,len(masks)):
                yj,xj=np.where(masks[j]);cj=np.array([xj.mean(),yj.mean()])
                if np.linalg.norm(ci-cj)<37 and min(len(xi),len(xj))<800:
                    masks[i]|=masks[j];masks.pop(j);changed=True;break
            if changed:break
    if len(masks)==1:
        yy,xx=np.where(masks[0]);
        if np.ptp(yy)>80:
            # Two table objects may touch. Split on the low-density row between modes.
            counts=np.bincount(yy,minlength=rgb.shape[0]).astype(float)
            sm=cv2.GaussianBlur(counts[:,None],(1,9),2).ravel()
            lo,hi=int(yy.min()),int(yy.max()); candidates=range(lo+24,hi-24)
            if candidates:
                cut=min(candidates,key=lambda v:sm[v])
                a=masks[0].copy();b=a.copy();a[cut:]=False;b[:cut]=False
                if min(a.sum(),b.sum())>=180:masks=[a,b]
    # A transparent object may have only weak edge contrast; recover a separated region.
    if len(masks)<2:
        low=(diff>7).astype(np.uint8);low[:65]=0;low[:,:20]=0;low[:,310:]=0;low[239:]=0
        low=cv2.morphologyEx(low,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));n,ll,ss,_=cv2.connectedComponentsWithStats(low)
        old=[np.array([np.where(m)[1].mean(),np.where(m)[0].mean()]) for m in masks]
        for i in sorted(range(1,n),key=lambda i:-ss[i,4]):
            if ss[i,4]<150 or ss[i,2]>100 or ss[i,3]>85:continue
            yy,xx=np.where(ll==i);c=np.array([xx.mean(),yy.mean()])
            if all(np.linalg.norm(c-v)>40 for v in old):masks.append(ll==i);break
    objs=[_region(m,rgb) for m in masks];objs=[o for o in objs if o is not None]
    return sorted(objs,key=lambda o:-o['area'])[:2]

class FeatureMemory:
    """Current observation at native decisions, preserving identities through occlusion."""
    def __init__(self, background, geometry_threshold=14.):
        self.background=background;self.threshold=float(geometry_threshold);self.reset()
    def reset(self):
        self.items=[];self.tick=0;self.events=[]
    def initialize(self, rgb, role):
        objs=detect(rgb,self.background)
        if len(objs)!=2:return False
        source=role(objs)
        self.items=[]
        for i in [source,1-source]:
            o=objs[i].copy();o.update(age=0,valid=True,confidence=1.,source='current_rgb')
            self.items.append(o)
        return True
    def update(self, rgb, holding=False):
        self.tick+=1;self.events=[]
        if not self.items:return
        for o in self.items:
            o['age']+=1;o['source']='historical';o['confidence']=max(.1,o['confidence']*.98)
        if rgb is None:
            for o in self.items:o.pop('pending',None)
            return
        objects=detect(rgb,self.background);used=set()
        # Resolve ordinary assignments first. A detection has one owner across
        # normal and contradictory matches, including held-source reservations.
        for identity,o in enumerate(self.items):
            if identity==0 and holding:
                o['source']='historical_grasp_geometry';o['valid']=False;o.pop('pending',None);continue
            choices=[]
            for j,new in enumerate(objects):
                if j in used:continue
                distance=np.linalg.norm(new['center']-o['center'])
                appearance=np.linalg.norm(new['descriptor'][:18]-o['descriptor'][:18])
                ratio=max(new['area'],o['area'])/max(min(new['area'],o['area']),1)
                if distance<self.threshold and appearance<.65 and ratio<2:
                    choices.append((distance+15*appearance,j,new))
            if choices:
                _,j,new=min(choices,key=lambda x:x[0]);used.add(j)
                o['center']=.6*new['center']+.4*o['center'];o.update(age=0,source='current_rgb',confidence=.95,valid=True);o.pop('pending',None)
                self.events.append('updated_'+str(identity))
        for identity,o in enumerate(self.items):
            if o['age']==0 or (identity==0 and holding):continue
            strong=[]
            for j,new in enumerate(objects):
                if j in used:continue
                if np.linalg.norm(new['descriptor'][:18]-o['descriptor'][:18])<.12 and .7<new['area']/o['area']<1.4 and self.threshold<np.linalg.norm(new['center']-o['center'])<80:
                    # A component plausibly belonging to the other old identity is
                    # ambiguous, rather than evidence that both identities moved.
                    others=[v for k,v in enumerate(self.items) if k!=identity]
                    if any(np.linalg.norm(new['center']-v['center'])<self.threshold for v in others):continue
                    strong.append((j,new))
            if len(strong)==1:
                j,new=strong[0];pending=o.get('pending')
                if pending is not None and pending['tick']==self.tick-1 and np.linalg.norm(pending['center']-new['center'])<4:
                    used.add(j);o['center']=new['center'].copy();o.update(age=0,source='contradiction_corrected',valid=True,confidence=.85);o.pop('pending',None);self.events.append('corrected_'+str(identity))
                else:
                    o['pending']={'center':new['center'].copy(),'tick':self.tick};o['valid']=False;self.events.append('contradictory_'+str(identity))
            else:
                o.pop('pending',None);self.events.append('occluded_or_ambiguous_'+str(identity))
    def vector(self):
        return np.concatenate([np.r_[o['center']/np.array([320.,240.]),o['descriptor'][:22]] for o in self.items])

def object_patch(rgb, obj, size=40):
    x,y,w,h=obj['rect']; side=max(w,h)+8
    cx,cy=obj['center']; x0=int(round(cx-side/2));y0=int(round(cy-side/2))
    tile=np.full((side,side,3),255,dtype=np.uint8);mask=np.zeros((side,side),np.uint8)
    xa,ya=max(0,x0),max(0,y0);xb,yb=min(rgb.shape[1],x0+side),min(rgb.shape[0],y0+side)
    tile[ya-y0:yb-y0,xa-x0:xb-x0]=rgb[ya:yb,xa:xb]
    mask[ya-y0:yb-y0,xa-x0:xb-x0]=obj['mask'][ya:yb,xa:xb]
    tile[mask==0]=255
    return cv2.resize(tile,(size,size),interpolation=cv2.INTER_AREA),cv2.resize(mask,(size,size),interpolation=cv2.INTER_NEAREST)

def match_patch(patch, mask, bank, bank_masks):
    """Silhouette plus colored texture matching over explicit in-plane rotations."""
    best=[];size=patch.shape[0]
    for angle in range(-180,180,10):
        matrix=cv2.getRotationMatrix2D(((size-1)/2,(size-1)/2),angle,1.)
        p=cv2.warpAffine(patch,matrix,(size,size),borderValue=(255,255,255)).astype(float)/255.
        m=cv2.warpAffine(mask,matrix,(size,size),flags=cv2.INTER_NEAREST)>0
        diff=np.mean((bank.astype(float)/255.-p[None])**2,axis=(1,2,3))
        union=np.logical_or(bank_masks,m[None]).sum(axis=(1,2));inter=np.logical_and(bank_masks,m[None]).sum(axis=(1,2))
        score=diff+.12*(1-inter/np.maximum(union,1))
        i=int(np.argmin(score));best.append((float(score[i]),i,float(angle)))
    return min(best)
