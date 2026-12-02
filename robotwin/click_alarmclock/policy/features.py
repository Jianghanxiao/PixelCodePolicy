"""Classical color/contour features; RGB is already decoded by the generic reader."""
import cv2
import numpy as np

def components(mask, minimum=20):
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    return [(labels==i,stats[i],centers[i]) for i in range(1,n) if stats[i,4]>=minimum]

def extract(rgb, previous=None):
    if rgb is None:return None
    rgb=np.asarray(rgb); h,w=rgb.shape[:2];gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mask=gray<130;mask[:45]=False;mask[:,:35]=False
    # Initial fixed robot portions lie at the outer image edges. Prefer an
    # object's previous neighborhood once a causal identity is established.
    cs=components(mask,650)
    choices=[]
    for m,st,c in cs:
        x,y,bw,bh,area=st
        if bw<20 or bh<25 or c[1]<80:continue
        score=float(area)
        if previous is not None:score/=1+np.sum((c-np.asarray(previous['center']))**2)/300
        choices.append((score,m,st,c))
    if not choices:return None
    _,body,st,c=max(choices,key=lambda z:z[0]);x,y,bw,bh,area=st
    yy,xx=np.where(body);pts=np.c_[xx,yy].astype(float);cov=np.cov(pts.T);ev,vec=np.linalg.eigh(cov);v=vec[:,1]
    if v[1]>0:v=-v
    long=np.sqrt(ev[1])*np.sqrt(12);short=np.sqrt(ev[0])*np.sqrt(12)
    green=(rgb[:,:,1].astype(float)-rgb[:,:,0]>9)&(rgb[:,:,1].astype(float)-rgb[:,:,2]>2)
    green[:45]=False;green[:,:35]=False
    ng=int(green.sum()); kind=int(ng>110)
    anchor=c.copy();quality=0.0;detail={}
    if kind:
        gy,gx=np.where(green);gp=np.c_[gx,gy].astype(float);gc=gp.mean(0);evg,vg=np.linalg.eigh(np.cov(gp.T));axis=vg[:,1]
        if axis[1]>0:axis=-axis
        axial=(gp-gc)@axis;across=(gp-gc)@np.array([-axis[1],axis[0]])
        lo,hi=np.quantile(axial,[.02,.98]);length=hi-lo
        # The small button broadens the colored strip. Locate its broad section
        # using 1-D width rather than using a potentially clipped body centroid.
        bins=np.linspace(lo,hi,25);width=[];mid=[]
        for a,b in zip(bins[:-1],bins[1:]):
            q=across[(axial>=a)&(axial<b)];width.append(float(np.ptp(q)) if len(q)>3 else 0);mid.append((a+b)/2)
        width=np.asarray(width);mid=np.asarray(mid)
        # Return geometry rich enough to compare geometric anchors during fit.
        bright=green&(rgb[:,:,1]>140)
        bp=components(bright,40)
        # The raised pad is separated from the stripe by dark seams. Its
        # bright interior is compared by connected area; this anchor was tested
        # but the selected controller uses calibrated color/body moments.
        if bp:
            dm,ds,bc=max(bp,key=lambda z:z[1][4])
            anchor=bc.copy()
        else:anchor=gc.copy()
        detail={'green_center':gc.tolist(),'green_axis':axis.tolist(),'green_length':float(length),'width':width.tolist(),'width_mid':mid.tolist()}
        quality=min(1,ng/500)
    else:
        dark=(gray<55)&body
        parts=components(dark,60);valid=[]
        for dm,ds,dc in parts:
            dx,dy,dw,dh,da=ds
            if da>area*.65:continue
            # The top surface is the upper of dark connected panels; the front
            # face lies below it under this fixed head camera.
            valid.append((dc[1],dm,ds,dc))
        if valid:
            _,dm,ds,anchor=min(valid,key=lambda z:z[0]);quality=min(1,float(ds[4])/400)
        else:quality=.1
    return {'kind':kind,'anchor':np.asarray(anchor).tolist(),'center':c.tolist(),'axis':v.tolist(),'long':float(long),'short':float(short),'area':int(area),'green_area':ng,'bbox':[int(x),int(y),int(bw),int(bh)],'quality':float(quality),'detail':detail}

def vector(f):
    a=np.asarray(f['anchor']);c=np.asarray(f['center']);v=np.asarray(f['axis']);d=f['detail'];g=np.asarray(d.get('green_center',c));gv=np.asarray(d.get('green_axis',v));gl=d.get('green_length',f['long'])
    return np.r_[a,c,v,f['long'],f['short'],g,gv,gl]

def numerical_features(rgb,f):
    """Interpretable first/second moments; exactly shared by fit and runtime."""
    im=np.asarray(rgb);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);x,y,w,h=f['bbox'];body=np.zeros(gray.shape,bool);body[y:y+h,x:x+w]=True
    R,G,B=np.moveaxis(im.astype(float),2,0);green=(G-R>9)&(G-B>2);green[:45]=False;green[:,:35]=False
    result=[]
    for mask in [body&(gray<130),green,green&(G>140),body&(gray<55),body&(gray<75),body&(gray<100)]:
        yy,xx=np.where(mask)
        if len(xx)<20:xx=np.full(20,f['center'][0]);yy=np.full(20,f['center'][1])
        u,v=xx.mean(),yy.mean();cov=np.cov(np.c_[xx,yy].T)
        result.extend([u,v,np.sqrt(cov[0,0]),np.sqrt(cov[1,1]),cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]+1),np.quantile(xx,.1)-u,np.quantile(xx,.9)-u,np.quantile(yy,.1)-v,np.quantile(yy,.9)-v])
    return np.asarray(result,dtype=float)

class FeatureMemory:
    def __init__(self,limits):self.limits=limits;self.reset()
    def reset(self):
        self.value=None;self.raw=None;self.age=0;self.updates=0;self.rejections=0;self.pending=None;self.contradiction=False;self.last_step=None;self.revision=0
    def update(self,rgb,step):
        if self.last_step==step:
            self.contradiction=False
            return self.value
        self.last_step=step
        raw=extract(rgb,self.value);self.raw=raw;self.contradiction=False
        if self.value is not None:self.age=step-self.value['observed_at']
        if raw is None:self.rejections+=1;return self.value
        raw['numeric']=numerical_features(rgb,raw).tolist();raw['observed_at']=int(step);raw['source']='current_head_rgb';raw['valid']=True;raw['revision']=self.revision
        if self.value is None:self.value=raw;self.age=0;self.updates+=1;return self.value
        old=self.value;ratio=raw['area']/old['area'];shape=raw['long']/max(raw['short'],1)
        supported=raw['kind']==old['kind'] and self.limits['area_ratio_min']<=ratio<=self.limits['area_ratio_max'] and self.limits['aspect_min']<=shape<=self.limits['aspect_max']
        delta=np.linalg.norm(np.asarray(raw['center'])-old['center'])
        if supported and delta<=self.limits['center_change_px']:
            self.value=raw;self.age=0;self.updates+=1;self.pending=None
        elif supported:
            # A second consistent, independently observed geometry can replace
            # historical geometry. It is marked contradictory to the old plan.
            if self.pending is not None and self.pending['observed_at']<step and np.linalg.norm(np.asarray(raw['center'])-self.pending['center'])<=self.limits['center_change_px']:
                self.revision+=1;raw['revision']=self.revision;self.value=raw;self.age=0;self.updates+=1;self.contradiction=True;self.pending=None
            else:self.pending=raw;self.rejections+=1
        else:self.rejections+=1
        return self.value
    def diagnostic(self):
        return {'source':None if self.value is None else self.value['source'],'age_native_commands':int(self.age),'valid':self.value is not None,'accepted_updates':self.updates,'rejected_updates':self.rejections,'contradiction':self.contradiction,'kind':None if self.value is None else self.value['kind']}
