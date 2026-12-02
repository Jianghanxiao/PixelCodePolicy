"""Classical head-RGB object geometry. No task-state or privileged inputs."""
from __future__ import annotations
import cv2
import numpy as np


def components(mask):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    return [(lab==i,stats[i],cent[i]) for i in range(1,n)]


def detect(rgb):
    """Return separate candidates and explicit geometric confidence evidence."""
    im=np.asarray(rgb,dtype=np.uint8); h,w=im.shape[:2]
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV); H,S,V=cv2.split(hsv)
    yy,xx=np.mgrid[:h,:w]
    warm=(H<42)&(S>65)&(V>85)&(yy>h*.10)&(yy<h*.93)
    warm=cv2.morphologyEx(warm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    bread=[]
    for m,st,c in components(warm):
        area=float(st[4]); bw,bh=st[2:4]
        if area<120 or area>10000 or min(bw,bh)<8:continue
        ys,xs=np.nonzero(m); dx=xs-c[0];dy=ys-c[1]
        cov=np.array([[np.mean(dx*dx),np.mean(dx*dy)],[np.mean(dx*dy),np.mean(dy*dy)]])+np.eye(2)*1e-5
        ev,vec=np.linalg.eigh(cov); d=vec[:,1]; an=2*np.arctan2(d[1],d[0]);ratio=np.sqrt(ev[1]/ev[0])
        vals=hsv[m]; crop=im[st[1]:st[1]+bh,st[0]:st[0]+bw]
        desc=cv2.resize(crop,(6,6),interpolation=cv2.INTER_AREA).astype(float).ravel()/255
        v=np.array([c[0]/w,c[1]/h,np.log(area)/10,np.cos(an),np.sin(an),np.log(ratio),area/(bw*bh),np.mean(vals[:,0])/180,np.mean(vals[:,1])/255,np.mean(vals[:,2])/255])
        bread.append({'feature':v,'descriptor':desc,'center':np.array(c)/[w,h], 'area':area,'shape_ratio':ratio,'bbox':st[:4].tolist(),'raw_quality':float(min(1,area/300))})
    # The light/dark vessel interior is low-saturation. Opening removes its thin handle.
    gray=(S<75)&(V<220)&(V>25)&(yy>h*.10)&(yy<h*.94)
    gray=cv2.morphologyEx(gray.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    body=cv2.morphologyEx(gray,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)))
    pans=[]
    for m,st,c in components(body):
        area=float(st[4]);bw,bh=st[2:4]
        if area<2000 or area>25000 or bw/bh<.55 or bw/bh>1.75:continue
        ys,xs=np.nonzero(m); radius=np.sqrt(area/np.pi)
        # Follow the thin lower handle, excluding short upper lugs and distant robot pixels.
        dist=np.hypot(xx-c[0],yy-c[1]); near=(gray>0)&(dist>radius*.90)&(dist<radius*2.8)&(yy>c[1]+radius*.35)
        labels=components(near)
        handle=None
        if labels:
            viable=[]
            for hm,hs,hc in labels:
                if hs[4]<20:continue
                hy,hx=np.nonzero(hm);dr=np.hypot(hx-c[0],hy-c[1]);
                if dr.min()<radius*1.4:viable.append((float(np.max(dr)),hm,hc))
            if viable:
                _,hm,hc=max(viable,key=lambda q:q[0]);hy,hx=np.nonzero(hm);dr=np.hypot(hx-c[0],hy-c[1]);idx=dr>=np.quantile(dr,.65);handle=np.array([hx[idx].mean(),hy[idx].mean()])
        if handle is None:handle=np.array([c[0],c[1]+radius*1.5]);hq=0.
        else:hq=1.
        delta=(handle-np.array(c))/[w,h]
        v=np.array([c[0]/w,c[1]/h,np.log(area)/10,delta[0],delta[1],bw/w,bh/h,float(np.mean(V[m]))/255])
        pans.append({'feature':v,'center':np.array(c)/[w,h],'area':area,'handle':handle/[w,h],'handle_quality':hq,'raw_quality':float(min(1,area/3500)),'bbox':st[:4].tolist()})
    return {'bread':bread,'pan':pans}


def select(candidates, previous=None, initial=False):
    result={}
    for name in ('bread','pan'):
        rows=candidates[name]
        if not rows:result[name]=None;continue
        if previous is not None and previous.get(name) is not None:
            old=previous[name]
            def score(r):
                d=np.linalg.norm(r['center']-old['center']);a=abs(np.log(r['area']/old['area']))
                return d*4+a*.15-r['raw_quality']*.05
            best=min(rows,key=score)
        else:
            # Initial objects inhabit opposite sides in supplied evidence; candidates still expose ambiguity.
            best=max(rows,key=lambda r:r['area'])
        result[name]=best
    return result


class FeatureMemory:
    """Causal updates with learned gates and explicit stale/unknown status."""
    def __init__(self,limits):self.limits=limits;self.reset()
    def reset(self):self.objects={};self.initial={};self.fragments={};self.tick=0;self.events=[]
    def update(self,rgb,stage):
        self.tick+=1;self.events=[]
        for fragment in self.fragments.values():fragment['age']+=1
        if rgb is None:
            for old in self.objects.values():old.update(age=old['age']+1,fresh=False)
            return
        det=select(detect(rgb),self.objects,initial=not self.objects)
        for name,new in det.items():
            old=self.objects.get(name)
            if new is None:
                if old is not None:old['age']+=1;old['fresh']=False
                self.events.append(name+':missing');continue
            lim=self.limits[name]
            valid=(lim['area_min']<=new['area']<=lim['area_max'])
            if name in self.initial:
                ratio=new['area']/self.initial[name]['area']
                valid=valid and lim.get('relative_area_min',.75)<=ratio<=lim.get('relative_area_max',1.3)
                if name=='bread' and stage>=2:
                    color=np.abs(new['feature'][7:10]-self.initial[name]['feature'][7:10])
                    if lim.get('fragment_ratio_min',.3)<=ratio<=lim.get('fragment_ratio_max',1.5) and np.all(color<=np.asarray(lim.get('fragment_color_tolerance',[.02,.2,.2]))):
                        self.fragments[name]={'center':new['center'].copy(),'age':0,'source':'warm_color_fragment','geometry_valid':False}
            if old is not None:
                jump=float(np.linalg.norm(new['center']-old['center']))
                # Interaction can cause real movement; require sequential confirmation for large jumps.
                if jump>lim['jump_max']:
                    pending=old.get('pending')
                    if pending is None or np.linalg.norm(new['center']-pending)>lim['jump_max']*.5:
                        old.update(pending=new['center'],age=old['age']+1,fresh=False)
                        self.events.append(name+':contradiction_pending');continue
                    self.events.append(name+':confirmed_relocation')
            if valid:
                self.objects[name]={**new,'age':0,'fresh':True,'valid':True,'source':'head_rgb','pending':None}
                if name not in self.initial:self.initial[name]=dict(self.objects[name])
            elif old is not None:old.update(age=old['age']+1,fresh=False);self.events.append(name+':area_rejected')
    def vector(self,mode='geometry'):
        v=[]
        for name,n in [('bread',10),('pan',8)]:
            ob=self.initial.get(name)
            if ob is None:v.extend([0.]*n)
            else:v.extend(ob['feature'])
        if mode=='centers':return np.asarray(v)[[0,1,10,11,13,14]]
        if mode=='appearance':
            ob=self.initial.get('bread');v.extend(ob['descriptor'] if ob is not None else np.zeros(108))
        return np.asarray(v,float)
    def summary(self):
        return {name:{'center':r['center'].tolist(),'age':r['age'],'fresh':r['fresh'],'valid':r['valid'],'source':r['source']} for name,r in self.objects.items()}
