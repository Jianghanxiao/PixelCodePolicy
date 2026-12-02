"""Classical object geometry, patch correspondence and causal feature memory."""
import cv2
import numpy as np
from geometry import state_vector


def candidates(rgb,method='contrast'):
    im=np.asarray(rgb,dtype=np.uint8)
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    if method=='adaptive':
        choices=[(hsv[:,:,2]<178,5,300),
                 ((hsv[:,:,0]>=8)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>25)&(hsv[:,:,2]>70),3,500),
                 (im.min(2)<242,13,500)]
        for raw,kh,minimum in choices:
            m=raw.astype(np.uint8);h,w=m.shape
            m[:23]=0;m[125:]=0;m[:,:24]=0
            m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((kh,1),np.uint8))
            m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            n,l,stats,centers=cv2.connectedComponentsWithStats(m)
            if any(stats[k,4]>=minimum and stats[k,3]>=25 and stats[k,1]<105 for k in range(1,n)):break
    elif method=='color':
        m=((hsv[:,:,1]>32)&(hsv[:,:,2]<246))|(hsv[:,:,2]<178)
    else:
        m=hsv[:,:,2]<242
    if method!='adaptive':
        m=m.astype(np.uint8);h,w=m.shape
        m[:int(h*.095)]=0;m[int(h*.565):]=0;m[:,:int(w*.075)]=0
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((7,3),np.uint8))
        n,l,stats,centers=cv2.connectedComponentsWithStats(m)
    result=[]
    for k in range(1,n):
        x,y,bw,bh,area=stats[k]
        if area<220 or area>8000 or bh<20 or bw<15 or bw>130 or bh>108 or centers[k,1]>h*.49:
            continue
        mask=l==k
        patch=im[y:y+bh,x:x+bw]
        shape=cv2.resize(mask[y:y+bh,x:x+bw].astype(np.float32),(8,8),interpolation=cv2.INTER_AREA)
        small=cv2.resize(patch,(8,8),interpolation=cv2.INTER_AREA).astype(float)/255
        gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
        edge=cv2.resize(cv2.Canny(gray,20,60).astype(float)/255,(8,8),interpolation=cv2.INTER_AREA)
        lines=cv2.HoughLinesP(cv2.Canny(gray,20,60),1,np.pi/180,threshold=12,
                              minLineLength=max(10,bw//4),maxLineGap=5)
        slopes=[]
        if lines is not None:
            for x1,y1,x2,y2 in lines[:,0]:
                dx=float(x2-x1);dy=float(y2-y1)
                if abs(dx)>bw*.25 and abs(dy/dx)<1.5:slopes.append(dy/dx)
        slope=float(np.median(slopes)) if slopes else 0.
        edge.reshape(-1)[-3:]=[slope,min(len(slopes),10)/10,float(bool(slopes))]
        ys,xs=np.where(mask);xy=np.stack([xs-xs.mean(),ys-ys.mean()])
        cov=xy@xy.T/max(1,len(xs));vals,vec=np.linalg.eigh(cov)
        v=vec[:,-1];orient=np.array([v[0]*v[0]-v[1]*v[1],2*v[0]*v[1]])
        geom=np.array([centers[k,0]/w,centers[k,1]/h,bw/w,bh/h,
                       area/(bw*bh),vals[0]/max(vals[1],1),*orient])
        result.append({'bbox':np.array([x,y,bw,bh],dtype=float),'area':area,
                       'geometry':geom,'patch':patch.copy(),
                       'vector':np.concatenate([geom,im[mask].mean(0)/255,small.reshape(-1),shape.reshape(-1),edge.reshape(-1)])})
    return sorted(result,key=lambda d:d['area'],reverse=True)


class FeatureState:
    def __init__(self,config):
        self.config=config;self.reset()

    def reset(self):
        self.vector=None;self.bbox=None;self.template=None;self.initial_patch=None
        self.age=0;self.confidence=0.;self.valid=False;self.source='missing'
        self.revisions=0;self.updates=0;self.issued=0;self.live=np.zeros(64)
        self.live_valid=False;self.match_score=0.;self.observation_count=0
        self.template_texture=0.;self.match_margin=0.;self.appearance_error=1.;self.identity_evidence=False

    def update(self,rgb,state,issued):
        self.observation_count+=1;self.issued=int(issued);self.age+=1
        self.live_valid=False
        self.identity_evidence=False
        rgb=np.asarray(rgb,dtype=np.uint8)
        if self.vector is None:
            detections=candidates(rgb,self.config['detector'])
            if detections:
                d=detections[0];self.vector=d['vector'].copy();self.bbox=d['bbox'].copy()
                self.template=d['patch'].copy();self.initial_patch=cv2.resize(self.template,(8,8)).mean(2)/255
                self.template_texture=float(self.template.astype(float).std(axis=(0,1)).mean())
                self.age=0;self.confidence=1.;self.valid=True;self.source='component'
                self.updates+=1
        else:
            # Global correspondence permits reliable contradiction revision; no permanent initial lock.
            x,y,bw,bh=self.bbox.astype(int);th,tw=self.template.shape[:2]
            search=rgb[23:136,24:,:]
            if search.shape[0]>=th and search.shape[1]>=tw:
                scores=cv2.matchTemplate(search,self.template,cv2.TM_CCOEFF_NORMED)
                _,best,_,loc=cv2.minMaxLoc(scores)
                self.match_score=float(best)
                nx,ny=loc[0]+24,loc[1]+23
                competing=scores.copy();radius=max(4,min(th,tw)//4)
                competing[max(0,loc[1]-radius):loc[1]+radius+1,max(0,loc[0]-radius):loc[0]+radius+1]=-1
                second=float(competing.max())
                self.match_margin=float(best-second)
                found=rgb[ny:ny+th,nx:nx+tw]
                self.appearance_error=float(np.sqrt(np.mean((found.astype(float)-self.template)**2))/255)
                distinctive=(self.template_texture>=self.config.get('template_texture_min',2.) and
                             self.match_margin>=self.config.get('template_margin_min',.02))
                self.identity_evidence=distinctive and self.appearance_error<.30 and best>=self.config.get('effect_visibility_threshold',.45)
                dx,dy=nx-x,ny-y
                accepted=np.isfinite(best) and distinctive and self.appearance_error<=self.config.get('template_error_max',.15) and best>=self.config.get('match_threshold',.84)
                if accepted:
                    # The template itself supplies identity; translated geometry replaces old estimates.
                    self.vector[0]+=dx/rgb.shape[1];self.vector[1]+=dy/rgb.shape[0]
                    self.bbox[:2]=[nx,ny]
                    self.age=0;self.confidence=float(best);self.valid=True;self.source='template'
                    self.updates+=1
                    if abs(dx)+abs(dy)>self.config.get('contradiction_pixels',3):self.revisions+=1
                else:
                    self.source='memory';self.confidence*=self.config.get('confidence_decay',.97)
                    self.valid=self.age<=self.config.get('max_memory_age',12)
                    # Appearance is sampled at the retained bbox, not an unrelated best-match location.
                    self.identity_evidence=bool(self.identity_evidence and abs(dx)+abs(dy)<=self.config.get('contradiction_pixels',3))
        if self.bbox is not None:
            x,y,bw,bh=self.bbox.astype(int)
            patch=rgb[max(y,0):min(y+bh,rgb.shape[0]),max(x,0):min(x+bw,rgb.shape[1])]
            if patch.size:
                current=cv2.resize(patch,(8,8),interpolation=cv2.INTER_AREA).mean(2)/255
                self.live=(current-self.initial_patch).reshape(-1)
                # A changed patch is evidence of appearance change, not certified contact.
                self.live_valid=self.identity_evidence or self.source=='component'
        vector=np.zeros(331) if self.vector is None else self.vector
        metadata=np.array([min(self.age,12)/12,self.confidence,float(self.valid),
                           float(self.live_valid),self.match_score])
        self.entry=np.concatenate([vector,self.live,metadata,state_vector(state)])
        return self.entry.copy()

    def debug(self):
        return {'source':self.source,'age_decisions':self.age,'confidence':self.confidence,
                'valid':self.valid,'updates':self.updates,'revisions':self.revisions,
                'match_score':self.match_score,'live_effect_visible':self.live_valid,
                'template_texture':self.template_texture,'match_peak_margin':self.match_margin,
                'template_appearance_error':self.appearance_error,
                'observation_count':self.observation_count,'issued_commands':self.issued}
