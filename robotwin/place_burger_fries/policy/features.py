"""Classical HSV geometry with causal, confidence-aware feature memory."""
import cv2
import numpy as np

NAMES = ['tray_cx','tray_cy','tray_width','tray_height','tray_cos2','tray_sin2',
         'left_cx','left_cy','left_width','left_height','left_cos2','left_sin2','left_area',
         'right_cx','right_cy','right_width','right_height','right_area']

def _geometry(mask, w, h, method='bbox'):
    yy,xx=np.where(mask)
    if len(xx)<6:return None
    x0,x1=xx.min(),xx.max();y0,y1=yy.min(),yy.max()
    ctr=np.array([(x0+x1)/2,(y0+y1)/2]) if method=='bbox' else np.array([xx.mean(),yy.mean()])
    p=np.c_[xx,yy].astype(float);cov=np.cov(p.T)
    _,v=np.linalg.eigh(cov);v=v[:,-1]; angle=np.arctan2(v[1],v[0])
    return np.array([ctr[0]/w,ctr[1]/h,(x1-x0+1)/w,(y1-y0+1)/h,np.cos(2*angle),np.sin(2*angle),len(xx)/(w*h)])

def extract(rgb, method='bbox', tray_method='hsv25'):
    im=np.asarray(rgb)
    if im.ndim!=3 or im.shape[2]!=3 or im.dtype!=np.uint8:raise ValueError('Expected uint8 HWC RGB')
    h,w=im.shape[:2]; hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV); H,S,V=cv2.split(hsv)
    yy,xx=np.mgrid[:h,:w]; x=xx/w;y=yy/h
    region=(x>55/320)&(x<280/320)&(y>100/240)&(y<238/240)
    if tray_method=='seeded_lab':
        lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB).astype(float)
        ref=np.median(lab[int(h*145/240):int(h*185/240),int(w*135/320):int(w*195/320)].reshape(-1,3),axis=0)
        tm=(np.linalg.norm(lab[:,:,1:]-ref[1:],axis=2)<25)&(S>25)&(V>50)
    elif tray_method=='chroma20':tm=(im.max(2).astype(int)-im.min(2).astype(int)>20)&(V>50)
    else:tm=(S>25)&(V>50)
    tray=(tm&region).astype(np.uint8)
    tray=cv2.morphologyEx(tray,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(tray)
    tv=None;quality=0.
    if n>1:
        k=1+int(np.argmax(stats[1:,4]));mask=(labels==k).astype(np.uint8)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        rect=cv2.minAreaRect(max(contours,key=cv2.contourArea));pts=cv2.boxPoints(rect)
        edges=np.roll(pts,-1,axis=0)-pts;ln=np.linalg.norm(edges,axis=1);j=int(np.argmax(ln));v=edges[j];ang=np.arctan2(v[1],v[0])
        long=float(ln[j]);short=float(ln[(j+1)%4]);area=float(stats[k,4])
        if method=='moments':
            mom=cv2.moments(mask);ctr=[mom['m10']/max(mom['m00'],1),mom['m01']/max(mom['m00'],1)]
        else:ctr=rect[0]
        tv=np.array([ctr[0]/w,ctr[1]/h,long/w,short/h,np.cos(2*ang),np.sin(2*ang)])
        quality=area/(max(long*short,1))
    left=((S>30)&(V>65)&(x>5/320)&(x<75/320)&(y>115/240)&(y<215/240)).astype(np.uint8)
    # Small isolated JPEG marks carry no stable object geometry.
    n,lab,st,_=cv2.connectedComponentsWithStats(left)
    left=np.isin(lab,np.flatnonzero(st[:,4]>=6)[1:]) if n>1 else np.zeros_like(left,bool)
    lv=_geometry(left,w,h,method)
    red=((H<6)|(H>174))&(S>100)&(V>100)&(x>.04)&(x<.99)&(y>.35)&(y<.96)
    n,lab,st,_=cv2.connectedComponentsWithStats(red.astype(np.uint8))
    rv=None;rquality=0.
    if n>1:
        valid=np.flatnonzero((st[:,4]>=20)&(st[:,4]<w*h*.05));valid=valid[valid>0]
        if len(valid):
            k=valid[np.argmax(st[valid,4])];g=_geometry(lab==k,w,h,method)
            rv=g[[0,1,2,3,6]];rquality=float(st[k,4])/(max(st[k,2]*st[k,3],1))
    return {'tray':tv,'left':lv,'right':rv,'tray_quality':quality,'right_quality':rquality}

def initialize_vector(raw):
    if any(raw[k] is None for k in ('tray','left','right')):return None
    return np.r_[raw['tray'],raw['left'],raw['right']]

class FeatureState:
    def __init__(self, config, method='bbox'):
        self.config=config;self.method=method;self.clock=-1;self.initial=None;self.tray=None;self.right=None;self.left=None
        self.sources={};self.age={'tray':0,'left':0,'right':0};self.valid={'tray':False,'left':False,'right':False};self.confidence={k:0. for k in self.age}
        self.corner_templates=[];self.corner_points=None;self.reference_quality=1.;self.source_area_ratio=1.;self.reference_target=None;self.left_target_feature=None;self.left_target_age=999;self.template=None;self.appearance=None;self.pending_tray=None;self.pending_count=0;self.last_raw=None
    def update(self,rgb):
        self.clock+=1
        for k in self.age:self.age[k]+=1
        self.left_target_age+=1
        if rgb is None:return
        raw=extract(rgb,self.method,self.config.get('tray_method','hsv25'));self.last_raw=raw
        if self.initial is None:
            vec=initialize_vector(raw)
            if vec is None:raise ValueError('Initial object/tray geometry is unavailable')
            self._initialize_corners(rgb,raw['tray']);self.reference_quality=max(raw['tray_quality'],.001);self.reference_target=target_patch(rgb,raw['tray']);self.appearance=appearance(rgb,raw['left']);self.initial=vec.copy();self.tray=raw['tray'].copy();self.left=raw['left'].copy();self.right=raw['right'].copy()
            for k in self.age:self.age[k]=0;self.valid[k]=True;self.confidence[k]=1.;self.sources[k]='initial_rgb'
            h,w=rgb.shape[:2]; cx,cy,bw,bh=self.left[:4]*np.array([w,h,w,h]); x0=max(0,int(cx-bw/2)-3);y0=max(0,int(cy-bh/2)-3);x1=min(w,int(cx+bw/2)+4);y1=min(h,int(cy+bh/2)+4)
            self.template=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY).copy()
            return
        self.source_area_ratio=0. if raw['left'] is None else float(raw['left'][6]/max(self.initial[12],1e-8))
        tr=raw['tray']; accepted=False
        if tr is not None and self.config.get('tray_tracking','corners')!='corners':
            shape=tr[2:4]/np.maximum(self.initial[2:4],.001)
            good=(raw['tray_quality']/self.reference_quality>=self.config.get('tray_quality_ratio_min',.95) and np.all(shape>self.config.get('tray_shape_low',.83)) and np.all(shape<self.config.get('tray_shape_high',1.17)))
            if good:
                dist=np.linalg.norm(tr[:2]-self.tray[:2]); threshold=self.config.get('tray_update_distance',.025)
                if dist<=threshold:accepted=True;self.pending_count=0
                else:
                    if self.pending_tray is not None and np.linalg.norm(tr[:2]-self.pending_tray[:2])<threshold:self.pending_count+=1
                    else:self.pending_count=1
                    self.pending_tray=tr.copy()
                    if self.pending_count>=2:accepted=True;self.sources['tray']='consistent_contradiction_update'
                if accepted:
                    self.tray=tr.copy();self.age['tray']=0;self.valid['tray']=True;self.confidence['tray']=float(raw['tray_quality']);self.sources['tray']='current_rgb' if self.pending_count==0 else 'consistent_contradiction_update'
        if self.config.get('tray_tracking','corners')=='corners':
            tracked=self._corner_geometry(rgb)
            if tracked is not None:
                self.tray,quality=tracked;self.age['tray']=0;self.valid['tray']=True;self.confidence['tray']=quality;self.sources['tray']='current_boundary_correspondence'
        if raw['right'] is not None:
            r=raw['right'];ref=self.initial[13:18]
            size=r[2:4]/np.maximum(ref[2:4],.001)
            if raw['right_quality']>=self.config.get('right_quality_min',.3) and np.all(size>.45) and np.all(size<1.7):
                self.right=r.copy();self.age['right']=0;self.valid['right']=True;self.confidence['right']=float(raw['right_quality']);self.sources['right']='current_rgb'
        # The initial left item's own intensity texture identifies it after displacement;
        # global color alone would confuse many packages with the tray.
        if self.template is not None:
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);h,w=gray.shape
            y0=int(h*.43);y1=int(h*.98);x1=int(w*.83)
            best=(-1.,None)
            for scale in (.9,1.,1.1):
                patch=cv2.resize(self.template,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
                if min(patch.shape)<3 or patch.shape[0]>=y1-y0:continue
                match=cv2.matchTemplate(gray[y0:y1,:x1],patch,cv2.TM_CCOEFF_NORMED)
                _,score,_,loc=cv2.minMaxLoc(match)
                if score>best[0]:best=(float(score),(np.array([(loc[0]+patch.shape[1]/2)/w,(loc[1]+y0+patch.shape[0]/2)/h]),patch.shape))
            source_candidate=best[1] is not None and np.linalg.norm(best[1][0]-self.initial[6:8])<max(self.initial[8:10])
            supported=not source_candidate or self.source_area_ratio>=self.config.get('source_area_ratio_min',.4)
            if supported and best[0]>=self.config.get('left_template_min',.82):
                self.left=self.left.copy();self.left[:2]=best[1][0];self.age['left']=0;self.valid['left']=True;self.confidence['left']=best[0];self.sources['left']='current_template_match'
        if self.reference_target is not None and self.source_area_ratio<self.config.get('source_area_ratio_min',.4):
            candidate=left_target_component(rgb,self.reference_target,self.tray)
            low=np.array(self.config.get('left_target_low',[.002,.20,.30,.017,.08]));high=np.array(self.config.get('left_target_high',[.081,.53,.67,.33,.44]))
            if candidate is not None and np.all(candidate>=low) and np.all(candidate<=high):
                self.left_target_feature=candidate.copy();self.left_target_age=0
        # Stale locations remain explicit historical values, never fresh detections.
        for k in self.age:
            if self.age[k]>self.config.get('max_feature_age',4):self.valid[k]=False
    def _initialize_corners(self,rgb,tray):
        h,w=rgb.shape[:2];cx,cy,tw,th=tray[:4]*np.array([w,h,w,h]);theta=.5*np.arctan2(tray[5],tray[4]);co,si=np.cos(theta),np.sin(theta)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);points=[];templates=[]
        corners=np.array([[cx+u*tw*co-v*th*si,cy+u*tw*si+v*th*co]for u,v in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]],np.int32)
        interior=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(interior,corners,255)
        # Actual rounded edges have discriminative keypoints; the artificial
        # corners of a bounding rectangle may lie in uniform background.
        kernel=np.ones((25,25),np.uint8);band=cv2.subtract(cv2.dilate(interior,kernel),cv2.erode(interior,kernel))
        detected=cv2.goodFeaturesToTrack(gray,maxCorners=24,qualityLevel=.03,minDistance=10,mask=band,blockSize=5)
        if detected is not None:
            for x,y in detected.reshape(-1,2):
                x=int(round(x));y=int(round(y));x0=max(0,x-10);x1=min(w,x+11);y0=max(0,y-10);y1=min(h,y+11)
                patch=gray[y0:y1,x0:x1].copy()
                if min(patch.shape)>=12 and patch.std()>=3:
                    points.append([(x0+x1-1)/2,(y0+y1-1)/2]);templates.append(patch)
        self.corner_points=np.array(points,float);self.corner_templates=templates
    def _corner_geometry(self,rgb):
        if self.corner_points is None or len(self.corner_points)<3:return None
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);h,w=gray.shape;src=[];dst=[];scores=[]
        shift=(self.tray[:2]-self.initial[:2])*np.array([w,h])
        for point,template in zip(self.corner_points,self.corner_templates):
            ph,pw=template.shape;px,py=point+shift;r=self.config.get('corner_search_pixels',12)
            x0=max(0,int(round(px-(pw-1)/2-r)));y0=max(0,int(round(py-(ph-1)/2-r)));x1=min(w,int(round(px+(pw-1)/2+r+1)));y1=min(h,int(round(py+(ph-1)/2+r+1)))
            search=gray[y0:y1,x0:x1]
            if search.shape[0]<ph or search.shape[1]<pw:continue
            response=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED);_,score,_,loc=cv2.minMaxLoc(response)
            if score<self.config.get('corner_match_min',.90):continue
            src.append(point);dst.append([x0+loc[0]+(pw-1)/2,y0+loc[1]+(ph-1)/2]);scores.append(score)
        if len(src)<3:return None
        src=np.array(src,float);dst=np.array(dst,float)
        cv2.setRNGSeed(1703)
        transform,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=self.config.get('corner_reprojection_pixels',1.75))
        if transform is None or inliers is None or inliers.sum()<3:return None
        supported=src[inliers.ravel().astype(bool)]
        extent=np.ptp(supported,axis=0);required=self.initial[2:4]*np.array([w,h])*np.array([.35,.30])
        if np.any(extent<required):return None
        scale=np.linalg.norm(transform[:,0]);rotation=np.arctan2(transform[1,0],transform[0,0]);residual=np.linalg.norm(src@transform[:,:2].T+transform[:,2]-dst,axis=1)
        if not .90<scale<1.10 or abs(rotation)>.20 or np.median(residual)>self.config.get('corner_reprojection_pixels',1.75):return None
        old=self.initial[:6];center=old[:2]*np.array([w,h]);center=transform[:,:2]@center+transform[:,2]
        angle=.5*np.arctan2(old[5],old[4])+rotation
        value=np.r_[center/np.array([w,h]),old[2:4]*scale,np.cos(2*angle),np.sin(2*angle)]
        return value,float(np.mean(scores))
    def effects(self):
        if self.initial is None:return {'left':'unknown','right':'unknown'}
        out={}
        for name,loc in (('left',self.left),('right',self.right)):
            if name=='left' and self.left_target_age<=1:
                out[name]='on_target';continue
            if loc is None or self.age[name]>1 or not self.valid[name]:out[name]='unknown';continue
            delta=np.abs(loc[:2]-self.tray[:2]);half=self.tray[2:4]/2
            # Conservative interior test, with a boundary band reported as unknown.
            if np.all(delta<half*.85):out[name]='on_target'
            elif np.any(delta>half*1.10):
                if name=='left' and self.source_area_ratio<self.config.get('source_area_ratio_min',.4):out[name]='unknown'
                else:out[name]='outside_target'
            else:out[name]='unknown'
        return out
    def debug(self):
        return {'age_decisions':dict(self.age),'valid':dict(self.valid),'confidence':{k:float(v) for k,v in self.confidence.items()},'source':dict(self.sources),'effects':self.effects(),'source_area_ratio':self.source_area_ratio,'left_target_component_age':int(self.left_target_age),'left_target_component':None if self.left_target_feature is None else self.left_target_feature.tolist()}


def appearance(rgb, left):
    """Explicit hue/saturation histogram and a coarse spatial Lab descriptor."""
    h,w=rgb.shape[:2];cx,cy,bw,bh=left[:4]*np.array([w,h,w,h])
    x0=max(0,int(cx-bw/2)-2);x1=min(w,int(cx+bw/2)+3);y0=max(0,int(cy-bh/2)-2);y1=min(h,int(cy+bh/2)+3)
    patch=rgb[y0:y1,x0:x1]
    hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV);mask=(hsv[:,:,1]>30)&(hsv[:,:,2]>65)
    hist=np.histogram(hsv[:,:,0][mask],bins=12,range=(0,180))[0].astype(float);hist/=max(hist.sum(),1)
    sat=np.histogram(hsv[:,:,1].ravel(),bins=6,range=(0,256))[0].astype(float);sat/=max(sat.sum(),1)
    val=np.histogram(hsv[:,:,2].ravel(),bins=6,range=(0,256))[0].astype(float);val/=max(val.sum(),1)
    tiny=cv2.resize(cv2.cvtColor(patch,cv2.COLOR_RGB2LAB),(4,3),interpolation=cv2.INTER_AREA).astype(float)/255.
    return np.r_[hist,sat,val,tiny.ravel(),bw/max(bh,1)]

def target_patch(rgb,tray):
    h,w=rgb.shape[:2];cx,cy,tw,th=tray[:4]*np.array([w,h,w,h]);angle=.5*np.arctan2(tray[5],tray[4]);co,si=np.cos(angle),np.sin(angle)
    u,v=np.meshgrid(np.linspace(-.5,.5,160),np.linspace(-.5,.5,90))
    mx=(cx+u*tw*co-v*th*si).astype(np.float32);my=(cy+u*tw*si+v*th*co).astype(np.float32)
    return cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))

def left_target_component(rgb,reference,tray):
    patch=target_patch(rgb,tray);lab=cv2.cvtColor(patch,cv2.COLOR_RGB2LAB).astype(float)
    old=cv2.cvtColor(reference,cv2.COLOR_RGB2LAB).astype(float);hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
    chroma=np.linalg.norm(lab[:,:,1:]-old[:,:,1:],axis=2);light=np.abs(lab[:,:,0]-old[:,:,0])
    yy,xx=np.mgrid[:90,:160];roi=(xx>18)&(xx<85)&(yy>10)&(yy<77)
    mask=(((chroma>15)|(light>45))&(hsv[:,:,2]>100)&roi).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    if n<2:return None
    k=1+np.argmax(stats[1:,4]);x,y,bw,bh,area=stats[k];cx,cy=centers[k]
    return np.array([area/(160*90),cx/160,cy/90,bw/160,bh/90])
