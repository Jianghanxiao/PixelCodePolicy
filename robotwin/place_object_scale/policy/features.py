"""Classical local descriptor correspondence with explicit causal feature memory."""
import cv2
import numpy as np

OBJECT_CLASSES=['mouse','knob','metal','green','stapler','white']
SUPPORT_CLASSES=['round','silver','digital','gold']

def keypoints(rgb,method='sift'):
    gray=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2GRAY)
    alg=cv2.SIFT_create(nfeatures=800,contrastThreshold=.015,edgeThreshold=15) if method=='sift' else cv2.ORB_create(nfeatures=1000,edgeThreshold=8,fastThreshold=8)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=((rgb.min(2)<185)|(hsv[:,:,1]>65)).astype(np.uint8)*255
    mask=cv2.dilate(mask,np.ones((7,7),np.uint8));mask[:55]=0;mask[:,:23]=0;mask[:,313:]=0
    k,d=alg.detectAndCompute(gray,mask)
    return np.array([x.pt for x in k],dtype=np.float32).reshape(-1,2),d

def correspond(rgb,bank,exclude=-1,ratio=.8,method='sift',required_object_class=None,search_roles=('object','support')):
    xy,des=keypoints(rgb,method); out={}
    if des is None or len(des)<3:return out
    matcher=cv2.BFMatcher(cv2.NORM_L2 if method=='sift' else cv2.NORM_HAMMING)
    for role in search_roles:
        candidates=[]
        for t in range(len(bank['ids'])):
            if int(bank['ids'][t])==exclude or int(bank['roles'][t])!=(0 if role=='object' else 1):continue
            if role=='object' and required_object_class is not None and int(bank['classes'][t])!=required_object_class:continue
            lo,hi=bank['offsets'][t:t+2]; td=bank['des'][lo:hi]; tx=bank['xy'][lo:hi]
            if len(td)<3:continue
            matches=matcher.knnMatch(td,des,k=2)
            good=[a for pair in matches if len(pair)==2 for a,b in [pair] if a.distance<ratio*b.distance]
            if len(good)<3:continue
            src=np.array([tx[a.queryIdx] for a in good]);dst=np.array([xy[a.trainIdx] for a in good])
            mat,inl=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=500,confidence=.98)
            if mat is None:continue
            n=int(inl.sum());sc=float(np.linalg.norm(mat[:,0]));det=float(np.linalg.det(mat[:,:2]));center=mat[:,2]
            if n<3 or not .65<sc<1.5 or det<=0 or not(5<center[0]<320 and 50<center[1]<245):continue
            pred=src@mat[:,:2].T+mat[:,2];err=float(np.median(np.linalg.norm(pred-dst,axis=1)[inl.ravel()>0]))
            # Count independent query keypoints to avoid repeated texture certainty.
            selected=dst[inl.ravel()>0]
            uniq=len(np.unique(np.round(selected,0),axis=0))
            spread=float(np.linalg.norm(np.std(selected,axis=0)))
            if spread<5 or uniq<3:continue
            score=uniq-err*.5
            candidates.append({'center':center,'matrix':mat,'score':score,'inliers':n,'unique':uniq,'error':err,'source_id':int(bank['ids'][t]),'class':int(bank['classes'][t]),'scale':sc,'rotation':float(np.arctan2(mat[1,0],mat[0,0]))})
        candidates.sort(key=lambda a:a['score'],reverse=True)
        if candidates:
            best=candidates[0]; near=[c for c in candidates if np.linalg.norm(c['center']-best['center'])<8]
            best=dict(best); best['agreement']=len(near);best['alternate_gap']=float(best['score']-next((c['score'] for c in candidates if np.linalg.norm(c['center']-best['center'])>=12),0));best['valid']=best['unique']>=4 and (best['agreement']>=2 or best['unique']>=7)
            out[role]=best
    if 'object' in out and 'support' in out and np.linalg.norm(out['object']['center']-out['support']['center'])<22:
        # A local texture cannot establish two different entities.
        for r in out:out[r]['valid']=False
    return out

class FeatureMemory:
    def __init__(self):self.data={};self.tick=0;self.events=[]
    def update(self,detections,phase):
        self.tick+=1;self.events=[]
        for role,d in detections.items():
            if not d.get('valid',False):continue
            old=self.data.get(role);jump=float(np.linalg.norm(d['center']-old['center'])) if old else 0
            if old and 'shape_distance' in d and role=='object':
                ratio=d['unique']/max(old['unique'],1)
                appearance_ok=d['class']==old['class'] and .5<ratio<1.7 and (d['shape_distance']<.0015 or (d['shape_distance']<.04 and d.get('orientation_inliers',0)>=4))
                if not appearance_ok:self.events.append(role+':occluded_or_identity_ambiguous');continue
            if old and role=='support' and ('error' in d):
                if d['class']!=old['class'] or d['unique']<max(4,old.get('unique_peak',old['unique'])*.65):
                    self.events.append(role+':weak_current_correspondence');continue
            # Support is static in the demonstrations; the movable entity is expected to move after grasp.
            if old and jump>15 and d['unique']<max(8,old['unique']+2):
                self.events.append(role+':contradiction_ambiguous');continue
            if role=='object' and phase>=2:
                # Preserve grasp-entry reference; separately track moving evidence for effects.
                self.data['object_current']=dict(d,tick=self.tick,source='current_rgb');continue
            self.data[role]=dict(d,tick=self.tick,source='current_rgb',unique_peak=max(d['unique'],old.get('unique_peak',old['unique']) if old else d['unique']));self.events.append(role+':updated')
        for role,d in self.data.items():d['age']=self.tick-d['tick'];d['fresh']=d['age']==0
        return self.data

def foreground(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    m=((rgb.min(2)<180)|(hsv[:,:,1]>65)).astype(np.uint8)
    m[:55]=0;m[:,:24]=0;m[:,313:]=0
    return m

def shape_feature(rgb,mask):
    yy,xx=np.nonzero(mask);pts=np.column_stack([xx,yy]);center=pts.mean(0)
    cov=np.cov(pts.T);val,vec=np.linalg.eigh(cov);axis=vec[:,-1];angle=float(np.arctan2(axis[1],axis[0]));hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);v=hsv[mask>0]
    hull=cv2.convexHull(pts.astype(np.int32));filled=np.zeros_like(mask);cv2.fillConvexPoly(filled,hull,1);v=hsv[filled>0]
    hist=np.histogram(v[:,0],bins=12,range=(0,180),weights=v[:,1]/255)[0];hist=hist/max(1,len(v))
    desc=np.r_[np.log(len(v)),np.log((val[-1]+1)/(val[0]+1)),rgb[filled>0].mean(0)/255,v[:,1].mean()/255,hist]
    return center,angle,desc

def detect(rgb,banks,exclude=-1):
    so=correspond(rgb,banks['sift'],exclude=exclude,method='sift');oo=correspond(rgb,banks['orb'],exclude=exclude,method='orb')
    support=so.get('support',oo.get('support'));result={}
    if support is None:return result
    support=dict(support);support['valid']=support['unique']>=4
    bank=banks['sift'] if 'support' in so else banks['orb']
    idx=np.flatnonzero((bank['ids']==support['source_id'])&(bank['roles']==1))[0]
    # The stored mask uses pixel coordinates relative to the source landmark.
    mat=support['matrix'].copy();mat[:,2]-=mat[:,:2]@np.array([64.,64.])
    entity=cv2.warpAffine(banks['support_masks'][int(support['source_id'])],mat,(rgb.shape[1],rgb.shape[0]),flags=cv2.INTER_NEAREST)
    remaining=foreground(rgb);remaining[cv2.dilate(entity,np.ones((7,7),np.uint8))>0]=0
    remaining=cv2.morphologyEx(remaining,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,l,stats,cent=cv2.connectedComponentsWithStats(remaining)
    candidates=[]
    for j in range(1,n):
        if stats[j,4]<8:continue
        if np.linalg.norm(cent[j]-support['center'])<28:continue
        candidates.append(j)
    if candidates:
        # Match score breaks ambiguity only after foreground geometry establishes an entity.
        raw=oo.get('object');j=max(candidates,key=lambda j:stats[j,4])
        if raw and raw['valid']:
            near=min(candidates,key=lambda j:np.linalg.norm(cent[j]-raw['center']))
            if np.linalg.norm(cent[near]-raw['center'])<18:j=near
        m=(l==j).astype(np.uint8);center,angle,desc=shape_feature(rgb,m)
        dist=np.mean(((banks['shape_des']-desc)/banks['shape_scale'])**2,axis=1)
        dist[banks['shape_ids']==exclude]=np.inf;k=int(np.argmin(dist));cls=int(banks['shape_classes'][k])
        object_={'center':center,'angle':angle,'descriptor':desc,'class':cls,'score':float(1/(1+dist[k])),'unique':int(stats[j,4]),'valid':stats[j,4]>=80 or cls==5,'source_id':int(banks['shape_ids'][k]),'shape_distance':float(dist[k]),'rotation':0.,'inliers':int(stats[j,4])}
        rotations=[]
        for method in ['orb','sift']:
            refs=correspond(rgb,banks[method],exclude=exclude,method=method,required_object_class=cls)
            ref=refs.get('object')
            if ref and ref['unique']>=4 and np.linalg.norm(ref['center']-center)<22:rotations.append(ref)
        if rotations:
            ref=max(rotations,key=lambda r:r['score']);object_['orientation_source']=ref['source_id'];object_['orientation_rotation']=ref['rotation'];object_['orientation_inliers']=ref['unique']
        result['object']=object_
    # Refine circles/chroma only near reliable correspondence; black platform uses local dark region.
    c=support['center'];yy,xx=np.indices(rgb.shape[:2]);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    if support['class']==3:
        m=(hsv[:,:,0]>10)&(hsv[:,:,0]<40)&(hsv[:,:,1]>80)&(np.abs(xx-c[0])<32)&(np.abs(yy-c[1])<32)
        if m.sum()>160:support['center']=np.array([xx[m].mean(),yy[m].mean()])
    elif support['class'] in [0,1]:
        circles=cv2.HoughCircles(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.HOUGH_GRADIENT,1,15,param1=100,param2=23,minRadius=12,maxRadius=28)
        if circles is not None:
            cs=circles[0];k=np.argmin(np.linalg.norm(cs[:,:2]-c,axis=1))
            if np.linalg.norm(cs[k,:2]-c)<23:support['center']=cs[k,:2]
    result['support']=support
    return result

def effect_reference(rgb,features):
    """One causal baseline and a source-derived chroma signature; never a future image."""
    if not all(r in features for r in ['object','support']):return None
    obj=features['object'];c=np.asarray(obj['center']);yy,xx=np.indices(rgb.shape[:2]);mask=foreground(rgb);mask[(np.abs(xx-c[0])>32)|(np.abs(yy-c[1])>32)]=0
    n,l,st,ct=cv2.connectedComponentsWithStats(mask);js=[j for j in range(1,n) if st[j,4]>=8]
    if not js:return None
    j=min(js,key=lambda j:np.linalg.norm(ct[j]-c));mask=(l==j).astype(np.uint8);pts=np.column_stack(np.nonzero(mask))[:,::-1];hull=cv2.convexHull(pts.astype(np.int32));cv2.fillConvexPoly(mask,hull,1)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);v=hsv[mask>0];sat=v[(v[:,1]>60)&(v[:,2]>45)];signature=None
    if len(sat)>=max(12,len(v)*.12):
        hist=np.bincount(sat[:,0],weights=sat[:,1],minlength=180);peak=int(hist.argmax());dist=np.minimum(np.abs(sat[:,0].astype(float)-peak),180-np.abs(sat[:,0].astype(float)-peak));near=sat[dist<=18]
        if len(near)>=12:
            band=float(np.clip(np.percentile(dist[dist<=18],95)+2,4,12));signature={'hue':peak,'band':band,'smin':float(max(50,np.percentile(near[:,1],10)-30)),'vmin':float(max(30,np.percentile(near[:,2],1)-35)),'vmax':float(min(255,np.percentile(near[:,2],99)+40))}
    ref={'baseline':np.asarray(rgb,dtype=np.uint8).copy(),'object_center':c.copy(),'support_center':np.asarray(features['support']['center']).copy(),'class':int(obj['class']),'source_area':int(obj['unique']),'chroma':signature}
    if signature:
        hd=np.abs(hsv[:,:,0].astype(float)-signature['hue']);hd=np.minimum(hd,180-hd);cm=(hd<=signature['band'])&(hsv[:,:,1]>=signature['smin'])&(hsv[:,:,2]>=signature['vmin'])&(hsv[:,:,2]<=signature['vmax'])&(mask>0);ref['chroma_area']=max(1,int(cm.sum()))
    return ref

def observe_effect(rgb,banks,reference,phase,features):
    """Independent post-grasp appearance path; it does not erase the support surface."""
    if reference is None or phase<2:return None
    cls=reference['class'];origin=reference['object_center'];support=np.asarray(features.get('support',{}).get('center',reference['support_center']));baseline=reference['baseline'];changed=np.mean(np.abs(rgb.astype(float)-baseline.astype(float)),axis=2)>22
    signature=reference['chroma'];candidates=[]
    if signature:
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);hd=np.abs(hsv[:,:,0].astype(float)-signature['hue']);hd=np.minimum(hd,180-hd)
        mask=((hd<=signature['band'])&(hsv[:,:,1]>=signature['smin'])&(hsv[:,:,2]>=signature['vmin'])&(hsv[:,:,2]<=signature['vmax'])).astype(np.uint8);mask[:55]=0;mask[:,:23]=0;mask[:,313:]=0
        n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        for j in range(1,n):
            count=int(stats[j,4]);ratio=count/reference['chroma_area'];center=centers[j];change=float(changed[labels==j].mean());at_source=np.linalg.norm(center-origin)<12
            if count<max(8,reference['chroma_area']*.03) or ratio>1.8:continue
            # Unchanged support labels/displays cannot stand in for the moved entity.
            if not at_source and change<.4:continue
            if np.linalg.norm(center-support)>70 and np.linalg.norm(center-origin)>100:continue
            candidates.append({'center':center,'class':cls,'unique':count,'valid':True,'effect_identity_valid':True,'evidence_kind':'source_chroma_and_causal_change','source_identity_coverage':ratio if at_source else 0.,'changed_fraction':change,'confidence':float(min(1,count/max(20,reference['chroma_area']*.2))),'orientation_inliers':0,'source_id':-1,'shape_distance':0.,'score':float(count*(.5+change))})
    else:
        for method in ['orb','sift']:
            d=correspond(rgb,banks[method],method=method,required_object_class=cls,search_roles=('object',)).get('object')
            if not d or d['unique']<7 or d['error']>1.5:continue
            center=d['center'];x,y=np.round(center).astype(int);x0,x1=max(0,x-18),min(rgb.shape[1],x+19);y0,y1=max(0,y-18),min(rgb.shape[0],y+19);change=float(changed[y0:y1,x0:x1].mean()) if x1>x0 and y1>y0 else 0.;at_source=np.linalg.norm(center-origin)<12
            if not at_source and change<.4:continue
            if np.linalg.norm(center-support)>70 and np.linalg.norm(center-origin)>100:continue
            candidates.append(dict(d,class_=cls))
            candidates[-1].update({'class':cls,'effect_identity_valid':True,'evidence_kind':'source_local_descriptor_and_causal_change','source_identity_coverage':1. if at_source and d['unique']>=10 else 0.,'changed_fraction':change,'confidence':float(min(1,d['unique']/12)),'orientation_inliers':d['unique'],'score':float(d['unique'])})
    if not candidates:return None
    # A newly visible destination entity is preferred to unchanged incidental color.
    candidate=max(candidates,key=lambda d:d['score']);candidate['valid']=candidate['confidence']>=.4
    return candidate if candidate['valid'] else None

def update_effect_memory(memory,evidence):
    if evidence is not None and evidence.get('valid'):
        memory.data['object_current']=dict(evidence,tick=memory.tick,age=0,fresh=True,source='current_rgb_effect_path')
        memory.events.append('object_current:independent_effect_observation')
    return memory.data
