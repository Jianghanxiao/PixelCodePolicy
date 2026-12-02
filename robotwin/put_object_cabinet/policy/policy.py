"""Interpretable, demonstration-fitted skill trajectories and causal visual memory."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

STAGES = ['grasp_table_object','grasp_drawer_handle','pull_drawer_open','lift_object','carry_into_drawer','lower_object','release_object']
POS = [0,1,2,8,9,10]

def rotation(q):
    q=np.asarray(q,float);q=q/max(np.linalg.norm(q),1e-12)
    return Rotation.from_quat(q[[1,2,3,0]]).as_matrix()

def quaternion(r):
    u,_,v=np.linalg.svd(r);r=u@np.diag([1,1,np.linalg.det(u@v)])@v
    q=Rotation.from_matrix(r).as_quat();return q[[3,0,1,2]]

def normalize(a):
    a=np.asarray(a,float).copy()
    for s in (3,11):a[...,s:s+4]/=np.maximum(np.linalg.norm(a[...,s:s+4],axis=-1,keepdims=True),1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a

def encode_segment(actions,entry):
    blocks=[]
    for s in (0,8):
        r0=rotation(entry[s+3:s+7]);rs=np.array([rotation(a[s+3:s+7]) for a in actions])
        rel=np.einsum('ij,tjk->tik',r0.T,rs)
        blocks.append(np.c_[actions[:,s:s+3]-entry[s:s+3],rel.reshape(-1,9),actions[:,s+7]])
    return np.c_[blocks[0],blocks[1]]

def decode_segment(values,entry):
    out=np.empty((len(values),16),float)
    for j,s in enumerate((0,8)):
        b=values[:,j*13:(j+1)*13];out[:,s:s+3]=b[:,:3]+entry[s:s+3]
        r0=rotation(entry[s+3:s+7]);out[:,s+3:s+7]=np.array([quaternion(r0@r.reshape(3,3)) for r in b[:,3:12]])
        out[:,s+7]=np.clip(b[:,12],0,1)
    return normalize(out)

def object_geometry(rgb,background,robot,threshold=12,closing=7):
    image=np.asarray(rgb)
    h,w=image.shape[:2]
    if (h,w)!=(240,320):
        raise ValueError('Fitted initial geometry expects 240x320 RGB')
    difference=np.max(background.astype(float)-image.astype(float),axis=2)
    roi=np.zeros((h,w),bool);roi[140:230,:110]=True
    mask=((difference>threshold)&roi&(robot==0)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((closing,closing),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[(a,k) for k,(x,y,ww,hh,a) in enumerate(stats[1:],1) if a>=15 and ww>=6 and hh>=5]
    if not candidates:
        return {'valid':False,'source':'initial_foreground','reason':'no_supported_component'}
    _,k=max(candidates);yy,xx=np.where(labels==k)
    hull=cv2.convexHull(np.c_[xx,yy].astype(np.int32))
    filled=np.zeros_like(mask);cv2.fillConvexPoly(filled,hull,1)
    yy,xx=np.where(filled);points=np.c_[xx,yy].astype(float)
    center=points.mean(0)
    weights=np.maximum(difference[yy,xx]-8,0)
    weighted=np.average(points,axis=0,weights=np.maximum(weights,1e-3))
    values,vectors=np.linalg.eigh(np.cov(points.T));direction=vectors[:,-1];angle=np.arctan2(direction[1],direction[0])
    rect=cv2.minAreaRect(points.astype(np.float32));ra=np.deg2rad(rect[-1]);box_center=np.asarray(rect[0]);box_sides=np.sort(rect[1])
    strong=difference[yy,xx]>40
    colors=image[yy[strong],xx[strong]].mean(0) if strong.any() else image[yy,xx].mean(0)
    result={'valid':True,'source':'initial_foreground','centroid':center.tolist(),'weighted_centroid':weighted.tolist(),
            'pca_cos2_sin2':[float(np.cos(2*angle)),float(np.sin(2*angle))],
            'box_cos4_sin4':[float(np.cos(4*ra)),float(np.sin(4*ra))],
            'box_center':box_center.tolist(),'box_sides':box_sides.tolist(),
            'anisotropy':float(values[-1]/max(values[0],1)),
            'axis_standard_deviations':np.sqrt(np.maximum(values,0)).tolist(),
            'area':int(len(xx)),'strong_fraction':float(strong.mean()),'foreground_rgb_mean':colors.tolist(),
            'border_clipped':bool(xx.min()==0 or yy.max()>=229),
            'component_area':int(stats[k,-1]),'hull':hull.reshape(-1,2).tolist()}
    return result


def handle_geometry(rgb):
    hsv=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,1]<48)&(hsv[:,:,2]>175)).astype(np.uint8)
    mask[:45]=0;mask[92:]=0;mask[:,:65]=0;mask[:,260:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((1,35),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[(ww,k) for k,(x,y,ww,hh,a) in enumerate(stats[1:],1) if ww>60 and hh<=8]
    if not candidates:return {'valid':False,'reason':'no_supported_horizontal_run'}
    _,k=max(candidates);yy,xx=np.where(labels==k)
    return {'valid':True,'center':[(float(xx.min())+float(xx.max()))/2,(float(yy.min())+float(yy.max()))/2],
            'width':int(xx.max()-xx.min()+1),'height':int(yy.max()-yy.min()+1)}


def visual_features(image,background):
    """Foreground moments at several thresholds plus local appearance and drawer geometry."""
    im=np.asarray(image,np.uint8)
    if im.shape!=background.shape:im=cv2.resize(im,(background.shape[1],background.shape[0]))
    imf=im.astype(float);bg=background.astype(float);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    dif=np.linalg.norm(imf-bg,axis=2);roi=np.zeros(gray.shape,np.uint8);roi[138:234,8:113]=1
    geom=[];masks=[]
    for threshold in (25,50,80):
        m=((dif>threshold)&(roi>0)).astype(np.uint8)
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,l,stats,_=cv2.connectedComponentsWithStats(m)
        valid=[i for i in range(1,n) if stats[i,4]>=10]
        if valid:m=(l==max(valid,key=lambda i:stats[i,4])).astype(np.uint8)
        ys,xs=np.where(m);masks.append(m)
        if len(xs)<5:geom.extend([0]*9);continue
        xy=np.c_[xs,ys].astype(float);cen=xy.mean(0);cov=np.cov(xy.T);ev,vec=np.linalg.eigh(cov);v=vec[:,-1]
        geom.extend([cen[0]/320,cen[1]/240,np.sqrt(ev[0])/100,np.sqrt(ev[1])/100,v[0]*v[0]-v[1]*v[1],2*v[0]*v[1],len(xs)/3000,np.ptp(xs)/100,np.ptp(ys)/100])
    weights=np.maximum(dif-15,0)*roi;edge=np.abs(cv2.Laplacian((imf-bg).mean(2).astype(np.float32),cv2.CV_32F))
    for w in (weights,np.minimum(edge,100)*roi):
        yy,xx=np.indices(w.shape);den=max(w.sum(),1)
        cx=float((xx*w).sum()/den);cy=float((yy*w).sum()/den)
        geom.extend([cx/320,cy/240,((xx-cx)**2*w).sum()/den/1000,((yy-cy)**2*w).sum()/den/1000,((xx-cx)*(yy-cy)*w).sum()/den/1000])
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    wood=((hsv[:,:,0]>=9)&(hsv[:,:,0]<=32)&(hsv[:,:,1]>58)&(hsv[:,:,2]>75));wood[:,:70]=False;wood[:,250:]=False
    top=wood.copy();top[125:]=False;ys,xs=np.where(top)
    if len(xs)>200:
        cabinet=[np.median(xs)/320,np.percentile(xs,5)/320,np.percentile(xs,95)/320,np.percentile(ys,95)/240]
    else:cabinet=[.5,.3,.7,.4]
    ys,xs=np.where(wood);drawer_y=float(np.percentile(ys,98)) if len(ys)>200 else np.nan
    rowcounts=wood.sum(1);lower_rows=np.flatnonzero((rowcounts>8)&(np.arange(len(rowcounts))>125))
    runs=np.split(lower_rows,np.flatnonzero(np.diff(lower_rows)>1)+1) if len(lower_rows) else []
    runs=[r for r in runs if len(r)>=3];drawer_front_y=float(runs[-1][0]) if runs else np.nan
    # Residual RGB and edge descriptors are explicit local appearance, not learned neural features.
    crop=np.clip((imf-bg)[138:234,8:113]/128,-2,2).astype(np.float32)
    app=cv2.resize(crop,(12,12),interpolation=cv2.INTER_AREA).reshape(-1)
    geom=np.asarray(geom+cabinet,float)
    robot=cv2.dilate((background.mean(2)<95).astype(np.uint8),np.ones((3,3),np.uint8));rob=object_geometry(im,background,robot);handle=handle_geometry(im)
    if rob['valid']:
        robust=np.r_[np.asarray(rob['centroid'])/[320,240],np.asarray(rob['weighted_centroid'])/[320,240],np.asarray(rob['box_center'])/[320,240],np.asarray(rob['box_sides'])/100,rob['box_cos4_sin4'],rob['pca_cos2_sin2'],np.asarray(rob['foreground_rgb_mean'])/255,rob['area']/3000,rob['strong_fraction'],rob['anisotropy']/20]
        count=rob['area'];center=np.asarray(rob['weighted_centroid']);confidence=float(min(1,count/120))
    else:robust=np.zeros(18);count=0;center=geom[:2]*[320,240];confidence=0.
    hf=np.r_[np.asarray(handle['center'])/[320,240],handle['width']/320,1.] if handle['valid'] else np.r_[cabinet[0],.28,.3,0.]
    histogram,signal=registration_features(im,background,rob.get('hull',[]))
    return {'histogram':histogram,'signal':signal,'geometry':geom,'robust':robust,'object_hull':rob.get('hull',[]),'appearance':app,'cabinet':np.asarray(cabinet),'handle':hf,'object_center':center, 'object_confidence':confidence,'drawer_y':drawer_y,'drawer_front_y':drawer_front_y,'object_pixels':count}


def registration_features(image, background, hull):
    """A bounded foreground signal and color histogram, independent of grasp labels."""
    difference=np.max(background.astype(float)-image.astype(float),axis=2)
    mask=np.zeros(image.shape[:2],np.uint8)
    if len(hull)>=3:cv2.fillConvexPoly(mask,np.asarray(hull,np.int32),1)
    bins=image.astype(np.int32)//32;bins=bins[:,:,0]*64+bins[:,:,1]*8+bins[:,:,2]
    hist=np.bincount(bins.ravel(),weights=(np.maximum(difference-12,0)*mask).ravel(),minlength=512)
    hist=np.sqrt(hist/max(hist.sum(),1))
    signal=np.maximum(background.astype(np.float32)-image.astype(np.float32)-15,0)/128
    robot=cv2.dilate((background.mean(2)<95).astype(np.uint8),np.ones((3,3),np.uint8));signal[robot>0]=0
    return hist,(signal[138:234,:113]**1.4).copy()

def template_patch(signal,center):
    return cv2.warpAffine(signal,np.float32([[1,0,64-center[0]],[0,1,64-(center[1]-138)]]),(128,128))

def resample_actions(actions,length):
    values=np.stack([np.interp(np.linspace(0,1,length),np.linspace(0,1,len(actions)),actions[:,j]) for j in range(16)],axis=1)
    for start in (3,11):
        q=actions[:,start:start+4].copy()
        for t in range(1,len(q)):
            if q[t]@q[t-1]<0:q[t]*=-1
        values[:,start:start+4]=np.stack([np.interp(np.linspace(0,1,length),np.linspace(0,1,len(q)),q[:,j]) for j in range(4)],axis=1)
    return normalize(values)

def warp_trajectory(reference, entry, goal, active, orientation_goal=None):
    """Preserve one fitted path while smoothly matching current entry and scene goal."""
    path=reference.copy();s=0 if active=='left' else 8
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(reference[:,s:s+3],axis=0),axis=1))]
    progress=distance/max(float(distance[-1]),1e-9)
    if distance[-1]<1e-6:progress=np.linspace(0,1,len(path))
    path[:,s:s+3]+=(entry[s:s+3]-reference[0,s:s+3])*(1-progress[:,None])+(goal-reference[-1,s:s+3])*progress[:,None]
    start_delta=Rotation.from_matrix(rotation(entry[s+3:s+7])@rotation(reference[0,s+3:s+7]).T).as_rotvec()
    end_delta=np.zeros(3) if orientation_goal is None else Rotation.from_matrix(orientation_goal@rotation(reference[-1,s+3:s+7]).T).as_rotvec()
    for t,fraction in enumerate(progress):path[t,s+3:s+7]=quaternion(Rotation.from_rotvec((1-fraction)*start_delta+fraction*end_delta).as_matrix()@rotation(reference[t,s+3:s+7]))
    other=8-s;path[:,other:other+8]=entry[other:other+8];path[0]=entry
    return normalize(path)

class FeatureMemory:
    def __init__(self,background,calibration):self.background=background;self.calibration=calibration;self.reset()
    def reset(self):self.object=None;self.current=None;self.age=0;self.observations=0;self.source='none';self.contradictions=0;self.valid=False;self.pending=None;self.pending_count=0;self.color_bins=None;self.color_pixels=0;self.initial_handle=None;self.table_pose_valid=False;self.association={'state':'unknown','support_pixels':0}
    def update(self,image,stage,allow_object_update=True):
        self.observations+=1;self.age+=1;self.table_pose_valid=False
        if image is None:self.current=None;self.association={'state':'unknown','support_pixels':0};return None
        f=visual_features(image,self.background);self.current=f
        support=self.calibration.get('object_pixel_support',[10,4500])
        if not support[0]<=f['object_pixels']<=support[1]:f['object_confidence']=0.0
        if self.observations==1 and stage==0:self._initialize_correspondence(image,f)
        if stage>=3:self.association=self._correspondence(image)
        # Once grasped, table geometry is invalidated for fresh control; the grasp-entry record remains explicitly historical.
        if stage==0 and allow_object_update and f['object_confidence']>=self.calibration['object_confidence_min']:
            if self.object is None or self.age>self.calibration['max_geometry_age']:
                self.object=f;self.age=0;self.source='head_current';self.valid=True;self.table_pose_valid=True
            else:
                jump=np.linalg.norm(f['object_center']-self.object['object_center'])
                if jump<=self.calibration['object_jump_pixels']:
                    self.object=f;self.age=0;self.source='head_current';self.valid=True;self.table_pose_valid=True
                elif f['object_confidence']>self.object['object_confidence']+.15:
                    self.object=f;self.age=0;self.source='head_contradiction_corrected';self.valid=True;self.table_pose_valid=True;self.contradictions+=1
                else:
                    self.source='historical_ambiguous';self.contradictions+=1
                    if self.pending is not None and np.linalg.norm(f['object_center']-self.pending['object_center'])<=self.calibration['object_jump_pixels']/2:self.pending_count+=1
                    else:self.pending=f;self.pending_count=1
                    if self.pending_count>=2:self.object=f;self.age=0;self.source='head_consistent_contradiction_corrected';self.valid=True;self.table_pose_valid=True;self.pending=None;self.pending_count=0
        elif self.object is not None:self.source='historical_grasp_geometry' if stage>0 or not allow_object_update else 'historical_occluded'
        return f
    def _initialize_correspondence(self,image,features):
        # Colors already common in robot, table or cabinet are intentionally nondiscriminative.
        hull=features['object_hull']
        if len(hull)<3:return
        mask=np.zeros(image.shape[:2],np.uint8);cv2.fillConvexPoly(mask,np.asarray(hull,np.int32),1)
        bins=(image.astype(np.int32)//32);bins=bins[:,:,0]*64+bins[:,:,1]*8+bins[:,:,2]
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);wood_hue=float(np.median(hsv[10:90,110:205,0]));hue_distance=np.abs(hsv[:,:,0].astype(float)-wood_hue);hue_distance=np.minimum(hue_distance,180-hue_distance);distinctive=(hsv[:,:,1]>100)&(hsv[:,:,2]>90)&(hue_distance>15)
        obj=np.bincount(bins[(mask>0)&distinctive],minlength=512).astype(float);bg=np.bincount(bins[mask==0],minlength=512).astype(float)
        op=(obj+.2)/(obj.sum()+.2*512);bp=(bg+.2)/(bg.sum()+.2*512)
        self.color_bins=(obj>=3)&(op/bp>6)&(bp<.002);self.color_pixels=int(obj[self.color_bins].sum());self.initial_handle=features['handle'].copy();self.wood_hue=wood_hue
    def _correspondence(self,image):
        result={'state':'unknown','support_pixels':0,'distinctive_initial_pixels':self.color_pixels}
        f=self.current
        if not self.calibration.get('deposit_color_enabled',True):return result
        if self.color_bins is None or self.color_pixels<10 or f is None or not np.isfinite(f['drawer_front_y']):return result
        hx=self.initial_handle[0]*image.shape[1];width=self.initial_handle[2]*image.shape[1];left=int(hx-width*.46);right=int(hx+width*.46);top=150;bottom=int(f['drawer_front_y']-3)
        if bottom<=top+4:return result
        bins=(image.astype(np.int32)//32);bins=bins[:,:,0]*64+bins[:,:,1]*8+bins[:,:,2];hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);hd=np.abs(hsv[:,:,0].astype(float)-self.wood_hue);hd=np.minimum(hd,180-hd);eligible=(hsv[:,:,1]>100)&(hsv[:,:,2]>90)&(hd>15);mask=np.zeros(image.shape[:2],np.uint8);mask[top:bottom,max(0,left):min(image.shape[1],right)]=self.color_bins[bins[top:bottom,max(0,left):min(image.shape[1],right)]]&eligible[top:bottom,max(0,left):min(image.shape[1],right)]
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((2,2),np.uint8));n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        if n<=1:return result
        best=1+int(np.argmax(stats[1:,4]));area=int(stats[best,4]);result['support_pixels']=area;result['center_px']=centers[best].tolist();result['interior_roi']=[left,top,right,bottom]
        threshold=max(self.calibration.get('deposit_color_min_pixels',10),self.color_pixels*.015)
        if area>=threshold:result['state']='object_correspondence_in_drawer_region'
        return result
    def summary(self):
        return {'object_source':self.source,'object_age_observations':self.age,'object_reference_valid':self.valid,'table_pose_currently_valid':self.table_pose_valid,'current_detection_confidence':None if self.current is None else self.current['object_confidence'],'contradictions':self.contradictions,'object_correspondence':self.association,'drawer_y':None if self.current is None or not np.isfinite(self.current['drawer_y']) else self.current['drawer_y']}

def model_features(stage,visual,object_visual,state,mode):
    v=object_visual if stage==0 else visual
    if v is None:v=object_visual
    if v is None:raise ValueError('A current initial RGB observation is required')
    scene=np.r_[v['geometry'],v['appearance']] if mode=='appearance' else v['geometry']
    if mode=='robust':scene=v['robust']
    if mode=='robust_appearance':scene=np.r_[v['robust'],v['appearance']]
    if stage==0:return scene
    # Later invocations use their own current visual cabinet and measured entry state.
    measured=[]
    for s in (0,8):measured.extend(state[s:s+3]);measured.extend(rotation(state[s+3:s+7]).reshape(-1));measured.append(state[s+7])
    hist=object_visual['geometry'][2:27] if object_visual is not None else np.zeros(25)
    cabinet=visual['cabinet'] if visual is not None else v['cabinet']
    if mode=='constant':return np.ones(1)
    relative=state[:3]-state[8:11]
    relevant=np.r_[relative,rotation(state[3:7]).reshape(-1)]
    if stage==1:relevant=np.r_[v['handle'],state[8:11]]
    if stage==2:relevant=state[8:11]
    if stage in (3,6):relevant=state[:3]
    if mode=='minimal':return relevant
    if mode=='appearance' and object_visual is not None:return np.r_[relevant,object_visual['appearance']]
    return np.r_[relevant,hist]

class Policy:
    def __init__(self,bundle_dir):
        self.path=Path(bundle_dir);archive=np.load(self.path/'parameters.npz',allow_pickle=False);self.p={key:archive[key] for key in archive.files};self._template_cache={};self.config=json.loads((self.path/'task_structure.json').read_text());self.background=self.p['background'];self.memory=FeatureMemory(self.background,self.config['calibration']);self.reset()
    def reset(self):
        self.memory.reset();self.stage=0;self.plan=None;self.cursor=0;self.issued_count=0;self.last_issued=None;self.history=[];self.evidence=[];self.last_state=None;self.last_prediction=None;self.stall_count=0;self.terminal=False;self.status='uninitialized';self.plans_created=0;self.object_template_index=None;self.registration=None;self.checkpoint=None;self.checkpoint_released=True
    def _ridge_plan(self,stage,state):
        cfg=self.config['controllers'][stage];x=model_features(stage,self.memory.current,self.memory.object,state,cfg['feature_mode'])
        z=(x-self.p[f'mean_{stage}'])/self.p[f'scale_{stage}'];self.support=float(np.sqrt(np.mean(z*z)));z=np.r_[1,z]
        values=(z@self.p[f'coef_{stage}']).reshape(self.config['samples'],26)
        duration=int(round(float(z@self.p[f'duration_{stage}'])));lo,hi=cfg['duration_support'];duration=int(np.clip(duration,lo,hi))
        sampled=np.stack([np.interp(np.linspace(0,1,duration+1),np.linspace(0,1,len(values)),values[:,c]) for c in range(26)],axis=1)
        path=decode_segment(sampled,state);other=8 if cfg['active_arm']=='left' else 0;path[:,other:other+8]=state[other:other+8];path[0]=state
        return path
    def _select_object_reference(self):
        if self.object_template_index is not None:return self.object_template_index
        feature=self.memory.object;hist=feature['histogram'];dist=np.sum((self.p['bank_histograms']-hist)**2,axis=1);order=np.argsort(dist)
        self.support=float(np.sqrt(dist[order[0]]));recipe=self.config['recipe'];supported=bool(dist[order[0]]<=recipe['registration_histogram_support'])
        best=(-np.inf,int(order[0]),0,0.,(0,0))
        if supported:
            canvas=cv2.copyMakeBorder(feature['signal'],64,64,64,64,cv2.BORDER_CONSTANT,value=0);canvas=cv2.resize(canvas,None,fx=.5,fy=.5)
            for idx in order[:recipe['registration_candidates']]:
                idx=int(idx)
                if idx not in self._template_cache:
                    patch=cv2.resize(self.p['bank_patches'][idx],(64,64));self._template_cache[idx]={degree:cv2.warpAffine(patch,cv2.getRotationMatrix2D((32,32),degree,1),(64,64)) for degree in range(-180,180,10)}
                for degree,patch in self._template_cache[idx].items():
                    _,score,_,location=cv2.minMaxLoc(cv2.matchTemplate(canvas,patch,cv2.TM_CCORR_NORMED));objective=score-recipe['registration_histogram_penalty']*dist[idx]
                    if objective>best[0]:best=(objective,idx,degree,score,location)
            _,idx,coarse,_,_=best
            for degree in range(coarse-8,coarse+10,2):
                patch=cv2.resize(self.p['bank_patches'][idx],(64,64));patch=cv2.warpAffine(patch,cv2.getRotationMatrix2D((32,32),degree,1),(64,64));_,score,_,location=cv2.minMaxLoc(cv2.matchTemplate(canvas,patch,cv2.TM_CCORR_NORMED));objective=score-recipe['registration_histogram_penalty']*dist[idx]
                if objective>best[0]:best=(objective,idx,degree,score,location)
        _,idx,degree,score,location=best;self.object_template_index=int(idx);self.registration={'reference_episode_id':int(self.p['bank_episode_ids'][idx]),'pixel_rotation_degrees':int(degree),'appearance_supported':supported,'nearest_histogram_distance':float(dist[order[0]]),'normalized_correlation':float(score),'matched_histogram_distance':float(dist[idx]),'matched_center_px':(np.asarray(location,dtype=float)*2+[0,138]).tolist()}
        return int(idx)
    def _enter(self,stage,state):
        self.stage=stage;self.stage_issued_start=self.issued_count;cfg=self.config['controllers'][stage]
        if cfg['method']=='ridge':path=self._ridge_plan(stage,state)
        elif stage==1:
            current=self.memory.current or self.memory.object;h=current['handle'][0];left=self.p['bank_entries'][:,1,:8]
            costs=((self.p['bank_handles'][:,0]-h)*32)**2+np.sum(((left[:,:3]-state[:3])/.05)**2,axis=1)
            for i in range(len(costs)):costs[i]+=.1*np.arccos(np.clip(abs(np.dot(left[i,3:7],state[3:7])),0,1))**2
            idx=int(np.argmin(costs));reference=resample_actions(self.p['bank_paths'][idx,1],int(self.p['bank_durations'][idx,1])+1);goal=np.r_[1,h]@self.p['handle_goal_coef'];path=warp_trajectory(reference,state,goal,'right');self.support=float(np.sqrt(costs[idx]))
        else:
            idx=self._select_object_reference();reference=resample_actions(self.p['bank_paths'][idx,stage],int(self.p['bank_durations'][idx,stage])+1)
            if stage==0:
                feature=self.memory.object;z=(feature['robust'][:4]-self.p['grasp_xy_mean'])/self.p['grasp_xy_scale'];goal_xy=np.r_[1,z]@self.p['grasp_xy_coef']
                clipped=bool(len(feature['object_hull']) and np.min(np.asarray(feature['object_hull'])[:,0])<=1)
                registration=self.registration;recipe=self.config['recipe']
                use_anchor=registration['appearance_supported'] and (registration['normalized_correlation']>=recipe['registered_xy_correlation_min'] or (clipped and registration['matched_histogram_distance']<=recipe['registered_xy_clipped_histogram_max']))
                if use_anchor:
                    mapping=self.p['image_to_xy'];ref_anchor=np.linalg.solve(mapping[:,:2],self.p['bank_grasp_xyz'][idx,:2]-mapping[:,2]);offset=ref_anchor-self.p['bank_centers'][idx];turn=cv2.getRotationMatrix2D((0,0),registration['pixel_rotation_degrees'],1)[:,:2];pixel=np.asarray(registration['matched_center_px'])+turn@offset;registered_xy=mapping@np.r_[pixel,1];blend=recipe['registered_xy_blend'];goal_xy=(1-blend)*goal_xy+blend*registered_xy
                registration['registered_xy_anchor_used']=bool(use_anchor);goal=np.r_[goal_xy,reference[-1,2]]
                if self.registration['appearance_supported']:
                    yaw=float(self.p['bank_grasp_yaws'][idx])+np.deg2rad(self.registration['pixel_rotation_degrees']);center=float(self.p['grasp_yaw_center']);yaw=center+.5*((2*(yaw-center)+np.pi)%(2*np.pi)-np.pi);source_yaw=float(self.p['bank_grasp_yaws'][idx]);target_rotation=Rotation.from_rotvec([0,0,yaw-source_yaw]).as_matrix()@rotation(reference[-1,3:7])
                else:
                    fallback=self._ridge_plan(0,state);target_rotation=rotation(fallback[-1,3:7]);goal[2]=fallback[-1,2]
                path=warp_trajectory(reference,state,goal,'left',target_rotation)
            elif stage==3:
                path=reference.copy();path[:,:3]+=state[:3]-reference[0,:3]
                relative=rotation(state[3:7])@rotation(reference[0,3:7]).T
                for t in range(len(path)):path[t,3:7]=quaternion(relative@rotation(reference[t,3:7]))
                path[:,8:]=state[8:];path[0]=state
            elif stage in (4,5) and not self.registration['appearance_supported']:path=self._ridge_plan(stage,state)
            elif stage in (4,5):
                goal=state[8:11]+reference[-1,:3]-reference[-1,8:11];path=warp_trajectory(reference,state,goal,'left')
            else:
                path=reference.copy();path[:,:3]+=state[:3]-reference[0,:3];relative=rotation(state[3:7])@rotation(reference[0,3:7]).T
                for t in range(len(path)):path[t,3:7]=quaternion(relative@rotation(reference[t,3:7]))
                path[:,8:]=state[8:];path[0]=state
        self.plan=normalize(path);self.cursor=0;self.plans_created+=1;self.stall_count=0;self.status='executing';self.entry_state=state.copy()
        self.checkpoint=None;self.checkpoint_released=True
        if stage in (0,1):
            grip=7 if stage==0 else 15;closed=np.flatnonzero(self.plan[:,grip]<.98)
            if len(closed):self.checkpoint=max(0,int(closed[0])-1);self.checkpoint_released=False
    def _remaining_indices(self,horizon):
        limit=len(self.plan)-1
        if self.checkpoint is not None and not self.checkpoint_released:limit=min(limit,self.checkpoint)
        return np.minimum(self.cursor+np.arange(1,horizon+1),limit)
    def _attainment(self,state):
        if self.plan is None:return False,{}
        s=0 if self.config['controllers'][self.stage]['active_arm']=='left' else 8;goal=self.plan[-1];pos=float(np.linalg.norm(state[s:s+3]-goal[s:s+3]));ang=float(2*np.arccos(np.clip(abs(np.dot(normalize(state)[s+3:s+7],goal[s+3:s+7])),0,1)));grip=float(abs(state[s+7]-goal[s+7]));cal=self.config['calibration'];ok=pos<=cal['attainment_position_m'] and ang<=cal['attainment_rotation_rad'] and grip<=cal['attainment_gripper'];return ok,{'position_error_m':pos,'rotation_error_rad':ang,'gripper_error':grip}
    def _effect(self,state):
        f=self.memory.current;cal=self.config['calibration'];result='unknown';detail={}
        if self.stage==0 and f is not None and self.memory.object is not None:
            # Closing at the demonstrated object-relative grasp configuration supports contact; possession is not certified until visible lift.
            result='grasp_geometry_supported' if state[7]<cal['closed_grip_max'] else 'gripper_not_closed'
        elif self.stage==2 and f is not None and np.isfinite(f['drawer_y']):
            if f['drawer_y']>=cal['drawer_open_y']:result='drawer_open_visible'
            elif f['drawer_y']<=cal['drawer_closed_y']:result='drawer_closed_visible'
            detail['front_lower_edge_y']=f['drawer_y']
        elif self.stage==3:
            lift=float(state[2]-self.entry_state[2]);result='lift_geometry_supported' if lift>=cal['lift_min_m'] and state[7]<cal['closed_grip_max'] else 'unknown';detail['measured_lift_m']=lift
        elif self.stage==6:
            result='release_geometry_supported' if state[7]>=cal['open_grip_min'] else 'gripper_not_open'
            association=self.memory.association
            detail['object_in_drawer']=association['state']
            if state[7]>=cal['open_grip_min'] and association['state']=='object_correspondence_in_drawer_region':result='released_object_correspondence_in_drawer'
            elif association['state']=='object_correspondence_at_source':result='object_remains_at_source_visible'
        return {'skill':STAGES[self.stage],'effect':result,**detail}
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('Current measured RAW16 robot_state is required')
        state=normalize(state);self.last_state=state.copy();self.memory.update(getattr(observation,'rgb',None),self.stage,allow_object_update=(self.plan is None or (self.stage==0 and self.cursor==0)))
        if self.plan is None:
            if self.memory.object is None:
                self.status='awaiting_supported_initial_geometry';self.last_prediction=np.repeat(state[None],horizon,axis=0);return np.ascontiguousarray(self.last_prediction,dtype=np.float32)
            self._enter(0,state)
        if self.checkpoint is not None and not self.checkpoint_released and self.cursor>=self.checkpoint:
            arm=0 if self.stage==0 else 8;goal=self.plan[self.checkpoint];pos=np.linalg.norm(state[arm:arm+3]-goal[arm:arm+3]);ang=2*np.arccos(np.clip(abs(np.dot(state[arm+3:arm+7],goal[arm+3:arm+7])),0,1));cal=self.config['calibration']
            if pos<=cal['attainment_position_m'] and ang<=cal['attainment_rotation_rad']:self.checkpoint_released=True;self.status='executing'
            else:self.status='waiting_for_measured_preclosure_pose'
        if self.cursor>=len(self.plan)-1 and not self.terminal:
            attained,err=self._attainment(state);effect=self._effect(state)
            if not attained:
                self.status='continuing_endpoint_until_measured_attainment';self.stall_count+=1
                if self.issued_count-self.stage_issued_start>2*self.config['controllers'][self.stage]['duration_support'][1]:self.status='unsupported_tracking_waiting_for_reliable_attainment'
            elif self.stage==2 and effect['effect']=='drawer_closed_visible':
                self.status='drawer_effect_unconfirmed_closed';self.stall_count+=1
                if self.issued_count-self.stage_issued_start>2*self.config['controllers'][self.stage]['duration_support'][1]:self.status='unsupported_contact_waiting_for_reliable_effect'
            else:
                self.evidence.append({**effect,**err,'issued_count':self.issued_count,'attainment':True})
                if self.stage==len(STAGES)-1:self.terminal=True;self.status='terminal_'+effect['effect']
                else:self._enter(self.stage+1,state)
        indices=self._remaining_indices(horizon);out=normalize(self.plan[indices]);self.last_prediction=out.copy();return np.ascontiguousarray(out,dtype=np.float32)
    def on_action_issued(self,action):
        action=normalize(action);self.last_issued=action.copy();self.history.append(action.copy());self.history=self.history[-64:];self.issued_count+=1
        if self.plan is not None:
            limit=len(self.plan)-1 if self.checkpoint_released or self.checkpoint is None else self.checkpoint
            if self.cursor<limit:self.cursor+=1
    def get_debug_state(self):
        return {'skill':STAGES[self.stage],'skill_index':self.stage,'status':self.status,'issued_count':self.issued_count,'skill_issued_progress':self.cursor,'skill_length':None if self.plan is None else len(self.plan)-1,'plans_created':self.plans_created,'prediction_does_not_advance':True,'stall_observations':self.stall_count,'support_standardized_rms':getattr(self,'support',None),'feature_state':self.memory.summary(),'boundary_evidence':self.evidence[-7:],'terminal':self.terminal,'preclosure_checkpoint':self.checkpoint,'preclosure_checkpoint_released':self.checkpoint_released,'object_registration':self.registration}

def load_policy(bundle_dir):return Policy(bundle_dir)
