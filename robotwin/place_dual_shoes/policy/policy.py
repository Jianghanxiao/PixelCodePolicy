"""Classical correspondence and compatible bimanual demonstration skill plans.

All geometry and motion parameters are fitted from authorized measured records.
No simulator, task API, neural model, or external service is used.
"""
from pathlib import Path
import json
from collections import deque
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

class PolicyStopped(RuntimeError):
    """Diagnosed bounded stop; reset is required before another episode."""


PHASES = ['approach', 'close', 'lift', 'left_transfer', 'left_release',
          'right_transfer_left_return', 'right_release', 'settle']


def rotation(q):
    q=np.asarray(q,dtype=float)
    return Rotation.from_quat(np.concatenate([q[...,1:],q[...,:1]],axis=-1))


def quaternion(r):
    q=r.as_quat()
    return np.concatenate([q[...,-1:],q[...,:3]],axis=-1)


def sanitize(a):
    a=np.array(a,dtype=np.float64,copy=True)
    for o in (0,8):
        q=a[...,o+3:o+7]
        norm=np.linalg.norm(q,axis=-1,keepdims=True)
        if np.any(norm<1e-10): raise ValueError('Zero output quaternion')
        a[...,o+3:o+7]=q/norm
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    if not np.isfinite(a).all():raise ValueError('Nonfinite action')
    return a.astype(np.float32)


def interpolate(a, times):
    a=np.asarray(a,dtype=float);times=np.clip(np.asarray(times),0,len(a)-1)
    low=np.floor(times).astype(int);hi=np.minimum(low+1,len(a)-1)
    frac=times-low
    out=a[low]*(1-frac[:,None])+a[hi]*frac[:,None]
    for off in (3,11):
        qa=a[low,off:off+4];qb=a[hi,off:off+4].copy()
        qb[np.sum(qa*qb,axis=1)<0]*=-1
        out[:,off:off+4]=qa*(1-frac[:,None])+qb*frac[:,None]
    return sanitize(out)


def components(rgb,side,threshold=220):
    """Foreground alternatives were compared on fit/development records.

    Side windows and target exclusion are measured image support, not object IDs.
    Geometry is deliberately not trusted after finger/object interaction.
    """
    if rgb is None:return []
    h,w=rgb.shape[:2]
    if (h,w)!=(240,320):rgb=cv2.resize(rgb,(320,240))
    x0,x1=(2,108) if side==0 else (225,319)
    y0,y1=78,211;roi=rgb[y0:y1,x0:x1]
    gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY)
    value=np.max(roi,axis=2)
    mask=((gray<threshold)&(value>45)).astype(np.uint8)*255
    gy,gx=np.mgrid[y0:y1,x0:x1]
    target=(gy>=137)&(gx>=109-.1*(gy-140))&(gx<=242+.12*(gy-140))
    mask[target]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for c in contours:
        area=cv2.contourArea(c)
        x,y,bw,bh=cv2.boundingRect(c)
        if not 180<area<5000 or bw<11 or bh<12:continue
        filled=np.zeros(mask.shape,np.uint8);cv2.drawContours(filled,[c],-1,255,-1)
        yy,xx=np.where(filled>0);pts=np.c_[xx,yy].astype(float)
        center=pts.mean(axis=0);ev,v=np.linalg.eigh(np.cov(pts.T));axis=v[:,np.argmax(ev)]
        theta=np.arctan2(axis[1],axis[0])
        f=np.r_[center+[x0,y0],np.cos(2*theta),np.sin(2*theta),np.sqrt(ev.max()),np.sqrt(ev.min()),area,bw,bh,np.mean(roi[filled>0],axis=0),np.quantile(gray[filled>0],[.1,.5,.9])]
        result.append({'features':f,'contour':c+np.array([[[x0,y0]]]),'area':area,'edge_touch':bool(x==0 or y==0 or x+bw==x1-x0 or y+bh==y1-y0)})
    result=sorted(result,key=lambda a:-a['area'])
    for obj in result[:1]:
        center=obj['features'][:2]
        M=np.array([[2/3,0,32-(2/3)*center[0]],[0,2/3,32-(2/3)*center[1]]])
        raw=cv2.warpAffine(rgb,M,(64,64),borderValue=(255,255,255))
        full=np.zeros((240,320),np.uint8);cv2.drawContours(full,[obj['contour']],-1,255,-1)
        obj['patch']=raw
        obj['patch_mask']=cv2.warpAffine(full,M,(64,64))
    return result


def image_features(rgb,threshold=220):
    features=[];objects=[]
    for side in (0,1):
        cc=components(rgb,side,threshold)
        obj=cc[0] if cc else None
        features.append(obj['features'] if obj else np.full(15,np.nan))
        objects.append(obj)
    return np.r_[features[0],features[1]],objects


def local_descriptors(rgb,objects=None):
    if rgb is None:return [(np.zeros((0,2),np.float32),np.zeros((0,128),np.float32))]*2
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    sift=cv2.SIFT_create(nfeatures=350,contrastThreshold=.015,edgeThreshold=15,sigma=1)
    out=[]
    for side in (0,1):
        obj=objects[side] if objects else None
        mask=None
        if objects is not None:
            mask=np.zeros_like(gray)
            if obj:cv2.drawContours(mask,[obj['contour']],-1,255,-1)
            mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
        if mask is None:
            pts,desc=sift.detectAndCompute(gray,None);offset=np.zeros(2)
        elif np.any(mask):
            yy,xx=np.where(mask>0);x0=max(0,int(xx.min())-6);x1=min(gray.shape[1],int(xx.max())+7);y0=max(0,int(yy.min())-6);y1=min(gray.shape[0],int(yy.max())+7)
            pts,desc=sift.detectAndCompute(gray[y0:y1,x0:x1],mask[y0:y1,x0:x1]);offset=np.array([x0,y0])
        else:pts=[];desc=None;offset=np.zeros(2)
        xy=np.array([p.pt for p in pts],np.float32).reshape(-1,2)+offset
        out.append((xy.astype(np.float32),desc if desc is not None else np.zeros((0,128),np.float32)))
        if objects is None:break
    return out


def correspond(source,target,ratio=.8,min_inliers=4):
    xy,d=source;uv,e=target
    if len(d)<4 or len(e)<4:return None
    matches=cv2.BFMatcher().knnMatch(np.asarray(d,np.float32),np.asarray(e,np.float32),k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance]
    if len(good)<4:return None
    p=np.array([xy[m.queryIdx] for m in good]);q=np.array([uv[m.trainIdx] for m in good])
    cv2.setRNGSeed(1729)
    A,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.2,maxIters=1500,confidence=.99)
    if A is None:return None
    inside=mask[:,0].astype(bool);n=int(inside.sum());scale=float(np.linalg.norm(A[:,0]))
    if n<min_inliers or not .75<scale<1.3:return None
    error=float(np.mean(np.linalg.norm(p[inside]@A[:,:2].T+A[:,2]-q[inside],axis=1)))
    angle=float(np.arctan2(A[1,0],A[0,0]))
    score=n-2*error-.4*abs(angle)-8*abs(np.log(scale))
    return {'affine':A,'inliers':n,'error':error,'angle':angle,'scale':scale,'score':score}


def dense_correspondence(source_patch,source_mask,target_patch,source_center,target_center):
    """Masked color template alignment resolves directed orientation at low texture.

    This compact classical template is fitted only from the selected donor shoe.
    Its dense score is validated against held-out measured grasp geometry.
    """
    if target_patch is None:return None
    query=cv2.copyMakeBorder(target_patch,24,24,24,24,cv2.BORDER_CONSTANT,value=(255,255,255))
    best=None
    for angle_deg in range(-180,180,10):
        R=cv2.getRotationMatrix2D((32,32),angle_deg,1)
        patch=cv2.warpAffine(source_patch,R,(64,64),borderValue=(255,255,255))
        mask=cv2.warpAffine(source_mask,R,(64,64))
        mask=(mask>180).astype(np.uint8)*255
        if np.count_nonzero(mask)<80:continue
        cost=cv2.matchTemplate(query,patch,cv2.TM_SQDIFF_NORMED,mask=mask)
        cost=np.where(np.isfinite(cost),cost,np.inf)
        iy,ix=np.unravel_index(np.argmin(cost),cost.shape)
        score=float(cost[iy,ix])
        if best is None or score<best['error']:
            # OpenCV positive angle rotates image coordinates clockwise in matrix form.
            linear=R[:,:2]
            shift=(np.array([ix,iy])-24)*1.5
            A=np.c_[linear,np.asarray(target_center)+shift-linear@np.asarray(source_center)]
            best={'affine':A,'error':score,'angle':float(np.arctan2(linear[1,0],linear[0,0])),'score':-score,'inliers':0,'source':'masked_color_template'}
    return best


def phase_bounds(states):
    """Interaction anchors use measured aperture events and lift plateau evidence."""
    s=np.asarray(states)
    start=int(np.flatnonzero(s[:,7]<.99)[0])
    closed=int(np.flatnonzero(s[:,7]<.01)[0])
    left_start=int(np.flatnonzero((np.arange(len(s))>closed)&(s[:,7]>.01))[0])
    left_end=int(np.flatnonzero((np.arange(len(s))>left_start)&(s[:,7]>.99))[0])
    right_start=int(np.flatnonzero((np.arange(len(s))>closed)&(s[:,15]>.01))[0])
    right_end=int(np.flatnonzero((np.arange(len(s))>right_start)&(s[:,15]>.99))[0])
    candidate=np.flatnonzero((np.arange(len(s))>closed)&(s[:,2]-s[closed,2]>.14)&(s[:,10]-s[closed,10]>.14))
    lift=int(candidate[0]) if len(candidate) else min(closed+21,left_start-1)
    return np.array([0,start,closed,lift,left_start,left_end,right_start,right_end,len(s)-1],int)


def ridge_predict(features,params,prefix='reg'):
    f=np.asarray(features);mu=params[prefix+'_mu'];sd=params[prefix+'_sd']
    f=np.where(np.isfinite(f),f,mu)
    return np.r_[1,(f-mu)/sd]@params[prefix+'_coef']


def scene_plan(features,objects,descriptors,p,method='correspondence'):
    """Choose one bimanual donor, then keep its grasp/path mode throughout."""
    z=(np.where(np.isfinite(features),features,p['feature_mu'])-p['feature_mu'])/p['feature_sd']
    distance=np.mean((p['initial_feature_z']-z)**2,axis=1)
    candidate_matches=[];scores=[]
    for i in range(len(p['episode_ids'])):
        mm=[]
        for side in (0,1):
            n=int(p['kp_count'][i,side]);src=(p['kp_xy'][i,side,:n],p['kp_desc'][i,side,:n])
            mm.append(correspond(src,descriptors[side]))
        candidate_matches.append(mm)
        scores.append(sum(max(0,m['score']) for m in mm if m)-.12*distance[i])
    if method=='appearance':donor=int(np.argmin(distance))
    elif method=='mean':donor=int(p['medoid_index'])
    else:donor=int(np.argmax(scores)) if max(scores)>p['match_min_score'] else int(np.argmin(distance))
    grasp_prediction=ridge_predict(features,p).reshape(2,3)
    shifts=[];yaws=[];flips=[];evidence=[]
    for side in (0,1):
        base=p['grasp'][donor,side];P=p['camera'][side];B=P[:,:2]
        match=candidate_matches[donor][side]
        strong=match is not None and match['inliers']>=p['match_min_inliers'] and match['error']<=p['match_max_error']
        dense=None
        if not strong and objects[side] is not None:
            dense=dense_correspondence(p['shoe_patch'][donor,side],p['shoe_mask'][donor,side],objects[side].get('patch'),p['initial_features'][donor,side*15:side*15+2],features[side*15:side*15+2])
        dense_supported=dense is not None and dense['error']<float(p['dense_max_error'])
        if strong:
            A=match['affine'];source='sift_ransac'
        elif dense_supported:
            A=dense['affine'];source='masked_color_template' 
        else:
            bf=p['initial_features'][donor,side*15:(side+1)*15]
            qf=features[side*15:(side+1)*15]
            if np.isfinite(qf[:4]).all():
                angle=.5*np.arctan2(qf[3]*bf[2]-qf[2]*bf[3],qf[2]*bf[2]+qf[3]*bf[3])
                R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                A=np.c_[R,qf[:2]-R@bf[:2]];source='contour_axis_fallback'
            else:A=np.c_[np.eye(2),np.zeros(2)];source='missing_geometry_fallback'
        pix=P@np.r_[base[:3],1]
        dp=np.linalg.solve(B,A[:,:2]@pix+A[:,2]-pix)
        shift=np.r_[dp,0.]
        # Descriptor support selects an asset-specific height; missing identity uses regression.
        if not strong and not dense_supported:
            shift=grasp_prediction[side]-base[:3]
        M=np.linalg.solve(B,A[:,:2]@B)
        yaw=float(np.arctan2(M[1,0]-M[0,1],M[0,0]+M[1,1]))
        R0=Rotation.from_rotvec([0,0,yaw])*rotation(base[3:7])
        fliprot=Rotation.from_rotvec([np.pi,0,0])
        ref=rotation(p['grasp_reference'][side])
        flip=bool((ref.inv()*R0*fliprot).magnitude()<(ref.inv()*R0).magnitude())
        shifts.append(shift);yaws.append(yaw);flips.append(flip)
        evidence.append({'source':source,'match_inliers':0 if match is None else int(match['inliers']),'reprojection_px':None if match is None else float(match['error']),'identity_supported':bool(strong or dense_supported),'dense_error':None if dense is None else float(dense['error'])})
    return {'donor':donor,'donor_episode_id':int(p['episode_ids'][donor]),'shifts':np.array(shifts),'yaws':np.array(yaws),'flips':np.array(flips),'evidence':evidence,'score':float(scores[donor]),'feature_distance':float(distance[donor])}


def smooth(t):return t*t*(3-2*t)


def adaptation_weights(phase,side,t):
    t=smooth(t)
    if phase==0:return t,t,t
    if side==0:
        if phase<=2:return np.ones_like(t),np.ones_like(t),np.ones_like(t)
        if phase==3:return 1-t,1-t,np.ones_like(t)
        if phase==4:return np.zeros_like(t),np.zeros_like(t),np.ones_like(t)
        return np.zeros_like(t),np.zeros_like(t),(1-t if phase==5 else np.zeros_like(t))
    if phase<=4:return np.ones_like(t),np.ones_like(t),np.ones_like(t)
    if phase==5:return 1-t,1-t,np.ones_like(t)
    return np.zeros_like(t),np.zeros_like(t),np.ones_like(t)


def make_phase(p,scene,phase,state=None,method='correspondence'):
    donor=scene['donor'];duration=int(p['durations'][donor,phase])
    duration=max(1,duration)
    t=np.linspace(0,1,duration+1)
    plan=interpolate(p['trajectories'][donor,phase],t*(p['trajectories'].shape[2]-1))
    if method!='mean':
        for side,off in enumerate((0,8)):
            wp,wy,wf=adaptation_weights(phase,side,t)
            plan[:,off:off+3]+=wp[:,None]*scene['shifts'][side]
            base=rotation(plan[:,off+3:off+7])
            world=Rotation.from_rotvec(np.c_[np.zeros((len(t),2)),wy*scene['yaws'][side]])
            local=Rotation.from_rotvec(np.c_[wf*np.pi*scene['flips'][side],np.zeros((len(t),2))])
            plan[:,off+3:off+7]=quaternion(world*base*local)
    if phase==0 and method!='mean':
        for side,off in enumerate((0,8)):
            goal=plan[-1,off:off+3].copy()
            z=(goal-p['approach_goal_mu'][side])/p['approach_goal_sd'][side]
            fitted=(np.r_[1,z]@p['approach_xyz_coef'][side]).reshape(101,3)
            xyz=np.column_stack([np.interp(t,np.linspace(0,1,101),fitted[:,axis]) for axis in range(3)])
            xyz+=smooth(t)[:,None]*(goal-xyz[-1])
            plan[:,off:off+3]=xyz
            target=rotation(plan[-1,off+3:off+7]);start=rotation(plan[0,off+3:off+7])
            rv=(start.inv()*target).as_rotvec()
            progress=np.interp(t,np.linspace(0,1,p['approach_rotation_progress'].shape[1]),p['approach_rotation_progress'][side])
            plan[:,off+3:off+7]=quaternion(start*Rotation.from_rotvec(progress[:,None]*rv))
    if state is not None:
        state=sanitize(np.asarray(state)[None])[0]
        # The entry state is a measurement, never a previously issued target.
        for side,off in enumerate((0,8)):
            constant=(side==1 and phase in (2,3,4))
            w=np.ones_like(t) if constant else 1-smooth(t)
            delta=state[off:off+3]-plan[0,off:off+3]
            plan[:,off:off+3]+=w[:,None]*delta
            dq=rotation(state[off+3:off+7])*rotation(plan[0,off+3:off+7]).inv()
            plan[:,off+3:off+7]=quaternion(Rotation.from_rotvec(w[:,None]*dq.as_rotvec())*rotation(plan[:,off+3:off+7]))
            plan[0,off+7]=state[off+7]
    return sanitize(plan)


class Policy:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir)
        with np.load(self.bundle_dir/'parameters.npz',allow_pickle=False) as a:self.p={k:a[k] for k in a.files}
        self.reset()

    def reset(self):
        self.phase=0;self.plan=None;self.cursor=0;self.attained_cursor=0;self.issued=deque(maxlen=64);self.issued_total=0;self.scene=None
        self.feature_state={'objects':[],'decisions':0};self.initial_descriptors=None
        self.observation_count=0;self.last_measured=None;self.effects={}
        self.completion='in_progress';self.progress_error=None;self.pending=None
        self.last_boundary_error=None;self.boundary_progress=deque(maxlen=16)
        self.stop_reason=None;self.waiting=False;self.wait_issued=0;self.last_improvement_issued=0;self.best_boundary_error=float('inf');self.phase_issued=0
        self.latest_precontact_geometry=None;self.entry_update_count=0

    def _features(self,rgb,measured):
        self.observation_count+=1
        f,obj=image_features(rgb)
        if self.scene is None:
            desc=local_descriptors(rgb,obj)
            self.scene=scene_plan(f,obj,desc,self.p)
            self.initial_descriptors=desc
            self.initial_features=f.copy()
            self.latest_precontact_geometry=f.copy()
            self.feature_state['objects']=[{'geometry':None if o is None else o['features'][:6].tolist(),'source':'initial_contour','age':0,'confidence':'supported' if o else 'unknown','valid':bool(o),'interaction':'ungrasped'} for o in obj]
        else:
            for side,record in enumerate(self.feature_state['objects']):
                record['age']+=1
                if 'correspondence' in record:record['correspondence']['age']+=1
                if 'current_geometry' in record:record['current_geometry']['age']+=1
                # Reobserve stationary ungrasped geometry only before closing.
                if self.phase==0 and obj[side] is not None:
                    new=obj[side]['features'][:6]
                    old=np.array(record['geometry']) if record['geometry'] is not None else None
                    consistent=old is None or np.linalg.norm(new[:2]-old[:2])<=float(self.p['feature_update_px'])
                    record['candidate_source']='current_contour';record['candidate_consistent']=bool(consistent)
                    if consistent:
                        record.update(geometry=new.tolist(),source='current_contour',age=0,confidence='supported',valid=True)
                        self.latest_precontact_geometry[side*15:side*15+6]=new
                    else:
                        record['confidence']='ambiguous_preserved'
                if self.phase>=1:
                    record['interaction']='held_or_released'
                    record['valid']=False
                    record['confidence']='historical_geometry_only'
        self.feature_state['decisions']=self.observation_count
        self.feature_state['measured_robot_state']=measured.tolist()
        return f,obj

    def _verify(self,rgb,phase,measured):
        effects={}
        if rgb is None:return {'effect':'unknown','reason':'no_rgb'}
        full=local_descriptors(rgb,None)[0]
        for side in (0,1):
            m=correspond(self.initial_descriptors[side],full,min_inliers=int(self.p['verification_min_inliers']))
            name='left' if side==0 else 'right'
            if m is None or m['error']>float(self.p['match_max_error']):
                effects[name]={'effect':'unknown','reason':'no_reliable_identity_correspondence'};continue
            initial=self.initial_features[side*15:side*15+2]
            center=m['affine'][:,:2]@initial+m['affine'][:,2]
            # Fixed camera target support was fitted from initial box boundaries.
            box=self.p['target_bounds'];inside=bool(box[0]<=center[0]<=box[2] and box[1]<=center[1]<=box[3])
            displacement=float(np.linalg.norm(center-initial))
            released=(side==0 and phase>=4) or (side==1 and phase>=6)
            if released and inside:effect='placed_visual_support'
            elif released and displacement<float(self.p['stationary_px']) and m['inliers']>=8:effect='contradicted_stationary_source'
            elif not released and phase>=2 and displacement>float(self.p['stationary_px']):effect='transport_visual_support'
            else:effect='unknown'
            effects[name]={'effect':effect,'center_px':center.tolist(),'inliers':int(m['inliers']),'residual_px':float(m['error']),'inside_target':inside,'source':'current_sift_ransac','age':0}
            self.feature_state['objects'][side]['correspondence']=dict(effects[name])
            self.feature_state['objects'][side]['current_geometry']={'center_px':center.tolist(),'source':'current_sift_ransac','age':0,'valid':True,'control_eligible':False,'reason':'postinteraction image geometry has no calibrated depth'}
            if effect=='contradicted_stationary_source':self.feature_state['objects'][side]['interaction']='contradicted_transport'
        # The pair is visually similar. The same matched instance cannot certify two placements.
        left=effects.get('left',{});right=effects.get('right',{})
        if left.get('effect')=='placed_visual_support' and right.get('effect')=='placed_visual_support':
            if np.linalg.norm(np.array(left['center_px'])-right['center_px'])<float(self.p['pair_separation_px']):
                left['effect']=right['effect']='unknown'
                left['reason']=right['reason']='ambiguous_pair_correspondence'
        return effects

    def _invoke(self,phase,measured):
        # Only pre-contact planar geometry has supported visual-to-robot calibration.
        # Consume accepted geometry once, at closure entry; donor/local grasp mode stay fixed.
        if phase==1 and self.latest_precontact_geometry is not None:
            shift=[]
            for side in (0,1):
                f=self.latest_precontact_geometry[side*15:side*15+2]
                old=self.initial_features[side*15:side*15+2]
                delta=np.zeros(3)
                if np.isfinite(f).all() and np.isfinite(old).all():
                    delta[:2]=np.linalg.solve(self.p['camera'][side,:,:2],f-old)
                shift.append(delta)
            self.scene['shifts']=self.scene['shifts']+np.array(shift)
            self.scene['entry_visual_correction_m']=np.array(shift).tolist()
            self.entry_update_count+=1
        self.plan=make_phase(self.p,self.scene,phase,measured)
        self.cursor=0;self.attained_cursor=0;self.phase_issued=0
        self.waiting=False;self.wait_issued=0;self.last_improvement_issued=0;self.best_boundary_error=float('inf')

    def _stop(self,reason):
        self.stop_reason=reason;self.completion=reason
        raise PolicyStopped(reason)

    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive horizon required')
        if self.stop_reason is not None:raise PolicyStopped(self.stop_reason)
        raw=observation.robot_state
        if raw is None:raise ValueError('Current measured robot_state is required')
        measured=sanitize(np.asarray(raw)[None])[0]
        if observation.rgb is None:raise ValueError('Current RGB is required')
        self._features(observation.rgb,measured)
        self.last_measured=measured.copy()
        if self.plan is None:
            self._invoke(self.phase,measured)
        issued_prefix=self.plan[:self.cursor+1]
        position_distance=np.sum((issued_prefix[:,[0,1,2,8,9,10]]-measured[[0,1,2,8,9,10]])**2,axis=1)
        orientation_distance=sum((rotation(issued_prefix[:,off:off+4]).inv()*rotation(measured[off:off+4])).magnitude()**2 for off in (3,11))
        nearest=int(np.argmin(position_distance+.0004*orientation_distance))
        self.attained_cursor=max(self.attained_cursor,nearest)
        if self.cursor>=len(self.plan)-1:
            terminal=self.plan[-1]
            per_arm=np.linalg.norm((measured-terminal)[[0,1,2,8,9,10]].reshape(2,3),axis=1)
            self.last_boundary_error=float(per_arm.max())
            self.effects=self._verify(observation.rgb,self.phase,measured)
            orientation=np.array([float((rotation(measured[off:off+4]).inv()*rotation(terminal[off:off+4])).magnitude()) for off in (3,11)])
            aperture=np.abs(measured[[7,15]]-terminal[[7,15]])
            ot=float(self.p['orientation_tolerance_rad'][self.phase]);gt=float(self.p['aperture_tolerance'][self.phase])
            score=max(float(per_arm.max())/float(self.p['attainment_tolerance_m']),float(orientation.max())/ot,float(aperture.max())/gt)
            self.feature_state['boundary_attainment']={'position_m':per_arm.tolist(),'orientation_rad':orientation.tolist(),'aperture_error':aperture.tolist(),'normalized_error':score}
            if score>1:
                self.waiting=True;self.completion='continuing_unattained_motion'
                if score<self.best_boundary_error-.05:
                    self.best_boundary_error=score;self.last_improvement_issued=self.wait_issued
                budget=int(self.p['no_progress_budget_rows'][self.phase])
                if self.wait_issued-self.last_improvement_issued>=budget or self.wait_issued>=2*budget:
                    self._stop('unsupported_stalled_execution')
                result=np.repeat(self.plan[-1:],horizon,axis=0)
                self.pending=result.copy();return sanitize(result)
            self.waiting=False
            critical=['left'] if self.phase==4 else (['left','right'] if self.phase>=6 else [])
            if any(self.effects.get(a,{}).get('effect')=='contradicted_stationary_source' for a in critical):
                self._stop('unsupported_task_effect_contradiction')
            self.boundary_progress.append({'phase':self.phase,'measured_error_m':float(per_arm.max()),'orientation_error_rad':orientation.tolist(),'aperture_error':aperture.tolist(),'effects':self.effects})
            if self.phase<7:
                self.phase+=1;self._invoke(self.phase,measured);self.completion='in_progress'
            else:
                labels=[self.effects.get(a,{}).get('effect','unknown') for a in ('left','right')]
                self.completion='visually_supported_complete' if all(x=='placed_visual_support' for x in labels) else 'terminal_effect_unknown'
                # Return one terminal chunk, then explicitly stop on another decision.
                self.stop_reason=self.completion
                return sanitize(np.repeat(self.plan[-1:],horizon,axis=0))
        idx=np.minimum(self.cursor+np.arange(1,horizon+1),len(self.plan)-1)
        result=sanitize(self.plan[idx]);self.pending=result.copy()
        return result

    def on_action_issued(self,action):
        action=np.asarray(action)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError("Issued action must be finite RAW16")
        # Acceptance is recorded separately from physical attainment.
        self.issued.append(action.copy());self.issued_total+=1;self.phase_issued+=1
        if self.waiting:self.wait_issued+=1
        if self.issued_total>int(self.p['episode_budget_rows']):self.stop_reason='unsupported_episode_budget'
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan)-1)

    def get_debug_state(self):
        return {'skill':PHASES[self.phase],'skill_index':self.phase,'issued_in_skill':self.cursor,'estimated_measured_attained_in_skill':self.attained_cursor,'planned_skill_actions':None if self.plan is None else len(self.plan)-1,'issued_total':self.issued_total,'issued_history_rows':len(self.issued),'stop_reason':self.stop_reason,'wait_issued_rows':self.wait_issued,'entry_visual_update_count':self.entry_update_count,'donor_episode_id':None if self.scene is None else self.scene['donor_episode_id'],'scene_evidence':None if self.scene is None else self.scene['evidence'],'feature_state':self.feature_state,'task_effects':self.effects,'completion':self.completion,'measured_boundary_position_error_m':self.last_boundary_error,'retry_policy':'No demonstrated failure/retry examples; unfinished phases continue without restarting.'}


def load_policy(bundle_dir):return Policy(bundle_dir)
