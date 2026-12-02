"""Interpretable RGB geometry and measured-entry skill policy (source-only)."""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation, Slerp

SKILLS = ('approach', 'insert', 'close_settle', 'lift', 'turn_transport', 'setdown', 'release')

def rot(q):
    q=np.asarray(q,float);return Rotation.from_quat(q[..., [1,2,3,0]])
def quat(r):
    return r.as_quat()[..., [3,0,1,2]]
def normalized(a):
    a=np.asarray(a,float).copy()
    for b in (0,8):
        a[...,b+3:b+7]/=np.linalg.norm(a[...,b+3:b+7],axis=-1,keepdims=True)
        a[...,b+7]=np.clip(a[...,b+7],0,1)
    return a

def image_features(rgb, background, family=None):
    """Explicit residual components, material moments, and a robust upper edge.

    No learned image embedding. All masks/geometry operate on original RGB.
    A later occluding robot is rejected by the causal feature update, not tracked
    as if it were the original stand.
    """
    im=np.asarray(rgb,np.uint8)
    if im.shape != background.shape:return None
    d=np.max(abs(im.astype(float)-background),axis=2)
    m=(d>28).astype(np.uint8);m[:40]=0
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,l,st,cent=cv2.connectedComponentsWithStats(m)
    valid=[j for j in range(1,n) if st[j,4]>=20]
    if not valid:return None
    j=max(valid,key=lambda k:st[k,4]);mask=l==j;y,x=np.where(mask)
    if len(x)<20:return None
    x0,y0,w,h=st[j,:4];base=np.array([x.mean(),y.mean()])
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    sat=im.max(2).astype(float)-im.min(2).astype(float)
    arrays=[];classification=[]
    for mm in [mask,mask&(sat>25),mask&(gray<100),mask&(gray<150),mask&(gray<190),mask&(d>60),mask&(d>90),mask&(gray>205)&(d>20)]:
        yy,xx=np.where(mm)
        if len(xx)<5:xx=x;yy=y
        xy=np.c_[xx,yy];cov=np.cov(xy.T);ev,vec=np.linalg.eigh(cov);u=vec[:,-1]
        theta=np.arctan2(u[1],u[0]);stats=[(xx.mean()-base[0])/30,(yy.mean()-base[1])/30,np.sqrt(max(0,ev[0]))/30,np.sqrt(max(0,ev[1]))/30,np.cos(2*theta),np.sin(2*theta),len(xx)/len(x)]
        stats+=((np.quantile(xx,[0,.1,.25,.5,.75,.9,1])-base[0])/30).tolist()
        stats+=((np.quantile(yy,[0,.1,.25,.5,.75,.9,1])-base[1])/30).tolist()
        arrays.append(stats);classification+=stats[2:7]
    result={'center':base,'bbox':np.array([x0,y0,w,h]),'area':int(len(x)),'classification':np.array(classification),'material_stats':np.array(arrays)}
    if family is None:return result
    # A second threshold preserves the upper silhouette with less shadow support.
    mm=(d>22).astype(np.uint8);mm[:40]=0;mm[:,:2]=0;mm[:,-2:]=0
    mm=cv2.morphologyEx(mm,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    nn,ll,ss,cc=cv2.connectedComponentsWithStats(mm)
    if nn<2:return None
    jj=max(range(1,nn),key=lambda k:ss[k,4]);mm=ll==jj;ww=ss[jj,2]
    if family==0:mm&=sat>25
    elif family in (1,2):mm&=gray<130
    mm=cv2.morphologyEx(mm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(bool)
    xx=np.flatnonzero(mm.any(0))
    if len(xx)<8:return None
    yy=np.array([np.flatnonzero(mm[:,k])[0] for k in xx]);best=None
    # For tan material a foreshortened side can dominate the upper envelope.
    # Require its diagonal sign to agree with the independent full material
    # covariance, whose sign remains stable across the observed tan variants.
    material_angle=.5*np.arctan2(result['material_stats'][1,5],result['material_stats'][1,4])
    required_sign=np.sign(material_angle) if family==0 and abs(material_angle)>.12 else 0
    for ia in range(len(xx)):
        for ib in range(ia+6,len(xx)):
            dx=xx[ib]-xx[ia]
            if dx<max(10,ww*.3):continue
            slope=(yy[ib]-yy[ia])/dx
            if abs(slope)>1.1 or (required_sign and slope*required_sign<0):continue
            intercept=yy[ia]-slope*xx[ia]
            inlier=abs(yy-slope*xx-intercept)/np.sqrt(1+slope*slope)<1.15
            score=int(inlier.sum())
            if best is None or score>best[0]:best=(score,inlier)
    inlier=np.ones(len(xx),bool) if best is None else best[1]
    slope,intercept=np.polyfit(xx[inlier],yy[inlier],1)
    cx=(xx[inlier].min()+xx[inlier].max())/2;cy=slope*cx+intercept
    # When a tan stand is clipped by the image border, its upper envelope
    # need not contain the panel edge. The longest visible material Canny line
    # provides a parallel width edge without inventing its missing endpoint.
    if family==0 and (x0<=2 or x0+w>=im.shape[1]-1):
        edge=cv2.Canny(gray,25,70);edge[~cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)]=0
        lines=cv2.HoughLinesP(edge,1,np.pi/720,threshold=14,minLineLength=15,maxLineGap=4)
        if lines is not None:
            choices=[]
            for line in lines[:,0]:
                dx,dy=line[2]-line[0],line[3]-line[1]
                if dx and abs(dy/dx)<1.1 and (not required_sign or dy/dx*required_sign>=0):choices.append(line)
            if choices:
                line=max(choices,key=lambda v:np.linalg.norm(v[2:]-v[:2]));slope=(line[3]-line[1])/(line[2]-line[0]);cx=(line[0]+line[2])/2;cy=(line[1]+line[3])/2
    result.update(family=int(family),angle=float(np.arctan(slope)),line_center=np.array([cx,cy]),line_coverage=float(inlier.mean()),line_span=float(np.ptp(xx[inlier])))
    return result

def yaw_design(f):
    t=f['angle'];x=(f['line_center'][0]-160)/100;y=(f['line_center'][1]-140)/100
    return np.array([1,t,x,y,t*x,t*y,t**3])
def line_normal(f):
    t=f['angle'];x,y=(f['line_center']-np.array([160,140]))/100
    return np.array([-np.sin(t),np.cos(t),np.sin(t)*x-np.cos(t)*y])
def infer_camera_yaw(camera,features):
    ll=np.array([line_normal(f) for f in features]);return np.arctan2(ll@camera[3:],ll@camera[:3])%np.pi
def camera_design(f):
    return np.r_[1,f['center']/100,[float(f['family']==k) for k in range(3)]]
def shape_design(f):return np.array([np.cos(f['angle']),np.sin(f['angle'])])

def sample_curve(curve, length):
    """Interpolate adjacent measured orientations, retaining the full winding."""
    n=len(curve);t=np.linspace(0,n-1,int(length)+1);native=np.arange(n)
    pp=np.column_stack([np.interp(t,native,curve[:,k]) for k in range(3)])
    qq=quat(Slerp(native,rot(curve[:,3:7]))(t))
    gg=np.interp(t,native,curve[:,7])
    return np.c_[pp,qq,gg]

def build_motion(p, stage, reference, current, grasp, goal_reference=None):
    """Complete nominal motion, recomputed once from its measured skill entry.

    The same reference and closed grasp persist through the middle skills.
    Corrections blend small entry/goal transforms over complete recorded paths;
    the path itself, including non-principal turns and tilt, is retained.
    """
    curve=p['curves'][reference,stage];duration=int(p['durations'][reference,stage]);path=sample_curve(curve,duration)
    if stage==0 and 'approach_weights' in p:
        branch=int(rot(grasp['pose'][3:7]).as_euler('xyz')[0]>0);group=int(p['arms'][reference])*2+branch
        if p['approach_valid'][group]:
            xx=np.r_[grasp['pose'][:3],grasp['yaw']];xx=np.r_[1,(xx-p['approach_mean'][group])/p['approach_scale'][group]]
            raw=(xx@p['approach_weights'][group]).reshape(65,9)
            first=raw[:,3:6];first/=np.maximum(np.linalg.norm(first,axis=1,keepdims=True),1e-8);second=raw[:,6:9]-np.sum(raw[:,6:9]*first,axis=1,keepdims=True)*first;second/=np.maximum(np.linalg.norm(second,axis=1,keepdims=True),1e-8);third=np.cross(first,second)
            rr=Rotation.from_matrix(np.stack([first,second,third],axis=2));grid=np.linspace(0,1,65);smooth=grid*grid*(3-2*grid)
            raw[:,:3]+=(1-smooth[:,None])*(current[:3]-raw[0,:3])
            c0=rot(current[3:7])*rr[0].inv();rr=Rotation.from_rotvec((1-smooth[:,None])*c0.as_rotvec())*rr
            return sample_curve(np.c_[raw[:,:3],quat(rr),np.ones(65)],duration)[1:]
    source0=path[0].copy();source1=path[-1].copy();s=np.linspace(0,1,len(path));smooth=s*s*(3-2*s)
    goal=None
    if stage<=1:
        source_contact=p['contacts'][reference]
        delta=float(grasp['yaw']-p['contact_yaw'][reference]);rz=Rotation.from_rotvec([0,0,delta])
        path[:,:3]=rz.apply(path[:,:3]-source_contact[:3])+grasp['pose'][:3]
        path[:,3:7]=quat(rz*rot(path[:,3:7]))
    elif stage in (2,3):
        path[:,:3]=path[:,:3]-source0[:3]+current[:3]
        path[:,3:7]=quat(rot(path[:,3:7])*rot(source0[3:7]).inv()*rot(current[3:7]))
    elif stage in (4,5):
        # This entry is current measured geometry, not the predicted predecessor.
        goal=p['phase_goals'][reference if goal_reference is None else goal_reference,stage]
        start_delta=current[:3]-source0[:3];end_delta=goal[:3]-source1[:3]
        path[:,:3]+=(1-smooth[:,None])*start_delta+smooth[:,None]*end_delta
        qstart=rot(current[3:7])*rot(source0[3:7]).inv()
        qend=rot(goal[3:7])*rot(source1[3:7]).inv()
        corr=Slerp([0,1],Rotation.concatenate([qstart,qend]))(smooth)
        path[:,3:7]=quat(corr*rot(path[:,3:7]))
    else:
        path[:,:3]=path[:,:3]-source0[:3]+current[:3];path[:,3:7]=quat(rot(path[:,3:7])*rot(source0[3:7]).inv()*rot(current[3:7]))
    # Anchor every plan at the actual entry while retaining its endpoint geometry.
    if stage<=1:
        path[:,:3]+=(1-smooth[:,None])*(current[:3]-path[0,:3])
        correction=rot(current[3:7])*rot(path[0,3:7]).inv()
        corr=Rotation.from_rotvec((1-smooth[:,None])*correction.as_rotvec())
        path[:,3:7]=quat(corr*rot(path[:,3:7]))
    if stage in (3,4):path[:,7]=0
    return path[1:]

def choose_motion_reference(p, acquisition, current, grasp, stage=4):
    """Choose supported winding using current measured entry and grasp memory.

    Alternate windings remain distinct small demonstrated support regions.
    A common route may borrow the same grasp geometry from another material;
    the acquisition family's final pose remains the goal in that case.
    """
    mode=int(abs(grasp['pose'][4])>.55);common=1 if mode==0 else -1
    eligible=np.flatnonzero((p['arms']==p['arms'][acquisition])&(p['orientation_modes']==mode))
    if not len(eligible):return acquisition
    xyz=np.asarray(grasp['pose'][:2]);yaw=float(grasp['yaw'])
    dd=np.sum(((p['contacts'][eligible,:2]-xyz)/.08)**2,axis=1)+((p['contact_yaw'][eligible]-yaw)/.5)**2
    alternate=[(int(j),float(d)) for j,d in zip(eligible,dd) if p['routes'][j]!=common]
    route=common
    for j,d in alternate:
        if d<float(p['alternate_radius_squared'][j]):route=int(p['routes'][j]);break
    pool=np.array([j for j in eligible if p['routes'][j]==route],int)
    if not len(pool):return acquisition
    same=pool[p['families'][pool]==p['families'][acquisition]]
    if len(same):pool=same
    elif p['families'][acquisition]!=3:
        ordinary=pool[p['families'][pool]!=3]
        if len(ordinary):pool=ordinary
    curve_entry=p['curves'][pool,stage,0]
    angular=(rot(curve_entry[:,3:7])*rot(current[3:7]).inv()).magnitude()
    score=np.sum(((curve_entry[:,:2]-current[:2])/.08)**2,axis=1)+(angular/.5)**2+.15*(p['families'][pool]!=p['families'][acquisition])
    return int(pool[np.argmin(score)])

class Policy:
    def __init__(self,bundle_dir,parameters=None):
        self.bundle_dir=Path(bundle_dir)
        if parameters is None:
            with np.load(self.bundle_dir/'parameters.npz',allow_pickle=False) as z:self.p={k:z[k] for k in z.files}
        else:self.p=parameters
        self.config={}
        self.reset()
    def reset(self):
        self.feature=None;self.feature_age=0;self.feature_source='none';self.geometry_valid=False
        self.stage=-1;self.plan=None;self.cursor=0;self.issued_count=0;self.issued_history=[];self.pending=None;self.pending_cursor=0
        self.reference=None;self.motion_reference=None;self.arm=None;self.grasp=None;self.grasp_measured=None;self.effects={};self.transitions=[]
        self.decision=0;self.last_measured=None;self.last_debug={};self.visual_status='unknown';self.retries=0
        self.original_plan=None;self.stage_entry_state=None;self.skill_references={};self.last_entry_vector=None;self.last_candidate=None
        self.continuation_issued=0;self.best_goal_error=None;self.suspended=False
    def _infer(self,rgb):
        f=image_features(rgb,self.p['background'])
        if f is None:return None
        v=(f['classification']-self.p['class_mean'])/self.p['class_scale']
        dist=np.mean((self.p['class_features']-v)**2,axis=1)
        j=int(np.argmin(dist));fam=int(self.p['families'][j])
        f=image_features(rgb,self.p['background'],fam)
        if f is None:return None
        f['identity_distance']=float(dist[j]);f['matched_template_index']=j;f['confidence']=float(np.exp(-dist[j]/max(float(self.p['class_limit']),1e-6)))
        ss=(shape_design(f)-self.p['shape_mean'])/self.p['shape_scale']
        kk=np.exp(-np.mean((ss-self.p['shape_features'])**2,axis=1)/(2*float(self.p['kernel_bandwidth'])**2))*(self.p['families']==fam)
        xy=np.r_[camera_design(f),kk]@self.p['geometry_weights']
        yaw=float(infer_camera_yaw(self.p['yaw_camera'],[f])[0]) if int(self.p['yaw_method'])==1 else float(yaw_design(f)@self.p['yaw_weights'])
        f.update(xy=xy,yaw=yaw)
        support=np.min(np.linalg.norm(self.p['contacts'][self.p['families']==fam,:2]-xy,axis=1))
        f['identity_confidence']=f['confidence'];f['geometry_confidence']=1.0
        f['supported']=bool(dist[j]<=float(self.p['class_limit']) and support<float(self.p['contact_support']) and float(self.p['yaw_limits'][0])-.12<yaw<float(self.p['yaw_limits'][1])+.12)
        return f
    def _update(self,rgb):
        self.feature_age+=1
        if self.stage>=2:
            self.geometry_valid=False;self.feature_source='retained_identity_and_grasp_geometry';return
        candidate=self._infer(rgb) if rgb is not None else None
        if candidate is None:
            if self.feature is not None:self.feature_source='historical_preserved_missing_observation'
            return
        if self.feature is None:
            if candidate['supported']:
                self.feature=candidate;self.feature_age=0;self.feature_source='current_rgb';self.geometry_valid=True
            return
        delta=np.linalg.norm(candidate['center']-self.feature['center'])
        xy_delta=float(np.linalg.norm(candidate['xy']-self.feature['xy']));yaw_delta=float(abs(candidate['yaw']-self.feature['yaw']))
        xy_limit=float(self.p['refresh_xy_limit']);yaw_limit=float(self.p['refresh_yaw_limit'])
        geometry_score=float(np.exp(-max((xy_delta/xy_limit)**2,(yaw_delta/yaw_limit)**2)))
        candidate['geometry_confidence']=geometry_score;candidate['confidence']=min(candidate['identity_confidence'],geometry_score)
        self.last_candidate={'xy_delta_m':xy_delta,'yaw_delta_rad':yaw_delta,'geometry_confidence':geometry_score,'identity_confidence':candidate['identity_confidence'],'accepted':False}
        consistent=candidate['family']==self.feature['family'] and delta<=float(self.p['stationary_pixel_limit']) and candidate['identity_distance']<=float(self.p['update_class_limit']) and candidate['supported'] and xy_delta<=xy_limit and yaw_delta<=yaw_limit
        if consistent:
            self.last_candidate['accepted']=True
            self.feature=candidate;self.feature_age=0;self.feature_source='current_rgb';self.geometry_valid=True
        else:self.feature_source='historical_preserved_through_ambiguity'
    def _select(self,current):
        f=self.feature;arm=int(f['xy'][0]>float(self.p['arm_split']))
        desired_branch=(-1 if f['yaw']<self.p['branch_yaw_thresholds'][arm] else 1) if arm==0 else (1 if f['yaw']>self.p['branch_yaw_thresholds'][arm] else -1)
        matched=f['matched_template_index']
        if f['identity_distance']<float(self.p['branch_template_limit']) and self.p['arms'][matched]==arm and self.p['families'][matched]==f['family']:
            desired_branch=int(self.p['grasp_branches'][matched])
        good=np.flatnonzero((self.p['families']==f['family'])&(self.p['arms']==arm)&(self.p['grasp_branches']==desired_branch))
        if not len(good):good=np.flatnonzero((self.p['families']==f['family'])&(self.p['arms']==arm))
        if not len(good):return False
        # Nearest complete path selects a demonstrated symmetry/winding route.
        d=np.sum(((self.p['contacts'][good,:2]-f['xy'])/.14)**2,axis=1)+((self.p['contact_yaw'][good]-f['yaw'])/.30)**2
        j=int(good[np.argmin(d)]);q=quat(Rotation.from_rotvec([0,0,f['yaw']-self.p['contact_yaw'][j]])*rot(self.p['contacts'][j,3:7]))
        self.reference=j;self.arm=arm;self.grasp={'pose':np.r_[f['xy'],self.p['family_z'][f['family']],q], 'yaw':f['yaw'],'family':f['family'],'feature_age':self.feature_age,'source':self.feature_source};return True
    def entry_vector(self,current):
        b=self.arm*8;v=current[b:b+8];matrix=rot(v[3:7]).as_matrix();g=self.grasp
        memory=v if self.grasp_measured is None else self.grasp_measured
        myaw=float(rot(memory[3:7]).as_euler('xyz')[2])
        return np.r_[v[:3],matrix[:,0],matrix[:,1],v[7],g['pose'][:3],np.sin(g['yaw']),np.cos(g['yaw']),memory[:3],np.sin(myaw),np.cos(myaw),float(self.geometry_valid),min(self.feature_age,4)/4]
    def _entry_reference(self,stage,current,preferred):
        if 'entry_vectors' not in self.p:return preferred
        pool=np.flatnonzero((self.p['arms']==self.arm)&(self.p['families']==self.grasp['family'])&(self.p['grasp_branches']==self.p['grasp_branches'][self.reference]))
        if stage>=3:
            desired=int(self.p['routes'][preferred]);pool=pool[self.p['routes'][pool]==desired]
            if not len(pool):
                pool=np.flatnonzero((self.p['arms']==self.arm)&(self.p['orientation_modes']==self.p['orientation_modes'][preferred])&(self.p['routes']==desired))
                if self.grasp['family']!=3:pool=pool[self.p['families'][pool]!=3]
        if not len(pool):return preferred
        vector=self.entry_vector(current);d=np.mean(((self.p['entry_vectors'][pool,stage]-vector)/self.p['entry_scales'][stage])**2,axis=1)
        return int(pool[np.argmin(d)])
    def _start(self,stage,current):
        b=self.arm*8
        if stage==1 and self.feature is not None and self.feature_age==0 and self.geometry_valid:
            f=self.feature;delta=f['xy']-self.grasp['pose'][:2];dyaw=f['yaw']-self.grasp['yaw']
            if np.linalg.norm(delta)<=float(self.p['grasp_update_xy_limit']) and abs(dyaw)<=float(self.p['grasp_update_yaw_limit']):
                updated=self.grasp['pose'].copy();updated[:2]=f['xy'];updated[3:7]=quat(Rotation.from_rotvec([0,0,dyaw])*rot(updated[3:7]));self.grasp.update(pose=updated,yaw=f['yaw'],feature_age=0,source='reliable_insert_entry_rgb')
        if stage>=2:self.geometry_valid=False;self.feature_source='retained_identity_and_grasp_geometry'
        if stage==3:self.grasp_measured=current[b:b+8].copy()
        self.stage=stage;self.cursor=0;self.stage_entry_state=current.copy();self.last_entry_vector=self.entry_vector(current)
        if stage==3:
            memory={'pose':self.grasp_measured[:7],'yaw':float(rot(self.grasp_measured[3:7]).as_euler('xyz')[2])}
            self.motion_reference=choose_motion_reference(self.p,self.reference,current[b:b+8],memory,stage=3)
        preferred=self.motion_reference if stage>=3 and self.motion_reference is not None else self.reference
        reference=self._entry_reference(stage,current,preferred);self.skill_references[stage]=reference
        if stage>=3:self.motion_reference=reference
        active=build_motion(self.p,stage,reference,current[b:b+8],self.grasp,goal_reference=self.reference)
        self.plan=np.repeat(current[None],len(active),axis=0);self.plan[:,b:b+8]=active;self.plan=normalized(self.plan);self.original_plan=self.plan.copy()
        self.continuation_issued=0;self.best_goal_error=None;self.suspended=False
        self.transitions.append({'skill':SKILLS[stage],'issued_at_entry':self.issued_count,'measured_entry':current[b:b+8].tolist(),'entry_vector':self.last_entry_vector.tolist(),'reference_episode_id':int(self.p['episode_ids'][reference]),'feature_age':self.feature_age,'geometry_valid':self.geometry_valid})
    def _continue_motion(self,current,effect):
        """Resume an unfinished invocation; keep its goal, route and grasp.

        Lack of measured progress eventually suspends repeated commands. New
        measured progress re-enables the remaining supported motion; no visit cap
        or skill restart is used.
        """
        b=self.arm*8;goal=self.original_plan[-1,b:b+8];error=effect['measured_position_error_m']+effect['measured_orientation_error_rad']*.03
        improved=self.best_goal_error is None or error<self.best_goal_error-float(self.p['attainment_pos_by_skill'][self.stage])*.25
        if improved:self.best_goal_error=error;self.continuation_issued=0
        budget=max(16,int(self.p['continuation_budget_multiplier'])*len(self.original_plan))
        self.suspended=self.continuation_issued>=budget and not improved
        if self.suspended:self.plan=np.repeat(current[None],16,axis=0)
        else:
            curve=self.original_plan[:,b:b+8];distance=np.linalg.norm(curve[:,:3]-current[b:b+3],axis=1)/float(self.p['attainment_pos_by_skill'][self.stage])
            distance+=(rot(curve[:,3:7])*rot(current[b+3:b+7]).inv()).magnitude()/float(self.p['attainment_angle_by_skill'][self.stage])
            index=int(np.argmin(distance));self.plan=self.original_plan[index:].copy()
            if current[b+7]<.15 and self.stage in (2,3,4):self.plan[:,b+7]=0
        self.cursor=0;self.visual_status='unfinished_motion_suspended_for_measured_progress' if self.suspended else 'continuing_unfinished_'+SKILLS[self.stage]
    def _effect(self,current,rgb):
        b=self.arm*8;target=(self.original_plan if self.original_plan is not None else self.plan)[-1,b:b+8]
        pe=float(np.linalg.norm(current[b:b+3]-target[:3]));qe=float((rot(current[b+3:b+7])*rot(target[3:7]).inv()).magnitude())
        e={'trajectory_issued':self.cursor>=len(self.plan),'measured_position_error_m':pe,'measured_orientation_error_rad':qe,'robot_attained':pe<float(self.p['attainment_pos_by_skill'][self.stage]) and qe<float(self.p['attainment_angle_by_skill'][self.stage]),'task_effect':'unknown'}
        if self.stage==2:e['task_effect']='gripper_closed_object_contact_unknown' if current[b+7]<.15 else 'closure_not_measured'
        elif self.stage==3 and self.grasp_measured is not None:e['task_effect']='wrist_lift_measured_object_attachment_unknown' if current[b+2]-self.stage_entry_state[b+2]>float(self.p['lift_min_progress']) else 'lift_not_measured'
        elif self.stage in (4,5,6):
            e['face_evidence']=self._front_evidence(rgb)
            if e['face_evidence']['positive']:e['task_effect']='printed_face_appearance_observed'
        return e
    def _front_evidence(self,rgb):
        if rgb is None:return {'positive':False,'status':'unknown','reason':'no_rgb'}
        gray=cv2.cvtColor(np.asarray(rgb,np.uint8),cv2.COLOR_RGB2GRAY);edges=(cv2.Canny(gray,60,120)>0).astype(float);density=cv2.boxFilter(edges,-1,(25,25),normalize=True)
        score=float(density[110:230,15:305].max())
        return {'positive':False,'texture_diagnostic':score,'status':'unknown','reason':'FIT_DEV texture overlaps back surfaces and robot; object-specific face effect is unverified'}
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        current=getattr(observation,'robot_state',None)
        if current is None:raise ValueError('current measured RAW16 state required')
        current=normalized(np.asarray(current,float))
        if current.shape!=(16,) or not np.isfinite(current).all():raise ValueError('finite measured RAW16 required')
        self.decision+=1;self.last_measured=current.copy();self._update(getattr(observation,'rgb',None))
        if self.stage<0:
            if self.feature is not None and self._select(current):self._start(0,current)
        elif self.stage<len(SKILLS) and self.cursor>=len(self.plan):
            e=self._effect(current,getattr(observation,'rgb',None));self.effects[SKILLS[self.stage]]=e
            # A measured open gripper at the end of closure is reliable negative
            # evidence: continue closing at this pose; do not restart the approach.
            if self.stage==2 and current[self.arm*8+7]>.15:
                hold=current.copy();hold[self.arm*8+7]=0;self.plan=np.repeat(hold[None],16,axis=0);self.cursor=0
            elif self.stage==6 and current[self.arm*8+7]<.85:
                hold=current.copy();hold[self.arm*8+7]=1;self.plan=np.repeat(hold[None],16,axis=0);self.cursor=0
            elif not e['robot_attained']:
                self._continue_motion(current,e)
            elif self.stage==3 and e['task_effect']=='lift_not_measured':
                self._continue_motion(current,e)
            elif self.stage+1<len(SKILLS):self._start(self.stage+1,current)
            else:self.stage=len(SKILLS);self.visual_status='awaiting_face_evidence_after_measured_opening'
        if self.stage>=len(SKILLS):
            face=self._front_evidence(getattr(observation,'rgb',None))
            self.effects['terminal_verification']={'face_evidence':face,'measured_gripper_open':bool(current[self.arm*8+7]>.85)}
            self.visual_status='robot_sequence_finished_object_effect_unknown'
        if self.stage<0 or self.stage>=len(SKILLS):out=np.repeat(current[None],horizon,axis=0)
        else:out=self.plan[np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)].copy()
        out=normalized(out).astype(np.float32);self.pending=out.copy();self.pending_cursor=0
        self.last_debug={'skill':SKILLS[self.stage] if 0<=self.stage<len(SKILLS) else ('observe' if self.stage<0 else ('verify_face' if self.stage==len(SKILLS) else 'face_appearance_observed')),'skill_index':self.stage,'plan_cursor':self.cursor,'plan_length':0 if self.plan is None else len(self.plan),'issued_count':self.issued_count,'reference_episode_id':None if self.reference is None else int(self.p['episode_ids'][self.reference]),'turn_reference_episode_id':None if self.motion_reference is None else int(self.p['episode_ids'][self.motion_reference]),'feature_age_decisions':self.feature_age,'feature_source':self.feature_source,'geometry_valid':self.geometry_valid,'feature_confidence':None if self.feature is None else self.feature['confidence'],'last_candidate':self.last_candidate,'continuation_suspended':self.suspended,'effects':self.effects,'task_status':self.visual_status,'retries':self.retries}
        return out
    def on_action_issued(self,action):
        a=normalized(np.asarray(action,float))
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued RAW16 required')
        self.issued_count+=1
        if self.stage>=0 and self.original_plan is not None and self.best_goal_error is not None:self.continuation_issued+=1
        self.issued_history.append(a.tolist())
        if len(self.issued_history)>256:self.issued_history=self.issued_history[-256:]
        if self.pending is not None and self.pending_cursor<len(self.pending):
            expected=self.pending[self.pending_cursor]
            # Callback records actual acceptance only. Equivalent quaternion signs
            # count as the same scheduled command.
            pos=np.r_[a[:3]-expected[:3],a[8:11]-expected[8:11]]
            qe=max((rot(a[b+3:b+7])*rot(expected[b+3:b+7]).inv()).magnitude() for b in (0,8))
            if np.max(abs(pos))<1e-5 and qe<1e-4 and np.max(abs(a[[7,15]]-expected[[7,15]]))<1e-5:
                if 0<=self.stage<len(SKILLS):self.cursor=min(self.cursor+1,len(self.plan))
            else:self.last_debug['unexpected_issued_command']=True
            self.pending_cursor+=1
    def get_debug_state(self):return json.loads(json.dumps(self.last_debug))

def load_policy(bundle_dir):return Policy(bundle_dir)
