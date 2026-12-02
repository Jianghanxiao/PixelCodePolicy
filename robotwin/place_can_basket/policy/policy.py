"""Interpretable causal visual memory and four event-aligned motion skills."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

POS = np.array([0,1,2,8,9,10])
GRIP = np.array([7,15])

def unit_actions(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for s in (3,11):
        q=a[...,s:s+4]; n=np.linalg.norm(q,axis=-1,keepdims=True)
        a[...,s:s+4]=q/np.maximum(n,1e-12)
    a[...,GRIP]=np.clip(a[...,GRIP],0,1)
    return a

def rotation_vector(q,ref):
    q=np.asarray(q);ref=np.asarray(ref)
    return (Rotation.from_quat(q[..., [1,2,3,0]]) * Rotation.from_quat(ref[..., [1,2,3,0]]).inv()).as_rotvec()

def apply_rotation(v,ref):
    r=Rotation.from_rotvec(v)*Rotation.from_quat(ref[..., [1,2,3,0]])
    return r.as_quat()[..., [3,0,1,2]]

def resample(a,n):
    a=unit_actions(a); u=np.linspace(0,len(a)-1,n); lo=np.floor(u).astype(int); hi=np.minimum(lo+1,len(a)-1); f=u-lo
    out=a[lo]*(1-f[:,None])+a[hi]*f[:,None]
    for s in (3,11):
        q0=a[lo,s:s+4];q1=a[hi,s:s+4].copy();q1[np.sum(q0*q1,axis=1)<0]*=-1
        out[:,s:s+4]=q0*(1-f[:,None])+q1*f[:,None]
    return unit_actions(out)

def extract(rgb,threshold=50,variant='bbox'):
    """Saturation components, silhouette geometry and compact appearance patches.

    Scene support bounds come from the nonreserved demonstration image audit.
    The largest central chromatic component is the container. A separated small
    component group is the cylinder; no single cylinder color is required.
    """
    rgb=np.asarray(rgb);h,w=rgb.shape[:2]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,1]>threshold)&(hsv[:,:,2]>40)).astype(np.uint8)
    mask[:int(.13*h)]=0;mask[int(.87*h):]=0
    mask[:,:int(.07*w)]=0;mask[:,int(.98*w):]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,lab,stats,centers=cv2.connectedComponentsWithStats(mask)
    candidates=[k for k in range(1,n) if stats[k,4]>.025*h*w and .25*w<centers[k,0]<.8*w]
    result={'basket':None,'can':None,'descriptor':None}
    if not candidates:return result
    k=max(candidates,key=lambda j:stats[j,4]);x,y,bw,bh,area=stats[k]
    points=np.column_stack(np.where(lab==k)[::-1]).astype(float)
    med=np.median(hsv[lab==k],axis=0)
    cov=np.cov(points.T); eigval,eigvec=np.linalg.eigh(cov);axis=eigvec[:,-1]
    if axis[1]<0:axis=-axis
    angle=float(np.arctan2(axis[0],axis[1]))
    center=centers[k] if variant=='centroid' else np.array([x+bw/2,y+bh/2])
    geo=np.array([*center,bw,bh,angle,med[0]/30.0],dtype=float)
    result['basket']={'geometry':geo,'area':float(area),'bbox':np.array([x,y,bw,bh],float),'confidence':float(min(1,area/(bw*bh)/.60)),'color_hue':float(med[0])}
    other=[j for j in range(1,n) if 55<stats[j,4]<.025*h*w and abs(centers[j,0]-centers[k,0])>.24*w and centers[j,1]<.63*h]
    if not other:return result
    seed=max(other,key=lambda j:stats[j,4]);sx=centers[seed,0]
    chosen=[j for j in other if abs(centers[j,0]-sx)<.075*w]
    yy,xx=np.where(np.isin(lab,chosen));
    if not len(xx):return result
    x0,x1=int(xx.min()),int(xx.max())+1;y0,y1=int(yy.min()),int(yy.max())+1
    # Extend only through local nonwhite pixels to include a silver lid, never
    # through the broad white-table shadows. The variant is development-selected.
    if variant=='foreground':
        margin=4; xa=max(0,x0-margin);xb=min(w,x1+margin);ya=max(0,y0-8);yb=min(h,y1+4)
        local=hsv[ya:yb,xa:xb]; fg=(local[:,:,1]>threshold)|(local[:,:,2]<175)
        ly,lx=np.where(fg)
        if len(lx)>30:x0,x1,y0,y1=xa+int(lx.min()),xa+int(lx.max())+1,ya+int(ly.min()),ya+int(ly.max())+1
    cx=(x0+x1)/2;cy=(y0+y1)/2
    if variant=='centroid':cx=float(np.mean(xx));cy=float(np.mean(yy))
    can_geo=np.array([cx,cy,x1-x0,y1-y0],float)
    crop=rgb[max(0,y0-3):min(h,y1+3),max(0,x0-3):min(w,x1+3)]
    patch=cv2.resize(crop,(12,16),interpolation=cv2.INTER_AREA).astype(float)/255
    # RGB retains texture and label location; spatial low resolution is a
    # transparent classical template descriptor, with no pretrained features.
    descriptor=patch.reshape(-1)
    result['can']={'geometry':can_geo,'area':float(len(xx)),'bbox':np.array([x0,y0,x1-x0,y1-y0],float),'confidence':float(min(1,len(xx)/max(1,(x1-x0)*(y1-y0))/.5))}
    result['descriptor']=descriptor
    return result

class FeatureMemory:
    def __init__(self,calibration):
        self.cal=calibration;self.objects={};self.descriptor=None;self.tick=0;self.contradictions=0
    def reliable_detection(self,name,d,descriptor=None):
        if d is None:return False
        bounds=self.cal[name+'_area_bounds']
        reliable=bounds[0]*.45<=d['area']<=bounds[1]*1.5 and d['confidence']>=self.cal['confidence_min']
        old=self.objects.get(name)
        if name=='basket' and old is not None:reliable=reliable and abs(d['color_hue']-old['color_hue'])<=8
        if name=='can' and self.descriptor is not None:
            reliable=reliable and descriptor is not None and float(np.mean((descriptor-self.descriptor)**2))<=self.cal.get('can_identity_mse_max',.08)
        return bool(reliable)
    def update(self,detection,skill):
        self.tick+=1
        for name in ('basket','can'):
            old=self.objects.get(name);d=detection.get(name)
            if name=='can' and skill>0:
                if old:old['valid_for_control']=False;old['age']+=1;old['source']='historical_pregrasp'
                continue
            if d is None:
                if old:old['age']+=1;old['source']='historical_occluded'
                continue
            reliable=self.reliable_detection(name,d,detection.get('descriptor'))
            if old is not None:
                if name=='basket' and abs(d['color_hue']-old['color_hue'])>8:
                    old['age']+=1;old['source']='historical_identity_conflict';continue
                displacement=float(np.linalg.norm(d['geometry'][:2]-old['geometry'][:2]))
                max_jump=self.cal[name+'_jump']
                if displacement>max_jump:
                    # Two consistent contradictory observations supersede old
                    # geometry. One ambiguous observation cannot move a plan.
                    pending=old.get('pending')
                    if reliable and pending is not None and np.linalg.norm(pending[:2]-d['geometry'][:2])<max_jump*.35:
                        self.contradictions+=1
                    else:
                        old['pending']=d['geometry'].copy() if reliable else None;old['age']+=1;old['source']='historical_ambiguous';continue
            if not reliable:
                if old:old['age']+=1;old['source']='historical_low_confidence'
                continue
            self.objects[name]={**d,'age':0,'source':'current_rgb','valid_for_control':True,'pending':None}
            if name=='can' and self.descriptor is None and detection.get('descriptor') is not None:self.descriptor=detection['descriptor'].copy()
    def vector(self):
        can=self.objects.get('can');basket=self.objects.get('basket')
        if can is None or basket is None or self.descriptor is None:return None
        return np.r_[can['geometry'],basket['geometry']]
    def debug(self):
        return {k:{'geometry':v['geometry'].tolist(),'age':v['age'],'source':v['source'],'confidence':v['confidence'],'valid_for_control':v['valid_for_control']} for k,v in self.objects.items()}

def entry_vector(geometry,descriptor,state,mean,pca):
    appearance=(descriptor-mean)@pca.T
    rotations=[]
    for s in (3,11):rotations.extend(Rotation.from_quat(state[s:s+4][[1,2,3,0]]).as_matrix().reshape(-1))
    return np.r_[geometry,appearance,state[POS],rotations,state[GRIP]]

def anchored_plan(nodes,length,state,skill):
    if skill<3:length=int(np.ceil(length/16)*16)
    plan=resample(nodes,length)
    blend=np.maximum(0,1-np.arange(length)/max(1,int(length*.30)))**2
    plan[:,POS]+=blend[:,None]*(state[POS]-plan[0,POS])
    for s in (3,11):
        rv=rotation_vector(state[s:s+4][None],plan[0,s:s+4][None])[0]
        plan[:,s:s+4]=apply_rotation(blend[:,None]*rv,plan[:,s:s+4])
    return unit_actions(plan)

def measured_attainment(state,goal,mode,skill,cal):
    position=np.linalg.norm(state[POS].reshape(2,3)-goal[POS].reshape(2,3),axis=1)
    orientation=np.array([np.rad2deg(np.linalg.norm(rotation_vector(state[s:s+4][None],goal[s:s+4][None])[0])) for s in (3,11)])
    active=mode if skill<2 else 1-mode
    grip_ok=bool(state[GRIP[active]]>.65) if skill==1 else bool(state[GRIP[active]]<.35)
    attained=bool(position.max()<=cal['attainment_tolerance_m'] and orientation[active]<=cal.get('orientation_attainment_tolerance_deg',15.) and grip_ok)
    return {'position_error_m':float(position.max()),'position_error_m_by_arm':position.tolist(),'orientation_error_deg_by_arm':orientation.tolist(),'active_critical_arm':int(active),'orientation_tolerance_deg':cal.get('orientation_attainment_tolerance_deg',15.),'gripper_attained':grip_ok,'attained':attained}

def update_decision_features(memory,detection,active_skill,enter_next_skill=False):
    """Shared ordering: freeze old-object control geometry before new entry."""
    memory.update(detection,min(3,active_skill+int(enter_next_skill)))

def predict_skill(data,config,mode,skill,query):
    config=config.get('skill_configs',[config]*4)[skill]
    ix=np.flatnonzero(data['modes']==mode)
    if config.get('same_basket_family',False):
        family=data['entries'][ix,skill,9]>.5
        supported=ix[family==(query[9]>.5)]
        if len(supported):ix=supported
    if skill==1 and config.get('preserve_transfer_modes',False):
        dims=np.array([16,17]) if mode==0 else np.array([19,20])
        # A routing split is learned from separated release-height clusters.
        # Only causal measured entry xy selects among those demonstrated modes.
        near=ix[np.argmin(np.sum((data['entries'][ix,skill][:,dims]-query[dims])**2,axis=1))]
        ix=ix[data['transfer_classes'][ix]==data['transfer_classes'][near]]
    X=data['entries'][ix,skill];scale=data['feature_scale'][mode,skill]
    q=(query-data['feature_mean'][mode,skill])/scale
    Z=(X-data['feature_mean'][mode,skill])/scale
    # Each family receives a controlled weight so high-dimensional pixel
    # descriptors and quaternion matrices cannot drown the geometric features.
    weights=np.ones(X.shape[1]);weights[:10]=config.get('geometry_weight',1)
    weights[10:16]=config.get('appearance_weight',.45)
    weights[16:22]=config.get('state_weight',.65) if skill else .05
    weights[22:40]=config.get('rotation_weight',.65) if skill else .05
    weights[40:]=.1
    dist=np.mean((Z-q)**2*weights,axis=1)
    pairwise=np.mean((Z[:,None]-Z[None,:])**2*weights,axis=-1)
    np.fill_diagonal(pairwise,np.inf)
    radius=max(.10,float(np.max(np.min(pairwise,axis=1)))*1.5) if len(ix)>1 else .25
    out_of_support=bool(np.min(dist)>radius)
    order=np.argsort(dist);method='nearest' if out_of_support else config['controller'];k=1 if method=='nearest' else min(config.get('neighbors',8),len(ix))
    selected=order[:k];neighbors=ix[selected];Y=data['trajectories'][neighbors,skill]
    reference=Y[0].copy()
    if method=='nearest':pred=reference;duration=float(data['durations'][neighbors[0],skill])
    else:
        W=np.exp(-dist[selected]/max(.05,dist[selected[-1]]));W/=W.sum()
        # Tangent rotations relative to nearest demonstrated complete motion
        # preserve q/-q equivalence and avoid averaging quaternion signs.
        target=np.empty((k,Y.shape[1],14));target[:,:,:6]=Y[:,:,POS]
        target[:,:,6:8]=Y[:,:,GRIP]
        for arm,s in enumerate((3,11)):
            target[:,:,8+arm*3:11+arm*3]=rotation_vector(Y[:,:,s:s+4].reshape(-1,4),np.broadcast_to(reference[:,s:s+4],(k,len(reference),4)).reshape(-1,4)).reshape(k,len(reference),3)
        if method=='weighted':
            result=np.tensordot(W,target,axes=(0,0));duration=float(W@data['durations'][neighbors,skill])
        else:
            # Low-dimensional geometric/entry-position local ridge, with
            # retrieval distance handling appearance and orientation branches.
            dims=np.r_[np.arange(10),np.arange(16,22)]
            A=np.c_[np.ones(k),Z[selected][:,dims]-q[dims]]
            penalty=np.eye(A.shape[1])*config.get('ridge',.5);penalty[0,0]=1e-9
            inv=np.linalg.solve(A.T@(W[:,None]*A)+penalty,A.T*W)
            coeff=inv@target.reshape(k,-1);result=coeff[0].reshape(Y.shape[1],14)
            duration=float((inv@data['durations'][neighbors,skill])[0])
        pred=reference.copy();pred[:,POS]=result[:,:6];pred[:,GRIP]=result[:,6:8]
        for arm,s in enumerate((3,11)):pred[:,s:s+4]=apply_rotation(result[:,8+arm*3:11+arm*3],reference[:,s:s+4])
    if skill==3:
        # The final demonstrated skill is a near-vertical lift with a retained
        # handle grasp. Preserve its measured entry transform throughout.
        pred[:,POS]+=query[16:22]-pred[0,POS]
        for arm,s in enumerate((3,11)):
            current=Rotation.from_matrix(query[22+9*arm:31+9*arm].reshape(3,3)).as_quat()[[3,0,1,2]]
            delta=rotation_vector(pred[:,s:s+4],np.broadcast_to(pred[0,s:s+4],(len(pred),4)))
            pred[:,s:s+4]=apply_rotation(delta,np.broadcast_to(current,(len(pred),4)))
    lower=float(data['duration_bounds'][mode,skill,0]);upper=float(data['duration_bounds'][mode,skill,1])
    duration=int(round(np.clip(duration,lower,upper)))
    return unit_actions(pred),max(2,duration),{'nearest_episode_id':int(data['ids'][neighbors[0]]),'distance':float(dist[order[0]]),'support_radius':radius,'out_of_support':out_of_support,'method_used':method,'neighbors':data['ids'][neighbors].astype(int).tolist()}

class Policy:
    def __init__(self,bundle_dir):
        root=Path(bundle_dir);self.config=json.loads((root/'model_config.json').read_text());self.cal=json.loads((root/'feature_calibration.json').read_text());self.task=json.loads((root/'task_structure.json').read_text())
        with np.load(root/'parameters.npz',allow_pickle=False) as z:self.data={k:z[k] for k in z.files}
        self.reset()
    def reset(self):
        self.features=FeatureMemory(self.cal);self.skill=0;self.mode=None;self.plan=None;self.plan_pos=0;self.issued_count=0;self.skill_issued=0;self.command_history=[];self.last_measured=None;self.effects=[];self.transition='not_initialized';self.plan_info={};self.retry_count=0;self.last_prediction=None;self.terminal='not_reached';self.measured_attainment=None
        self.containment={'effect':'cylinder_inside_container','status':'unknown','reason':'no_current_observation','age':0};self.lift_entry_basket=None;self.outside_count=0;self.unattained_issued=0;self.best_tail_error=None
        self.outside_previous=None;self.event_history=[];self.last_entry_features=None
    def _start_plan(self,state):
        g=self.features.vector()
        if g is None:
            # A missing initial feature remains unknown. Measured-pose holding
            # is reevaluated on every fresh observation, never a permanent gate.
            self.plan_info={'reason':'initial_visual_identity_unknown'};return False
        if self.mode is None:self.mode=int(g[0]>g[4])
        query=entry_vector(g,self.features.descriptor,state,self.data['descriptor_mean'],self.data['descriptor_pca'])
        self.last_entry_features={'geometry':g.tolist(),'objects':self.features.debug(),'entry_vector':query.tolist()}
        nodes,length,info=predict_skill(self.data,self.config,self.mode,self.skill,query)
        # Measured entry anchoring provides continuity. Correction decays before
        # the interaction-critical segment, without altering grasp/contact end.
        if self.terminal not in ('not_reached','active'):self.event_history.append({'terminal':self.terminal,'resumed_at_skill':self.skill,'issued_count':self.issued_count})
        self.terminal='active'
        self.plan=anchored_plan(nodes,length,state,self.skill);self.plan_pos=0;self.skill_issued=0;self.plan_info=info;self.transition='new_skill_entry';self.unattained_issued=0;self.best_tail_error=None;return True
    def _task_effect(self,state):
        primary=0 if self.mode==0 else 1;secondary=1-primary
        can=self.features.objects.get('can');basket=self.features.objects.get('basket')
        if self.skill==0:
            # Actual visible cylinder departure is available only while tracked;
            # the demonstrated grasp is usually occluded at contact.
            return {'effect':'cylinder_grasp','status':'unknown','measured_gripper_closed':bool(state[GRIP[primary]]<.3),'reason':'head_view_contact_occluded; closure alone is not proof'}
        if self.skill==1:
            # Independently match initial cylinder chromatic pixels inside the
            # container after release. Similar-colored contents remain ambiguous.
            return self._containment_evidence()
        if self.skill==2:
            return {'effect':'container_handle_grasp','status':'unknown','measured_gripper_closed':bool(state[GRIP[secondary]]<.3),'reason':'handle_contact_not_observable_from_head_alone'}
        moved=False
        if basket and basket['age']==0 and self.lift_entry_basket is not None:
            moved=float(self.lift_entry_basket[1]-basket['geometry'][1])>self.cal['lift_pixel_threshold']
        return {'effect':'container_lift','status':'supported' if moved and state[GRIP[secondary]]<.3 else 'unknown','visual_upward_motion':moved,'measured_closed':bool(state[GRIP[secondary]]<.3)}
    def _containment_evidence(self):
        return getattr(self,'containment',{'effect':'cylinder_inside_container','status':'unknown','reason':'no_distinct_visible_content_evidence'})
    def _observe_effects(self,rgb):
        self.containment={'effect':'cylinder_inside_container','status':'unknown','reason':'current_identity_or_visibility_insufficient','age':0}
        basket=self.features.objects.get('basket')
        if basket is None or basket['age']>0 or self.features.descriptor is None:return
        x,y,w,h=basket['bbox'];hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        patch=self.features.descriptor.reshape(16,12,3)
        initial_hsv=cv2.cvtColor(np.uint8(np.clip(patch*255,0,255)),cv2.COLOR_RGB2HSV)
        selected=initial_hsv[:,:,1]>self.config['threshold']
        if selected.sum()<8:return
        # Histogram correspondence excludes the container's own color family;
        # contents with the same hue cannot certify containment.
        hs=initial_hsv[:,:,0][selected]; bins=np.bincount((hs//10).astype(int),minlength=18).astype(float);bins/=bins.sum()
        container_bin=int(basket['color_hue']//10);bins[max(0,container_bin-1):min(18,container_bin+2)]=0
        if bins.sum()<.18:
            self.containment={'effect':'cylinder_inside_container','status':'unknown','reason':'cylinder_container_appearance_ambiguous'};return
        ya=max(0,int(y+h*.30));yb=min(rgb.shape[0],int(y+h*.91));xa=max(0,int(x+w*.12));xb=min(rgb.shape[1],int(x+w*.88))
        region=hsv[ya:yb,xa:xb];match=(bins[(region[:,:,0]//10).astype(int)]>.055)&(region[:,:,1]>55)&(region[:,:,2]>50)
        count=int(match.sum());minimum=int(self.cal['content_pixel_min'])
        self.containment={'effect':'cylinder_inside_container','status':'supported' if count>=minimum else 'unknown','matched_pixels':count,'minimum':minimum,'reason':'distinct_initial_appearance_inside_current_container' if count>=minimum else 'missing_or_occluded_content'}
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('current measured RAW16 robot_state is required')
        state=unit_actions(np.asarray(state,float));self.last_measured=state.copy()
        boundary=self.plan is not None and self.plan_pos>=len(self.plan)
        before_update_attainment=measured_attainment(state,self.plan[-1],self.mode,self.skill,self.cal) if boundary else None
        enter_next=bool(boundary and self.skill<3 and before_update_attainment['attained'])
        rgb=getattr(observation,'rgb',None)
        if rgb is not None:
            detection=extract(rgb,self.config['threshold'],self.config['detector_variant']);update_decision_features(self.features,detection,self.skill,enter_next);self._observe_effects(rgb)
            current_can=detection.get('can');old_can=self.features.objects.get('can')
            if self.skill>=1 and current_can is not None and old_can is not None and self.features.reliable_detection('can',current_can,detection.get('descriptor')):
                stationary=np.linalg.norm(current_can['geometry'][:2]-old_can['geometry'][:2])<self.cal['outside_position_tolerance_pixels']
                size_ratio=current_can['geometry'][2:4]/np.maximum(old_can['geometry'][2:4],1)
                stationary=bool(stationary and np.all((size_ratio>=.65)&(size_ratio<=1.35)))
                consistent=self.outside_previous is not None and np.linalg.norm(current_can['geometry'][:2]-self.outside_previous[:2])<self.cal['can_jump']*.35
                self.outside_count=(self.outside_count+1 if consistent else 1) if stationary else 0
                self.outside_previous=current_can['geometry'].copy() if stationary else None
            else:self.outside_count=0;self.outside_previous=None
        else:
            self.containment={'effect':'cylinder_inside_container','status':'unknown','reason':'missing_current_rgb','age':self.containment.get('age',0)+1}
            self.outside_count=0;self.outside_previous=None
        if self.plan is None and not self._start_plan(state):
            self.last_prediction=np.repeat(state[None],horizon,axis=0).astype(np.float32);return self.last_prediction.copy()
        if self.plan_pos>=len(self.plan):
            goal=self.plan[-1];self.measured_attainment=measured_attainment(state,goal,self.mode,self.skill,self.cal);error=self.measured_attainment['position_error_m']
            effect=self._task_effect(state)
            primary=0 if self.mode==0 else 1;secondary=1-primary
            grip_arm=primary if self.skill in (0,1) else secondary
            expected_open=self.skill==1
            grip_ok=state[GRIP[grip_arm]]>.65 if expected_open else state[GRIP[grip_arm]]<.35
            # Measured failure influences transitions, while unknown task-effect
            # evidence does not block the demonstrated nominal sequence.
            if not self.measured_attainment['attained']:
                self.transition='continue_unattained_tail';self.terminal='unfinished_motion'
                if self.best_tail_error is None or error<self.best_tail_error-.002:self.best_tail_error=error;self.unattained_issued=0
                if self.unattained_issued>self.cal['no_progress_issued_budget']:self.terminal='unsupported_tracking_no_progress';self.transition='no_progress_hold_rechecked_each_observation'
                self.last_prediction=np.repeat(goal[None],horizon,axis=0).astype(np.float32);return self.last_prediction.copy()
            if self.skill==1 and self.outside_count>=2:
                # A cylinder still visibly at its original location contradicts
                # transfer. Do not start lifting an empty container. No source
                # demonstration supports a mid-air failed-grasp recovery path.
                self.transition='contradictory_transfer_evidence';self.terminal='unsupported_transfer_failure';self.effects.append({'effect':'cylinder_inside_container','status':'contradicted','reason':'repeated_reliable_cylinder_at_original_location'})
                self.last_prediction=np.repeat(goal[None],horizon,axis=0).astype(np.float32);return self.last_prediction.copy()
            self.effects.append(effect)
            if self.skill<3:
                self.skill+=1
                if self.skill==3 and self.features.objects.get('basket') is not None:self.lift_entry_basket=self.features.objects['basket']['geometry'].copy()
                self.plan=None;self._start_plan(state);self.transition='nominal_effect_boundary'
            else:
                self.terminal='lift_supported' if effect['status']=='supported' else 'trajectory_complete_effect_unknown';self.transition='terminal_hold'
        indices=np.minimum(self.plan_pos+np.arange(horizon),len(self.plan)-1)
        self.last_prediction=self.plan[indices].astype(np.float32)
        return self.last_prediction.copy()
    def on_action_issued(self,action):
        action=np.asarray(action,float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('issued RAW16 must be finite')
        self.command_history.append(action.copy());self.command_history=self.command_history[-64:];self.issued_count+=1
        if self.plan is not None:
            if self.plan_pos>=len(self.plan):self.unattained_issued+=1
            self.plan_pos=min(self.plan_pos+1,len(self.plan));self.skill_issued+=1
    def get_debug_state(self):
        return {'skill':self.task['skills'][self.skill]['name'],'skill_index':self.skill,'mode':self.mode,'issued_count':self.issued_count,'skill_issued':self.skill_issued,'plan_progress':self.plan_pos,'plan_length':None if self.plan is None else len(self.plan),'transition':self.transition,'terminal':self.terminal,'measured_attainment':self.measured_attainment,'effects':self.effects[-8:],'current_containment_evidence':getattr(self,'containment',None),'features':self.features.debug(),'plan':self.plan_info,'retry_count':self.retry_count,'event_history':self.event_history[-8:]}

def load_policy(bundle_dir):return Policy(bundle_dir)
