"""Interpretable causal six-skill policy fitted only from selected demonstrations."""
from pathlib import Path
import hashlib,json,copy
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SKILLS=['approach_contact','capture','lift','carry_align','place_release','settle']

def unit_actions(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for k in (3,11):
        q=a[...,k:k+4];a[...,k:k+4]=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a.astype(np.float32)

def rot(q):
    q=np.asarray(q);return Rotation.from_quat(q[...,[1,2,3,0]]).as_matrix()

def quat(r):
    q=Rotation.from_matrix(r).as_quat();return q[...,[3,0,1,2]]

def heading(q):
    r=rot(q);return np.arctan2(r[...,1,1],r[...,0,1])

def angular(a,b):return np.arctan2(np.sin(a-b),np.cos(a-b))

def downward(theta):
    x=np.array([0.,0.,-1.]);y=np.array([np.cos(theta),np.sin(theta),0.]);return quat(np.column_stack([x,y,np.cross(x,y)]))

def foreground(im,bg,threshold=25,closing=15):
    d=np.max(np.abs(im.astype(float)-bg.astype(float)),axis=2);yy,xx=np.indices(d.shape)
    blue=(im[:,:,2]>150)&(im[:,:,2].astype(float)-np.maximum(im[:,:,0],im[:,:,1])>80)
    m=((d>threshold)&(yy>35)&(yy<210)&(xx>9)&(xx<319)&~blue).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((closing,closing),np.uint8))
    n,l,st,c=cv2.connectedComponentsWithStats(m,8)
    if n<2:return None,np.zeros_like(m)
    k=1+np.argmax(st[1:,cv2.CC_STAT_AREA]);obj=(l==k).astype(np.uint8)
    obj=cv2.morphologyEx(obj,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8));cs,_=cv2.findContours(obj,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(obj,cs,-1,1,-1)
    y,x=np.where(obj);pts=np.c_[x,y]
    if len(pts)<30:return None,obj
    val,vec=np.linalg.eigh(np.cov(pts.T));v=vec[:,1]
    return np.r_[pts.mean(0),v[0]**2-v[1]**2,2*v[0]*v[1],np.sqrt(np.maximum(val[::-1],0)),len(pts)],obj

def keypoints(im,mask=None):
    s=cv2.SIFT_create(600,contrastThreshold=.01,edgeThreshold=15)
    kp,de=s.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),None if mask is None else (mask*255).astype(np.uint8))
    return np.asarray([k.pt for k in kp],dtype=np.float32).reshape(-1,2),de

def correspondence(pp,pd,qp,qd):
    if pd is None or qd is None or min(len(pd),len(qd))<5:return None
    mm=[a for a,b in cv2.BFMatcher().knnMatch(pd,qd,k=2) if a.distance<.8*b.distance]
    used=set();mm=[m for m in sorted(mm,key=lambda x:x.distance) if not(m.trainIdx in used or used.add(m.trainIdx))]
    if len(mm)<5:return None
    src=np.float32([pp[m.queryIdx] for m in mm]);dst=np.float32([qp[m.trainIdx] for m in mm])
    T,ins=cv2.estimateAffine2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=4000)
    if T is None:return None
    sel=ins[:,0].astype(bool);n=int(sel.sum());sv=np.linalg.svd(T[:,:2],compute_uv=False)
    spread=np.sqrt(max(np.linalg.det(np.cov(src[sel].T)),0)) if n>2 else 0
    if n<5 or min(sv)<.45 or max(sv)>1.9 or np.linalg.det(T[:,:2])<.1 or spread<12:return None
    err=float(np.median(np.linalg.norm(src[sel]@T[:,:2].T+T[:,2]-dst[sel],axis=1)))
    return {'T':T,'n':n,'error':err,'score':n/(1+err),'spread':spread}

def resample(a,n):
    x=np.linspace(0,1,len(a));t=np.linspace(0,1,n)
    return np.column_stack([np.interp(t,x,a[:,i]) for i in range(a.shape[1])])

def encode(actions,entry,side):
    k=side*8;a=actions[:,k:k+8];r0=rot(entry[k+3:k+7]);rr=np.einsum('ij,njk->nik',r0.T,rot(a[:,3:7]))
    return np.c_[a[:,:3]-entry[k:k+3],rr.reshape(-1,9),a[:,7]]

def decode(curve,entry,side):
    k=side*8;r0=rot(entry[k+3:k+7]);m=curve[:,3:12].reshape(-1,3,3);u,_,v=np.linalg.svd(m);rr=u@v;neg=np.linalg.det(rr)<0
    if np.any(neg):u[neg,:,-1]*=-1;rr=u@v
    q=quat(np.einsum('ij,njk->nik',r0,rr));a=np.repeat(entry[None],len(curve),axis=0);a[:,k:k+3]=curve[:,:3]+entry[k:k+3];a[:,k+3:k+7]=q;a[:,k+7]=curve[:,12]
    return unit_actions(a)

class Vision:
    def __init__(self,p,config):self.p=p;self.c=config;self.reset()
    def reset(self):self.memory={'object':None,'source_grasp':None,'goal':None,'identity':None,'age':None,'confidence':0.,'source_valid':False,'observation_index':-1};self.initial=None
    def initial_features(self,im):
        f,mask=foreground(im,self.p['background'],self.c['foreground_threshold'],self.c['foreground_closing'])
        if f is None:raise ValueError('No supported initial foreground geometry')
        z=np.r_[1.,(f[:6]-self.p['vision_mu'])/self.p['vision_sd']]
        xyz=z@self.p['xyz_coef'];axis=z@self.p['yaw_coef'];theta=.5*np.arctan2(axis[1],axis[0]);side=int(f[0]>self.c['arm_pixel_split'])
        theta+=np.pi*round((self.p['arm_heading_mean'][side]-theta)/np.pi)
        qp,qd=keypoints(im,cv2.dilate(mask,np.ones((5,5),np.uint8)));candidates=[]
        for j in range(len(self.p['episode_ids'])):
            n=int(self.p['kp_count'][j]);match=correspondence(self.p['kp_points'][j,:n],self.p['kp_descriptors'][j,:n],qp,qd)
            if match is not None:candidates.append((match['score'],j,match))
        candidates.sort(key=lambda v:v[0],reverse=True)
        match=None
        if candidates:
            _,j,match=candidates[0];ref=self.p['grasps'][j];A=self.p['camera'];anchor=match['T'][:,:2]@(A@np.r_[ref[:3],1])+match['T'][:,2]
            sx=np.r_[np.linalg.solve(A[:,:2],anchor-A[:,2]*ref[2]-A[:,3]),ref[2]]
            W=np.linalg.solve(A[:,:2],match['T'][:,:2]@A[:,:2]);delta=np.arctan2(W[1,0]-W[0,1],W[0,0]+W[1,1]);st=heading(ref[3:7])+delta
            st+=np.pi*round((self.p['arm_heading_mean'][side]-st)/np.pi)
            w=self.c['sift_xyz_weight'];xyz=(1-w)*xyz+w*sx;theta+=self.c['sift_yaw_weight']*angular(st,theta)
        else:
            # Appearance histogram and axial geometry provide an interpretable fallback identity.
            appearance=np.mean(im[mask>0],axis=0)/255
            dist=np.sum((self.p['appearance']-appearance)**2,axis=1)+.2*np.sum((self.p['raw_features'][:,2:4]-f[2:4])**2,axis=1)
            j=int(np.argmin(dist))
        ref=self.p['grasps'][j];source=np.r_[xyz,downward(theta)]
        # The selected identity supplies object-to-gripper goal mode; branch flips are propagated.
        goal=self.p['goals'][j].copy();rtheta=heading(ref[3:7]);flip=int(abs(angular(theta,rtheta))>np.pi/2)
        if flip:goal[3:7]=quat(Rotation.from_rotvec([0,0,np.pi]).as_matrix()@rot(goal[3:7]))
        goal[:2]=self.p['goal_xy_mean'][side];goal[2]=xyz[2]+self.p['goal_z_offset']
        self.initial={'features':f,'source':source,'goal':goal,'side':side,'identity':j,'match_inliers':0 if match is None else match['n'],'fallback_identity':match is None,'reference_transform':None if match is None else match['T'].copy(),'archived_source':source.copy(),'source_revision':0,'contact_pixel':f[:2].copy()}
        self.memory.update(object={'xy':f[:2].tolist(),'axis':f[2:4].tolist(),'source':'initial_foreground','valid':True},source_grasp=source.tolist(),goal=goal.tolist(),identity=int(self.p['episode_ids'][j]),identity_status='appearance_candidate' if match is None else 'correspondence_candidate',age=0,confidence=float(min(1,(match['n']/12))) if match else .4,source_valid=True)
        return self.initial
    def update(self,im,state,issued,skill):
        self.memory['observation_index']+=1
        if self.initial is None:self.initial_features(im)
        elif im is not None:
            j=self.initial['identity'];n=int(self.p['kp_count'][j]);qp,qd=keypoints(im);m=correspondence(self.p['kp_points'][j,:n],self.p['kp_descriptors'][j,:n],qp,qd)
            self.memory['age']+=1
            if m is not None:
                center=self.p['raw_features'][j,:2];xy=m['T'][:,:2]@center+m['T'][:,2]
                old=np.asarray(self.memory['object']['xy']);jump=float(np.linalg.norm(xy-old))
                if jump<self.c['track_jump_px'] or m['n']>=self.c['track_strong_inliers']:
                    axis0=.5*np.arctan2(self.p['raw_features'][j,3],self.p['raw_features'][j,2]);direction=m['T'][:,:2]@np.array([np.cos(axis0),np.sin(axis0)]);aa=np.arctan2(direction[1],direction[0]);self.memory['object']={'xy':xy.tolist(),'axis':[float(np.cos(2*aa)),float(np.sin(2*aa))],'source':'current_sift','valid':True,'inliers':m['n'],'reprojection_error_px':m['error']};self.memory['age']=0;self.memory['confidence']=float(min(1,m['n']/12))
                    # Before contact, a supported affine revision updates the next entry's geometry.
                    # A cached executing skill is never regenerated by this feature update.
                    k=self.initial['side']*8
                    if skill<=1 and state[k+7]>.9 and self.memory['source_valid'] and m['n']>=self.c['track_strong_inliers']:
                        prev=self.initial.get('reference_transform');A=self.p['camera'];old_source=self.initial['source'].copy()
                        if prev is not None:
                            H=np.vstack([m['T'],[0,0,1]])@np.linalg.inv(np.vstack([prev,[0,0,1]]))
                            anchor=H[:2,:2]@(A@np.r_[old_source[:3],1])+H[:2,2]
                            newxy=np.linalg.solve(A[:,:2],anchor-A[:,2]*old_source[2]-A[:,3])
                            W=np.linalg.solve(A[:,:2],H[:2,:2]@A[:,:2]);delta=np.arctan2(W[1,0]-W[0,1],W[0,0]+W[1,1])
                        else:
                            newxy=old_source[:2]+np.linalg.solve(A[:,:2],xy-old);delta=0.
                        self.initial['source']=np.r_[newxy,old_source[2],quat(Rotation.from_rotvec([0,0,delta]).as_matrix()@rot(old_source[3:7]))]
                        self.initial['reference_transform']=m['T'].copy();self.initial['contact_pixel']=xy.copy();self.initial['source_revision']+=1
                        self.memory['source_grasp']=self.initial['source'].tolist();self.memory['source_revision']=self.initial['source_revision']

            if self.memory['age']>self.c['track_stale_decisions']:self.memory['object']['valid']=False
        elif self.initial is not None:
            self.memory['age']+=1
            if self.memory['age']>self.c['track_stale_decisions']:self.memory['object']['valid']=False
        self.memory['measured_state']=np.asarray(state).tolist();self.memory['issued_count']=issued
        k=8*self.initial['side']
        if self.memory['source_valid'] and state[k+7]<.9:self.initial['archived_source']=self.initial['source'].copy()
        if state[k+7]<.9 or (skill>=2 and state[k+2]-self.initial['source'][2]>self.c['source_motion_invalidation_m']):self.memory['source_valid']=False
        return self.snapshot()
    def snapshot(self):return copy.deepcopy(self.initial)
    def effect(self,skill,state):
        k=self.initial['side']*8;obj=self.memory['object'];fresh=obj is not None and obj['valid'] and self.memory['age']==0 and obj['source']=='current_sift' and obj.get('inliers',0)>=self.c['track_strong_inliers']
        effect={'status':'unknown','reason':'missing_or_occluded_object_evidence'}
        if fresh:
            xy=np.asarray(obj['xy']);source=self.initial.get('contact_pixel',self.initial['features'][:2]);target=self.p['target_center']
            if skill in (2,3):
                moved=np.linalg.norm(xy-source)>self.c['object_motion_px'];effect={'status':'supported' if moved else 'unknown','reason':'identity_correspondence_moved' if moved else 'source_projection_ambiguous','object_xy':xy.tolist()}
            if skill>=4:
                d=float(np.linalg.norm(xy-target));axis=obj.get('axis');ae=None if axis is None else abs(.5*np.arctan2(axis[1],axis[0]));status='contradicted' if d>self.c['target_radius_px'] else 'unknown'
                if d<self.c['target_radius_px'] and ae is not None and ae<self.c.get('target_axis_tolerance_rad',.35):status='supported'
                effect={'status':status,'reason':'identity_target_center_and_axis_relationship','distance_px':d,'horizontal_axis_error_rad':ae}
        return effect

def entry_vector(state,init):
    k=init['side']*8;theta=heading(state[k+3:k+7]);s=init['source'];g=init['goal'];gt=heading(g[3:7]);st=heading(s[3:7])
    return np.r_[state[k:k+3],np.cos(theta),np.sin(theta),state[k+7],s[:3],np.cos(st),np.sin(st),g[:3],np.cos(gt),np.sin(gt),init['side']]

class Policy:
    def __init__(self,p,config):self.p=p;self.config=config;self.vision=Vision(p,config);self.reset()
    def reset(self):
        self.vision.reset();self.skill=0;self.plan=None;self.offset=0;self.issued=[];self.entry=None;self.effect={'status':'unknown'};self.transition_log=[];self.pending=[];self.last_measurement=None;self.attainment_extensions=0;self.no_progress_actions=0;self.terminal=False;self.terminal_reason=None;self.bootstrap_status='pending';self.nominal_plan=None;self.measured_index=0;self.continuation_issued=0;self.blocked_effect=False
    def plan_skill(self,state,init,skill):
        x=entry_vector(state,init);X=self.p['entry_vectors'][:,skill];sd=self.p['entry_sd'][skill];d=np.mean(((X-x)/sd)**2,axis=1)
        side=self.p['sides'];d[side!=init['side']]+=8
        # Preserve the separately observed long path only in its own nearby entry support.
        mode=self.p['long_mode'];normal=d.copy();normal[mode]+=8
        nearest=int(np.argmin(d));long_supported=bool(mode[nearest] and d[nearest]<self.config['long_mode_distance'])
        if not long_supported:d=normal
        else:d[~mode]+=32
        order=np.argsort(d);num=1 if long_supported else self.config['controller_neighbors'];ii=order[:num];w=np.exp(-(d[ii]-d[ii[0]])/self.config['kernel_temperature']);w/=w.sum()
        curves=self.p['curves'][ii,skill]
        supported=d[ii[0]]<=self.config.get('controller_support_distance',1e9)
        if self.config['controller']=='local_ridge' and len(ii)>1 and supported:
            Z=np.c_[np.ones(len(ii)),(X[ii]-x)/sd];P=np.diag(np.r_[1e-8,np.full(len(x),self.config['local_ridge'])]);beta=np.linalg.solve(Z.T@(w[:,None]*Z)+P,Z.T@(w[:,None]*curves.reshape(len(ii),-1)));curve=beta[0].reshape(curves.shape[1:])
        else:curve=np.einsum('n,nij->ij',w,curves)
        duration=int(round(np.dot(w,self.p['durations'][ii,skill])/16)*16) if skill<5 else int(round(np.dot(w,self.p['durations'][ii,skill])))
        duration=max(16,duration);curve=resample(curve,duration);a=decode(curve,state,init['side'])
        if self.config.get('geometry_anchor',False):
            k=init['side']*8;offset=np.einsum('n,nj->j',w,self.p['end_offsets'][ii,skill])
            anchor=init['source'][:3] if skill<2 else (init['goal'][:3] if skill in (3,4) else state[k:k+3])
            goal=anchor+offset;u=np.linspace(0,1,len(a));blend=3*u*u-2*u*u*u
            a[:,k:k+3]+=blend[:,None]*(goal-a[-1,k:k+3])
            # Endpoint correction uses the same grasp/goal references across related skills.
            qgoal=init['source'][3:7] if skill<2 else (init['goal'][3:7] if skill in (3,4) else state[k+3:k+7])
            correction=Rotation.from_matrix(rot(qgoal)@rot(a[-1,k+3:k+7]).T).as_rotvec()
            rr=np.einsum('nij,njk->nik',Rotation.from_rotvec(blend[:,None]*correction).as_matrix(),rot(a[:,k+3:k+7]));a[:,k+3:k+7]=quat(rr)
            a=unit_actions(a)
        if skill==1:
            k=init['side']*8;a[:,k+7]=np.minimum(a[:,k+7],state[k+7])
        # Current measured entry is the physical origin; retrieve only the demonstrated relative path.
        return a,{'neighbors':self.p['episode_ids'][ii].astype(int).tolist(),'distances':d[ii].tolist(),'long_mode':long_supported,'entry_supported':bool(supported),'entry_vector':x.tolist(),'duration':duration}
    def bootstrap_applicable(self,state):
        initial=self.p.get('bootstrap_states')
        if initial is None:initial=self.p['entry_vectors'][:,0,:3]
        if initial.ndim!=2 or initial.shape[1]!=16:return False
        for ref in initial:
            pd=max(np.linalg.norm(state[k:k+3]-ref[k:k+3]) for k in (0,8))
            qd=max((Rotation.from_matrix(rot(ref[k+3:k+7])).inv()*Rotation.from_matrix(rot(state[k+3:k+7]))).magnitude() for k in (0,8))
            if pd<=self.config.get('bootstrap_position_tolerance_m',.005) and qd<=.0524 and np.max(abs(state[[7,15]]-ref[[7,15]]))<=.05:return True
        return False
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('current measured RAW16 state is required')
        state=unit_actions(np.asarray(state).reshape(1,16))[0];im=getattr(observation,'rgb',None);self.last_measurement=state.copy()
        if self.bootstrap_status!='active':
            if im is None or not self.bootstrap_applicable(state):
                self.bootstrap_status='unknown_unsupported_cold_entry';self.plan_info={'entry_supported':False,'bootstrap':'measured_initial_applicability_unknown'}
                return np.repeat(state[None],horizon,axis=0)
            self.vision.reset();init=self.vision.update(im,state,len(self.issued),0)
            candidate,info=self.plan_skill(state,init,0)
            if not info['entry_supported']:
                self.bootstrap_status='unknown_unsupported_visual_entry';self.plan_info=info
                return np.repeat(state[None],horizon,axis=0)
            self.bootstrap_status='active';self.plan=candidate;self.nominal_plan=candidate.copy();self.plan_info=info;self.entry=state.copy();self.offset=0
        else:init=self.vision.update(im,state,len(self.issued),self.skill)
        if self.blocked_effect:
            self.effect=self.vision.effect(self.skill,state)
            if self.effect['status']!='supported':
                self.plan_info={'unsupported_failure':'contradicted_placement_pending_supported_evidence'}
                return np.repeat(state[None],horizon,axis=0)
            self.blocked_effect=False;self.plan=None;self.skill=5;self.offset=0
        if self.plan is not None and self.offset>=len(self.plan) and not self.terminal:
            self.effect=self.vision.effect(self.skill,state);k=init['side']*8;end=self.plan[-1]
            err=float(np.linalg.norm(state[k:k+3]-end[k:k+3]));qe=float((Rotation.from_matrix(rot(state[k+3:k+7])).inv()*Rotation.from_matrix(rot(end[k+3:k+7]))).magnitude())
            if self.skill>=4 and self.effect['status']=='contradicted':
                self.blocked_effect=True;self.plan_info={'unsupported_failure':'contradicted_placement_no_demonstrated_recovery'}
                return np.repeat(state[None],horizon,axis=0)
            path=self.nominal_plan;pos=np.linalg.norm(path[:,k:k+3]-state[k:k+3],axis=1)
            rr=Rotation.from_matrix(np.einsum('ij,njk->nik',rot(state[k+3:k+7]).T,rot(path[:,k+3:k+7]))).magnitude()
            score=pos+.05*rr+.05*abs(path[:,k+7]-state[k+7]);best=int(np.argmin(score));self.measured_index=max(self.measured_index,best)
            path_span=float(np.max(np.linalg.norm(path[:,k:k+3]-path[0,k:k+3],axis=1)))
            earlier=(best<len(path)-8 and pos[best]<max(self.config['attainment_position_m'],.2*path_span) and abs(path[best,k+7]-state[k+7])<.15 and score[best]<.5*score[-1])
            if earlier and (err>self.config['attainment_position_m'] or qe>self.config['attainment_orientation_rad']):
                if self.continuation_issued>=int(np.max(self.p['durations'][:,self.skill])):
                    self.terminal=True;self.terminal_reason='measured_no_progress_beyond_demonstrated_skill_budget';self.plan=np.repeat(state[None],16,axis=0)
                else:
                    start=min(self.measured_index+1,len(path)-1);self.plan=path[start:].copy()
                    if len(self.plan)<16:self.plan=np.vstack([self.plan,np.repeat(self.plan[-1:],16-len(self.plan),axis=0)])
                    self.attainment_extensions+=1
                self.offset=0;self.plan_info={'continuation':True,'measured_path_index':best,'measured_path_distance_m':float(pos[best]),'issued_ceiling':len(self.issued),'measured_endpoint_error_m':err}
            else:
                self.transition_log.append({'from':SKILLS[self.skill],'effect':self.effect,'measured_error_m':err,'attainment_status':'supported' if err<=self.config['attainment_position_m'] and qe<=self.config['attainment_orientation_rad'] else 'unknown_model_measurement_disagreement','issued_count':len(self.issued)})
                if self.skill==5:self.terminal=True
                elif self.skill==4 and self.effect['status']=='supported' and state[k+7]>.9:
                    self.skill=5;self.plan=np.repeat(end[None],16,axis=0);self.offset=0;self.terminal=True;self.plan_info={'verified_release_to_settle':True}
                else:self.skill+=1;self.plan=None;self.offset=0
        if self.plan is None:
            self.plan,self.plan_info=self.plan_skill(state,init,self.skill);self.nominal_plan=self.plan.copy();self.entry=state.copy();self.offset=0;self.measured_index=0;self.continuation_issued=0
        ix=np.minimum(np.arange(self.offset,self.offset+horizon),len(self.plan)-1);chunk=self.plan[ix].copy();self.pending=[row.copy() for row in chunk];return unit_actions(chunk)
    def on_action_issued(self,action):
        a=unit_actions(np.asarray(action).reshape(1,16))[0];self.issued.append(a.copy())
        # Predictions do not advance execution. Each native-accepted issued target advances one prefix row.
        if self.plan is not None:
            self.offset=min(self.offset+1,len(self.plan))
            if getattr(self,'plan_info',{}).get('continuation'):self.continuation_issued+=1
        if self.pending:self.pending.pop(0)
    def get_debug_state(self):
        return {'skill':SKILLS[self.skill],'skill_index':self.skill,'issued_count':len(self.issued),'plan_offset':self.offset,'plan_length':None if self.plan is None else len(self.plan),'terminal':self.terminal,'terminal_reason':self.terminal_reason,'task_effect':self.effect,'feature_state':self.vision.memory,'planning':getattr(self,'plan_info',{}),'attainment_extensions':self.attainment_extensions,'transition_count':len(self.transition_log),'bootstrap_status':self.bootstrap_status,'blocked_effect':self.blocked_effect,'measured_path_index':self.measured_index,'success_claim':False}

def load_policy(bundle_dir):
    root=Path(bundle_dir);manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Artifact hash mismatch: '+name)
    z=np.load(root/'parameters.npz',allow_pickle=False);p={k:z[k] for k in z.files};return Policy(p,json.loads((root/'model_config.json').read_text()))
