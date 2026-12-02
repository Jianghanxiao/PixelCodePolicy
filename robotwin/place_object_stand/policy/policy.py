"""Interpretable scene geometry and entry-anchored measured-motion skills."""
from pathlib import Path
import numpy as np
import cv2


def unit(q):
    q=np.asarray(q,dtype=float);return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)


def align(q,ref):
    q=np.asarray(q,dtype=float).copy();q*=np.where(np.sum(q*ref,axis=-1,keepdims=True)<0,-1.,1.);return q


def qmul(a,b):
    w,x,y,z=np.moveaxis(np.asarray(a),-1,0);v,p,q,r=np.moveaxis(np.asarray(b),-1,0)
    return np.stack([w*v-x*p-y*q-z*r,w*p+x*v+y*r-z*q,w*q-x*r+y*v+z*p,w*r+x*q-y*p+z*v],axis=-1)


def qinv(q):
    return np.asarray(q)*np.array([1,-1,-1,-1])


def resample(a,n):
    a=np.asarray(a);u=np.linspace(0,len(a)-1,n);return np.stack([np.interp(u,np.arange(len(a)),a[:,j]) for j in range(a.shape[1])],axis=1)


def normalized_actions(a):
    a=np.asarray(a,dtype=float).copy()
    for j in (3,11):a[:,j:j+4]=unit(a[:,j:j+4])
    a[:,[7,15]]=np.clip(a[:,[7,15]],0,1)
    return a.astype(np.float32)


def _largest(mask):
    n,l,s,c=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n<2:return np.zeros_like(mask,dtype='uint8')
    return (l==(1+np.argmax(s[1:,4]))).astype('uint8')


def _geometry(im,mask):
    yy,xx=np.where(mask);pts=np.c_[xx,yy].astype('float32')
    if len(pts)<8:raise ValueError('Insufficient supported scene geometry')
    (cx,cy),(w,h),ang=cv2.minAreaRect(pts)
    if w<h:w,h=h,w;ang+=90
    # Centroid remains stable when side walls or legs perturb the rectangle.
    cx=float(xx.mean());cy=float(yy.mean());theta=np.deg2rad(ang)
    pix=im[mask>0].astype(float)/255
    geom=np.array([cx/320,cy/240,w/100,h/100,np.cos(2*theta),np.sin(2*theta),len(xx)/1000,*pix.mean(0)])
    x,y,bw,bh=cv2.boundingRect(pts)
    patch=cv2.resize(im[y:y+bh,x:x+bw],(16,16)).astype(float)/255
    hist=np.concatenate([np.histogram(pix[:,j],bins=6,range=(0,1))[0]/len(pix) for j in range(3)])
    desc=np.r_[w/100,h/100,len(xx)/1000,pix.mean(0),pix.std(0),hist]
    return geom,desc,(x,y,bw,bh),patch


def extract_scene(im):
    """Color-core support plus grouped non-support object; FIT-derived ROI."""
    im=np.asarray(im,dtype=np.uint8);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    chroma=im.max(2).astype(float)-im.min(2)
    raw=((gray<165)|(chroma>35)).astype('uint8')
    raw[:60]=0;raw[215:]=0;raw[:,:24]=0;raw[:,319:]=0
    raw[150:,:90]=0;raw[165:,260:]=0
    n,l,s,c=cv2.connectedComponentsWithStats(raw)
    candidates=[i for i in range(1,n) if s[i,4]>650 and 100<c[i,0]<245 and c[i,1]>115]
    if not candidates:raise ValueError('No supported initial support detection')
    si=max(candidates,key=lambda i:s[i,4]);large=(l==si)
    median=np.median(im[large],axis=0)
    color=(np.max(abs(im.astype(float)-median),axis=2)<24).astype('uint8')
    color*=large.astype('uint8');support=_largest(color)
    cnt=cv2.findNonZero(support);rect=cv2.minAreaRect(cnt)
    polygon=np.int32(cv2.boxPoints(rect));erase=np.zeros_like(raw);cv2.fillConvexPoly(erase,polygon,1)
    erase=cv2.dilate(erase,np.ones((9,9),np.uint8))
    residual=raw.copy();residual[erase>0]=0
    n,l,s,c=cv2.connectedComponentsWithStats(residual)
    candidates=[i for i in range(1,n) if s[i,4]>25 and c[i,1]<163 and (c[i,0]<112 or c[i,0]>230)]
    if not candidates:raise ValueError('No supported initial object detection')
    oi=max(candidates,key=lambda i:s[i,4]);obj=(l==oi).astype('uint8')
    if s[oi,4]<150:
        pale=(gray<229).astype('uint8');pale[:60]=0;pale[170:]=0;pale[:,:24]=0;pale[:,319:]=0;pale[erase>0]=0
        pale=cv2.morphologyEx(pale,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        n,lp,sp,cp=cv2.connectedComponentsWithStats(pale)
        overlap=[int((obj*(lp==i)).sum()) for i in range(1,n)]
        if overlap and max(overlap)>0:obj=(lp==(1+np.argmax(overlap))).astype('uint8')
    go,do,bo,po=_geometry(im,obj);gs,ds,bs,ps=_geometry(im,support)
    return {'arm':int(go[0]>.5)*8,'x':np.r_[go,gs],'object_descriptor':do,'support_descriptor':ds,'object_box':bo,'support_box':bs,'object_patch':po,'support_patch':ps,'object_mask':obj,'support_mask':support,'confidence':1.0,'geometry_flags':{'object_geometry_partial':bool(np.any((obj>0)&large)),'object_crop_partial':bool(bo[0]<=24 or bo[0]+bo[2]>=319 or bo[1]<=60 or bo[1]+bo[3]>=165),'yaw_weak_for_round_shape':bool(go[3]/max(go[2],1e-6)>.8)}}


def regression(model,z):
    return np.r_[1,(np.asarray(z)-model['mean'])/model['scale']]@model['coef']


class Policy:
    names=('acquire','carry','place_release')
    def __init__(self,bundle):
        self.bundle=Path(bundle)
        with np.load(self.bundle/'parameters.npz',allow_pickle=False) as d:self.p={k:d[k] for k in d.files}
        self.models={name:{part:self.p[name+'_'+part] for part in ['mean','scale','coef']} for name in ['grasp','place','orientation']}
        self.reset()

    def reset(self):
        self.scene=None;self.feature_memory={};self.skill=0;self.skill_issued=0;self.issued_count=0;self.plan=None;self.history=[];self.last_issued=None;self.transitions=[];self.effects={};self.terminal=False;self.entry_state=None;self.selected=None;self.last_measured=None;self.source_evidence={'status':'unknown','valid':False,'age':0,'source':'none','issued_at_evidence':None};self.source_reference=None

    def _estimate(self,scene):
        x=scene['x'];grasp=regression(self.models['grasp'],x[self.p['grasp_indices']]);place=regression(self.models['place'],x[self.p['place_indices']])
        # Appearance residuals improve pale/raised objects without assigning asset names.
        desc=scene['object_descriptor'];delta=(self.p['object_descriptors']-desc)/self.p['object_desc_scale'];dist=np.mean(delta*delta,axis=1)
        k=int(self.p['residual_k']);nn=np.argsort(dist)[:k];weights=1/(dist[nn]+.05);weights/=weights.sum()
        grasp+=weights@self.p['grasp_residuals'][nn]
        sd=(self.p['support_descriptors']-scene['support_descriptor'])/self.p['support_desc_scale'];si=np.argsort(np.mean(sd*sd,axis=1))[:int(self.p['support_k'])]
        place+=np.mean(self.p['place_residuals'][si],axis=0)
        # Transport an exemplar's demonstrated grasp orientation by the observed
        # major-axis change in the fitted head-plane metric. Jaw symmetry is pi.
        ref=int(nn[0]);theta=.5*np.arctan2(x[5],x[4]);rt=.5*np.arctan2(self.p['scene_x'][ref,5],self.p['scene_x'][ref,4])
        ratio=float(self.p['orientation_plane_ratio']);theta=np.arctan2(-ratio*np.sin(theta),np.cos(theta));rt=np.arctan2(-ratio*np.sin(rt),np.cos(rt))
        delta=(theta-rt+np.pi/2)%np.pi-np.pi/2
        q=unit(qmul(np.array([np.cos(delta/2),0,0,np.sin(delta/2)]),self.p['contact_quaternions'][ref]))
        return grasp,place,q,dist

    def _update_features(self,image):
        if image is None:return
        if self.scene is None:
            self.scene=extract_scene(image);self.grasp,self.place,self.contact_q,self.appearance_distance=self._estimate(self.scene)
            self.arm=int(self.scene['x'][0]>.5)*8
            self.source_reference={'box':list(self.scene['object_box']),'center':(np.array(self.scene['object_box'][:2])+np.array(self.scene['object_box'][2:])/2).tolist(),'template':image[self.scene['object_box'][1]:self.scene['object_box'][1]+self.scene['object_box'][3],self.scene['object_box'][0]:self.scene['object_box'][0]+self.scene['object_box'][2]].copy()}
            hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);mask=self.scene['object_mask']>0;good=mask&(hsv[:,:,1]>=60)&(hsv[:,:,2]>=50);counts=np.bincount((hsv[:,:,0][good]//10).astype(int),minlength=18);total=int(good.sum())
            self.scene['hue_bins']=np.where(counts>=max(12,total*.12))[0];self.scene['initial_chroma_pixels']=total;self.scene['distinctive_chroma']=bool(total>=100 and total/max(int(mask.sum()),1)>=.35)
            for key in ['object','support']:
                x,y,w,h=self.scene[key+'_box'];self.feature_memory[key]={'center':[x+w/2,y+h/2],'age':0,'confidence':1.,'source':'initial_color_geometry','valid':True,'template':image[y:y+h,x:x+w].copy(),'box':[x,y,w,h]}
            return
        for key in ['object','support']:
            mem=self.feature_memory[key];mem['age']+=1
            template=mem['template'];h,w=template.shape[:2]
            if h>=image.shape[0] or w>=image.shape[1]:continue
            score=cv2.matchTemplate(image,template,cv2.TM_CCOEFF_NORMED)
            # A component's appearance alone is insufficient when robot occlusion dominates.
            if key=='support':
                cx,cy=mem['center'];yy,xx=np.indices(score.shape);score[(abs(xx+w/2-cx)>12)|(abs(yy+h/2-cy)>12)]=-1
            else:
                score[:50]=-1;score[210:]=-1
            _,best,_,loc=cv2.minMaxLoc(score);x,y=loc;patch=image[y:y+h,x:x+w]
            color_error=float(np.mean(abs(patch.astype(float).mean((0,1))-template.astype(float).mean((0,1))))/255)
            reliable=best>=float(self.p['tracking_score'][0 if key=='object' else 1]) and color_error<float(self.p['tracking_color_limit'])
            if key=='object' and self.skill>0 and not self.scene.get('distinctive_chroma',False):reliable=False
            mem['last_candidate_score']=float(best);mem['last_candidate_color_error']=color_error
            if reliable:
                old=np.array(mem['center']);new=np.array([x+w/2,y+h/2])
                # Reliable contradiction refreshes geometry; uncertain changes preserve history.
                if key=='support':
                    self.scene['x'][10:12]+=(new-old)/np.array([320.,240.])
                else:
                    self.scene['x'][:2]+=(new-old)/np.array([320.,240.])
                self.grasp,self.place,self.contact_q,self.appearance_distance=self._estimate(self.scene)
                mem.update(center=new.tolist(),age=0,confidence=float(best),source='current_rgb_template',valid=True,box=[x,y,w,h])
            else:mem['source']='historical_geometry_occluded_or_ambiguous'
        obj=self.feature_memory['object'];sup=self.feature_memory['support'];sx,sy,sw,sh=sup['box'];ox,oy=obj['center']
        current=obj['age']==0
        self.effects['object_on_support']='unknown'
        if self.scene.get('distinctive_chroma',False):
            hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);hit=np.isin(hsv[:,:,0]//10,self.scene['hue_bins'])&(hsv[:,:,1]>=60)&(hsv[:,:,2]>=50);region=np.zeros(hit.shape,bool);region[max(0,sy-15):min(240,sy+sh+4),max(0,sx-8):min(320,sx+sw+8)]=True;yy,xx=np.where(hit&region)
            if len(xx)>=max(15,self.scene['initial_chroma_pixels']*.08):
                initial_center=np.array(self.scene['object_box'][:2])+np.array(self.scene['object_box'][2:])/2
                if np.linalg.norm(np.array([np.median(xx),np.median(yy)])-initial_center)>=float(self.p['effect_displacement_px']):self.effects['object_on_support']='supported_appearance_relation_contact_unknown'
        if self.skill>0 and not self.scene.get('distinctive_chroma',False):self.feature_memory['object']['valid']=False
        self.effects['source_region_changed']='supported' if self.effects['object_on_support'].startswith('supported') else 'unknown'
        # Verification uses immutable source geometry, separate from live control coordinates.
        bx,by,bw,bh=self.source_reference['box'];original=self.source_reference['template'].astype(float);present=image[by:by+bh,bx:bx+bw].astype(float)
        aa=original-original.mean();bb=present-present.mean();score=float(np.sum(aa*bb)/max(np.linalg.norm(aa)*np.linalg.norm(bb),1e-12));difference=float(np.mean(abs(original-present))/255)
        stationary=score>=float(self.p['source_stationary_score']) and difference<=float(self.p['source_stationary_color'])
        self.source_evidence['age']+=1
        gray=cv2.cvtColor(present.astype('uint8'),cv2.COLOR_RGB2GRAY);neutral=(present.max(2)-present.min(2))<20
        cleared=float(np.mean((gray>220)&neutral))>=.8
        target_supported=self.effects['object_on_support'].startswith('supported')
        if stationary and self.skill>=1:
            previous=self.source_evidence.get('issued_at_evidence')
            self.source_evidence.update(status='source_object_stationary',valid=True,age=0,source='current_rgb_fixed_source_match',issued_at_evidence=self.issued_count if previous is None else previous)
        elif self.source_evidence['valid'] and cleared and target_supported:
            self.source_evidence.update(status='resolved_source_clear_and_target_relation',valid=False,age=0,source='current_rgb_source_and_target')
        elif self.source_evidence['valid']:
            self.source_evidence['source']='historical_negative_evidence_unresolved'
        self.effects['source_stationary_object']='supported' if self.source_evidence['valid'] else 'unknown'
        if self.source_evidence['valid'] and target_supported:self.effects['evidence_conflict']='source_contradiction_retained'
        if self.source_evidence['valid'] and self.source_evidence['issued_at_evidence'] is not None and self.issued_count-self.source_evidence['issued_at_evidence']>=int(self.p.get('no_progress_command_budget',160)):
            self.effects['no_progress']='unsupported_state_no_demonstrated_recovery'


    def build_plan(self,skill,state,scene=None):
        """Plan a complete skill using its current measured causal entry state."""
        if scene is not None:
            self.scene=scene;self.grasp,self.place,self.contact_q,self.appearance_distance=self._estimate(scene);self.arm=int(scene.get('arm',int(scene['x'][0]>.5)*8))
        a=self.arm;start=np.asarray(state,dtype=float);x=self.scene['x']
        # Selection uses current entry feedback and scene geometry for every skill.
        d=np.mean(((self.p.get('entry_scene_x',np.repeat(self.p['scene_x'][:,None,:],3,axis=1))[:,skill]-x)/self.p['scene_scale'])**2,axis=1)
        d+=.2*np.mean(((self.p['entry_states'][:,skill,a:a+3]-start[a:a+3])/.08)**2,axis=1)
        d[self.p['arms']!=a]=np.inf
        index=int(np.argmin(d));n=int(self.p['lengths'][index,skill]);ref=self.p['templates'][index,skill]
        plan=resample(ref,n);rp=plan[:,a:a+3];rs=self.p['entry_states'][index,skill,a:a+3]
        if skill==0:
            reference_end=ref[-1,a:a+3];end=self.grasp+(reference_end-self.p['grasp_targets'][index,:3])
            # The approach establishes grasp-relative geometry before descent.
            progress=np.linalg.norm(rp-rs,axis=1);progress=np.maximum.accumulate(progress);weight=np.clip(progress/max(np.linalg.norm(reference_end-rs),1e-6),0,1)
            delta0=start[a:a+3]-rs;delta1=end-reference_end
        elif skill==1:
            end=self.place+self.p['preplace_offsets'][index];reference_end=ref[-1,a:a+3]
            distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rp,axis=0),axis=1))];weight=distances/max(distances[-1],1e-6)
            delta0=start[a:a+3]-rs;delta1=end-reference_end
        else:
            end=self.place;reference_end=self.p['place_targets'][index,:3]
            distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rp,axis=0),axis=1))];weight=distances/max(distances[-1],1e-6)
            delta0=start[a:a+3]-rs;delta1=end-reference_end
        plan[:,a:a+3]=rp+(1-weight[:,None])*delta0+weight[:,None]*delta1
        rq=unit(plan[:,a+3:a+7]);reference_contact=self.p['contact_quaternions'][index]
        if skill==0:
            correction=qmul(self.contact_q,qinv(reference_contact));corrected=qmul(correction,rq)
            # Quaternion interpolation starts from measured orientation and preserves the reference rotation shape.
            initial_correction=qmul(start[a+3:a+7],qinv(self.p['entry_states'][index,skill,a+3:a+7]))
            initial=qmul(initial_correction,rq);corrected=align(corrected,initial)
            plan[:,a+3:a+7]=unit((1-weight[:,None])*initial+weight[:,None]*corrected)
        else:
            correction=qmul(start[a+3:a+7],qinv(self.p['entry_states'][index,skill,a+3:a+7]));plan[:,a+3:a+7]=unit(qmul(correction,rq))
        inactive=8-a;plan[:,inactive:inactive+8]=start[inactive:inactive+8]
        if skill==0 and bool(self.p.get('acquire_regression_used',False)):
            model={part:self.p['acquire_'+part] for part in ['mean','scale','coef']}
            relative=regression(model,x[self.p['acquire_indices']]).reshape(129,3);positions=resample(relative,n)+start[a:a+3]
            desired_end=self.grasp+(ref[-1,a:a+3]-self.p['grasp_targets'][index,:3]);correction=desired_end-positions[-1];w=np.minimum(np.linspace(0,2,n),1)
            plan[:,a:a+3]=positions+w[:,None]*correction
        self.selected=int(self.p['episode_ids'][index]);return normalized_actions(plan)

    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        state=np.asarray(observation.robot_state,dtype=float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Current measured RAW16 required')
        self.last_measured=state.copy();self._update_features(observation.rgb)
        if self.scene is None:raise ValueError('Current head RGB required for initial scene')
        if self.plan is not None and self.skill_issued>=len(self.plan) and not self.terminal:
            a=self.arm;err=float(np.linalg.norm(state[a:a+3]-self.plan[-1,a:a+3]));position_attained=err<=float(self.p['attainment_tolerance']);grip_goal=float(self.plan[-1,a+7]);grip_attained=abs(float(state[a+7])-grip_goal)<=float(self.p['gripper_attainment_tolerance']);orientation_error=float(np.rad2deg(2*np.arccos(np.clip(abs(np.dot(unit(state[a+3:a+7]),unit(self.plan[-1,a+3:a+7]))),0,1))));orientation_attained=orientation_error<=float(self.p.get('orientation_attainment_degrees',90.));attained=position_attained and grip_attained and orientation_attained
            effect=self.effects.get('object_on_support' if self.skill==2 else 'source_region_changed','unknown')
            self.transitions.append({'skill':self.names[self.skill],'measured_position_error_m':err,'measured_orientation_error_degrees':orientation_error,'orientation_attainment':orientation_attained,'robot_attainment':attained,'task_effect':effect,'issued':self.issued_count})
            # Missing RGB effects remain unknown; demonstrated nominal motion continues after measured attainment.
            contradiction=self.skill==1 and self.effects.get('source_stationary_object')=='supported' 
            if contradiction:self.effects['continuation']='source_object_unchanged_no_demonstrated_recovery'
            if attained and not contradiction:
                if self.skill<2:self.skill+=1;self.plan=None;self.skill_issued=0
                else:self.terminal=True
            else:
                # Continue toward the same goal; never restart an invocation or infer attainment from callbacks.
                self.effects['continuation']='same_skill_endpoint_not_measured_attained'
        if self.plan is None:
            self.entry_state=state.copy();self.plan=self.build_plan(self.skill,state);self.skill_issued=0
        indices=np.minimum(np.arange(self.skill_issued,self.skill_issued+horizon),len(self.plan)-1)
        return normalized_actions(self.plan[indices])

    def on_action_issued(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Invalid issued RAW16')
        self.last_issued=action.copy();self.history.append(action.copy());self.history=self.history[-256:];self.issued_count+=1
        if self.plan is not None:self.skill_issued+=1

    def get_debug_state(self):
        return {'skill':self.names[self.skill],'skill_issued':self.skill_issued,'plan_length':None if self.plan is None else len(self.plan),'issued_count':self.issued_count,'selected_episode_id':self.selected,'terminal':self.terminal,'task_status':'appearance_relation_supported_contact_unknown' if self.effects.get('object_on_support','unknown').startswith('supported') else 'unknown','initial_geometry_flags':None if self.scene is None else self.scene.get('geometry_flags',{}),'source_evidence':dict(self.source_evidence),'control_object_xy':None if self.scene is None else self.scene['x'][:2].tolist(),'effects':dict(self.effects),'features':{k:{n:v for n,v in m.items() if n!='template'} for k,m in self.feature_memory.items()},'transitions':self.transitions[-6:]}


def load_policy(bundle_dir):return Policy(bundle_dir)
