"""Interpretable, demonstration-fitted garment skill controller (RAW16)."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

cv2.setNumThreads(1)
POS = np.array([0,1,2,8,9,10])
GRIP = np.array([7,15])

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def normalize(a):
    a = np.asarray(a, dtype=np.float64).copy()
    for q in (slice(3,7),slice(11,15)):
        n=np.linalg.norm(a[...,q],axis=-1,keepdims=True)
        if np.any(n<1e-9): raise ValueError('Degenerate quaternion')
        a[...,q] /= n
    a[...,GRIP]=np.clip(a[...,GRIP],0,1)
    return a

def resample(actions, knots, counts):
    """Event-aligned resampling, retaining every event and both arm rotations."""
    a=normalize(actions); knots=np.asarray(knots,int)
    times=np.concatenate([np.linspace(knots[j],knots[j+1],int(counts[j]),endpoint=False) for j in range(len(knots)-1)]+[np.array([knots[-1]],float)])
    out=np.empty((len(times),16)); ix=np.arange(len(a))
    for k in range(16): out[:,k]=np.interp(times,ix,a[:,k])
    for start in (3,11):
        q=a[:,start:start+4][:,[1,2,3,0]]
        out[:,start:start+4]=Slerp(ix,Rotation.from_quat(q))(times).as_quat()[:,[3,0,1,2]]
    return normalize(out)

def descriptor(image, roi):
    """Spatial Lab, contrast-normalized edge orientation cells, and color histogram."""
    im=cv2.resize(np.asarray(image,np.uint8),(160,120),interpolation=cv2.INTER_AREA)
    x0,y0,x1,y1=np.asarray(roi,int); crop=im[y0:y1,x0:x1]
    lab=cv2.cvtColor(crop,cv2.COLOR_RGB2LAB).astype(float)/255
    small=cv2.resize(lab,(10,6),interpolation=cv2.INTER_AREA).reshape(-1)
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0); gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    mag=np.hypot(gx,gy); angle=np.arctan2(gy,gx)%np.pi
    hog=[]
    for yy in np.array_split(np.arange(len(gray)),4):
        for xx in np.array_split(np.arange(gray.shape[1]),5):
            m=mag[np.ix_(yy,xx)]; g=angle[np.ix_(yy,xx)]
            h=np.array([m[(g>=k*np.pi/4)&(g<(k+1)*np.pi/4)].sum() for k in range(4)])
            hog.extend(h/(np.linalg.norm(h)+.01))
    hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    # Appearance histogram is compared separately to spatial/correspondence features.
    hist=np.histogram2d(hsv[:,:,0].ravel(),hsv[:,:,1].ravel(),bins=(6,3),range=((0,180),(0,256)))[0].ravel();hist/=max(hist.sum(),1)
    flat=np.r_[small,np.array(hog),hist]
    return flat.astype(np.float32)

def sift(image, roi):
    im=cv2.resize(np.asarray(image,np.uint8),(160,120),interpolation=cv2.INTER_AREA)
    mask=np.zeros(im.shape[:2],np.uint8);x0,y0,x1,y1=np.asarray(roi,int);mask[y0:y1,x0:x1]=255
    kp,d=cv2.SIFT_create(nfeatures=220,contrastThreshold=.015,edgeThreshold=12).detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask)
    return np.array([k.pt for k in kp],np.float32).reshape(-1,2),d

def correspondence(source,current,roi):
    sp,sd=source;tp,td=current
    if sd is None or td is None or len(sd)<4 or len(td)<4: return None
    pairs=cv2.BFMatcher().knnMatch(sd,td,k=2)
    good=[p[0] for p in pairs if len(p)==2 and p[0].distance < .75*p[1].distance]
    if len(good)<4:return None
    src=np.array([sp[m.queryIdx] for m in good],np.float32);dst=np.array([tp[m.trainIdx] for m in good],np.float32)
    cv2.setRNGSeed(0)
    matrix,mask=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=1000,confidence=.99,refineIters=10)
    if matrix is None:return None
    valid=mask.ravel().astype(bool);n=int(valid.sum())
    if n<4:return None
    pred=src@matrix[:,:2].T+matrix[:,2]; residual=float(np.sqrt(np.mean(np.sum((pred[valid]-dst[valid])**2,1))))
    x0,y0,x1,y1=roi;area=max((x1-x0)*(y1-y0),1)
    spread=float(np.prod(np.ptp(src[valid],axis=0))/area)
    c=np.array([(x0+x1)/2,(y0+y1)/2]);shift=matrix[:,:2]@c+matrix[:,2]-c
    angle=float(np.arctan2(matrix[1,0],matrix[0,0]));scale=float(np.hypot(matrix[0,0],matrix[1,0]))
    return dict(vector=np.r_[shift,scale-1,angle].astype(float).tolist(),inliers=n,matches=len(good),residual=residual,spread=spread)

def image_quality(image,roi):
    im=cv2.resize(np.asarray(image,np.uint8),(160,120));x0,y0,x1,y1=np.asarray(roi,int)
    gray=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY)
    edge=np.abs(cv2.Laplacian(gray,cv2.CV_32F));mid=edge.shape[1]//2
    return float(gray.std()),float(edge.mean()),float(edge[:,:mid].mean()),float(edge[:,mid:].mean())

def motion_metrics(pred,truth,critical):
    pred=normalize(pred);truth=normalize(truth)
    pos=np.linalg.norm((pred[:,POS]-truth[:,POS]).reshape(-1,2,3),axis=-1)
    angles=[]
    for start in (3,11):
        dot=np.abs(np.sum(pred[:,start:start+4]*truth[:,start:start+4],axis=-1));angles.append(np.degrees(2*np.arccos(np.clip(dot,0,1))))
    ori=np.stack(angles,1);g=np.abs(pred[:,GRIP]-truth[:,GRIP])
    critical=np.asarray(critical,bool)
    return dict(xyz_mean_m=float(pos.mean()),xyz_p95_m=float(np.quantile(pos,.95)),xyz_max_m=float(pos.max()),orientation_mean_deg=float(ori.mean()),orientation_p95_deg=float(np.quantile(ori,.95)),gripper_mae=float(g.mean()),critical_xyz_mean_m=float(pos[critical].mean()),critical_orientation_mean_deg=float(ori[critical].mean()),relative_arm_mean_m=float(np.linalg.norm((pred[:,:3]-pred[:,8:11])-(truth[:,:3]-truth[:,8:11]),axis=1).mean()))

class Model:
    def __init__(self,root):
        self.root=Path(root);self.config=json.loads((self.root/'model.json').read_text())
        z=np.load(self.root/'parameters.npz',allow_pickle=False)
        self.a={k:z[k] for k in z.files};self.roi=self.config['roi'];self.sift_cache={};self.regression_cache={}
    def feature(self,im):return descriptor(im,self.roi)
    def distances(self,f,stage,kind='spatial'):
        ids=np.flatnonzero(self.a['stage']==stage)
        delta=(self.a['features'][ids]-f)/self.a['feature_scale']
        if kind=='color':dist=np.mean(delta[:,-18:]**2,axis=1)
        else:dist=np.mean(delta**2,axis=1)
        return ids,dist
    def select(self,f,state,stage,image,mode=None):
        recipe=self.config['recipe'] if mode is None else mode
        ids,dist=self.distances(f,stage,recipe['feature'])
        state_delta=(self.a['entry_states'][ids][:,POS]-np.asarray(state)[POS])/self.a['state_scale']
        sd=np.mean(state_delta**2,axis=1)
        qcols=np.r_[3:7,11:15];qtrain=self.a['entry_states'][ids][:,qcols].copy();qquery=np.asarray(state)[qcols].copy()
        for start in (0,4):
            ref=qtrain[0,start:start+4]
            qtrain[:,start:start+4]*=np.where(np.sum(qtrain[:,start:start+4]*ref,axis=1,keepdims=True)<0,-1,1)
            if np.dot(qquery[start:start+4],ref)<0:qquery[start:start+4]*=-1
        context=np.c_[qtrain,self.a['entry_states'][ids][:,GRIP]];query_context=np.r_[qquery,np.asarray(state)[GRIP]]
        context_scale=np.maximum(context.std(0),np.r_[np.full(8,.02),np.full(2,.04)])
        context=context/context_scale;query_context=query_context/context_scale
        context_weight=recipe.get('context_weight',0.)
        cd=np.mean((context-query_context)**2,axis=1)
        score=dist+recipe['state_weight']*sd+context_weight*cd
        order=np.argsort(score,kind='stable')[:recipe['neighbors']];chosen=ids[order]
        if score[order][0]<1e-10:
            chosen=chosen[:1];order=order[:1];weights=np.ones(1)
        elif recipe.get('weighting','softmax')=='inverse':
            weights=1/np.maximum(score[order],1e-9);weights/=weights.sum()
        else:
            weights=np.exp(-(score[order]-score[order][0])/max(self.config['distance_temperature'],1e-9));weights/=weights.sum()
        query_sift=None;corrections=[];corr=[]
        for i in chosen:
            c=None
            if recipe['geometry']:
                if query_sift is None:query_sift=sift(image,self.roi)
                if int(i) not in self.sift_cache:self.sift_cache[int(i)]=sift(self.a['entry_images'][i],self.roi)
                c=correspondence(self.sift_cache[int(i)],query_sift,self.roi)
            delta=np.zeros(6)
            if c is not None:
                valid=c['inliers']>=self.config['correspondence']['min_inliers'] and c['spread']>=self.config['correspondence']['min_spread'] and c['residual']<=self.config['correspondence']['max_residual']
                v=np.asarray(c['vector'])/self.a['geometry_scale'][stage]
                supported=np.all(np.abs(v)<=self.a['geometry_support'][stage]+1e-6)
                if valid and supported:delta=v@self.a['geometry_map'][stage]
                c.update(valid=bool(valid),supported=bool(supported),xyz_correction=delta.tolist())
            corrections.append(delta);corr.append(c)
        curves=self.a['curves'][chosen].copy()
        for n,i in enumerate(chosen):curves[n][:,POS]+=np.asarray(corrections[n])[None,:]*self.a['correction_envelope'][stage,:,None]
        curve=np.tensordot(weights,curves,axes=(0,0))
        for q in (3,11):
            base=curves[0,:,q:q+4]
            qs=curves[:,:,q:q+4].copy();qs*=np.where(np.sum(qs*base[None],axis=2,keepdims=True)<0,-1.,1.)
            curve[:,q:q+4]=np.tensordot(weights,qs,axes=(0,0))
        curve=normalize(curve)
        regression_diagnostic=None
        if recipe.get('controller','retrieval')=='ridge' and score[order][0]>=1e-10:
            key=(stage,recipe['regression_ridge'],recipe['state_weight'],context_weight,recipe.get('joint_orientation',False))
            if key not in self.regression_cache:
                x=(self.a['features'][ids])/self.a['feature_scale']
                x=np.c_[x/np.sqrt(x.shape[1]),np.sqrt(recipe['state_weight'])*(self.a['entry_states'][ids][:,POS]/self.a['state_scale'])/np.sqrt(6),np.sqrt(context_weight)*context/np.sqrt(10)]
                center=x.mean(0);xc=x-center
                y=self.a['curves'][ids][:,:,POS].reshape(len(ids),-1)
                if recipe.get('joint_orientation',False):
                    qs=self.a['curves'][ids][:,:,qcols].copy()
                    for start in (0,4):qs[:,:,start:start+4]*=np.where(np.sum(qs[:,:,start:start+4]*qs[0:1,:,start:start+4],axis=2,keepdims=True)<0,-1,1)
                    y=np.c_[y,qs.reshape(len(ids),-1)]
                mean=y.mean(0)
                gram=xc@xc.T+recipe['regression_ridge']*np.eye(len(ids))
                coef=np.linalg.solve(gram,y-mean)
                self.regression_cache[key]=(center,xc,coef,mean,float(np.linalg.cond(gram)))
            center,xc,coef,mean,condition=self.regression_cache[key]
            xq=np.r_[(f/self.a['feature_scale'])/np.sqrt(len(f)),np.sqrt(recipe['state_weight'])*(np.asarray(state)[POS]/self.a['state_scale'])/np.sqrt(6),np.sqrt(context_weight)*query_context/np.sqrt(10)]
            prediction=mean+(xq-center)@xc.T@coef
            curve[:,POS]=prediction[:97*6].reshape(97,6)
            if recipe.get('joint_orientation',False):curve[:,qcols]=prediction[97*6:].reshape(97,8)
            curve=normalize(curve)
            regression_diagnostic=dict(condition=condition,feature_distance=float(score[order][0]),exact_source_interpolation=False)
        # A short entry bridge corrects actual measured start discrepancy; held-object
        # intervals use one committed curve and never switch source mid-contact.
        delta=np.asarray(state)[POS]-curve[0,POS]
        bridge=self.a['bridge_envelope'][stage]
        curve[:,POS]+=bridge[:,None]*delta
        for start in (3,11):
            measured=Rotation.from_quat(np.asarray(state)[start:start+4][[1,2,3,0]])
            planned=Rotation.from_quat(curve[:,start:start+4][:,[1,2,3,0]])
            offset=(measured*planned[0].inv()).as_rotvec()
            corrected=Rotation.from_rotvec(bridge[:,None]*offset[None,:])*planned
            curve[:,start:start+4]=corrected.as_quat()[:,[3,0,1,2]]
        durations=np.tensordot(weights,self.a['durations'][chosen],axes=(0,0))
        interval_counts=np.maximum(1,np.rint(durations[:self.config['intervals'][stage]]).astype(int))
        knots=self.a['canonical_knots'][stage,:self.config['intervals'][stage]+1].astype(int)
        plan=resample(curve,knots,interval_counts)
        return plan,dict(source_indices=chosen.tolist(),source_episode_ids=[self.config['episode_ids'][int(self.a['episode'][i])] for i in chosen],weights=weights.tolist(),distance=float(score[order][0]),correspondences=corr,interval_counts=interval_counts.tolist(),initial_bridge_m=delta.tolist(),regression=regression_diagnostic)

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir);manifest=json.loads((self.root/'manifest.json').read_text())
        for name,digest in manifest['artifacts'].items():
            if sha(self.root/name)!=digest:raise ValueError('Artifact identity mismatch '+name)
        self.model=Model(self.root);self.reset()
    def reset(self):
        self.terminal=False;self.sequence_end=False;self.task_effect='unknown';self.stage=0;self.stage_started=False;self.plan=None;self.cursor=0;self.issued=[];self.receipt_count=0;self.pending=None;self.last_packet=None;self.features=None;self.feature_age=0;self.observation_updates=0;self.feature_valid=False;self.feature_source=None;self.feature_rejections=0;self.history=[];self.last_state=None;self.last_image=None;self.latest_raw_feature=None;self.transition_evidence=[];self.selection={};self.settle_issued=0;self.last_attainment=None;self.entry_stage_inferred=False;self.unexpected_receipts=0;self.feature_confidence=0.;self.feature_contradictions=0;self.last_interaction_issue=0;self.current_effect_feature=None;self.current_effect_quality=None
    def _observation(self,o):
        get=o.get if hasattr(o,'get') else lambda n,d=None:getattr(o,n,d)
        im=get('rgb');state=get('robot_state')
        if im is None:raise ValueError('Current head RGB required')
        if state is None:raise ValueError('Current measured EE16 required')
        im=np.asarray(im,dtype=np.uint8);state=normalize(np.asarray(state).reshape(16))
        packet=hashlib.sha256(im.tobytes()+state.tobytes()+str((get('timestamp'),get('action_index'))).encode()).hexdigest()
        self.last_state=state;self.last_image=im
        if packet==self.last_packet:return
        self.last_packet=packet;self.observation_updates+=1;self.feature_age+=1
        f=self.model.feature(im);self.latest_raw_feature=f;self.current_effect_feature=descriptor(im,self.model.config['effect_roi']);self.current_effect_quality=image_quality(im,self.model.config['effect_roi'])
        quality=image_quality(im,self.model.roi);c=self.model.config
        delta=(self.model.a['support_features']-f)/self.model.a['feature_scale'];distance=float(np.min(np.mean(delta**2,axis=1)))
        quality_ok=quality[0]>=c['quality_min_std'] and quality[1]>=c['quality_min_edge'] and bool(np.all(np.array(quality[2:])>=np.array(c['quality_min_halves'])))
        valid=quality_ok and distance<=c['feature_distance_limit']
        self.feature_valid=bool(valid);self.feature_confidence=float(np.exp(-distance/max(c['feature_distance_limit'],1e-8))) if quality_ok else 0.
        if valid:
            if self.features is not None:
                change=float(np.mean(((f-self.features)/self.model.a['feature_scale'])**2))
                if change>c['feature_change_threshold']:self.feature_contradictions+=1
            self.features=f;self.feature_age=0;self.feature_source=dict(observation=self.observation_updates,issued=self.receipt_count,distance=distance)
        else:self.feature_rejections+=1
    def _effect(self,next_stage):
        if not self.feature_valid or self.feature_source is None or self.feature_source['issued']<self.last_interaction_issue:return dict(effect='unknown',reason='geometry is occluded, unsupported, or predates a material-changing interaction',confidence=self.feature_confidence)
        if self.current_effect_quality[0]<self.model.config['effect_quality_min_std'] or self.current_effect_quality[1]<self.model.config['effect_quality_min_edge']:
            return dict(effect='unknown',reason='central material region lacks demonstrated texture support',confidence=0.)
        f=self.current_effect_feature;means=[]
        for stage in range(4):
            proto=self.model.a['effect_features'][self.model.a['effect_stage']==stage]
            dist=np.mean(((proto-f)/self.model.a['effect_feature_scale'])**2,axis=1);means.append(float(np.min(dist)))
        nearest=int(np.argmin(means));ordered=np.sort(means);margin=float(ordered[1]-ordered[0])
        confident=margin>=self.model.config['effect_margin'] and means[nearest]<=self.model.config['effect_distance_limit']
        verdict='supported' if confident and nearest>=next_stage else ('contradicted' if confident and nearest<next_stage else 'unknown')
        return dict(effect=verdict,nearest_visual_stage=nearest,expected_stage=next_stage,distances=means,margin=margin,confidence=self.feature_confidence,meaning='central material-region sleeve/body-fold appearance support; not physical grasp certification')
    def _applicable(self,stage):
        a=self.model.a;mask=a['applicability_stage']==stage
        d=np.linalg.norm((a['applicability_states'][mask]-self.last_state[POS])/a['applicability_scale'][stage],axis=1)
        distance=float(np.min(d));limit=float(a['applicability_limit'][stage])
        return dict(supported=bool(distance<=limit),normalized_distance=distance,learned_limit=limit,stage=int(stage),meaning='recorded free-entry/release measured-pose envelope, not issued endpoint attainment')
    def _start(self):
        if self.features is None:
            self.terminal=True;self.task_effect='unknown';self.selection={'reason':'no supported initial visual feature'};return
        if not self.entry_stage_inferred:
            ef=self._effect(0);nearest=ef.get('nearest_visual_stage',0)
            # Every initial stage consumer uses the complete calibrated verdict.
            # An argmin/margin alone is not supported material-stage evidence.
            if ef['effect']!='supported':
                self.terminal=True;self.sequence_end=False;self.task_effect='unknown';self.selection=dict(reason='calibrated initial material stage is unknown; no invocation or completion inferred',candidate_visual_stage=ef.get('nearest_visual_stage'),effect_evidence=ef);self.entry_stage_inferred=True;return
            if nearest==3:
                applicable=self._applicable(3)
                self.terminal=True;self.sequence_end=bool(applicable['supported']);self.task_effect='supported' if applicable['supported'] else 'unknown';self.selection=dict(reason='calibrated completed visual stage before first send',applicability=applicable,effect_evidence=ef);self.entry_stage_inferred=True;return
            if nearest in (1,2):
                self.stage=nearest
                applicable=self._applicable(nearest)
                if not applicable['supported']:
                    self.terminal=True;self.task_effect='unknown';self.selection=dict(reason='visual progress preserved; measured entry is outside demonstrated support',visual_stage=nearest,applicability=applicable,effect_evidence=ef);self.entry_stage_inferred=True;return
            self.entry_stage_inferred=True
        applicable=self._applicable(self.stage)
        if not applicable['supported']:
            self.terminal=True;self.task_effect='unknown';self.selection=dict(reason='measured free-entry is outside demonstrated support',visual_stage=self.stage,applicability=applicable);return
        self.plan,self.selection=self.model.select(self.features,self.last_state,self.stage,self.last_image)
        self.cursor=0;self.stage_started=True;self.settle_issued=0
        self.history.append(dict(event='skill_entry',stage=self.stage,issued=self.receipt_count,feature_source=self.feature_source,feature_age=self.feature_age,selection=self.selection))
    def predict(self,observation,horizon=16):
        if int(horizon)!=16:raise ValueError('The supported prediction horizon is16')
        self._observation(observation)
        if self.terminal:return np.tile(self.last_state,(16,1)).astype(np.float32)
        if not self.stage_started:self._start()
        if self.terminal:return np.tile(self.last_state,(16,1)).astype(np.float32)
        if self.cursor>=len(self.plan):
            end=self.plan[-1];distance=np.linalg.norm((self.last_state[POS]-end[POS]).reshape(2,3),axis=1)
            self.last_attainment=distance.tolist();attained=bool(np.max(distance)<=self.model.config['attainment_limit_m'])
            effect=self._effect(self.stage+1);applicability=self._applicable(self.stage+1)
            observed_goal=effect['effect']!='contradicted' and applicability['supported']
            # A demonstrated measured next-entry state and the observed fold effect
            # can establish progress independently of a retrieved donor's endpoint.
            # Preserve endpoint error; do not turn source-fit bias into failed effect.
            if effect['effect']=='contradicted':
                effect.update(stage=self.stage,issued=self.receipt_count,measured_attained=attained,endpoint_errors_m=distance.tolist(),next_applicability=applicability,completion_basis='reliable contradictory material effect')
                self.transition_evidence.append(effect);self.terminal=True;self.task_effect='contradicted';self.history.append(dict(event='unsupported_effect',stage=self.stage));return np.tile(end,(16,1)).astype(np.float32)
            if not attained and not observed_goal and self.settle_issued<self.model.config['settle_budget_actions']:
                out=np.tile(end,(16,1));self.pending=out.copy();return out.astype(np.float32)
            effect.update(stage=self.stage,issued=self.receipt_count,measured_attained=attained,endpoint_errors_m=distance.tolist(),next_applicability=applicability,completion_basis=('observed_effect_and_measured_next_entry' if effect['effect']=='supported' else 'issued_sequence_and_measured_next_entry_effect_unknown') if observed_goal else 'issued_plan_and_measured_endpoint')
            self.transition_evidence.append(effect)
            if not attained and not observed_goal:
                self.terminal=True;self.task_effect='unknown';self.history.append(dict(event='unsupported_measured_continuation',stage=self.stage));return np.tile(end,(16,1)).astype(np.float32)
            if self.stage==2:
                self.sequence_end=True;self.terminal=True;self.task_effect=effect['effect'];return np.tile(end,(16,1)).astype(np.float32)
            if effect['effect']=='contradicted':
                # Demonstrations provide no failed-fold retries. Stop here (terminal)
                # instead of fabricating cloth recovery movements.
                self.terminal=True;self.task_effect='contradicted';self.history.append(dict(event='unsupported_effect',stage=self.stage));return np.tile(end,(16,1)).astype(np.float32)
            self.stage+=1;self.stage_started=False;self._start()
        ix=np.minimum(np.arange(self.cursor,self.cursor+16),len(self.plan)-1);out=normalize(self.plan[ix]);self.pending=out.copy()
        return out.astype(np.float32)
    def on_action_issued(self,action):
        a=normalize(np.asarray(action).reshape(16))
        if self.terminal:raise RuntimeError('No actions may be issued after terminal')
        self.issued.append(a.copy());self.receipt_count+=1
        if self.plan is None:raise RuntimeError('Issued action without initialized plan')
        if self.cursor<len(self.plan):
            if np.max(np.abs(a-self.plan[self.cursor]))>2e-5:self.unexpected_receipts+=1
            self.cursor+=1
            counts=self.selection.get('interval_counts',[])
            if len(counts)>=2 and counts[0]<=self.cursor<=counts[0]+counts[1]+1:self.last_interaction_issue=self.receipt_count
        else:self.settle_issued+=1
    def get_debug_state(self):
        return dict(terminal=bool(self.terminal),sequence_end=bool(self.sequence_end),task_effect=self.task_effect,skill=int(self.stage),skill_name=self.model.config['skills'][self.stage],issued_count=int(self.receipt_count),skill_issued=int(self.cursor),skill_plan_length=0 if self.plan is None else len(self.plan),settle_issued=int(self.settle_issued),observation_updates=int(self.observation_updates),feature_valid=bool(self.feature_valid),feature_age=int(self.feature_age),feature_issued_age=0 if self.feature_source is None else int(self.receipt_count-self.feature_source['issued']),feature_geometry_valid=bool(self.feature_source is not None and self.feature_source['issued']>=self.last_interaction_issue),last_interaction_issue=int(self.last_interaction_issue),feature_confidence=float(self.feature_confidence),feature_source=self.feature_source,feature_rejections=int(self.feature_rejections),feature_contradictions=int(self.feature_contradictions),selection=self.selection,measured_attainment_errors_m=self.last_attainment,transition_evidence=self.transition_evidence,history=self.history,unexpected_receipts=self.unexpected_receipts)

def load_policy(bundle_dir):return Policy(bundle_dir)
