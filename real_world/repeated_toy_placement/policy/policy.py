"""Interpretable red-object transfer skills, fitted only from authorized episodes."""
from pathlib import Path
import hashlib
import json
import zlib
import cv2
import numpy as np
from scene_features import scene_vector, effect_decision, table_decision
from fitting_support import local_vector

FEATURE_NAMES = ['cx','cy','area','width','height','cos2theta','sin2theta','solidity','purity','dominance','present']
FEATURE_COLUMNS = [0, 1, 3, 4, 5, 6]


def red_feature(rgb, method='hsv'):
    """Fixed classical alternatives; normalized image geometry and explicit support."""
    annotation_seed = method == 'hsv_seed'
    if annotation_seed:method='hsv'
    image = np.asarray(rgb, dtype=np.uint8)
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    if method == 'hsv':
        mask = (((hsv[:,:,0] <= 9) | (hsv[:,:,0] >= 170)) & (hsv[:,:,1] >= 100) & (hsv[:,:,2] >= 35))
    elif method == 'rgb':
        mask = (r > 1.55*g) & (r > 1.45*b) & (r > 55)
    elif method == 'lab':
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        mask = (lab[:,:,1] > 145) & (r > g*1.3) & (r > b*1.25)
    else:
        raise ValueError(method)
    # Find the identity seed in the lower scene, then recover its entire current
    # connected component. The seed crop must not truncate object geometry.
    full_mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    mask=full_mask.copy()
    mask[:int(.25*h)] = False
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    candidates = [i for i in range(1,n) if stats[i,4] >= 9]
    if not candidates:
        return np.zeros(11, dtype=np.float64)
    candidates.sort(key=lambda i: stats[i,4], reverse=True)
    k = candidates[0]
    ys, xs = np.where(labels == k)
    if annotation_seed:
        # Historical lower-scene geometry is only an offline annotation cue.
        # Current runtime/fitted geometry always uses the entire seeded object.
        second=stats[candidates[1],4] if len(candidates)>1 else 0
    else:
        _,complete_labels,complete_stats,complete_centers=cv2.connectedComponentsWithStats(full_mask,8)
        complete_k=int(complete_labels[ys[0],xs[0]])
        seeded_ids={int(complete_labels[tuple(np.argwhere(labels==i)[0])]) for i in candidates}
        second=max((complete_stats[i,4] for i in seeded_ids if i!=complete_k),default=0)
        ys,xs=np.where(complete_labels==complete_k)
        stats=complete_stats;centers=complete_centers;k=complete_k
    points = np.stack([xs,ys],axis=1).astype(np.float32)
    _, vectors, values = cv2.PCACompute2(points, mean=None)
    direction = vectors[0]
    theta = np.arctan2(direction[1],direction[0])
    hull = cv2.convexHull(points)
    hull_area = max(cv2.contourArea(hull),len(points))
    x,y,ww,hh,area = stats[k]
    purity = float(np.mean((r[ys,xs]-g[ys,xs]) / np.maximum(r[ys,xs],1)))
    return np.array([centers[k,0]/w,centers[k,1]/h,area/(h*w),ww/w,hh/h,
                     np.cos(2*theta),np.sin(2*theta),area/hull_area,purity,
                     area/(area+second),1.],dtype=np.float64)


def basket_feature(rgb):
    """Find repeated closed lattice cells; their connected extent is the basket interior."""
    image=np.asarray(rgb,np.uint8);h,w=image.shape[:2]
    edges=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),20,50)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    mask=np.zeros((h,w),np.uint8)
    for contour in contours:
        x,y,ww,hh=cv2.boundingRect(contour);area=cv2.contourArea(contour)
        if y>.4*h and 8<area<.007*h*w and 2<ww<.12*w and 2<hh<.1*h and x>.1*w and x+ww<.9*w:
            cv2.drawContours(mask,[contour],-1,255,-1)
    k=max(3,int(round(.085*h))|1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    c=max(contours,key=cv2.contourArea);x,y,ww,hh=cv2.boundingRect(c)
    if ww<.15*w or hh<.1*h:return None
    return np.array([x/w,y/h,(x+ww)/w,(y+hh)/h])


def normalize_actions(actions):
    a=np.asarray(actions,dtype=np.float64).copy()
    for q in (slice(3,7),slice(11,15)):
        norm=np.linalg.norm(a[...,q],axis=-1,keepdims=True)
        if np.any(norm<1e-10):raise ValueError('Invalid quaternion')
        a[...,q]/=norm
    a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
    if not np.isfinite(a).all():raise ValueError('Nonfinite action')
    return a


def feature_score(raw,config):
    f=np.asarray(raw,float)
    name=config.get('representation','area_quality')
    if name=='height':return float(f[4])
    if name=='width':return float(f[3])
    if name=='area':return float(f[2])
    if name=='shape_quality':return float(f[7]*f[8]*f[9])
    if name=='area_quality':return float(f[2]*f[7]*f[8]*f[9])
    raise ValueError('Unknown confidence representation '+name)


def current_feature_supported(raw,config):
    f=np.asarray(raw,float)
    return bool(f[10] and feature_score(f,config)>=config['score_threshold'] and f[8]>=config['purity_min'])


class FeatureMemory:
    """Current detections and last supported geometry remain separate."""
    def __init__(self, config):
        self.config=config;self.feature=None;self.age=0;self.valid=False
        self.source='none';self.count=0;self.confidence=0.;self.previous=None
        self.fresh=False;self.contradiction=False

    def update(self, raw, observation_number):
        f=np.asarray(raw,float);self.age+=1;self.fresh=False;self.contradiction=False
        supported=current_feature_supported(f,self.config)
        if not supported:
            self.source='historical' if self.feature is not None else 'none';self.count=0
            return
        if self.feature is not None:
            jump=float(np.linalg.norm(f[:2]-self.feature[:2]))
            self.contradiction=jump>self.config['stationary_distance']
        stable=self.previous is not None and np.linalg.norm(f[:2]-self.previous[:2])<=self.config['stationary_distance']
        self.count=self.count+1 if stable else 1
        self.previous=f.copy();self.feature=f.copy();self.age=0;self.valid=True;self.fresh=True
        self.confidence=float(min(f[7],f[8],f[9]));self.source='current'

    def debug(self):
        return {'feature':None if self.feature is None else self.feature.tolist(),'age_observations':self.age,
                'valid':self.valid,'fresh':self.fresh,'source':self.source,'confidence':self.confidence,
                'stable_observations':self.count,'contradiction':self.contradiction}


def select_source(model, feature, state, arm):
    ids=np.where(model['arms']==arm)[0]
    if not len(ids):raise ValueError('No demonstrated source for selected arm')
    query=np.asarray(feature)[FEATURE_COLUMNS]
    d=np.sum(((model['features'][ids][:,FEATURE_COLUMNS]-query)/model['feature_scale'])**2,axis=1)
    # Active-arm measured entry state is a causal tie-breaker and motion-support cue.
    j=8*arm
    ds=np.sum(((model['starts'][ids,j:j+3]-state[j:j+3])/model['start_scale'][arm])**2,axis=1)
    scores=d+model['state_weight']*ds
    return int(ids[np.argmin(scores)]),float(np.min(scores))


def choose_arm(model,feature):
    return int(model['arm_left_value'] if feature[0]<model['arm_threshold'] else 1-model['arm_left_value'])


def plan_skill(model, feature, state, arm, recipe=None):
    recipe=recipe or model['recipe'];idx,support=select_source(model,feature,state,arm)
    start,stop=model['offsets'][idx:idx+2];plan=model['actions'][start:stop].copy()
    j=arm*8;other=(1-arm)*8;knots=model['knots'][idx]
    close,lift,release=map(int,knots)
    length=len(plan);t=np.arange(length)
    # Preserve inactive arm at the measured entry, instead of copying unrelated source movement.
    plan[:,other:other+8]=state[other:other+8]
    if recipe=='affine':
        x=np.r_[1.,np.asarray(feature)[:2]];x0=np.r_[1.,model['features'][idx,:2]]
        delta=(x-x0)@model['calibration'][arm]
        weight=np.interp(t,[0,close,lift,release,length-1],[0,1,1,0,0])
        plan[:,j:j+3]+=weight[:,None]*delta
    elif recipe=='calibrated':
        phi=np.r_[1.,(np.asarray(feature)[FEATURE_COLUMNS]-model['feature_mean'])/model['feature_scale']]
        delta=phi@model['calibration_shape'][arm]-plan[close,j:j+3]
        grasp_weight=np.interp(t,[0,close,lift,release,length-1],[0,1,1,0,0])
        release_delta=model['release_mean'][arm]-plan[release,j:j+3]
        release_weight=np.interp(t,[0,close,lift,release,length-1],[0,0,0,1,0])
        plan[:,j:j+3]+=grasp_weight[:,None]*delta+release_weight[:,None]*release_delta
    # Entry warp decays before contact, leaving the entire demonstrated interaction intact.
    entry_delta=np.asarray(state[j:j+3])-plan[0,j:j+3]
    weight=1-np.minimum(t/max(close,1),1)
    plan[:,j:j+3]+=weight[:,None]*entry_delta
    # Quaternion shortest-arc interpolation only on the entry approach.
    source=plan[0,j+3:j+7].copy();current=np.asarray(state[j+3:j+7],float)
    if np.dot(source,current)<0:current=-current
    plan[:,j+3:j+7]+=weight[:,None]*(current-source)
    plan=normalize_actions(plan)
    return plan,{'source_index':idx,'source_episode':str(model['episode_ids'][idx]),'support_distance':support,
                 'arm':int(arm),'close':close,'lift':lift,'release':release,'recipe':recipe}


def model_from_files(bundle_dir):
    root=Path(bundle_dir);manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Artifact hash mismatch: '+name)
    parameters=json.loads((root/'parameters.json').read_text())
    with np.load(root/'model.npz',allow_pickle=False) as source:
        model={name:source[name] for name in source.files}
    model.update(parameters)
    return model


class Policy:
    def __init__(self,model):self.model=model;self.reset()

    def reset(self):
        self.memory=FeatureMemory(self.model['confidence']);self.plan=None;self.plan_info=None
        self.progress=0;self.issued=[];self.last_issued=None;self.pending=None;self.pending_cursor=0
        self.terminal=False;self.sequence_end=False;self.task_effect='unknown';self.mode='observe'
        self.observations=0;self.last_packet=None;self.last_state=None;self.last_raw=None
        self.wait_ticks=0;self.bin_ticks=0;self.cycles=0;self.transitions=[];self.measured_attainment=None
        self.basket=np.asarray(self.model['basket'],float);self.events=[]
        self.nonprogress_observations=0;self.last_invocation_feature=None;self.previous_effect='unknown'
        self.initial_head=None;self.scene=None;self.effect_evidence={'verdict':'unknown'}
        self.current_local={};self.current_head_hsv=None;self.local_alignment=None
        self.last_feature_packet=None;self.cached_effect_prediction=None
        self.cached_table_prediction=None;self.table_evidence={'verdict':'unknown'}

    def _packet(self,observation):
        rgb=np.asarray(observation.get('rgb'))
        state=np.asarray(observation.get('robot_state'),float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Current measured RAW16 state required')
        if rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('Current head RGB required')
        views=observation.get('rgb_views') or {'head':rgb}
        if 'effect_columns' in self.model:
            missing=[k for k in ('head','wrist_1','wrist_2') if k not in views]
            if missing:raise ValueError('Current scene evidence requires declared cameras '+str(missing))
        feature_packet=(tuple((k,zlib.crc32(np.asarray(v).tobytes())) for k,v in sorted(views.items())),state.tobytes())
        signature=feature_packet+(observation.get('timestamp'),observation.get('action_index'))
        fresh=signature!=self.last_packet
        if fresh:
            self.last_packet=signature;self.observations+=1;self.last_state=state.copy()
            self.table_evidence={'verdict':'unknown','current_observation':self.observations,'reason':'not_yet_consumed'}
            if self.initial_head is None:self.initial_head=rgb.copy()
            if feature_packet!=self.last_feature_packet:
                self.last_feature_packet=feature_packet
                self.last_raw=red_feature(rgb,self.model['detector'])
                if 'effect_columns' in self.model:
                    self.scene=scene_vector(views,self.initial_head,state)
                    self.cached_effect_prediction=effect_decision(self.model,self.scene)
                    if 'table_components' in self.model:self.cached_table_prediction=table_decision(self.model,self.scene)
                self.current_head_hsv=red_feature(rgb,'hsv')
                self.current_local={k:red_feature(v,'hsv') for k,v in views.items() if k.startswith('wrist_')}
            self.memory.update(self.last_raw,self.observations)
            if self.plan_info is not None and self.progress>self.plan_info['close'] and not self.memory.fresh:
                self.memory.valid=False
        return state,fresh

    def _table(self):
        f=self.memory.feature
        geometric=bool(f is not None and self.memory.fresh and self.memory.count>=self.model['stable_observations']
                    and self.model['table_y'][0]<=f[1]<=self.model['table_y'][1]
                    and f[1]+f[4]/4<self.basket[1]
                    and self.model['table_x'][0]<=f[0]<=self.model['table_x'][1])
        self.table_evidence={'verdict':'unknown','geometric_entry':geometric,'current_observation':self.observations}
        if not geometric or self.cached_table_prediction is None:return False
        supported,evidence=self.cached_table_prediction;arm=choose_arm(self.model,f)
        _,distance=select_source(self.model,f,self.last_state,arm)
        ceiling=float(self.model['table_source_support_max'][arm]);source_supported=distance<=ceiling
        open_grip=all(self.last_state[a*8+7]>=self.model['grip_thresholds'][a] for a in (0,1))
        self.table_evidence={**evidence,'current_observation':self.observations,'geometric_entry':True,
            'source_distance':distance,'source_support_max':ceiling,'source_supported':bool(source_supported),'candidate_gripper_open':open_grip,
            'verdict':'released_table_supported' if supported and source_supported and open_grip else 'unknown'}
        return bool(supported and source_supported and open_grip)

    def _effect(self,state):
        self.effect_evidence={'verdict':'unknown','current_observation':self.observations,'reason':'insufficient_current_support'}
        f=self.memory.feature
        if f is None or not self.memory.fresh:return 'unknown'
        b=self.basket
        inside=bool(b[0]<=f[0]<=b[2] and b[1]<=f[1]<=b[3])
        # Current task effect needs fresh visual support and a measured open gripper.
        if inside and self.plan_info is not None:
            arm=self.plan_info['arm'];open_grip=state[arm*8+7]>=self.model['grip_thresholds'][arm]
            release_issued=self.progress>self.plan_info['release']
            if open_grip and release_issued and self.scene is not None and 'effect_columns' in self.model:
                supported,evidence=self.cached_effect_prediction
                self.effect_evidence=dict(evidence)
                self.effect_evidence.update({'current_observation':self.observations,'robot_open':bool(open_grip),'accepted_release':bool(release_issued)})
                return 'object_in_basket' if supported else 'unknown'
            self.effect_evidence={'verdict':'unknown','robot_open':bool(open_grip),'accepted_release':bool(release_issued)}
            return 'unknown'
        if self._table():return 'object_on_table'
        return 'unknown'

    def _begin(self,state):
        if not self._table():raise RuntimeError('Unsupported released-table invocation')
        f=self.memory.feature
        if self.last_invocation_feature is None or np.linalg.norm(f[:2]-self.last_invocation_feature[:2])>self.model['confidence']['stationary_distance']:
            self.nonprogress_observations=0
        self.last_invocation_feature=f.copy()
        arm=choose_arm(self.model,f)
        self.plan,self.plan_info=plan_skill(self.model,f,state,arm)
        self.local_alignment={'applied':False,'reason':'awaiting_current_local_support'}
        self.progress=0;self.wait_ticks=0;self.bin_ticks=0;self.cycles+=1;self.mode='transfer'
        self.task_effect='object_on_table';self.sequence_end=False
        self.transitions.append({'observation':self.observations,'event':'supported_table_reinvocation','arm':arm,
                                 'source_episode':self.plan_info['source_episode']})

    def _refine_grasp(self,state):
        if self.plan is None or 'local_lead' not in self.model or (self.local_alignment and self.local_alignment.get('applied')):return
        arm=self.plan_info['arm'];j=8*arm;close=self.plan_info['close'];view='wrist_2' if arm==0 else 'wrist_1'
        if not 0<self.progress<close:return
        if self.current_head_hsv is None or not self.current_head_hsv[10]:return
        if state[j+7]<self.model['grip_thresholds'][arm]:return
        if view not in self.current_local:return
        f=self.current_local[view]
        x=local_vector(f,self.current_head_hsv,state,arm)
        z=(x-self.model[f'local_mean_{arm}'])/self.model[f'local_scale_{arm}']
        distance=float(np.mean((self.model[f'local_bank_{arm}']-z)**2,axis=1).min())
        negative_distance=float(np.mean((self.model[f'local_negative_bank_{arm}']-z)**2,axis=1).min())
        confidence=negative_distance/(distance+negative_distance+1e-12)
        quality=float(f[2]*f[8])
        if distance>self.model[f'local_support_{arm}'] or quality<self.model[f'local_quality_min_{arm}'] or confidence<self.model[f'local_confidence_threshold_{arm}']:
            self.local_alignment={'applied':False,'reason':'local_geometry_unknown','distance':distance,'quality':quality,'confidence':confidence};return
        estimate=np.r_[1,z]@self.model[f'local_coef_{arm}']
        if np.any(estimate[:3]<self.model[f'local_delta_min_{arm}']) or np.any(estimate[:3]>self.model[f'local_delta_max_{arm}']):
            self.local_alignment={'applied':False,'reason':'local_correction_outside_demonstrated_support','distance':distance};return
        goal=state[j:j+3]+estimate[:3];delta=goal-self.plan[close,j:j+3]
        if np.linalg.norm(delta)/max(close-self.progress,1)>self.model[f'local_step_limit_{arm}']:
            self.local_alignment={'applied':False,'reason':'insufficient_supported_approach_duration','distance':distance};return
        before=self.plan[close,j:j+7].copy();t=np.arange(len(self.plan))
        weights=np.interp(t,[self.progress,close,self.plan_info['lift'],self.plan_info['release'],len(self.plan)-1],[0,1,1,0,0])
        self.plan[:,j:j+3]+=weights[:,None]*delta
        q=state[j+3:j+7]+estimate[3:7];q/=np.linalg.norm(q)
        source=self.plan[close,j+3:j+7].copy()
        if q@source<0:q=-q
        def multiply(a,b):
            return np.r_[a[0]*b[0]-a[1:]@b[1:],a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:],b[1:])]
        rotation=multiply(q,np.r_[source[0],-source[1:]])
        if rotation[0]<0:rotation=-rotation
        angle=np.arccos(np.clip(rotation[0],-1,1));axis=rotation[1:]/max(np.sin(angle),1e-12)
        qw=np.interp(t,[self.progress,close,self.plan_info['release'],len(self.plan)-1],[0,1,1,0])
        for k in range(self.progress,len(self.plan)):
            factor=np.r_[np.cos(angle*qw[k]),axis*np.sin(angle*qw[k])]
            self.plan[k,j+3:j+7]=multiply(factor,self.plan[k,j+3:j+7])
        self.plan=normalize_actions(self.plan)
        self.local_alignment={'applied':True,'observation':self.observations,'progress':self.progress,'view':view,
                              'distance':distance,'quality':quality,'confidence':confidence,'old_grasp':before.tolist(),
                              'new_grasp':self.plan[close,j:j+7].tolist(),'xyz_delta':delta.tolist(),
                              'rotation_delta_degrees':float(2*np.degrees(angle))}

    def predict(self,observation,horizon=16):
        if horizon!=16:raise ValueError('This policy uses horizon16 RAW16')
        state,fresh=self._packet(observation)
        if self.terminal:
            result=np.repeat(state[None],horizon,0)
        else:
            if fresh:self.nonprogress_observations+=1
            if fresh and self.plan_info is not None:self.task_effect=self._effect(state)
            if fresh and self.task_effect=='object_in_basket' and self.previous_effect!='object_in_basket':
                self.nonprogress_observations=0
            self.previous_effect=self.task_effect
            if self.plan is not None:
                if fresh:self._refine_grasp(state)
                j=self.plan_info['arm']*8
                reference=self.plan[min(max(self.progress-1,0),len(self.plan)-1)]
                self.measured_attainment={'xyz_error_m':float(np.linalg.norm(state[j:j+3]-reference[j:j+3])),
                                          'measured_gripper':float(state[j+7]),'issued_progress':self.progress}
                if fresh:self.task_effect=self._effect(state)
                # Reliable external replacement invalidates an obsolete post-release retreat.
                # A grasp/carry is never restarted, and the new invocation uses measured entry.
                if (fresh and self.progress>self.plan_info['release'] and self._table()
                    and state[j+7]>=self.model['grip_thresholds'][self.plan_info['arm']]
                    and state[j+2]>=self.model['reentry_clearance'][self.plan_info['arm']]
                    and state[j+1]<=self.model['reentry_return_y'][self.plan_info['arm']]):
                    self.transitions.append({'observation':self.observations,'event':'new_table_after_released_interaction','task_effect':self.task_effect})
                    self.plan=None;self.mode='observe'
                if self.plan is not None and self.progress>=len(self.plan):
                    self.sequence_end=True;self.mode='verify';self.plan=None
                    self.transitions.append({'observation':self.observations,'event':'source_motion_issued','task_effect':self.task_effect})
            if self.plan is None:
                if fresh and self._table():self._begin(state)
                elif fresh:
                    self.wait_ticks+=1
                    if self.task_effect=='object_in_basket':self.bin_ticks+=1
                    else:self.bin_ticks=0
                    if self.cycles and self.bin_ticks>=self.model['settle_observations']:
                        self.terminal=True;self.mode='terminal_verified'
                    elif self.wait_ticks>=self.model['unsupported_observation_budget']:
                        self.terminal=True;self.mode='terminal_unknown';self.task_effect='unknown'
            if self.nonprogress_observations>=self.model['unsupported_observation_budget']:
                self.terminal=True;self.mode='terminal_no_progress';self.task_effect='unknown'
            if self.plan is None or self.terminal:
                # Keep the last accepted target when available; measured feedback is not an issued target.
                hold=self.last_issued if self.last_issued is not None else state
                result=np.repeat(hold[None],horizon,0)
            else:
                indices=np.minimum(np.arange(self.progress,self.progress+horizon),len(self.plan)-1)
                result=self.plan[indices].copy()
        result=normalize_actions(result).astype(np.float32)
        self.pending=result.copy();self.pending_cursor=0
        return result

    def on_action_issued(self,action):
        target=np.asarray(action,dtype=np.float64)
        if target.shape!=(16,) or not np.isfinite(target).all():raise ValueError('Invalid accepted action')
        if self.terminal:raise RuntimeError('Adapter must sample fresh terminal before send')
        if self.pending is None or self.pending_cursor>=len(self.pending):raise RuntimeError('No pending prediction receipt')
        if not np.allclose(target,self.pending[self.pending_cursor],rtol=0,atol=2e-6):raise RuntimeError('Out-of-order or unpredicted action')
        self.pending_cursor+=1;self.issued.append(target.copy());self.last_issued=target.copy()
        if self.plan is not None:self.progress+=1

    def get_debug_state(self):
        return {'terminal':bool(self.terminal),'sequence_end':bool(self.sequence_end),'task_effect':self.task_effect,
                'mode':self.mode,'issued_actions':len(self.issued),'plan_progress':self.progress,
                'plan_length':None if self.plan is None else len(self.plan),'cycles':self.cycles,
                'observations':self.observations,'feature_state':self.memory.debug(),'source':self.plan_info,
                'measured_attainment':self.measured_attainment,'transitions':self.transitions[-10:],
                'nonprogress_observations':self.nonprogress_observations,
                'current_support_evidence':self.effect_evidence,'local_alignment':self.local_alignment,
                'table_support_evidence':self.table_evidence,
                'executed_prefix':1,'nominal_hz':15}


def load_policy(bundle_dir):return Policy(model_from_files(bundle_dir))
