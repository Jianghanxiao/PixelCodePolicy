"""Demonstration-fitted, CPU-only three-transfer policy. No source data at runtime."""
from pathlib import Path
import json
import numpy as np
import cv2

XYZ = [0, 1, 2, 8, 9, 10]
Q = (slice(3, 7), slice(11, 15))
GRID = np.array([0, 24, 36, 54, 78, 90, 102, 120])


def normalize(a):
    a = np.asarray(a, dtype=np.float64).copy()
    for q in Q:
        n = np.linalg.norm(a[..., q], axis=-1, keepdims=True)
        a[..., q] /= np.maximum(n, 1e-12)
    a[..., [7, 15]] = np.clip(a[..., [7, 15]], 0, 1)
    return a


def detections(rgb, method='split'):
    """Cavity chroma components, distance maxima, and ellipse geometry.

    Connected cavities are split only when they contain multiple separated,
    thick interior maxima. Low-support fragments are omitted, never fresh facts.
    RGB channels follow the declared recording profile without conversion swaps.
    """
    if rgb is None:
        return []
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([85, 40, 25]), np.array([112, 255, 200]))
    mask[:25] = 0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    work = dist.copy()
    peaks = []
    for _ in range(3):
        _, val, _, p = cv2.minMaxLoc(work)
        if val < 10:
            break
        peaks.append([p[0], p[1], val])
        cv2.circle(work, p, 34, 0, -1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < 650:
            continue
        pp = [p for p in peaks if labels[int(p[1]), int(p[0])] == label]
        if not pp:
            continue
        yy, xx = np.where(labels == label)
        assignment = np.argmin((xx[:, None] - np.array(pp)[:, 0]) ** 2 +
                              (yy[:, None] - np.array(pp)[:, 1]) ** 2, axis=1)
        for j, p in enumerate(pp):
            part = np.zeros_like(mask)
            part[yy[assignment == j], xx[assignment == j]] = 255
            contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if len(c) < 10 or area < 500:
                continue
            (cx, cy), axes, angle = cv2.fitEllipse(c)
            if max(axes) > 110 or min(axes) < 12:
                continue
            moments=cv2.moments(c)
            centroid=np.array([moments['m10']/moments['m00'],moments['m01']/moments['m00']])
            center_gap=float(np.linalg.norm(np.array([cx,cy])-centroid))
            if method == 'peaks' or np.linalg.norm(np.array([cx, cy]) - p[:2]) > 25:
                cx, cy = p[:2]
            if method == 'centroid' or (method=='hybrid' and center_gap>3):
                m = cv2.moments(c)
                cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
            solidity = min(1., area / max(np.pi * np.prod(axes) / 4, 1))
            quality = float(min(1., p[2] / 16) * min(1., area / 1200) * solidity)
            result.append({'uv': np.array([cx, cy]), 'quality': quality,
                           'area': float(area), 'radius': float(p[2]),
                           'split': len(pp) > 1,'center_gap':center_gap})
    return sorted(result, key=lambda d: -d['uv'][1])


def stack_measurement(rgb):
    if rgb is None:return None
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=np.uint8((hsv[:,:,0]>=80)&(hsv[:,:,0]<=115)&(hsv[:,:,1]>=60)&(hsv[:,:,2]>=30))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    area=int(mask[95:210,130:220].sum())
    if area<1200:return None
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]<900:continue
        cs,_=cv2.findContours(np.uint8(labels==i),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        c=max(cs,key=cv2.contourArea)
        if len(c)<10:continue
        (x,y),axes,angle=cv2.fitEllipse(c)
        if abs(x-175)<32 and 110<y<170:candidates.append((x,y))
    if len(candidates)!=1:return None
    return np.array([candidates[0][1],area],dtype=float)


class FeatureState:
    """Causal table-geometry memory; removed/held geometry is invalidated."""
    def __init__(self, config):
        self.config = config
        self.objects = []
        self.time = 0
        self.last_detections = []
        self.target = None
        self.target_age = None
        self.target_confidence = 0.
        self.update_log = []
        self.pending = {}
        self.stack_observation = None
        self.admission_reason = 'awaiting_three_supported_sources'

    def update(self, rgb, state, active=-1, arm=-1):
        self.time += 1
        ds = detections(rgb, self.config['feature_method'])
        self.stack_observation = stack_measurement(rgb)
        self.last_detections = ds
        if not self.objects:
            supported=(len(ds)==3 and all(np.isfinite(d['quality']) and
                       d['quality']>=self.config['min_update_quality'] and
                       np.asarray(d['uv']).shape==(2,) and np.isfinite(d['uv']).all()
                       for d in ds))
            self.admission_reason=('supported_initial_sources' if supported else
                                   'insufficient_initial_confidence' if len(ds)==3 else
                                   'awaiting_three_supported_sources')
            if supported:
                if 'source_order_coeff' in self.config:
                    def order(d):
                        u,v=(d['uv']-[160.,120.])/[160.,120.]
                        return np.array([1.,u,v,u*u,u*v,v*v])@self.config['source_order_coeff'][str(int(d['uv'][0]>160))]
                    ds=sorted(ds,key=order)
                self.objects = [{'uv': d['uv'].copy(), 'age': 0,
                                 'confidence': d['quality'], 'valid': True,
                                 'source': 'current_head_cavity', 'last_seen': self.time,
                                 'area':d['area'],'anchor_uv':d['uv'].copy(),'initial_center_gap':d['center_gap']}
                                for d in ds]
            return
        if active >= 0 and arm >= 0 and state[arm * 8 + 7] < .2:
            self.objects[active]['valid'] = False
            self.objects[active]['source'] = 'invalidated_by_measured_closure'
        eligible = [i for i, o in enumerate(self.objects) if o['valid']]
        for o in self.objects:
            o['age'] += 1
        # Exhaustive tiny matching; a detection cannot refresh two identities.
        pairs = sorted((float(np.linalg.norm(o['uv'] - d['uv'])), i, j)
                       for i, o in enumerate(self.objects) if i in eligible
                       for j, d in enumerate(ds))
        taken_i, taken_j = set(), set()
        for distance, i, j in pairs:
            if i in taken_i or j in taken_j:
                continue
            d, o = ds[j], self.objects[i]
            if distance > self.config['tracking_gate_px'] or d['quality'] < self.config['min_update_quality']:
                continue
            if arm>=0 and state[arm*8+7]<.8 and np.linalg.norm(d['uv']-o['anchor_uv'])>8:
                continue
            if not (.8 <= d['area']/o['area'] <= 1.1 and d['center_gap'] <= 2.):
                continue
            # The stack region is a distinct relation, not an untouched source.
            if np.linalg.norm(d['uv'] - np.array(self.config['stack_uv'])) < 38 and i != active:
                continue
            old = o['uv'].copy()
            o.update(uv=d['uv'].copy(), age=0, confidence=d['quality'],
                     source='current_head_cavity', last_seen=self.time)
            self.update_log.append({'id': i, 'step': self.time, 'delta_px': float(np.linalg.norm(old-d['uv']))})
            taken_i.add(i); taken_j.add(j)
        # A preceding manipulation can push an unpicked bowl. Reidentify the
        # unique remaining same-side cavity only after two consistent views and
        # after the other untouched identities have been accounted for.
        missing=[i for i in eligible if i not in taken_i]
        for i in missing if (arm<0 or state[arm*8+7]>.8) else []:
            o=self.objects[i]
            choices=[(j,d) for j,d in enumerate(ds) if j not in taken_j
                     and (d['uv'][0]>160)==(o['uv'][0]>160)
                     and np.linalg.norm(d['uv']-np.array(self.config['stack_uv']))>=38
                     and np.linalg.norm(d['uv']-o['uv'])<110
                     and d['quality']>=.5 and d['center_gap']<=3.
                     and d['area']>=.8*o['area']]
            # Other sources can themselves be occluded. A cavity is still
            # identifiable if its nearest same-side remaining identity has a
            # clear geometric margin over every competing stale identity.
            choices=[(j,d) for j,d in choices if all(
                np.linalg.norm(d['uv']-self.objects[h]['uv'])-
                np.linalg.norm(d['uv']-o['uv'])>20
                for h in missing if h!=i and (self.objects[h]['uv'][0]>160)==(o['uv'][0]>160))]
            if len(choices)==1:
                j,d=choices[0];previous=self.pending.get(i)
                if (previous is not None and np.linalg.norm(previous-d['uv'])<24) or (d['quality']>=.9 and d['center_gap']<1.):
                    delta=float(np.linalg.norm(o['uv']-d['uv']))
                    o.update(uv=d['uv'].copy(),age=0,confidence=d['quality'],area=d['area'],
                             source='supported_reidentification',last_seen=self.time,anchor_uv=d['uv'].copy())
                    self.update_log.append({'id':i,'step':self.time,'delta_px':delta,'reidentified':True})
                    self.pending.pop(i,None)
                    taken_j.add(j)
                else:self.pending[i]=d['uv'].copy()
            else:self.pending.pop(i,None)
        target = [d for d in ds if np.linalg.norm(d['uv'] - np.array(self.config['stack_uv'])) < 38]
        if len(target) == 1 and target[0]['quality'] >= self.config['min_update_quality']:
            self.target = target[0]['uv'].copy()
            self.target_age = 0
            self.target_confidence = target[0]['quality']
        elif self.target_age is not None:
            self.target_age += 1

    def entry(self, stage):
        applicable,reason=self.source_status(stage)
        if not applicable:
            raise ValueError('source entry is unavailable: '+reason)
        return self.objects[stage]['uv'].copy()

    def source_status(self, stage):
        if not 0<=stage<len(self.objects):return False,self.admission_reason
        source=self.objects[stage]
        if not source['valid']:return False,'source_geometry_invalidated'
        if not np.isfinite(source['confidence']) or source['confidence']<self.config['min_update_quality']:
            return False,'source_confidence_unsupported'
        if np.asarray(source['uv']).shape!=(2,) or not np.isfinite(source['uv']).all():
            return False,'source_geometry_nonfinite'
        # Age is provenance, not an expiry. A valid, reliable earlier estimate
        # remains applicable through ordinary missing/occluded observations.
        return True,'current_geometry' if source['age']==0 else 'reliable_historical_geometry'

    def effect(self, stage, origin, transfer_stage=None):
        """Tri-state visual relation; source disappearance alone is insufficient."""
        if any(o['valid'] and j != stage and np.linalg.norm(o['uv']-origin) < 48
               for j, o in enumerate(self.objects)):
            return 'unknown', 'another source overlaps the vacated-source region'
        near = [d for d in self.last_detections
                if np.linalg.norm(d['uv'] - origin) < self.config['source_persistence_px']
                and d['quality'] >= self.config['min_effect_quality']]
        if near:
            return 'contradicted', 'a well-supported cavity remains at the invoked source'
        if self.stack_observation is not None and 'stack_means' in self.config:
            distances=np.linalg.norm((np.asarray(self.config['stack_means'])-self.stack_observation)/self.config['stack_scale'],axis=1)
            inferred=int(np.argmin(distances))
            if inferred>=(stage if transfer_stage is None else transfer_stage) and distances[inferred]<5:
                return 'supported', 'source is absent and fitted cavity-height/area growth supports the stack relation'
        return 'unknown', 'source/stack evidence is occluded or ambiguous'

    def debug(self):
        return {'initial_admission':self.admission_reason,
                'objects': [{**o, 'uv': o['uv'].tolist(),'anchor_uv':o['anchor_uv'].tolist()} for o in self.objects],
                'target_uv': None if self.target is None else self.target.tolist(),
                'target_age': self.target_age, 'target_confidence': self.target_confidence}


def design(uv, state, previous_same, kind, stage=0, next_uv=None):
    u, v = (np.asarray(uv) - [160., 120.]) / [160., 120.]
    if kind.startswith('pooled'):
        s1,s2=float(stage==1),float(stage==2)
        values=[1.,u,v,u*u,u*v,v*v,s1,s2,float(previous_same),
                s1*previous_same,s2*previous_same,s2*u,s2*v]
        if kind in ('pooled_interactions','pooled_mode','pooled_state','pooled_context','pooled_context_state'):values += [s1*u,s1*v]
        if kind in ('pooled_mode','pooled_state'):values += [previous_same*u,previous_same*v]
        if kind=='pooled_state':
            values += ((np.asarray(state)[XYZ]-np.array([-.25,-.15,1.,.25,-.15,1.]))/.2).tolist()
        if kind in ('pooled_context','pooled_context_state'):
            has=float(next_uv is not None)
            nu,nv=(np.asarray(next_uv if next_uv is not None else [160.,120.])-[160.,120.])/[160.,120.]
            same=float(has and ((nu>0)==(u>0)))
            values += [has,same,has*nu,has*nv,same*nu,same*nv]
        if kind=='pooled_context_state':
            values += ((np.asarray(state)[XYZ]-np.array([-.25,-.15,1.,.25,-.15,1.]))/.2).tolist()
        return np.array(values)
    basic = [1., u, v, float(previous_same)]
    if kind in ('quadratic','compact_quadratic'):
        basic += [u*u, u*v, v*v, u*previous_same, v*previous_same]
    # Entry geometry is observed at this skill, never an episode-initial proxy.
    if not kind.startswith('compact'):
        basic += ((np.asarray(state)[XYZ] - np.array([-.25, -.15, 1., .25, -.15, 1.])) / .2).tolist()
    return np.array(basic)


def canonical(a):
    a = normalize(a)
    for q in Q:
        for t in range(1, len(a)):
            if a[t-1, q] @ a[t, q] < 0:
                a[t, q] *= -1
        if a[0, q][0] < 0:
            a[:, q] *= -1
    return a


def make_plan(params, config, stage, arm, previous_arm, uv, measured, next_uv=None):
    key = f's{stage}a{arm}'
    x = design(uv, measured, previous_arm == arm, config['design'],stage,next_uv)
    mean, scale = params[key+'_mean'], params[key+'_scale']
    z = (x-mean)/scale
    z[0] = 1.
    bank_x = params[key+'_x']
    distance = np.linalg.norm((bank_x[:, 1:] - x[1:]) / scale[1:], axis=1)
    support = float(distance.min())
    if config['controller'] == 'retrieval':
        j = int(np.argmin(distance))
        shape = params[key+'_y'][j].copy()
        lengths = params[key+'_lengths'][j].copy()
    else:
        shape = np.tensordot(z, params[key+'_coef'], axes=1)
        lengths = z @ params[key+'_durcoef']
        if config['controller']=='ridge_local':
            same_next=int(next_uv is not None and ((next_uv[0]>160)==(uv[0]>160)))
            role=np.array([stage,int(previous_arm==arm),same_next])
            compatible=np.where(np.all(params[key+'_roles']==role,axis=1))[0]
            if len(compatible):
                ds=np.linalg.norm((params[key+'_uv'][compatible]-uv)/40.,axis=1)
                if same_next:ds+=np.linalg.norm((params[key+'_nextuv'][compatible]-next_uv)/40.,axis=1)
                chosen=compatible[np.argsort(ds)[:config['local_neighbors']]]
                dd=np.sort(ds)[:len(chosen)]
                weights=1/(dd*dd+.25);weights/=weights.sum()
                bz=(bank_x[chosen]-mean)/scale;bz[:,0]=1
                residual=params[key+'_y'][chosen]-np.tensordot(bz,params[key+'_coef'],axes=1)
                shape+=config['local_gain']*np.tensordot(weights,residual,axes=1)
                lengths+=config['local_gain']*(weights@(params[key+'_lengths'][chosen]-bz@params[key+'_durcoef']))
    # Durations stay within observed support; this is interpolation of fitted
    # phase durations, not a position/angle safety clip.
    lengths = np.clip(lengths, params[key+'_durlo'], params[key+'_durhi'])
    times = np.r_[0, np.cumsum(lengths)]
    if stage < 2:
        times *= max(16, round(times[-1]/16)*16)/times[-1]
    total = max(1, int(round(times[-1])))
    time_grid = np.interp(np.arange(121), GRID, times)
    result = np.stack([np.interp(np.arange(total+1), time_grid, shape[:, d]) for d in range(16)], axis=1)
    result = canonical(result)
    # Align the observed entry to the learned motion before contact. The same
    # bridge is evaluated in fitting, validation and deployment.
    bridge = np.maximum(0., 1.-np.arange(total+1)/max(times[1], 1))
    result[:, XYZ] += bridge[:, None]*(measured[XYZ]-result[0, XYZ])
    for q in Q:
        initial = measured[q].copy()
        if initial @ result[0, q] < 0:
            initial *= -1
        result[:, q] += bridge[:, None]*(initial-result[0, q])
    result = normalize(result)
    return result[1:].astype(np.float32), {'support_distance': support,
                  'phase_times': times.tolist(), 'source_uv': np.asarray(uv).tolist(),
                  'mode': key, 'duration': total}


class Policy:
    def __init__(self, bundle_dir):
        bundle_dir = Path(bundle_dir)
        self.config = json.loads((bundle_dir/'configuration.json').read_text())
        with np.load(bundle_dir/'parameters.npz', allow_pickle=False) as p:
            self.params = {k:p[k] for k in p.files}
        self.config.update(stack_means=self.params['stack_means'].tolist(),stack_scale=self.params['stack_scale'].tolist())
        self.config['source_order_coeff']={str(arm):self.params['ordering_coeff'][arm].tolist() for arm in range(2)}
        self.reset()

    def reset(self):
        self.features = FeatureState(self.config)
        self.stage = 0
        self.arm = -1
        self.previous_arm = -1
        self.plan = None
        self.plan_info = None
        self.origin = None
        self.issued = 0
        self.total_issued = 0
        self.last_issued = None
        self.issued_tail = []
        self.measured_progress = 0
        self.effect = 'unknown'
        self.effect_reason = 'no completed transfer'
        self.contradictions = 0
        self.blocked = False
        self.debug = {}
        self.transition_evidence = None
        self.entry_applicability = {'applicable':False,'reason':'not_yet_observed'}

    def predict(self, observation, horizon=16):
        if type(horizon) is not int or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        if observation.robot_state is None:
            raise ValueError('current measured RAW16 state is required')
        state = normalize(np.asarray(observation.robot_state, dtype=np.float64))
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError('finite measured RAW16 state is required')
        self.features.update(observation.rgb, state, self.stage if self.plan is not None else -1, self.arm)
        attainment = None
        if self.plan is not None:
            lo, hi = max(0, min(self.issued, len(self.plan))-32), min(len(self.plan), self.issued+17)
            if hi > lo:
                delta = np.linalg.norm(self.plan[lo:hi][:, XYZ]-state[XYZ],axis=1)
                self.measured_progress = lo + int(np.argmin(delta))
            if self.issued_tail:
                distances=[np.linalg.norm(a[XYZ]-state[XYZ]) for _,a in self.issued_tail]
                self.measured_progress=self.issued_tail[int(np.argmin(distances))][0]
            attainment = float(np.linalg.norm(self.plan[-1, XYZ]-state[XYZ]))
        if self.plan is not None and self.issued >= len(self.plan):
            self.effect, self.effect_reason = self.features.effect(self.stage, self.origin)
            self.contradictions = self.contradictions+1 if self.effect == 'contradicted' else 0
            if self.contradictions >= 2:
                self.blocked = True
            if self.effect == 'supported':
                self.blocked = False
            key=f's{self.stage}a{self.arm}'
            free_distance=float(np.min(np.linalg.norm(self.params[key+'_release_support']-state[self.arm*8:self.arm*8+3],axis=1)))
            supported_free_pose=(self.effect=='supported' and free_distance<=float(self.params[key+'_release_radius']))
            # Missing visual evidence stays unknown. Measured attainment and
            # release remain distinct from the visual task-effect assessment.
            if (attainment <= self.config['entry_attainment_m'] or supported_free_pose) and state[self.arm*8+7] > .8 and not self.blocked and self.effect!='contradicted':
                self.transition_evidence={'completed_stage':self.stage,'task_effect':self.effect,
                    'endpoint_distance_m':attainment,'released_pose_distance_m':free_distance,
                    'released_pose_radius_m':float(self.params[key+'_release_radius']),
                    'measured_pose_rule':'endpoint' if attainment<=self.config['entry_attainment_m'] else 'demonstrated_released_pose_with_visual_effect'}
                self.features.objects[self.stage]['valid'] = False
                self.features.objects[self.stage]['source'] = 'completed_transfer_history'
                self.previous_arm = self.arm
                self.stage += 1
                self.plan = None
                self.issued = 0
                self.issued_tail = []
                attainment=None
                self.measured_progress=0
        if self.stage >= 3:
            self.debug = {'skill':'terminal', 'effect':self.effect, 'effect_reason':self.effect_reason,
                          'terminal_physical_success':'not_certified', 'total_issued':self.total_issued,
                          'last_transition':self.transition_evidence,
                          'features':self.features.debug()}
            return np.repeat(state[None],horizon,axis=0).astype(np.float32)
        if self.plan is None:
            available,reason=self.features.source_status(self.stage)
            next_uv=None
            if available and self.stage<2:
                next_available,next_reason=self.features.source_status(self.stage+1)
                if not next_available:available,reason=False,'next_context_'+next_reason
                else:next_uv=self.features.entry(self.stage+1)
            if available:
                uv=self.features.entry(self.stage)
                self.arm=int(uv[0]>self.config['arm_boundary_u'])
                if state[self.arm*8+7]<=.8:available,reason=False,'measured_active_gripper_not_open'
            self.entry_applicability={'applicable':bool(available),'reason':reason}
            if available:
                self.origin=uv.copy()
                self.plan,self.plan_info=make_plan(self.params,self.config,self.stage,self.arm,
                                                 self.previous_arm,uv,state,next_uv)
        if self.plan is None or self.blocked:
            output = np.repeat(state[None],horizon,axis=0)
        else:
            indices = np.minimum(np.arange(self.issued,self.issued+horizon),len(self.plan)-1)
            output = self.plan[indices]
        self.debug = {'skill':f'transfer_{self.stage+1}', 'active_arm':self.arm,
                      'issued_in_skill':self.issued,'total_issued':self.total_issued,
                      'measured_nearest_progress':self.measured_progress,'endpoint_distance_m':attainment,
                      'task_effect':self.effect,'effect_reason':self.effect_reason,
                      'unsupported_failure':self.blocked, 'plan':self.plan_info,
                      'last_transition':self.transition_evidence,
                      'entry_applicability':self.entry_applicability,
                      'features':self.features.debug()}
        return normalize(output).astype(np.float32)

    def on_action_issued(self, action):
        action = np.asarray(action,dtype=np.float32)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError('issued action must be finite RAW16')
        self.last_issued = action.copy()
        self.total_issued += 1
        if self.plan is not None:
            self.issued_tail.append((self.issued,action.copy()))
            self.issued_tail=self.issued_tail[-32:]
        if self.plan is not None and not self.blocked:
            self.issued += 1

    def get_debug_state(self):
        return self.debug


def load_policy(bundle_dir):
    return Policy(bundle_dir)
