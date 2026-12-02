"""Interpretable, demonstration-fitted six-skill pixel controller.

Head RGB is RGB in the adapter contract. No simulator or dataset is accessed here.
Only callbacks advance issued progress; measured pose separately verifies attainment.
"""
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

SKILLS = ('reach', 'descend', 'grasp', 'carry', 'seat', 'release')
POS = [0, 1, 2, 8, 9, 10]


def normalized_state(x):
    x = np.array(x, dtype=np.float64, copy=True)
    if x.shape != (16,) or not np.isfinite(x).all():
        raise ValueError('Current measured RAW16 state is required')
    for s in (3, 11):
        n = np.linalg.norm(x[s:s+4])
        if n < 1e-8:
            raise ValueError('Zero measured quaternion')
        x[s:s+4] /= n
    x[[7, 15]] = np.clip(x[[7, 15]], 0, 1)
    return x


def quat_matrix(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()


def clean_path(path):
    path = np.asarray(path, dtype=np.float64).copy()
    for s in (3, 11):
        q = path[:, s:s+4]
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    path[:, [7, 15]] = np.clip(path[:, [7, 15]], 0, 1)
    return path


def resample(values, count):
    values = np.asarray(values)
    old = np.linspace(0., 1., len(values))
    new = np.linspace(0., 1., count)
    return np.stack([np.interp(new, old, values[:, j]) for j in range(values.shape[1])], axis=1)


def detect_features(rgb, variant='edges'):
    """Classical foreground rectangles; fitted geometry bounds supplied by caller."""
    # The production extractor is fitted by fit.py after feature comparison.
    if rgb is None:
        return {'phone': None, 'support': None}
    im = np.asarray(rgb)
    if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
        raise ValueError('Expected uint8 HWC RGB')
    if im.shape[:2] != (240, 320):
        im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    # A contrast mask is the deliberately compared baseline.
    if variant == 'threshold':
        mask = ((gray < 165) | (hsv[:, :, 1] > 70)).astype(np.uint8) * 255
        mask[:95] = 0
        mask[:, :12] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    elif variant == 'grouped':
        mask = ((hsv[:,:,2] < 205) | ((hsv[:,:,1] > 45) & (hsv[:,:,2] < 245))).astype(np.uint8) * 255
        mask[:,:18] = 0
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,labels,stats,centers = cv2.connectedComponentsWithStats(mask,8)
        holder = [(int(st[4]),i) for i,st in enumerate(stats[1:],1) if st[4]>350 and 15<st[2]<65 and 35<st[3]<145 and centers[i,1]<105]
        if holder:
            _,i = max(holder)
            x,y,w,h,_ = stats[i]
            mask[max(0,y-3):min(240,y+h+3),max(0,x-3):min(320,x+w+3)]=0
        mask[:85]=0
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    else:
        mask = (gray < 200).astype(np.uint8) * 255
        mask[:95] = 0
        mask[:, :12] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    phones = []
    for c in contours:
        area = cv2.contourArea(c)
        (u, v), (a, b), angle = cv2.minAreaRect(c)
        if min(a, b) < 10:
            continue
        aspect = max(a, b) / min(a, b)
        if not (400 < area < 6500 and 1.35 < aspect < 3.4 and 108 < v < 235):
            continue
        box = cv2.boxPoints(((u, v), (a, b), angle))
        edges = np.roll(box, -1, axis=0) - box
        axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
        if axis[1] > 0:
            axis = -axis
        theta = np.arctan2(axis[0], -axis[1])
        score = float(min(1., area / max(a*b, 1.)) * np.exp(-.5*((aspect-2.05)/.65)**2))
        cmask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(cmask, [c], -1, 255, -1)
        color = np.mean(im[cmask > 0], axis=0) / 255.
        phones.append({'geometry': np.array([u, v, theta, min(a,b), max(a,b), area]), 'score': score, 'color': color, 'box': box})
    # Colored support separates from neutral table and black/white robot surfaces.
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    support_mask = ((sat > 48) & (((hue < 30) & (im[:, :, 0] > 100)) | ((hue > 35) & (hue < 100)))).astype(np.uint8)*255
    support_mask[150:] = 0
    support_mask[:, :15] = 0
    support_mask = cv2.morphologyEx(support_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(support_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    supports = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if area < 220 or not (15 < w < 85 and 25 < h < 145):
            continue
        mom = cv2.moments(c)
        u = mom['m10']/max(mom['m00'],1.)
        v = mom['m01']/max(mom['m00'],1.)
        pix = im[y:y+h,x:x+w]
        orange = float(np.mean(pix[:,:,0]) > np.mean(pix[:,:,1]))
        supports.append({'geometry':np.array([u, y+h-1, w, h, area, orange]),'score':float(min(1.,area/(w*h))),'center':np.array([u,v])})
    phones.sort(key=lambda x:x['score'],reverse=True)
    if phones:
        phones[0]['candidate_count']=len(phones)
        phones[0]['margin']=float((phones[0]['score']-phones[1]['score'])/max(phones[0]['score'],1e-9)) if len(phones)>1 else 1.
    return {'phone': phones[0] if phones else None,
            'support': max(supports, key=lambda x:x['geometry'][4]) if supports else None}


def contact_descriptor(rgb,geometry):
    """Small classical RGB contact patch, normalized by the remembered object rectangle."""
    if rgb is None or geometry is None:
        return None
    u,v,theta,width,length,_=geometry
    long=np.array([np.sin(theta),-np.cos(theta)])
    across=np.array([-long[1],long[0]])
    center=np.array([u,v]);hw=width*.8;hl=length*.65
    source=np.float32([center-across*hw-long*hl,center+across*hw-long*hl,center+across*hw+long*hl,center-across*hw+long*hl])
    target=np.float32([[0,0],[23,0],[23,39],[0,39]])
    image=np.asarray(rgb)
    if image.shape[:2]!=(240,320):image=cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
    patch=cv2.warpPerspective(image,cv2.getPerspectiveTransform(source,target),(24,40),borderValue=(255,255,255))
    return patch.astype(np.float32).ravel()/255.


class FeatureState:
    """Causal, age-labelled geometry; partial occlusions never overwrite anchors."""
    def __init__(self, config):
        self.config = config
        self.values = {}
        self.age = {'phone': 0, 'support': 0}
        self.confidence = {'phone': 0., 'support': 0.}
        self.valid = {'phone': False, 'support': False}
        self.source = {'phone': 'unobserved', 'support': 'unobserved'}
        self.fresh = {'phone': False, 'support': False}
        self.pending = {}
        self.raw = {'phone': None, 'support': None}
        self.current_descriptor = None
        self.capture = None
        self.initial_phone = None
        self.blue_reference = None
        self.effect_evidence = {'transport':'unknown'}
        self.last_issued = 0

    def update(self, rgb, issued, skill):
        raw = detect_features(rgb, self.config['feature_variant'])
        self.raw = raw
        elapsed = max(0, issued-self.last_issued)
        self.last_issued = issued
        for name in ('phone', 'support'):
            self.age[name] += elapsed
            self.fresh[name] = False
            d = raw[name]
            if d is None:
                self.source[name] = 'remembered_occluded' if self.valid[name] else 'unobserved'
                continue
            geom = d['geometry'].copy()
            lo = np.array(self.config['feature_bounds'][name]['lower'])
            hi = np.array(self.config['feature_bounds'][name]['upper'])
            good = (name != 'phone' or d.get('margin',1.) >= self.config['phone_candidate_margin_min']) and d['score'] >= self.config['feature_bounds'][name]['score_min'] and np.all(geom >= lo) and np.all(geom <= hi)
            # Object geometry after grasp is live effect evidence; pickup anchor is retained separately.
            if name == 'phone' and skill >= 2:
                self.source[name] = 'pickup_anchor_after_interaction'
                continue
            if name in self.values:
                old = self.values[name]
                ai = 5 if name == 'phone' else 4
                ratio = geom[ai] / max(old[ai], 1.)
                good = good and self.config['area_ratio'][name][0] <= ratio <= self.config['area_ratio'][name][1]
                dims = [3,4] if name == 'phone' else [2,3]
                good = good and np.all(np.abs(geom[dims]/np.maximum(old[dims],1.)-1.) <= self.config['shape_update_fraction'][name])
                if name == 'phone':
                    angular = abs((geom[2]-old[2]+np.pi/2)%np.pi-np.pi/2)
                    good = good and angular <= self.config['phone_axis_update_rad']
                delta = np.linalg.norm(geom[:2]-old[:2])
                if good and delta > self.config['update_jump_px'][name]:
                    prior = self.pending.get(name)
                    self.pending[name] = geom
                    if prior is None or np.linalg.norm(prior[:2]-geom[:2]) > self.config['contradiction_confirm_px']:
                        self.source[name] = 'contradiction_pending'
                        continue
            if good:
                self.values[name] = geom
                self.confidence[name] = float(d['score'])
                self.valid[name] = True
                self.age[name] = 0
                self.source[name] = 'current_rgb'
                self.fresh[name] = True
                self.pending.pop(name, None)
                if name == 'phone':
                    self.initial_phone = dict(geometry=geom.copy(),color=d['color'].copy(),box=d['box'].copy())
            else:
                self.source[name] = 'remembered_ambiguous' if self.valid[name] else 'ambiguous'
        self.current_descriptor=contact_descriptor(rgb,self.geometry('phone'))
        self._update_effect(rgb)
        return raw

    def _update_effect(self,rgb):
        self.effect_evidence={'transport':'unknown'}
        if rgb is None or self.initial_phone is None or self.geometry('support') is None:
            return
        im=np.asarray(rgb)
        if im.shape[:2]!=(240,320):
            im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
        wide=im.astype(np.int16)
        blue=(wide[:,:,2]>wide[:,:,1]+8)&(wide[:,:,2]>wide[:,:,0]+12)&(wide[:,:,2]>50)
        mask=np.zeros((240,320),np.uint8)
        cv2.fillConvexPoly(mask,np.rint(self.initial_phone['box']).astype(np.int32),1)
        source_count=int(np.count_nonzero(blue & (mask>0)))
        if self.blue_reference is None:
            self.blue_reference=source_count
        if self.blue_reference<self.config['blue_reference_min_pixels']:
            return
        s=self.geometry('support');u,b,w,h=s[:4]
        x0=max(0,int(u-w/2-20));x1=min(320,int(u+w/2+20))
        y0=max(0,int(b-h-20));y1=min(240,int(b+20))
        target_count=int(blue[y0:y1,x0:x1].sum())
        cleared=source_count<max(10,.1*self.blue_reference)
        present=target_count>max(20,.1*self.blue_reference)
        status='transported_to_support_region' if cleared and present else 'source_not_cleared' if source_count>.5*self.blue_reference else 'unknown'
        self.effect_evidence={'transport':status,'source_blue_pixels':source_count,'support_blue_pixels':target_count,'initial_blue_pixels':self.blue_reference,'seat_contact':'unknown'}

    def geometry(self, name):
        return self.values.get(name)

    def debug(self):
        return {n:dict(valid=self.valid[n],age_issued=self.age[n],confidence=self.confidence[n],source=self.source[n],fresh=self.fresh[n],geometry=self.values[n].tolist() if n in self.values else None) for n in ('phone','support')}


def entry_features(stage, features, measured, arm):
    """Each controller consumes its own current entry measurement and causal memory."""
    p = features.geometry('phone')
    s = features.geometry('support')
    if p is None or s is None:
        raise ValueError('Reliable phone and support geometry have not been observed')
    a = measured[arm:arm+8].copy()
    if a[3] < 0:
        a[3:7] *= -1
    side = float(arm == 8)
    # Scene descriptors are small, explicit physical/appearance statistics.
    p0 = features.initial_phone
    color = p0['color'] if p0 is not None else np.zeros(3)
    u, v = (p[0]-160.)/100., (p[1]-160.)/100.
    th = p[2]
    pu = np.array([u,v,th,u*u,u*v,v*v,th*th,p[3]/40.,p[4]/80.,*color,side])
    support = np.array([(s[0]-160.)/100.,(s[1]-90.)/60.,s[2]/40.,s[3]/80.,s[5]])
    if stage == 0:
        return np.r_[pu, a[:3], a[3:7]]
    if stage in (1,2):
        return np.r_[a[:3],a[3:7],side]
    if stage == 3:
        return np.r_[support, a[:3],a[3:7],pu[[2,7,8,9,10,11]],side]
    return np.r_[a[:3],a[3:7],side]


class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        self.config = json.loads((self.bundle_dir/'task_structure.json').read_text())
        with np.load(self.bundle_dir/'parameters.npz',allow_pickle=False) as data:
            self.model = {k:data[k].copy() for k in data.files}
        self.reset()

    def reset(self):
        self.features = FeatureState(self.config)
        self.skill = 0
        self.arm = None
        self.plan = None
        self.progress = 0
        self.issued = 0
        self.history = []
        self.pending = None
        self.pending_index = 0
        self.verification = []
        self.status = 'awaiting_geometry'
        self.last_measurement = None
        self.last_entry = None
        self.plan_count = 0
        self.best_endpoint_error=float('inf')
        self.stalled_boundary_decisions=0
        self.nonprogress_hold=False
        self.unsupported = False
        self.effect = {'grasp':'unknown','seat':'unknown','release':'unknown'}

    def _plan(self, measured):
        stage = self.skill
        bounds=self.config['entry_position_bounds'][stage][int(self.arm==8)]
        xyz=measured[self.arm:self.arm+3]
        outside_entry_envelope=bool(np.any(xyz<bounds['lower']) or np.any(xyz>bounds['upper']))
        if stage==0 and outside_entry_envelope:
            self.unsupported=True;self.status='unsupported_new_skill_entry_position';self.plan=None
            return False
        x = entry_features(stage,self.features,measured,self.arm)
        mu, scale = self.model[f'mu_{stage}'],self.model[f'scale_{stage}']
        z = (x-mu)/scale
        self.unsupported = outside_entry_envelope or bool(np.any(np.abs(z) > self.config['support_standardized_max'][stage]))
        mode = self.config['controller_modes'][stage]
        duration_value=float(np.r_[1.,z] @ self.model[f'duration_{stage}'])
        duration = int(np.clip(np.rint(duration_value),*self.config['duration_bounds'][stage]))
        duration = max(2,duration)
        qentry = measured[self.arm+3:self.arm+7]
        if mode in ('ridge','robust_ridge'):
            y = (np.r_[1.,z] @ self.model[f'coef_{stage}']).reshape(-1,8)
        elif mode == 'nearest':
            bank = self.model[f'x_{stage}']
            ds = np.mean((bank-z)**2,axis=1)
            y = self.model[f'y_{stage}'][np.argmin(ds)].copy()
        else:
            y = self.model[f'mean_{stage}'].copy()
        self.appearance_match=None
        if stage==3 and 'carry_residual_descriptors' in self.model and self.features.current_descriptor is not None:
            ds=np.mean((self.model['carry_residual_descriptors']-self.features.current_descriptor)**2,axis=1)
            j=int(np.argmin(ds));limit=float(self.model['carry_residual_thresholds'][j])
            if ds[j]<limit:
                y[:,:3]+=self.model['carry_residual_position'][j]
                delta=Rotation.from_quat(self.model['carry_residual_rotation'][j][:,[1,2,3,0]])
                orient=delta*Rotation.from_quat(y[:,[4,5,6,3]])
                y[:,3:7]=orient.as_quat()[:,[3,0,1,2]]
                self.appearance_match={'reference_id':int(self.model['carry_residual_ids'][j]),'mse':float(ds[j]),'max_supported_mse':limit,'scope':'conservative demonstrated contact-patch correspondence'}
        y = resample(y,duration)
        # Geometric skills preserve their own entry pose and held-object relation.
        if mode in ('tool_relative','world_relative'):
            if mode == 'tool_relative':
                y[:,:3] = y[:,:3] @ quat_matrix(qentry).T
            y[:,:3] += measured[self.arm:self.arm+3]
            rel = Rotation.from_quat(y[:,[4,5,6,3]])
            ori = Rotation.from_quat(qentry[[1,2,3,0]]) * rel
            y[:,3:7] = ori.as_quat()[:,[3,0,1,2]]
        elif self.config['relative_position'][stage]:
            y[:,:3] += measured[self.arm:self.arm+3]
        # Sign alignment and a short demonstrated-entry bridge avoid a controller switch jump.
        if np.dot(y[0,3:7],qentry)<0:
            y[:,3:7] *= -1
        bridge = min(self.config['entry_bridge_rows'][stage],len(y))
        if bridge:
            delta = measured[self.arm:self.arm+3]-y[0,:3]
            y[:bridge,:3] += np.linspace(1.,0.,bridge)[:,None]*delta
        full = np.repeat(measured[None,:],duration,axis=0)
        full[:,self.arm:self.arm+8] = y
        self.plan = clean_path(full)
        self.progress = 0
        self.last_entry = {'features':x.tolist(),'measured':measured.tolist(),'duration':duration,'unsupported':self.unsupported,'contact_correspondence':self.appearance_match}
        self.plan_count += 1
        self.best_endpoint_error=float('inf')
        self.stalled_boundary_decisions=0
        self.nonprogress_hold=False
        self.status = SKILLS[stage]
        return True

    def _effect_evidence(self, measured):
        s = self.features.geometry('support')
        phone = self.features.raw.get('phone')
        result = {'skill':SKILLS[self.skill],'issued':self.issued,'progress':self.progress,'task_effect':'unknown'}
        target=self.plan[-1]
        dist=float(np.linalg.norm(measured[self.arm:self.arm+3]-target[self.arm:self.arm+3]))
        q=measured[self.arm+3:self.arm+7];qt=target[self.arm+3:self.arm+7]
        angle=float(2*np.arccos(np.clip(abs(np.dot(q,qt)),0,1)))
        result.update(measured_position_error_m=dist,measured_orientation_error_rad=angle)
        grip_error=float(abs(measured[self.arm+7]-target[self.arm+7]))
        grip_attained=self.skill not in (2,3,4,5) or grip_error<=self.config['attainment_gripper']
        result.update(measured_gripper_error=grip_error,measured_gripper_attainment=grip_attained)
        attained=dist<=self.config['attainment_position_m'][self.skill] and angle<=self.config['attainment_angle_rad'][self.skill] and grip_attained
        result['measured_attainment']=attained
        transport=self.features.effect_evidence.get('transport','unknown')
        result['visual_transport_evidence']=dict(self.features.effect_evidence)
        if self.skill==2:
            self.effect['grasp']='unknown'
        if self.skill>=3:
            result['task_effect']=transport
        if self.skill>=4:
            self.effect['seat']='object_in_support_region_contact_unknown' if transport=='transported_to_support_region' else 'unknown'
        if self.skill==5:
            self.effect['release']='opened_with_object_at_support_contact_unknown' if transport=='transported_to_support_region' and measured[self.arm+7]>.8 else 'unknown'
        return result,attained

    def predict(self, observation, horizon=16):
        if type(horizon) is not int or horizon<1:
            raise ValueError('horizon must be positive integer')
        measured=normalized_state(observation.robot_state)
        self.last_measurement=measured.copy()
        self.features.update(observation.rgb,self.issued,self.skill)
        if self.arm is None:
            p=self.features.geometry('phone')
            if p is None or self.features.geometry('support') is None:
                self.status='awaiting_geometry'
                out=np.repeat(measured[None,:],horizon,axis=0).astype(np.float32)
                self.pending=out.copy();self.pending_index=0
                return out
            self.arm=8 if p[0]>self.config['arm_split_pixel'] else 0
        if self.plan is None:
            self._plan(measured)
        if self.plan is None:
            out=np.repeat(measured[None,:],horizon,axis=0).astype(np.float32)
            self.pending=out.copy();self.pending_index=0
            return out
        if self.progress>=len(self.plan):
            evidence,attained=self._effect_evidence(measured)
            self.verification.append(evidence)
            self.verification=self.verification[-32:]
            err=evidence['measured_position_error_m']+self.config['attainment_position_m'][self.skill]*(evidence['measured_orientation_error_rad']+evidence['measured_gripper_error']/self.config['attainment_gripper'])
            if err<self.best_endpoint_error-self.config['attainment_position_m'][self.skill]*.1:
                self.best_endpoint_error=err;self.stalled_boundary_decisions=0;self.nonprogress_hold=False
            else:
                self.stalled_boundary_decisions+=1
            # A linear nominal graph is supported. No displaced failed-grasp
            # recovery is demonstrated, so no arbitrary restart is synthesized.
            if self.plan is not None and self.skill<5 and (attained or (evidence['task_effect']=='transported_to_support_region' and evidence['measured_gripper_attainment'] and evidence['measured_position_error_m']<2*self.config['attainment_position_m'][self.skill] and evidence['measured_orientation_error_rad']<self.config['attainment_angle_rad'][self.skill])):
                self.skill+=1;self.plan=None
            elif self.plan is not None and self.skill==5 and attained:
                self.status='nominal_sequence_complete_effect_'+self.effect['release']
            elif self.plan is not None:
                self.status='continuing_endpoint_attainment'
                if self.progress>self.config['execution_budget_rows'][self.skill] and self.stalled_boundary_decisions>=3:
                    self.nonprogress_hold=True
                    self.status='unsupported_endpoint_nonattainment_no_demonstrated_recovery'
            if self.plan is None:
                self._plan(measured)
        if self.plan is None:
            out=np.repeat(measured[None,:],horizon,axis=0).astype(np.float32)
            self.pending=out.copy();self.pending_index=0
            return out
        idx=np.minimum(self.progress+np.arange(horizon),len(self.plan)-1)
        out=(np.repeat(measured[None,:],horizon,axis=0) if self.nonprogress_hold else self.plan[idx]).astype(np.float32)
        if self.nonprogress_hold:
            out[:,self.arm+7]=self.plan[-1,self.arm+7]
        self.pending=out.copy();self.pending_index=0
        return out

    def on_action_issued(self, action):
        a=normalized_state(action)
        self.history.append(a.copy())
        self.history=self.history[-256:]
        self.issued+=1
        matched=self.pending is not None and self.pending_index<len(self.pending) and np.allclose(a,self.pending[self.pending_index],atol=2e-5,rtol=0)
        if self.plan is not None and matched:
            # A callback records native command acceptance, not measured attainment.
            self.progress+=1
        elif self.plan is not None:
            self.status='issued_command_outside_prediction_progress_preserved'
        self.pending_index+=1

    def get_debug_state(self):
        return {'skill':SKILLS[self.skill],'status':self.status,'issued_count':self.issued,'skill_issued':self.progress,'plan_length':len(self.plan) if self.plan is not None else 0,'plan_count':self.plan_count,'active_arm':self.arm,'features':self.features.debug(),'unsupported_entry':self.unsupported,'contact_correspondence':getattr(self,'appearance_match',None),'task_effect':dict(self.effect),'visual_effect':dict(self.features.effect_evidence),'boundary_verification':self.verification[-1] if self.verification else None}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
