"""Interpretable, causal, template-and-geometry policy. No simulator imports."""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np

POS=np.array([0,1,2,8,9,10]); GRIP=[7,15]
SKILLS=['acquire_object','place_and_release','retract_and_acquire_container','lift_container']

def normalize(a):
    a=np.asarray(a,dtype=float).copy()
    for q in (3,11):
        n=np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True)
        a[...,q:q+4]/=np.maximum(n,1e-12)
    a[...,GRIP]=np.clip(a[...,GRIP],0,1)
    return a

def components(mask):
    n,l,stats,centers=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    return [(stats[j],centers[j],l==j) for j in range(1,n)]

def extract(rgb,method='color_dark'):
    """RGB profile has already been decoded by the generic reader; never swap."""
    if rgb is None: return {'object':None,'container':None}
    im=np.asarray(rgb,dtype=np.uint8);h,w=im.shape[:2]
    if (h,w)!=(240,320):im=cv2.resize(im,(320,240))
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);s=hsv[:,:,1];v=hsv[:,:,2]
    # Large colored support is discovered across FIT initial scenes.
    mask=(s>65)&(v>65);mask[:45]=False;mask[215:]=False;mask[:,:90]=False;mask[:,235:]=False
    mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    bc=[]
    for box,c,m in components(mask):
        x,y,bw,bh,area=box
        if area>1100 and bw>35 and bh>55:
            bc.append((area,c,box,m))
    basket=None
    if bc:
        _,c,b,m=max(bc,key=lambda z:z[0]); vals=hsv[:,:,0][m]
        typ=float(np.median(vals)>15) # hue separates the two observed supports
        basket={'xy':c.astype(float),'box':b[:4].astype(float),'type':typ,'area':float(b[4]),'confidence':1.0}
    if method=='saturation': fg=(s>60)&(v>45)
    elif method=='edges':
        g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);fg=cv2.Canny(g,55,130);fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
    else:fg=(s>45)|(v<120)
    fg=fg.copy();fg[:60]=False;fg[192:]=False;fg[:,:19]=False;fg[:,300:]=False
    if basket is not None:
        x,y,bw,bh=basket['box'].astype(int);fg[max(0,y-15):min(240,y+bh+15),max(0,x-15):min(320,x+bw+15)]=False
    fg=cv2.morphologyEx(fg.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));fg=cv2.dilate(fg,np.ones((3,3),np.uint8))
    cand=[]
    for box,c,m in components(fg):
        x,y,bw,bh,area=box
        if 80<=area<=2400 and 8<=bw<=75 and 10<=bh<=75 and (c[0]<128 or c[0]>231) and x>=18 and x+bw<=302 and y>=60 and y+bh<=192:
            pts=np.column_stack(np.where(m))[:,::-1].astype('float32');rect=cv2.minAreaRect(pts);corners=cv2.boxPoints(rect);edges=np.roll(corners,-1,axis=0)-corners;k=np.argmax(np.linalg.norm(edges,axis=1));e=edges[k];theta=np.arctan2(e[1],e[0]);major=max(rect[1]);minor=max(1,min(rect[1]))
            crop=im[y:y+bh,x:x+bw];cm=(m[y:y+bh,x:x+bw]*255).astype('uint8')
            hm=cv2.calcHist([cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)],[0,1],cm,[12,4],[0,180,0,256]).ravel();hm=hm/max(1,hm.sum())
            hv=cv2.calcHist([cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)],[2],cm,[8],[0,256]).ravel();hv=hv/max(1,hv.sum());hm=np.r_[hm,hv]
            desc=np.r_[hm,np.mean(crop[cm>0],axis=0)/255,major/40,minor/40]
            f={'xy':np.asarray(rect[0],dtype=float),'box':box[:4].astype(float),'angle':float(theta),'axis':np.array([np.cos(2*theta),np.sin(2*theta)]),'size':np.array([major,minor]),'descriptor':desc,'area':float(area),'confidence':1.0}
            cand.append(f)
    obj=None
    if cand:
        cand.sort(key=lambda z:z['area'],reverse=True);obj=cand[0]
        # Additional substantial side foreground is ambiguous, not confident identity.
        if len(cand)>1 and cand[1]['area']>.35*obj['area']:obj['confidence']=.35
    return {'object':obj,'container':basket}

def vector(f):
    o=f['object'];b=f['container']
    return np.r_[o['xy']/100,o['axis'],o['size']/30,o['descriptor'],b['xy']/100,b['type']]

class FeatureState:
    def __init__(self,limits=None):
        self.values={};self.meta={};self.tick=0;self.limits=limits or {'object_jump':15.,'container_jump':12.}
    def update(self,rgb,skill,issued):
        fresh=extract(rgb);self.tick+=1
        for name in ['object','container']:
            z=fresh[name];old=self.values.get(name);meta=self.meta.setdefault(name,{'age':0,'valid':False,'confidence':0.,'source':'none','contradictions':0})
            meta['age']+=1
            if name=='object' and skill>0:
                meta['valid']=False;meta['source']='interaction_invalidated';continue
            if z is None or z['confidence']<.7:
                meta['source']='historical_occlusion' if old is not None else 'missing';continue
            if name=='container' and old is not None:
                reference=meta.get('reference_area',old['area'])
                if z['type']!=old['type'] or z['area']<reference*.78 or z['box'][2]<old['box'][2]*.82 or z['box'][3]<old['box'][3]*.82:
                    meta['source']='historical_occlusion';continue
            if name=='object' and old is not None and np.linalg.norm(z['descriptor'][:-5]-old['descriptor'][:-5])>.8:
                meta['source']='identity_ambiguous';continue
            jump=np.linalg.norm(z['xy']-old['xy']) if old is not None else 0
            if old is not None and jump>self.limits[name+'_jump']:
                meta['contradictions']+=1
                pending=meta.get('pending')
                if pending is None or np.linalg.norm(np.asarray(pending)-z['xy'])>3:
                    meta['pending']=z['xy'].tolist();meta['source']='contradictory_pending';continue
                # Consistent new geometry replaces stale geometry on a second causal observation.
                meta.pop('pending',None)
            meta.pop('pending',None)
            self.values[name]=z;meta.update(age=0,valid=True,confidence=float(z['confidence']),source='current_rgb')
            if name=='container':meta.setdefault('reference_area',z['area'])
        return fresh
    def serial(self):return {k:dict(v) for k,v in self.meta.items()}

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir);self.params=np.load(self.root/'parameters.npz',allow_pickle=False)
        self.config=json.loads((self.root/'task_structure.json').read_text());self.reset()
    def reset(self):
        self.memory=FeatureState(self.config.get('feature_limits'));self.skill=0;self.cursor=0;self.plan=None;self.template=None;self.initial_features=None;self.issued=[];self.done=False;self.evidence={};self.entry_measured=None;self.decision=0;self.effect_baseline=None;self.retry_pending=False;self.no_progress=0;self.last_measured=None;self.task_effects={'object_in_container':'unknown'};self.support_distance=None;self.entry_features=None
        self.boundary_issued=0;self.boundary_best_score=None;self.boundary_checkpoint=0;self.stalled=False
    def _select(self,f):
        v=vector(f);F=self.params['features'][:,0];side=int(f['object']['xy'][0]>160)
        weights=self.params['feature_weights'];d=np.sum(((F-v)/self.params['feature_scale']*weights)**2,axis=1)
        d+=10000*(self.params['sides']!=side)
        if 'retrieval_eligible' in self.params:d+=1e9*(~self.params['retrieval_eligible'])
        if not self.config.get('factorized',False):d+=10000*(np.round(F[:,-1])!=round(v[-1]))
        k=int(np.argmin(d));self.support_distance=float(np.sqrt(max(0,d[k])))
        return k
    def _select_container(self,measured):
        b=self.memory.values.get('container',self.initial_features['container']);F=self.params['features'][:,2];pick=int(self.params['sides'][self.template])
        d=np.sum(((F[:,-3:-1]-b['xy']/100)/self.params['feature_scale'][-3:-1])**2,axis=1)
        entry=self.params['entry_states'][:,2]
        d+=np.sum(((entry[:,POS]-measured[POS])/.08)**2,axis=1)
        for q in (3,11):d+=(2*np.arccos(np.clip(abs(entry[:,q:q+4]@measured[q:q+4]),0,1))/.6)**2
        d+=10000*(self.params['sides']!=pick);d+=10000*(np.round(F[:,-1])!=round(b['type']))
        if 'container_eligible' in self.params:d+=1e9*(~self.params['container_eligible'])
        return int(np.argmin(d))
    def _entry_plan(self,measured):
        k=self.template;bounds=self.params['boundaries'][k];a=self.params['trajectories'][k,:self.params['lengths'][k]].astype(float);start,end=map(int,bounds[self.skill:self.skill+2]);plan=a[start:end].copy()
        # Source geometry and current, causal geometry, only at skill entry.
        f=self.initial_features;b=self.memory.values.get('container',f['container']);v=vector({'object':f['object'],'container':b});source=self.params['features'][k,self.skill]
        pick=int(self.params['sides'][k]);other=1-pick;po=pick*8;bo=other*8;A=self.params['object_xy_map'][pick];B=self.params['container_xy_map'][other]
        od=np.r_[v[:2]-source[:2],0.]@A # maps normalized pixels to metres
        bd=np.r_[v[-3:-1]-source[-3:-1],0.]@B
        n=len(plan);u=np.linspace(0,1,n)
        if self.skill==0:
            weight=np.clip(u*3,0,1);plan[:,po:po+2]+=weight[:,None]*od
        elif self.skill==1:
            # Carry motion begins at the acquired object pose and converges to container geometry.
            blend=np.clip((u-.1)/.65,0,1);plan[:,po:po+2]+=(1-blend[:,None])*od+blend[:,None]*bd
            if self.config.get('factorized',False):plan[:,po+2]+=blend*(v[-1]-source[-1])*self.config['container_type_z_delta']
        elif self.skill==2:
            plan[:,po:po+2]+=(1-np.clip(u*2,0,1))[:,None]*bd
            plan[:,bo:bo+2]+=np.clip(u*2,0,1)[:,None]*bd
        else:plan[:,bo:bo+2]+=bd
        # Entry position continuity uses real measurement, not issued-target attainment.
        prior=self.params['initials'][k] if start==0 else a[start-1]
        anchor=normalize(prior.copy());delta=measured[POS]-anchor[POS]
        # Template already carries inferred geometric shift at entry. Correct relative to it.
        if self.skill==1:delta[pick*3:pick*3+2]-=od
        if self.skill>=2:
            delta[pick*3:pick*3+2]-=bd if self.skill==2 else 0
            if self.skill==3:delta[other*3:other*3+2]-=bd
        fade=np.maximum(0,1-u/.35)
        plan[:,POS]+=fade[:,None]*delta
        # Preserve source rotation and grasp-to-object relation. Quaternion sign aligned below.
        for q in (3,11):
            if np.dot(plan[0,q:q+4],measured[q:q+4])<0:plan[:,q:q+4]*=-1
            # Entry mismatch is blended out without rebuilding internal carried orientation.
            qq=measured[q:q+4];t=np.minimum(1,u/.18)[:,None];mix=(1-t)*qq+t*plan[:,q:q+4];plan[:,q:q+4]=mix/np.linalg.norm(mix,axis=1,keepdims=True)
        self.plan=normalize(plan);self.cursor=0;self.entry_measured=measured.copy();self.entry_features=v.tolist();self.retry_pending=False
        self.boundary_issued=0;self.boundary_best_score=None;self.boundary_checkpoint=0;self.stalled=False;self.no_progress=0
        if self.skill>0 and 'object' in self.memory.meta:self.memory.meta['object'].update(valid=False,source='interaction_invalidated')
    def _effect(self,rgb,measured):
        """Three-valued evidence: robot attainment and visual task effect remain distinct."""
        pick=int(self.params['sides'][self.template]);other=1-pick;po=pick*8;bo=other*8
        e={'trajectory_exhausted':self.plan is not None and self.cursor>=len(self.plan)}
        if self.plan is not None:
            e['measured_endpoint_error_m']=float(np.linalg.norm((measured-self.plan[-1])[POS]));e['measured_endpoint_attained']=e['measured_endpoint_error_m']<=self.config['attainment_tolerance_m']
            e['measured_endpoint_rotation_error_deg']=float(max(2*np.arccos(np.clip(abs(self.plan[-1,q:q+4]@measured[q:q+4]),0,1))*180/np.pi for q in (3,11)))
            spatial=np.linalg.norm(self.plan[:,POS]-measured[POS],axis=1);angular=np.zeros(len(self.plan))
            for q in (3,11):angular+=2*np.arccos(np.clip(abs(self.plan[:,q:q+4]@measured[q:q+4]),0,1))
            nearest=int(np.argmin(spatial+angular*.02+np.linalg.norm(self.plan[:,GRIP]-measured[GRIP],axis=1)*.03))
            e['measured_nearest_plan_index']=nearest;e['measured_progress_fraction']=float(nearest/max(1,len(self.plan)-1));e['measured_path_distance_m']=float(spatial[nearest])
        e['gripper_state']=[float(measured[7]),float(measured[15])]
        if self.skill==0:
            e['object_acquisition']='unknown' # closed fingers alone cannot certify contact
            fresh=extract(rgb);o=fresh['object'];initial=self.initial_features['object']
            if measured[po+7]<.2 and o is not None and np.linalg.norm(o['xy']-initial['xy'])<3:e['object_acquisition']='unknown' # table-level view can remain unchanged while clamped
        if self.skill>=1:
            b=self.memory.values.get('container');score=None
            if rgb is not None and b is not None and self.effect_baseline is not None:
                x,y,w,h=b['box'].astype(int);x0=x+int(w*.23);x1=x+int(w*.77);y0=y+int(h*.47);y1=y+int(h*.82)
                patch=np.asarray(rgb)[y0:y1,x0:x1];base=self.effect_baseline[y0:y1,x0:x1]
                if patch.shape==base.shape and patch.size:
                    diff=np.mean(np.abs(patch.astype(float)-base.astype(float)),axis=2);not_arm=np.max(patch,axis=2)>65;score=float(np.mean((diff>35)&not_arm))
            e['container_interior_change']=score
            home=self.params['initials'][self.template,po:po+3]
            clear=(measured[po+2]>1.05 or np.linalg.norm(measured[po:po+3]-home)<.08) and measured[po+7]>.7
            # Only before container lifting can baseline interior change support
            # placement. Preserve this causal evidence through later occlusion.
            if self.skill==2 and score is not None and score>self.config['interior_change_threshold'] and clear:self.task_effects['object_in_container']='supported'
            e['object_in_container']=self.task_effects['object_in_container']
        if self.skill==3:
            grasp_z=float(self.config['container_grasp_z_by_type'][int(self.initial_features['container']['type'])]);dz=float(measured[bo+2]-grasp_z);e['container_lift_dz_m']=dz
            meta=self.memory.meta.get('container',{});reliable=meta.get('source')=='current_rgb' and meta.get('age')==0 and meta.get('valid',False) and meta.get('confidence',0)>=.7
            b=self.memory.values.get('container') if reliable else None;b0=self.initial_features['container'];rim_shift=None if b is None else float(b['box'][1]+b['box'][3]-b0['box'][1]-b0['box'][3])
            e['container_rim_evidence_source']=meta.get('source','missing');e['container_rim_reliable_current']=bool(reliable)
            # The visible lower rim moves up in these head-camera lift examples.
            # This is image motion, distinct from measured positive world-Z motion.
            e['container_lower_rim_shift_px']=rim_shift;e['container_lift']='supported' if dz>self.config['lift_evidence_m'] and measured[bo+7]<.3 and rim_shift is not None and rim_shift<-self.config['lift_visual_px'] else 'unknown'
        return e
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('current measured RAW16 required')
        measured=normalize(state);rgb=getattr(observation,'rgb',None);self.decision+=1
        if rgb is not None and np.asarray(rgb).shape[:2]!=(240,320):rgb=cv2.resize(np.asarray(rgb),(320,240))
        self.memory.update(rgb,self.skill,len(self.issued))
        if self.initial_features is None:
            if 'object' not in self.memory.values or 'container' not in self.memory.values:
                self.evidence={'bootstrap':'unknown; awaiting supported visual geometry'};return np.tile(measured,(horizon,1)).astype('float32')
            self.initial_features={k:dict(v) for k,v in self.memory.values.items()};self.effect_baseline=np.asarray(rgb).copy();self.template=self._select(self.initial_features);self._entry_plan(measured)
        self.evidence=self._effect(rgb,measured)
        if self.cursor>=len(self.plan) and not self.done:
            # Measured gripper conditions influence transitions. Position
            # attainment is diagnostic; unknown visual effects do not hard-gate.
            pick=int(self.params['sides'][self.template]);other=1-pick
            grip_contradiction=(self.skill==0 and measured[pick*8+7]>.5) or (self.skill==1 and measured[pick*8+7]<.5) or (self.skill==2 and measured[other*8+7]>.5)
            excursion=float(np.linalg.norm((self.plan[-1]-self.entry_measured)[POS]));position_limit=max(.025,min(self.config.get('material_endpoint_error_m',.10),excursion*.6))
            material=self.evidence['measured_endpoint_error_m']>position_limit or self.evidence['measured_endpoint_rotation_error_deg']>self.config.get('material_endpoint_rotation_deg',60.)
            self.evidence['material_position_limit_m']=position_limit
            if grip_contradiction or material:
                self.evidence['transition']='continue_unfinished_motion'
                self.evidence['measured_gripper_contradiction']=bool(grip_contradiction)
                self.evidence['material_measured_nonattainment']=bool(material)
                score=self.evidence['measured_endpoint_error_m']+.02*np.deg2rad(self.evidence['measured_endpoint_rotation_error_deg'])+.05*float(np.linalg.norm(measured[GRIP]-self.plan[-1,GRIP]))
                if self.boundary_best_score is None or score<self.boundary_best_score-self.config.get('boundary_progress_min_score',.005):
                    self.boundary_best_score=score;self.boundary_checkpoint=self.boundary_issued;self.stalled=False
                self.no_progress=self.boundary_issued-self.boundary_checkpoint
                if self.no_progress>=self.config.get('boundary_settle_commands',32):self.stalled=True
                self.evidence['execution_status']='stalled_unsupported' if self.stalled else 'waiting_measured_attainment'
                self.evidence['no_progress_commands']=self.no_progress;self.evidence['boundary_budget_commands']=self.config.get('boundary_settle_commands',32)
                # The output contract requires targets even when unsupported.
                # After the budget, hold the actual measurement rather than
                # endlessly reissuing the unattained endpoint. New measured
                # progress can resume continuation; no recovery is invented.
                if self.stalled:return np.tile(measured,(horizon,1)).astype('float32')
                return np.tile(self.plan[-1],(horizon,1)).astype('float32')
            previous=self.skill
            if self.skill<3:
                self.skill+=1
                if self.skill==2 and self.config.get('factorized',False):self.template=self._select_container(measured)
                self._entry_plan(measured);self.evidence['transition']={'from':SKILLS[previous],'to':SKILLS[self.skill],'basis':'nominal_motion_exhausted_with_effect_'+self.evidence.get('object_in_container','unknown')}
            else:
                self.done=True;self.evidence['terminal']='demonstrated_program_complete';self.evidence['task_success']='supported' if self.evidence.get('container_lift')=='supported' and self.evidence.get('object_in_container')=='supported' else 'unknown'
        # A reliable pregrasp contradiction may reinitialize only before first command.
        if not self.issued and self.skill==0:
            z=self.memory.values.get('object')
            if z is not None and np.linalg.norm(z['xy']-self.initial_features['object']['xy'])>self.config['feature_limits']['object_jump']:
                self.initial_features['object']=dict(z);self.template=self._select(self.initial_features);self._entry_plan(measured)
        idx=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
        # Do not cross an unobserved skill boundary in a speculative chunk; pad last target.
        return normalize(self.plan[idx]).astype('float32')
    def on_action_issued(self,action):
        a=normalize(action)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('invalid issued action')
        self.issued.append(a.copy())
        if self.plan is not None:
            if self.cursor<len(self.plan):self.cursor+=1
            else:self.boundary_issued+=1
    def get_debug_state(self):
        return {'stage':SKILLS[self.skill], 'issued_count':len(self.issued),'skill_issued':self.cursor,'skill_length':None if self.plan is None else len(self.plan),'template_episode':None if self.template is None else int(self.params['episode_ids'][self.template]),'feature_state':self.memory.serial(),'evidence':self.evidence,'task_program_complete':self.done,'support_distance':self.support_distance,'entry_features':self.entry_features,'stalled_unsupported':self.stalled,'boundary_issued':self.boundary_issued,'no_progress_commands':self.no_progress}

def load_policy(bundle_dir):
    root=Path(bundle_dir);manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch: '+name)
    return Policy(root)
