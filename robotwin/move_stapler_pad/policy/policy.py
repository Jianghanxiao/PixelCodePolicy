"""Interpretable, event-aligned visual skill policy. Only issued actions advance plans."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import importlib.util
_spec=importlib.util.spec_from_file_location("_local_policy_vision",Path(__file__).with_name("vision.py"))
_vision=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_vision)
detect=_vision.detect

SKILLS=('approach','descend','close','lift','transport','lower','release')

def unit(q):
    q=np.asarray(q,float); return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
def rotation(q):
    q=unit(q); return Rotation.from_quat(np.concatenate((q[...,1:],q[...,:1]),axis=-1))
def quat(r):
    q=r.as_quat(); return np.concatenate((q[...,3:],q[...,:3]),axis=-1)
def angle(a,b):
    return 2*np.arccos(np.clip(np.abs(np.sum(unit(a)*unit(b),axis=-1)),0,1))
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
def axis_delta(a,b): return (a-b+np.pi/2)%np.pi-np.pi/2

def resample(a,n):
    a=np.asarray(a);x=np.linspace(0,1,len(a));u=np.linspace(0,1,n)
    out=np.stack([np.interp(u,x,a[:,j]) for j in range(a.shape[1])],axis=1)
    out[:,3:7]=quat(Slerp(x,rotation(a[:,3:7]))(u))
    return out

def grasp_input(geom):
    u,v=(np.asarray(geom[:2])-160.)/100.
    return np.r_[u,v,u*u,u*v,v*v,geom[2:4]]

def ridge_predict(model, x):
    z=(np.asarray(x)-model['mean'])/model['scale']
    return np.r_[1,z]@model['coef']

class FeatureState:
    def __init__(self,config,background=None):
        self.background=background;self.config=config; self.entities={}; self.tick=0; self.robot=None;self.issued=0
        self.initial_object=None;self.contact_object=None;self.pending={};self.last_observation_issued=None;self.last_observation=None
    def update(self,rgb,robot,issued,carrying=False):
        self.robot=np.array(robot,float,copy=True);self.issued=issued
        # Issued count is the available decision identity. Repeated predictions
        # without new accepted actions must not create independent evidence.
        if self.last_observation_issued==issued:return self.last_observation
        self.last_observation_issued=issued;self.tick+=1
        obs=detect(rgb,self.background);self.last_observation=obs
        for name in ('object','pad'):
            d=obs.get(name); old=self.entities.get(name)
            if old:
                old['age']+=1;old['fresh']=False
                if name=='object' and carrying:old['valid']=False
            if d is None or d['confidence']<self.config['confidence_min']:continue
            if old:
                if name=='object':
                    identity=np.mean((np.asarray(d['descriptor'])-np.asarray(self.initial_object['descriptor']))**2)
                    ratio=d['length']/max(self.initial_object['length'],1)
                    if identity>self.config['identity_mse'] or not .7<ratio<1.35:continue
                jump=np.linalg.norm(np.array(d['xy'])-old['xy'])
                # A pad cannot jump; an object may move while carried. Confirm
                # a contradictory stationary reference twice before replacing it.
                limit=self.config['pad_jump_px'] if name=='pad' else self.config['object_jump_px']
                if jump>limit and not (name=='object' and carrying):
                    p=self.pending.get(name)
                    if p is None or np.linalg.norm(np.array(p['xy'])-d['xy'])>self.config['pad_jump_px']:
                        self.pending[name]=d;continue
            self.entities[name]={**d,'detector_source':d['source'],'xy':np.array(d['xy'],float),'age':0,'fresh':True,'valid':True,'source':'current_head_rgb','observed_tick':self.tick}
            self.pending.pop(name,None)
            if name=='object' and self.initial_object is None:self.initial_object=dict(self.entities[name])
        return obs
    def get(self,name):return self.entities.get(name)
    def vector(self):
        o=self.get('object');p=self.get('pad')
        if o is None or p is None:return None
        # Directed appearance descriptor is used separately; geometry uses the
        # unoriented long axis so 180-degree ambiguity cannot move the grasp.
        a=o['angle'];return np.r_[o['xy'],np.cos(2*a),np.sin(2*a),p['xy']]
    def debug(self):
        return {k:{z:(v.tolist() if isinstance(v,np.ndarray) else v) for z,v in d.items() if z not in ('descriptor','patch')} for k,d in self.entities.items()}

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir); self.config=json.loads((self.root/'model.json').read_text())
        self.data=dict(np.load(self.root/'parameters.npz',allow_pickle=False));self.reset()
    def reset(self):
        self.features=FeatureState(self.config['feature_state'],self.data['background']);self.skill=0;self.plan=None;self.cursor=0
        self.issued_count=0;self.history=[];self.active=None;self.geometry=None;self.mode=None
        self.reference=None;self.last_measurement=None;self.effects={};self.entry_snapshots=[]
        self.finished=False;self.last_prediction=None;self.wait_reason=None;self.direction_confidence=None;self.task_evidence={}
    def _model(self,name):
        return {k:self.data[name+'_'+k] for k in ('mean','scale','coef')}
    def _initial_geometry(self):
        v=self.features.vector()
        if v is None:return False
        self.geometry=v.copy(); self.active=int(ridge_predict(self._model('arm'),v[:4])[0]>.5)
        o=self.features.get('object');desc=np.asarray(o['descriptor'])
        # Classical nearest appearance prototypes, augmented by axis and side.
        ds=np.mean(((self.data['descriptors']-desc)/self.data['descriptor_scale'])**2,axis=1)
        labels=self.data['modes'] ^ self.data['arms'];class_dist=np.array([ds[labels==k].min() for k in (0,1)])
        margin=float(abs(class_dist[1]-class_dist[0])/max(class_dist.sum(),1e-12))
        self.direction_confidence={'margin':margin,'nearest_distance':float(ds.min()),'ambiguous':margin<self.config['direction_margin_min']}
        canonical=int(np.argmin(class_dist))
        self.mode=canonical ^ self.active
        ids=np.where((self.data['arms']==self.active)&(self.data['modes']==self.mode))[0]
        score=ds[ids]+self.config['mode_axis_weight']*axis_delta(o['angle'],self.data['object_angles'][ids])**2
        ii=ids[np.argmin(score)];self.reference=int(ii)
        return True
    def _goal(self,state):
        s=self.skill;off=8*self.active; start=state[off:off+8].copy();v=self.features.vector()
        # The current pad is used at every later skill entry. The source object
        # geometry is preserved after contact because it is no longer static.
        if v is not None:
            if s<2:self.geometry[:4]=v[:4]
            self.geometry[4:]=v[4:]
        geom=self.geometry
        grasp=ridge_predict(self._model('grasp'),grasp_input(geom))
        if self.config['grasp_geometry']!='quadratic':
            h=self.data['grasp_homography']@np.r_[geom[:2],1.];grasp[:2]=h[:2]/h[2]
        end=start.copy()
        if s==0:end[:3]=grasp;end[2]=self.config['hover_height'][self.active]
        elif s==1:end[:3]=grasp;end[:2]=start[:2]
        elif s==2:end[7]=0
        elif s==3:end[2]=self.config['hover_height'][self.active]
        elif s==4:
            end[:3]=ridge_predict(self._model('place_entry'),np.r_[geom[4:],geom[:2],start[:3],self.mode, self.active]);end[2]=self.config['hover_height'][self.active]
        elif s==5:end[2]=ridge_predict(self._model('place'),np.r_[geom[4:],self.mode])[2]
        elif s==6:end[7]=1
        if s==0:
            a=.5*np.arctan2(geom[3],geom[2]);ii=self.reference
            delta=float(axis_delta(a,self.data['object_angles'][ii]))*self.config['axis_to_yaw']
            end[3:7]=quat(Rotation.from_rotvec([0,0,delta])*rotation(self.data['grasp_q'][ii]))
        elif s==4:end[3:7]=self.data['place_q'][self.mode]
        return start,end
    def _entry_plan(self,state):
        start,end=self._goal(state);s=self.skill;arm=self.active
        if s==2 and self.features.get('object') is not None:self.features.contact_object=dict(self.features.get('object'))
        idx=np.where(self.data['arms']==arm)[0]
        if s==4:idx=idx[self.data['modes'][idx]==self.mode]
        # Retrieval depends on this skill's actual measured entry and endpoint,
        # rather than only on episode-initial visual geometry.
        entries=self.data['entry'][:,s]; ends=self.data['ends'][:,s]
        cost=np.sum((entries[idx,:3]-start[:3])**2,axis=1)+np.sum((ends[idx,:3]-end[:3])**2,axis=1)
        cost+=.004*angle(entries[idx,3:7],start[3:7])**2+.004*angle(ends[idx,3:7],end[3:7])**2
        ii=int(idx[np.argmin(cost)]);self.reference=ii
        dur_x=np.r_[np.linalg.norm(end[:3]-start[:3]),float(angle(start[3:7],end[3:7]))]
        duration=float(ridge_predict(self._model('duration_'+str(s)),dur_x)[0])
        n=int(np.clip(round(duration),self.config['duration_bounds'][s][0],self.config['duration_bounds'][s][1]))
        template=resample(self.data['curves'][ii,s],n+1)
        u=np.linspace(0,1,n+1)
        # Complete event-aligned demonstrated motion plus endpoint adaptation.
        # Cross-skill continuity is exact at u=0 and follows measured entry.
        pos_res=template[:,:3]-((1-u[:,None])*template[0,:3]+u[:,None]*template[-1,:3])
        if self.config.get('controller_by_skill',[self.config['controller']]*7)[s]=='ridge_curve':
            x=np.r_[end[:3]-start[:3],float(angle(start[3:7],end[3:7]))]
            curve=ridge_predict(self._model('curve_'+str(s)),x).reshape(self.config['knots'],3)
            pos_res=np.stack([np.interp(u,np.linspace(0,1,len(curve)),curve[:,j]) for j in range(3)],1)
        result=template.copy();result[:,:3]=(1-u[:,None])*start[:3]+u[:,None]*end[:3]+pos_res
        rtemp=rotation(template[:,3:7]);c0=rotation(start[3:7])*rtemp[0].inv();c1=rotation(end[3:7])*rtemp[-1].inv()
        correction=Slerp([0,1],Rotation.from_quat(np.stack([c0.as_quat(),c1.as_quat()])))(u)
        result[:,3:7]=quat(correction*rtemp)
        if s in (0,1):result[:,7]=1
        elif s in (3,4,5):result[:,7]=0
        else:
            # Keep the fitted close/open timing including contact dwell.
            result[:,7]=np.clip(template[:,7]+(start[7]-template[0,7])*(1-u),0,1)
        self.plan=np.repeat(state[None],n,axis=0);self.plan[:,arm*8:arm*8+8]=result[1:]
        self.plan[:,3:7]=unit(self.plan[:,3:7]);self.plan[:,11:15]=unit(self.plan[:,11:15]);self.cursor=0
        self.entry_snapshots.append({'skill':SKILLS[s],'issued':self.issued_count,'measured':state.tolist(),'geometry':self.geometry.tolist(),'mode':self.mode,'reference_episode':int(self.data['ids'][ii]),'duration':n})
    def _verify(self,state):
        if self.plan is None:return 'unknown'
        off=8*self.active; target=self.plan[-1,off:off+8]
        pos=float(np.linalg.norm(state[off:off+3]-target[:3]));ang=float(angle(state[off+3:off+7],target[3:7]))
        measured=pos<=self.config['attainment_m'] and ang<=self.config['attainment_rad']
        evidence={'position_error_m':pos,'orientation_error_rad':ang,'measured_attainment':measured,'task_effect':self.task_evidence.get(SKILLS[self.skill],{}).get('task_effect','unknown')}
        o=self.features.get('object');p=self.features.get('pad')
        if self.skill==2:
            evidence['measured_closed']=bool(state[off+7]<.2)
            evidence['task_effect']='unknown_grasp_contact'
        if self.skill==3 and o is not None and o['fresh'] and self.features.contact_object is not None:
            moved=float(np.linalg.norm(o['xy']-self.features.contact_object['xy']))
            evidence['object_motion_px']=moved
            evidence['task_effect']='observed_lifted_object_motion' if moved>self.config['feature_state']['object_jump_px'] else 'visible_object_at_source'
            self.task_evidence['lift']={'task_effect':evidence['task_effect'],'observed_issued':self.issued_count,'observed_tick':self.features.tick}
        if self.skill==3 and 'lift' in self.task_evidence:
            evidence['persistent_evidence']=dict(self.task_evidence['lift'])
        if self.skill in (5,6) and o is not None and p is not None and o['fresh'] and p['valid']:
            distance=np.linalg.norm(o['xy']-p['xy']); evidence['object_pad_distance_px']=float(distance)
            evidence['task_effect']='supported_overlap' if distance<=self.config['pad_overlap_px'] else 'visible_off_pad'
        if self.skill==6:evidence['measured_open']=bool(state[off+7]>.8)
        self.effects[SKILLS[self.skill]]=evidence
        if not measured:return 'not_attained'
        if self.skill==3 and evidence['task_effect']=='visible_object_at_source':return 'contradictory_task_effect'
        if self.skill==2 and not evidence['measured_closed']:return 'not_attained'
        if self.skill==6 and not evidence['measured_open']:return 'not_attained'
        return evidence['task_effect']
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive horizon required')
        state=np.asarray(observation.robot_state,dtype=float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('current measured RAW16 required')
        state=state.copy();state[3:7]=unit(state[3:7]);state[11:15]=unit(state[11:15]);state[[7,15]]=np.clip(state[[7,15]],0,1)
        self.last_measurement=state;self.features.update(observation.rgb,state,self.issued_count,self.skill>=3)
        if self.active is None and not self._initial_geometry():
            self.wait_reason='need_reliable_object_and_pad';return np.repeat(state[None],horizon,0).astype(np.float32)
        if self.finished:
            self._verify(state);return np.repeat(self.plan[-1][None],horizon,0).astype(np.float32)
        if self.plan is not None and self.cursor>=len(self.plan):
            outcome=self._verify(state)
            if outcome=='contradictory_task_effect':
                self.wait_reason='visible_object_at_source_after_lift';return np.repeat(state[None],horizon,0).astype(np.float32)
            if outcome=='not_attained':
                self.wait_reason='continue_unattained_endpoint';return np.repeat(self.plan[-1][None],horizon,0).astype(np.float32)
            # Absence of visual evidence remains unknown; it does not cause an
            # unsupported retry or interrupt a demonstrated nominal sequence.
            if self.skill==6:
                self.finished=True;return np.repeat(self.plan[-1][None],horizon,0).astype(np.float32)
            self.skill+=1;self.plan=None;self.wait_reason=None
        if self.plan is None:self._entry_plan(state)
        indices=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1)
        self.last_prediction=self.plan[indices].copy();return self.last_prediction.astype(np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('invalid issued action')
        self.issued_count+=1;self.history.append(a.copy());self.history=self.history[-64:]
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
    def get_debug_state(self):
        return {'skill':SKILLS[self.skill],'active_arm':self.active,'issued_count':self.issued_count,'plan_cursor':self.cursor,'plan_length':None if self.plan is None else len(self.plan),'mode':self.mode,'direction_confidence':self.direction_confidence,'task_evidence':self.task_evidence,'finished':self.finished,'wait_reason':self.wait_reason,'feature_state':self.features.debug(),'effects':self.effects,'entry_count':len(self.entry_snapshots)}

def load_policy(bundle_dir):
    # Loader adds only this bundle directory for its adjacent pure-Python module.
    return Policy(bundle_dir)
