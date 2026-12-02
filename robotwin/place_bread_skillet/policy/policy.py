"""Source-only role-aware geometric skill policy."""
from __future__ import annotations
import hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np


def _local(name):
    path=Path(__file__).with_name(name+'.py');key='_place_bread_skillet_'+name
    spec=importlib.util.spec_from_file_location(key,path);module=importlib.util.module_from_spec(spec);sys.modules[key]=module;spec.loader.exec_module(module);return module

# Local helpers import only one another, with paths scoped to this bundle.
_vision=_local('vision');_controller=_local('controller')
_saved=sys.modules.get('controller');sys.modules['controller']=_controller
try:_geometry=_local('geometry')
finally:
    if _saved is None:sys.modules.pop('controller',None)
    else:sys.modules['controller']=_saved


def _current(mem):
    return np.concatenate([np.r_[mem.objects.get(n,{}).get('center',[0,0]),float(mem.objects.get(n,{}).get('fresh',False))] for n in ('bread','pan')])


class Policy:
    def __init__(self,bundle_dir):
        self.path=Path(bundle_dir);self.config=json.loads((self.path/'model_config.json').read_text())
        with np.load(self.path/'parameters.npz',allow_pickle=False) as f:self.arrays={n:f[n].copy() for n in f.files}
        self.geo={k[4:]:v for k,v in self.arrays.items() if k.startswith('geo_')}
        self.models={}
        for key,meta in self.config['models'].items():
            self.models[key]={**meta,**{n:self.arrays[key+'_'+n] for n in ('mean','std','weights','ref','X','Y','duration_range')}}
        self.banks={key:{n:self.arrays[key+'_bank_'+n] for n in ('traces','entries','features','duration')} for key in self.models}
        self.memory=_vision.FeatureMemory(self.config['limits']);self.reset()
    def reset(self):
        self.memory.reset();self.stage=0;self.food=None;self.trajectory=None;self.cursor=0;self.issued_count=0;self.history=[];self.initial_rgb=None;self.initial_det=None;self.effect='unknown';self.evidence={};self.completed=False;self.waiting=False;self.plans_started=0;self.last_prediction=None;self.last_state=None;self.transitions=[];self.wait_start=None;self.best_error=None;self.last_improvement=None;self.unsupported=False;self.reentries=0;self.previous_visual=None;self.comotion_count=0
    def _plan(self,state):
        m=self.models[f'm{self.food}_{self.stage}'];x=_controller.feature(self.memory.vector('appearance'),_current(self.memory),state,m['mode'],m['ref'])
        traj=_controller.plan(x,state,m,m['duration']);self.evidence={'support_distance':float(np.min(np.mean((m['X']-(x-m['mean'])/m['std'])**2,axis=1)))}
        if self.stage==0:
            target,reg=_geometry.endpoints(self.initial_rgb,self.initial_det,self.food,self.geo,traj[-1]);mask=int(self.config['geometric_acquire_mask']);food=self.food*8;support=(1-self.food)*8
            for bit,ind in enumerate((list(range(food,food+3)),list(range(food+3,food+7)),list(range(support,support+3)),list(range(support+3,support+7)))):
                if not mask&(1<<bit):target[ind]=traj[-1,ind]
            traj=_geometry.adapt(traj,target);self.evidence.update(reg)
        else:
            traj,diag=_controller.primitive_plan(state,self.memory.vector('appearance'),self.banks[f'm{self.food}_{self.stage}'],self.stage,self.food,int(self.config['primitive_k']));self.evidence.update(diag)
        self.trajectory=traj;self.cursor=0;self.plans_started+=1;self.waiting=False;self.wait_start=None;self.best_error=None;self.last_improvement=self.issued_count;self.unsupported=False
    def _comotion(self,state):
        b=self.memory.objects.get('bread')
        if b is None or self.food is None:return
        if not b['fresh']:
            fragment=self.memory.fragments.get('bread')
            if fragment is None or fragment['age']!=0:return
            b=fragment
        xy=state[self.food*8:self.food*8+2];pixel=_geometry.project(self.geo['H'],xy)
        if self.previous_visual is not None and self.stage in (2,3,4):
            prev,ee=self.previous_visual;du=b['center']-prev;dv=pixel-ee
            if np.linalg.norm(du)>.008 and np.linalg.norm(dv)>.008:
                cosine=float(np.dot(du,dv)/(np.linalg.norm(du)*np.linalg.norm(dv)))
                if cosine>.7:self.comotion_count+=1
                self.evidence['observed_motion_alignment']=cosine
        self.previous_visual=(b['center'].copy(),pixel.copy())
    def _maybe_reenter(self,state,rgb):
        if not self.unsupported or self.stage!=0 or rgb is None or np.min(state[[7,15]])<.9:return False
        if not all(n in self.memory.objects and self.memory.objects[n]['fresh'] for n in ('bread','pan')):return False
        movement=max(np.linalg.norm(self.memory.objects[n]['center']-self.initial_det[n]['center']) for n in ('bread','pan'))
        if movement<=self.config['reentry_visual_shift']:return False
        self.memory.initial={n:dict(self.memory.objects[n]) for n in ('bread','pan')};self.initial_det={n:dict(self.memory.objects[n]) for n in ('bread','pan')};self.initial_rgb=np.array(rgb,copy=True);self.reentries+=1;self._plan(state);return True
    def _effect(self,state):
        objects=self.memory.objects;b=objects.get('bread');p=objects.get('pan');food=self.food*8;support=(1-self.food)*8
        ev={'food_gripper':float(state[food+7]),'support_gripper':float(state[support+7])}
        status='unknown'
        if b is not None and p is not None and b['fresh'] and p['fresh']:
            # Projected object containment is evidence only when both whole-object detections survive.
            distance=float(np.linalg.norm((b['center']-p['center'])*[320,240]));radius=float(np.sqrt(p['area']/np.pi));ev.update(projected_distance_px=distance,pan_radius_px=radius)
            status='supported' if distance<radius*.8 else 'separate'
        self.effect=status;self.evidence.update(ev)
    def predict(self,observation,horizon=16):
        if type(horizon)is not int or horizon<1:raise ValueError('horizon must be a positive integer')
        measured=observation.robot_state
        if measured is None:measured=observation.initial_state
        if measured is None:raise ValueError('current measured RAW16 state is required')
        state=_controller.normalized(np.asarray(measured,float))
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('invalid measured state')
        self.last_state=state.copy();self.memory.update(observation.rgb,self.stage)
        if self.food is None:
            if not all(n in self.memory.initial for n in ('bread','pan')):
                self.last_prediction=np.repeat(state[None],horizon,axis=0).astype('float32');return self.last_prediction
            self.food=0 if self.memory.initial['bread']['center'][0]<self.memory.initial['pan']['center'][0] else 1
            self.initial_rgb=np.array(observation.rgb,copy=True);self.initial_det={n:dict(self.memory.initial[n]) for n in ('bread','pan')}
        self._comotion(state);self._maybe_reenter(state,observation.rgb)
        if self.trajectory is not None and self.cursor>=len(self.trajectory) and not self.completed:
            endpoint=self.trajectory[-1];position=np.linalg.norm((state-endpoint)[_controller.XYZ].reshape(2,3),axis=1);rotation=_controller.angle(state,endpoint)
            ptol=self.config['attainment_position_by_stage'][self.stage];qtol=self.config['attainment_rotation_by_stage'][self.stage]
            attained=bool(np.max(position)<=ptol and np.max(rotation)<=qtol)
            grips=bool(np.max(np.abs(state[[7,15]]-endpoint[[7,15]]))<=.10)
            self._effect(state);self.evidence.update(position_attainment_m=position.tolist(),orientation_attainment_rad=rotation.tolist(),measured_attained=attained,grippers_attained=grips)
            if self.stage==4 and self.effect=='separate' and self.evidence.get('projected_distance_px',0)>1.4*self.evidence.get('pan_radius_px',float('inf')):
                attained=False;self.evidence['transition_reason']='reliable transfer geometry contradicts release; continue endpoint and reobserve'
            if attained and grips:
                self.transitions.append({'skill':_controller.NAMES[self.stage],'issued':self.issued_count,'task_effect':self.effect});self.transitions=self.transitions[-6:]
                if self.stage==5:self.completed=True
                else:self.stage+=1;self.trajectory=None
            else:
                self.waiting=True;error=float(np.max(position)+ptol*np.max(rotation)/max(qtol,1e-5))
                if self.wait_start is None:self.wait_start=self.issued_count;self.best_error=error;self.last_improvement=self.issued_count
                if error<self.best_error-ptol*.2:self.best_error=error;self.last_improvement=self.issued_count;self.unsupported=False
                if self.issued_count-self.last_improvement>=self.config['endpoint_wait_actions'][self.stage]:
                    self.unsupported=True;self.evidence['unsupported_reason']='No measured progress within the demonstrated-duration wait budget; no supported regrasp is available.'
        if self.trajectory is None:self._plan(state)
        if self.unsupported:
            self.last_prediction=np.repeat(state[None],horizon,axis=0).astype('float32');return self.last_prediction
        ids=np.minimum(np.arange(horizon)+self.cursor,len(self.trajectory)-1)
        out=self.trajectory[ids].copy();self.last_prediction=out.astype('float32');return self.last_prediction
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued action must be finite RAW16')
        self.history.append(a.tolist());self.history=self.history[-128:];self.issued_count+=1
        if self.trajectory is not None and not self.completed:self.cursor+=1
    def get_debug_state(self):
        return {'skill':_controller.NAMES[self.stage],'food_arm':None if self.food is None else ('left' if self.food==0 else 'right'),'progress':self.cursor,'planned_actions':0 if self.trajectory is None else len(self.trajectory),'issued_count':self.issued_count,'plans_started':self.plans_started,'waiting_for_measured_attainment':self.waiting,'unsupported_stall':self.unsupported,'reentries':self.reentries,'food_comotion_evidence_count':self.comotion_count,'nominal_plan_complete':self.completed,'task_effect':self.effect,'evidence':self.evidence,'features':self.memory.summary(),'feature_events':self.memory.events,'transitions':self.transitions,'recovery':'bounded endpoint continuation; explicit unsupported hold; fresh open-gripper acquisition reentry only'}


def load_policy(bundle_dir):
    path=Path(bundle_dir)
    manifest=json.loads((path/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch: '+name)
    return Policy(path)
