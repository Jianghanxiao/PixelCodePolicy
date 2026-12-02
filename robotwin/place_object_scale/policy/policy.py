"""Interpretable dense skill policy; issued progress, measured attainment and effects stay separate."""
from pathlib import Path
import importlib.util,hashlib,json,sys
import numpy as np

def _module(bundle,name):
    key='_place_object_scale_'+name+'_'+hashlib.sha256(str(bundle).encode()).hexdigest()[:12]
    spec=importlib.util.spec_from_file_location(key,bundle/(name+'.py'));module=importlib.util.module_from_spec(spec);sys.modules[key]=module;spec.loader.exec_module(module);return module

class Policy:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.f=_module(self.bundle,'features');self.m=_module(self.bundle,'motion')
        self.p={k:v for k,v in np.load(self.bundle/'parameters.npz',allow_pickle=False).items()};a=dict(np.load(self.bundle/'visual_bank.npz',allow_pickle=False));self.banks={method:{k.split('__',1)[1]:v for k,v in a.items() if k.startswith(method+'__')} for method in ['orb','sift']};self.banks.update({k:v for k,v in a.items() if '__' not in k});self.reset()
    def reset(self):
        self.memory=self.f.FeatureMemory();self.plans=None;self.cursor=0;self.issued_total=0;self.history=[];self.pending=[];self.meta={};self.last_phase=-1;self.effect={};self.status='awaiting_features';self.last_state=None;self.feature_reference=None;self.verification=[];self.continuation_count=0;self.capture_contradictions=0;self.grasp_relationship_invalid=False;self.effect_reference=None;self.skill_entries=[];self.terminal_verified=False
    def _state(self,observation):
        state=observation.robot_state
        if state is None:raise ValueError('current measured RAW16 required')
        state=np.asarray(state,dtype=np.float64)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('finite RAW16 required')
        return self.m.normalize(state)
    def _flat(self):return np.concatenate([a[1:] for a in self.plans])
    def _phase(self):
        sizes=np.array([len(a)-1 for a in self.plans]);bounds=np.r_[0,np.cumsum(sizes)];i=min(int(np.searchsorted(bounds[1:],self.cursor,side='right')),6);return i,int(min(self.cursor-bounds[i],sizes[i])),bounds
    def _effects(self,features,state,phase):
        current=features.get('object_current');obj=features.get('object');sup=features.get('support');e={'capture':'unknown','placement':'unknown'}
        if current and obj and current.get('fresh') and current['class']==obj['class'] and (current.get('effect_identity_valid',False) or .45<current['unique']/max(obj['unique'],1)<2.2):
            displacement=float(np.linalg.norm(current['center']-obj['center']));e['object_displacement_px']=displacement
            if phase>=3 and state[8*self.meta['arm']+7]<.2 and displacement>18:e['capture']='appearance_moves_with_closed_hand'
            if sup and np.linalg.norm(current['center']-sup['center'])<20 and state[8*self.meta['arm']+7]>.9:e['placement']='appearance_near_support_with_open_hand'
            if phase>=4 and displacement<10:e['capture']='contradicted_object_still_at_source'
        return e
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive horizon required')
        state=self._state(observation);self.last_state=state.copy()
        if self.issued_total>=int(self.p['max_execution_budget']):
            self.status='unsupported_execution_budget';self.pending=[(state.copy(),False)]*horizon;return np.repeat(state[None],horizon,0).astype(np.float32)
        phase=0 if self.plans is None else self._phase()[0]
        rgb=observation.rgb
        detections=self.f.detect(np.asarray(rgb,dtype=np.uint8),self.banks) if rgb is not None else {}
        if self.plans is not None and 'object' in detections:
            old=self.memory.data.get('object');d=detections['object']
            if old and (d.get('shape_distance',1)>.18 or not .4<d['unique']/max(old['unique'],1)<2.3):d['valid']=False
        features=self.memory.update(detections,phase)
        if self.plans is None:
            if not all(r in features for r in ['object','support']):
                self.status='unknown_initial_geometry';self.pending=[(state.copy(),False)]*horizon;return np.repeat(state[None],horizon,0).astype(np.float32)
            self.feature_reference={r:dict(features[r]) for r in ['object','support']};self.plans,self.meta=self.m.program(self.feature_reference,state,self.p,str(self.p['controller_kind']));self.status='nominal'
        if self.effect_reference is None and rgb is not None:self.effect_reference=self.f.effect_reference(np.asarray(rgb,dtype=np.uint8),features)
        if rgb is not None:
            evidence=self.f.observe_effect(np.asarray(rgb,dtype=np.uint8),self.banks,self.effect_reference,phase,features);features=self.f.update_effect_memory(self.memory,evidence)
        phase,local,bounds=self._phase();off=8*self.meta['arm'];flat=self._flat()
        # New reliable geometry can alter a supported unfinished invocation at a decision boundary.
        changed=False
        for role in ['object','support']:
            z=features.get(role);old=self.feature_reference[role]
            eligible=(role=='object' and phase<=1 and state[off+7]>.9) or (role=='support' and phase<=4)
            if eligible and z and z.get('fresh') and z['class']==old['class'] and 3<np.linalg.norm(z['center']-old['center'])<18:
                self.feature_reference[role]=dict(z);changed=True
        if changed:
            proposed,meta=self.m.program(self.feature_reference,state,self.p,str(self.p['controller_kind']))
            # Preserve dense path, duration, orientation and the retained grasp across already completed skills.
            for k in range(phase,7):
                old=self.plans[k];new=self.m.resample(proposed[k],len(old));self.plans[k][:,off:off+3]=new[:,off:off+3]
            self.meta['geometry_update_at_issued']=self.issued_total;flat=self._flat()
        self.effect=self._effects(features,state,phase)
        observed=features.get('object_current');source=features.get('object')
        if self.effect.get('capture')=='appearance_moves_with_closed_hand' or self.effect.get('placement')=='appearance_near_support_with_open_hand':
            self.capture_contradictions=0;self.grasp_relationship_invalid=False
        elif self.effect.get('capture')=='contradicted_object_still_at_source' and observed and source and (observed.get('source_identity_coverage',0)>=.75 or (observed.get('orientation_inliers',0)>=8 and .75<observed['unique']/max(source['unique'],1)<1.4)) and np.linalg.norm(state[off:off+3]-np.asarray(self.meta['source']))>.08:
            self.capture_contradictions+=1
            if self.capture_contradictions>=2:self.grasp_relationship_invalid=True
        elif not self.grasp_relationship_invalid:self.capture_contradictions=0
        if self.grasp_relationship_invalid:
            # Strong repeated evidence invalidates the carried-object relation. No failed recovery was demonstrated.
            self.status='unsupported_capture_failure';self.pending=[(state.copy(),False)]*horizon;return np.repeat(state[None],horizon,0).astype(np.float32)
        if self.issued_total>=int(self.p['max_execution_budget']):
            self.status='unsupported_execution_budget';self.pending=[(state.copy(),False)]*horizon;return np.repeat(state[None],horizon,0).astype(np.float32)
        previous_boundary=int(bounds[phase])
        if phase>0 and local==0 and previous_boundary>0:
            previous=flat[previous_boundary-1];next_target=flat[min(self.cursor,len(flat)-1)]
            endpoint_error=float(np.linalg.norm(state[off:off+3]-previous[off:off+3]));progress_error=float(np.linalg.norm(state[off:off+3]-next_target[off:off+3]))
            orientation_error=float(self.m.angle(state[off+3:off+7],previous[off+3:off+7]))
            grip_goal=float(previous[off+7]);grip_error=abs(float(state[off+7])-grip_goal);gripper_unattained=(grip_goal<.1 and state[off+7]>float(self.p['closed_attainment_max'])) or (grip_goal>.9 and state[off+7]<float(self.p['open_attainment_min']))
            lag=gripper_unattained or (endpoint_error>float(self.p['tracking_tolerance'][phase-1]) and progress_error>float(self.p['tracking_tolerance'][phase-1])*1.5) or (orientation_error>.65 and local<3)
            if lag:
                self.status='continuing_unattained_gripper' if gripper_unattained else 'continuing_unattained_endpoint';self.continuation_count+=1;out=np.repeat(previous[None],horizon,0);self.pending=[(a.copy(),False) for a in out];return out.astype(np.float32)
        if phase!=self.last_phase:
            if self.last_phase>=0:
                goal=self.plans[self.last_phase][-1];err=float(np.linalg.norm(state[off:off+3]-goal[off:off+3]));self.verification.append({'skill':self.m.PHASES[self.last_phase],'issued_complete':True,'measured_endpoint_distance_m':err,'measured_gripper':float(state[off+7]),'expected_gripper':float(goal[off+7]),'effect':dict(self.effect),'task_success_certified':False})
            if phase>0:
                refs={r:dict(features.get(r,self.feature_reference[r])) for r in ['object','support']}
                refq=self.plans[2][0,off+3:off+7].copy();candidate,localmeta=self.m.skill_plan(refs,state,self.p,phase,refq)
                self.plans[phase]=self.m.resample(candidate,len(self.plans[phase]));self.meta['active_phase_template']=localmeta['template_episode']
            # Reconstruct remaining active skill from its current measured entry state; never restart its cursor.
            a=self.plans[phase];start=min(local,len(a)-1);n=len(a)-start;weight=np.linspace(1,0,n)
            if n>1:a[start:,off:off+3]+=weight[:,None]*(state[off:off+3]-a[start,off:off+3])
            self.last_phase=phase;self.skill_entries.append({'phase':phase,'name':self.m.PHASES[phase],'cursor':self.cursor,'issued_total':self.issued_total,'measured_state':state.tolist(),'feature_tick':self.memory.tick});flat=self._flat()
        self.status='terminal_unverified' if self.cursor>=len(flat) else 'nominal'
        if self.issued_total>=int(self.p['max_execution_budget']):
            self.status='unsupported_execution_budget';self.pending=[(state.copy(),False)]*horizon;return np.repeat(state[None],horizon,0).astype(np.float32)
        # Never issue a subsequent skill before its next causal observation/entry check.
        remaining=max(0,int(bounds[phase+1])-self.cursor);take=min(horizon,remaining)
        prefix=flat[self.cursor:self.cursor+take];endpoint=self.plans[phase][-1]
        out=np.concatenate([prefix,np.repeat(endpoint[None],horizon-take,axis=0)])
        self.pending=[(a.copy(),i<take) for i,a in enumerate(out)]
        if self.cursor>=len(flat):
            if state[off+7]<float(self.p['open_attainment_min']):self.status='continuing_unattained_release'
            elif not self.terminal_verified:
                self.verification.append({'skill':self.m.PHASES[6],'issued_complete':True,'measured_gripper':float(state[off+7]),'effect':dict(self.effect),'task_success_certified':False});self.terminal_verified=True
        return self.m.normalize(out).astype(np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=np.float64)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued action must be finite RAW16')
        # Only callbacks record command history; never consume a merely predicted suffix.
        self.history.append(a.copy());self.history=self.history[-64:];self.issued_total+=1
        if self.pending:
            expected,advance=self.pending.pop(0)
            if np.allclose(a,expected,atol=2e-5,rtol=0) and advance:self.cursor+=1
            elif not np.allclose(a,expected,atol=2e-5,rtol=0):self.status='issued_target_differs_from_prediction'
    def get_debug_state(self):
        phase=0 if self.plans is None else self._phase()[0]
        return {'status':self.status,'skill':self.m.PHASES[phase],'program_issued_cursor':self.cursor,'issued_total':self.issued_total,'template':self.meta,'feature_state':{r:{'center':d['center'].tolist(),'class':int(d['class']),'age':int(d.get('age',0)),'fresh':bool(d.get('fresh',False)),'source':d.get('source'),'valid':bool(d.get('valid',False))} for r,d in self.memory.data.items()},'feature_events':list(self.memory.events),'effects':self.effect,'recent_boundary_verification':self.verification[-2:],'continuation_decisions':self.continuation_count,'task_success_certified':False,'grasp_relationship_invalid':self.grasp_relationship_invalid,'capture_contradictions':self.capture_contradictions,'skill_entries':[x['phase'] for x in self.skill_entries],'terminal_measured_release_verified':self.terminal_verified}

def load_policy(bundle_dir):
    b=Path(bundle_dir).resolve();manifest=json.loads((b/'manifest.json').read_text())
    for name,sha in manifest['artifacts'].items():
        if hashlib.sha256((b/name).read_bytes()).hexdigest()!=sha:raise ValueError('Artifact hash mismatch: '+name)
    return Policy(b)
