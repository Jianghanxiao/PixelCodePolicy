"""Seven event-aligned manipulation skills; classical vision and ridge trajectories."""
from pathlib import Path
import hashlib,importlib.util,json,sys
import numpy as np


def _module(bundle,name):
    key='_place_burger_fries_'+name+'_'+hashlib.sha256(str(bundle).encode()).hexdigest()[:12]
    if key in sys.modules:return sys.modules[key]
    spec=importlib.util.spec_from_file_location(key,bundle/(name+'.py'));module=importlib.util.module_from_spec(spec)
    sys.modules[key]=module;spec.loader.exec_module(module);return module

class Policy:
    def __init__(self,bundle_dir):
        self.bundle=Path(bundle_dir);self.model=_module(self.bundle,'model');self.vision=_module(self.bundle,'features');self.replay=_module(self.bundle,'replay')
        self.config=json.loads((self.bundle/'config.json').read_text())
        with np.load(self.bundle/'parameters.npz',allow_pickle=False)as z:self.p={k:z[k].copy()for k in z.files}
        self.reset()
    def reset(self):
        self.features=self.vision.FeatureState(self.config,self.config['method']);self.stage=0;self.cursor=0;self.plan=None
        self.mode=None;self.mode_confidence=None;self.last_issued=None;self.issued_count=0;self.issued_history=[]
        self.pending=None;self.pending_index=0;self.transitions=[];self.status='awaiting_initial_geometry';self.boundary_waits=0
        self.attainment={'position_m':None,'orientation_rad':None,'gripper':None};self.support={};self.entry_state=None;self.entry_snapshot=None;self.completed_skills=set()
    def _select_mode(self):
        app=self.features.appearance;cols=self.p['selector_columns'].astype(int);bank=self.p['selector_bank'];scale=self.p['selector_scale']
        distance=np.mean(((app[None,cols]-bank[:,cols])/scale[cols])**2,axis=1);order=np.argsort(distance);mode=int(self.p['selector_labels'][order[0]])
        other=distance[self.p['selector_labels']!=mode]
        self.mode_confidence={'nearest_distance':float(distance[order[0]]),'other_mode_margin':float(other.min()-distance[order[0]])if len(other)else None,'source':'initial_HSV_histogram_and_geometry'}
        return mode
    def _x(self,state):return self.replay.feature_vector(self.features,state,self.model,self.mode)
    def _plan(self,state):
        j=self.stage;cfg=self.config['skills'][j];length=cfg['length'];x=self._x(state);columns=self.p[f'p{j}_columns'].astype(int)
        self.entry_snapshot={'feature_vector':x.tolist(),'feature_state':self.features.debug(),'entry_state':state.tolist(),'issued_total':self.issued_count}
        # Extrapolation is explicitly reported; no arbitrary clipping of geometry.
        center=self.p['training_feature_mean'][j];scale=self.p['training_feature_scale'][j]
        lo=self.p['training_feature_min'][j];hi=self.p['training_feature_max'][j]
        outside=np.maximum(np.maximum(lo-x,x-hi),0)/scale
        self.support={'maximum_standardized_outside_range':float(outside.max()),'outside_feature_count':int(np.sum(outside>0))}
        if cfg['kind']=='retrieval':
            bx=self.p[f'p{j}_bank_x'];by=self.p[f'p{j}_bank_y'];bm=self.p[f'p{j}_bank_mode'];valid=np.flatnonzero(bm==self.mode)
            d=np.mean(((bx[valid]-x[:38])/self.p[f'p{j}_scale'])**2,axis=1);delta=by[valid[np.argmin(d)]].copy()
        else:
            delta=self.model.predict_model(x[columns],self.p[f'p{j}_mean'],self.p[f'p{j}_scale'],self.p[f'p{j}_coef'],length)[0]
        z=delta+self.model.encode(state)[None,:];z[:,[6,13]]=self.p[f'p{j}_grip']
        duration=cfg['duration'];kind=duration['kind']
        if kind=='constant':planned_length=duration['value']
        elif kind=='ridge':planned_length=float((self.model.make_design(x,self.p[f'd{j}_mean'],self.p[f'd{j}_scale'])@self.p[f'd{j}_coef']).ravel()[0])
        else:
            candidates=np.flatnonzero(self.p[f'd{j}_bank_mode']==self.mode);distance=np.mean(((self.p[f'd{j}_bank_x'][candidates]-x)/self.p[f'd{j}_scale'])**2,axis=1)
            planned_length=float(self.p[f'd{j}_bank_y'][candidates[np.argmin(distance)]])
        planned_length=int(np.rint(np.clip(planned_length,duration['minimum'],duration['maximum'])))
        self.support['duration_steps']=planned_length;self.support['demonstrated_duration_range']=[duration['minimum'],duration['maximum']]
        if planned_length!=length:
            old=np.linspace(0,1,length);new=np.linspace(0,1,planned_length);z=np.stack([np.interp(new,old,z[:,k])for k in range(14)],axis=1)
        self.plan=self.model.decode(z).astype(np.float32);self.cursor=0;self.entry_state=state.copy();self.boundary_waits=0;self.status='executing'
    def _attained(self,state):
        end=self.plan[-1]; pe=max(np.linalg.norm(state[:3]-end[:3]),np.linalg.norm(state[8:11]-end[8:11]))
        oe=float(self.model.quaternion_errors(state[None],end[None]).max());ge=float(np.max(np.abs(state[[7,15]]-end[[7,15]])))
        self.attainment={'position_m':float(pe),'orientation_rad':oe,'gripper':ge}
        return pe<=self.config['attainment_position_m']and oe<=self.config['attainment_orientation_rad']and ge<=self.config['attainment_gripper']
    def _boundary(self,state):
        attained=self._attained(state);effects=self.features.effects();negative=False
        if self.stage>=3:negative=effects['left']=='outside_target'
        if self.stage>=5:negative=negative or effects['right']=='outside_target'
        if not attained:
            self.boundary_waits+=1;self.status='continuing_unattained_endpoint';return False
        if negative:
            self.boundary_waits+=1;self.status='reobserve_contradictory_task_effect';return False
        if self.stage not in self.completed_skills:
            self.transitions.append({'completed_skill':self.config['skills'][self.stage]['skill'],'issued_total':self.issued_count,'measured_attained':True,'effects':effects.copy()})
            self.completed_skills.add(self.stage)
        if self.stage==len(self.config['skills'])-1:
            self.status='terminal_verified'if all(v=='on_target'for v in effects.values())else'terminal_effect_unknown'
            return False
        self.stage+=1;self._plan(state);return True
    def predict(self,observation,horizon=16):
        if type(horizon)is not int or horizon<1:raise ValueError('horizon must be a positive integer')
        state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        if state is None:raise ValueError('Current measured RAW16 state is required')
        state=np.asarray(state,dtype=float)
        if state.shape!=(16,)or not np.isfinite(state).all():raise ValueError('Invalid measured RAW16 state')
        if any(np.linalg.norm(state[j:j+4])<1e-12 for j in (3,11)):raise ValueError('Measured quaternions must be nonzero')
        state=self.model.normalized(state)
        rgb=getattr(observation,'rgb',None)
        try:self.features.update(rgb)
        except ValueError:
            if self.features.initial is not None:raise
            self.status='awaiting_initial_geometry';out=np.repeat(state[None],horizon,axis=0).astype(np.float32);self.pending=out.copy();self.pending_index=0;return out
        if self.features.initial is None:
            out=np.repeat(state[None],horizon,axis=0).astype(np.float32);self.pending=out.copy();self.pending_index=0;return out
        if self.mode is None:self.mode=self._select_mode()
        if self.plan is None:self._plan(state)
        elif self.cursor>=len(self.plan):self._boundary(state)
        indices=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1);out=np.ascontiguousarray(self.plan[indices],dtype=np.float32)
        self.pending=out.copy();self.pending_index=0
        return out
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,)or not np.isfinite(a).all():raise ValueError('Invalid issued RAW16 action')
        # Only callbacks advance execution. Unconsumed predictions do not enter history.
        self.last_issued=a.astype(np.float32).copy();self.issued_count+=1;self.issued_history.append(self.last_issued.copy())
        if len(self.issued_history)>64:self.issued_history.pop(0)
        self.pending_index+=1
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
        if self.issued_count>self.config['unsupported_budget_commands']and self.status in ('continuing_unattained_endpoint','reobserve_contradictory_task_effect'):
            self.status='unsupported_no_progress'
    def get_debug_state(self):
        return {'skill':self.config['skills'][self.stage]['skill'],'skill_index':int(self.stage),'mode':self.mode,'mode_confidence':self.mode_confidence,
                'status':self.status,'issued_total':int(self.issued_count),'issued_progress_in_skill':int(self.cursor),'planned_length':None if self.plan is None else len(self.plan),
                'measured_attainment':self.attainment,'feature_state':self.features.debug(),'motion_support':self.support,'boundary_reobservations':self.boundary_waits,
                'transitions':self.transitions[-7:],'issued_history_length':len(self.issued_history)}

def load_policy(bundle_dir):return Policy(Path(bundle_dir))
