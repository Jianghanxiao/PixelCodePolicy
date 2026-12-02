"""Demonstration-only causal geometric policy with complete reusable motions."""
from pathlib import Path
import importlib.util
import numpy as np


def _local(name,root):
    spec=importlib.util.spec_from_file_location('_put_bottles_dustbin_'+name+'_'+str(abs(hash(str(root)))),Path(root)/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir);self.motion=_local('motion',self.root);self.vision=_local('perception',self.root)
        import json
        self.config=json.loads((self.root/'structure.json').read_text())
        bank=np.load(self.root/'parameters.npz',allow_pickle=False)
        self.models={m:{k:bank[m+'__'+k] for k in self.config['model_keys']} for m in ['direct','transfer']}
        self.source_bank={k:bank['source_bank_'+k] for k in ['design','identity','mode','scale']}
        self.special={}
        for m in self.config['special_modes']:
            self.special[m]={k:bank[m+'__'+k] for k in ['bank_y','bank_d','bank_phases','bank_design','bank_identity']}
        self.reset()

    def reset(self):
        self.memory=self.vision.FeatureMemory(self.config['vision'])
        self.plan=None;self.cursor=0;self.active=None;self.completed=[];self.events=[]
        self.mode=None;self.durations=None;self.first_contact=0;self.release_start=0
        self.issued=[];self.command_count=0;self.invocations=0;self.status='observing'
        self.pending=None;self.pending_cursor=0;self.effects={};self.attainment={};self.support={}
        self.progress={};self.source=None;self.last_state=None;self.last_action=None;self.release_witness=None

    def _effect(self,rgb):
        return self.vision.effect(rgb,self.active,self.source,self.config['vision'])

    def _begin(self,state):
        available=[k for k in range(3) if k not in self.completed and self.memory.valid[k]]
        if not available:
            self.status='nominal_motion_complete' if len(self.completed)==3 else 'unknown_source'
            self.plan=None;return
        cut=self.config['side_cut_pixel']
        k=min(available,key=lambda j:(self.memory.values[j,6]>cut,-self.memory.values[j,7]))
        f=self.memory.values[k].copy();self.active=int(k);self.source=f.copy()
        fresh=self.memory.fresh[k]
        mode='transfer' if f[6]>cut else 'direct'
        x=self.motion.design(f,k,state)
        candidates=np.flatnonzero(self.source_bank['identity']==k)
        distances=np.linalg.norm((self.source_bank['design'][candidates]-x)/self.source_bank['scale'],axis=1)
        nearest=int(candidates[np.argmin(distances)])
        rare_code=int(self.source_bank['mode'][nearest])
        special={2:'lying',3:'fallen'}.get(rare_code)
        if special:
            b=self.special[special]
            candidates_rare=np.flatnonzero(b['bank_identity']==k)
            if len(candidates_rare):
                distances_rare=np.linalg.norm((b['bank_design'][candidates_rare]-x)/self.source_bank['scale'],axis=1)
                chosen=int(candidates_rare[np.argmin(distances_rare)])
                phases=int(b['bank_phases'][chosen]);y=b['bank_y'][chosen,:phases*self.motion.SAMPLES+1];d=b['bank_d'][chosen,:phases].astype(int)
                model={**self.models['direct' if phases==5 else 'transfer']}
                model['y']=y[None];model['d']=d[None];model['x']=x[None];model['scale']=np.ones(len(x))
                model['duration_min']=d;model['duration_max']=d
                p,d,dbg=self.motion.predict_model(model,x,state,'retrieval',align_boundary=len(self.completed)<2)
                mode=special;dbg['support']='rare_complete_measured_motion_bank_unvalidated_generalization';dbg['rare_bank_size']=len(candidates_rare);dbg['rare_bank_row']=chosen
            else:
                self.status='unsupported_source_mode';self.plan=None;return
        else:
            p,d,dbg=self.motion.predict_model(self.models[mode],x,state,self.config['controller'],align_boundary=len(self.completed)<2)
            dbg['support']='FIT_geometric_regression'
        self.plan=p[1:].astype(np.float32);self.cursor=0;self.durations=d;self.mode=mode
        self.first_contact=int(d[0]+d[1]);self.release_start=int(np.sum(d[:-2]));self.release_witness=None;self.invocations+=1;self.status='executing'
        dbg['source_mode_nearest_bank_row']=nearest;dbg['source_mode_nearest_distance']=float(np.min(distances))
        self.support=dbg;self.effects={'source_departure':'unknown','containment':'unknown'}
        self.events.append({'event':'invocation','identity':k,'mode':mode,'issued_count':self.command_count,'feature_revision':int(self.memory.revision[k]),'feature_fresh':bool(fresh),'feature_age_issued':int(self.command_count-self.memory.seen[k]),'plan_length':len(self.plan)})

    def _boundary(self,rgb,state):
        target=self.plan[-1]
        xyz=np.linalg.norm((state[self.motion.XYZ]-target[self.motion.XYZ]).reshape(2,3),axis=1)
        self.attainment={'current_endpoint_xyz_error_m':xyz.tolist(),'release_witness':self.release_witness,'measured_release':'supported' if self.release_witness else 'unknown','receiver_gripper':float(state[7])}
        self.effects=self._effect(rgb)
        # A current closed receiver contradicts finished release. A spatial
        # witness can be missed between decisions; it stays unknown and does
        # not impose an unnecessarily strict endpoint gate on nominal progress.
        if state[7]<self.config['release_grip_min'] and self.release_witness is None:
            self.status='continuing_final_release';self.attainment['measured_release']='contradicted';return
        if self.effects['source_departure']=='contradicted':
            self.status='source_effect_contradicted'
            # A fresh displaced source and valid current entry can be a new
            # invocation of the same demonstrated skill. Unchanged geometry
            # is documented lack of progress, never an arbitrary visit cap.
            if self.memory.fresh[self.active] and self.memory.valid[self.active]:
                shift=np.linalg.norm(self.memory.current[self.active,:2]-self.source[:2])
                if shift>self.config['vision']['revision_radius_px'][self.active]:
                    self.events.append({'event':'supported_geometric_reentry','identity':self.active,'shift_px':float(shift)})
                    self.memory.values[self.active]=self.memory.current[self.active].copy();self.memory.spatial_valid[self.active]=True
                    self.memory.seen[self.active]=self.command_count;self.memory.revision[self.active]+=1
                    self.plan=None;self._begin(state)
            return
        self.events.append({'event':'boundary','identity':self.active,'issued_count':self.command_count,'attainment':self.attainment,'effects':self.effects.copy(),'success_claim':'source departure and release proxy only; containment unknown'})
        self.completed.append(self.active);self.memory.valid[self.active]=False;self.plan=None;self.active=None
        self._begin(state)

    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive horizon required')
        rgb=observation.rgb;state=np.asarray(observation.robot_state,dtype=float)
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('current measured RAW16 required')
        if rgb is None or rgb.dtype!=np.uint8 or rgb.shape!=(240,320,3):raise ValueError('current authorized head RGB required')
        state=self.motion.normalize(state);self.last_state=state.copy()
        self.memory.update(rgb,self.command_count,self.completed,self.active if self.plan is not None and self.cursor>=self.first_contact else None)
        if self.plan is not None and self.cursor>=self.release_start-16:
            error=float(np.linalg.norm(state[:3]-np.array(self.config['release_center_xyz'])))
            if error<=self.config['release_radius_m'] and state[7]>=self.config['release_grip_min']:
                self.release_witness={'issued_count':self.command_count,'measured_xyz_error_m':error,'measured_receiver_gripper':float(state[7])}
        if self.plan is None:self._begin(state)
        elif self.cursor>=len(self.plan):self._boundary(rgb,state)
        if self.plan is None:
            result=np.repeat(state[None],horizon,axis=0)
        else:
            # Measured progress is diagnostic; it cannot advance issued cursor
            # or restart the skill. Both histories have different semantics.
            lo=max(0,self.cursor-16);hi=min(len(self.plan),self.cursor+16)
            if hi>lo:
                distance=np.linalg.norm(self.plan[lo:hi,self.motion.XYZ]-state[self.motion.XYZ],axis=1)
                ix=lo+int(np.argmin(distance));self.progress={'issued_cursor':self.cursor,'measured_nearest_index':ix,'measured_xyz_residual_m':float(distance[ix-lo])}
            result=self.plan[np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)]
        result=self.motion.normalize(result).astype(np.float32)
        self.pending=result.copy();self.pending_cursor=0
        return result

    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued RAW16 required')
        if self.pending is None or self.pending_cursor>=len(self.pending):raise ValueError('callback without a pending predicted prefix')
        if not np.allclose(a,self.pending[self.pending_cursor],atol=2e-5,rtol=0):raise ValueError('callback differs from next predicted target')
        self.pending_cursor+=1;self.command_count+=1;self.issued.append(a.copy());self.last_action=a.copy()
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))

    def get_debug_state(self):
        return {'stage':self.status,'active_identity':self.active,'motion_mode':getattr(self,'mode',None),'completed_identities':self.completed.copy(),'issued_count':self.command_count,'active_issued_cursor':self.cursor,'active_plan_length':0 if self.plan is None else len(self.plan),'progress':self.progress,'attainment':self.attainment,'effects':self.effects,'support':self.support,'features':self.memory.debug(self.command_count),'recent_graph_events':self.events[-6:]}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
