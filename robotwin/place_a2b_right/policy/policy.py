"""Causal seven-skill pixel policy, fitted entirely from selected demonstrations."""
from pathlib import Path
import importlib.util,hashlib,json
import numpy as np

# File-relative imports make a copied bundle independently loadable.
def _local(name):
    spec=importlib.util.spec_from_file_location('_place_a2b_right_'+name+'_'+hashlib.sha256(str(Path(__file__).parent).encode()).hexdigest()[:8],Path(__file__).with_name(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
M=_local('model');V=_local('vision')

class FeatureState:
    def __init__(self,scene,rgb,source_index):
        objects=[scene['reference'],scene['source']]
        self.items={}
        for name,index in (('source',source_index),('reference',1-source_index)):
            o=objects[index]
            self.items[name]={'feature':o['feature'].copy(),'center':o['center'].copy(),'initial_center':o['center'].copy(),'template':V.make_template(rgb,o),'last_seen':0,'confidence':float(o['confidence']),'valid':True,'observation':'initial_detection','candidate':None,'candidate_count':0}
    def update(self,rgb,decision,parameters,source_expected=None):
        for name,item in self.items.items():
            expected=source_expected if name=='source' and source_expected is not None else item['center']
            obs=V.match_template(rgb,item['template'],expected,26 if name=='source' else 18)
            threshold=float(parameters['template_error_max']); reliable=obs is not None and np.isfinite(obs['error']) and obs['error']<=threshold
            moving=name=='source' and source_expected is not None
            if moving and not reliable:
                obs=V.match_chromatic_source(rgb,item['template'],expected)
                reliable=obs is not None
            if not reliable:
                item['confidence']*=.5
                if moving:item['valid']=False
                item['observation']='moved_source_geometry_unknown' if moving else 'occluded_or_ambiguous';continue
            center=obs['center'];shift=float(np.linalg.norm(center-item['center']))
            supported_motion=moving and np.linalg.norm(center-expected)<=max(18.,item['template']['radius']*.6)
            if shift>float(parameters['template_consistency_px']) and not supported_motion:
                old=item['candidate'];item['candidate_count']=item['candidate_count']+1 if old is not None and np.linalg.norm(old-center)<3 else 1;item['candidate']=center
                if item['candidate_count']<2:
                    item['observation']='contradictory_candidate_pending';continue
            delta=center-item['center'];item['feature'][[0,2,3]]+=delta[0];item['feature'][[1,4,5]]+=delta[1]
            item.update(center=center,last_seen=decision,confidence=obs['confidence'],observation=obs.get('source','fresh_template_match'),valid=True,candidate=None,candidate_count=0)
    def debug(self,decision):
        return {name:{'center_px':o['center'].tolist(),'age_decisions':decision-o['last_seen'],'confidence':o['confidence'],'valid':o['valid'],'source':o['observation']} for name,o in self.items.items()}

class Policy:
    def __init__(self,parameters):self.p=parameters;self.reset()
    def reset(self):
        self.features=None;self.stage=0;self.plan=None;self.cursor=0;self.issued=[];self.pending=[];self.pending_cursor=0;self.decision=0;self.context={};self.effects={};self.finished=False;self.block_reason=None;self.waiting_reason=None;self.arm=None;self.role_confidence=None;self.continuation_rows=0;self.last_error=None;self.no_progress=0;self.last_state=None
    def _bootstrap(self,rgb,state):
        scene=V.extract_scene(rgb,self.p['background'],str(self.p['detector_method']))
        if scene is None:
            self.waiting_reason='No reliable pair of object proposals; awaiting current RGB';return
        objects=np.stack([scene[k]['feature'] for k in ('reference','source')]);chosen,confidence=M.choose_source(objects,self.p)
        self.features=FeatureState(scene,rgb,chosen);self.role_confidence=confidence;self.arm=int(objects[chosen,0]>float(self.p['arm_threshold']));self.waiting_reason=None
    def _entry(self,state):
        self.plan=M.make_plan(self.p,self.stage,state,self.features.items['source']['feature'],self.features.items['reference']['feature'],self.arm,self.context);self.cursor=0;self.continuation_rows=0;self.no_progress=0;self.last_error=None
    def _evidence(self,state):
        off=self.arm*8;end=self.plan[-1];error=float(np.linalg.norm(state[off:off+3]-end[off:off+3]));qerror=float(M.angle(state[off+3:off+7],end[off+3:off+7]));attained=error<=float(self.p['attainment_position_m']) and qerror<=float(self.p['attainment_orientation_deg'])
        evidence={'issued_plan':self.cursor>=len(self.plan),'measured_position_error_m':error,'measured_orientation_error_deg':qerror,'measured_attainment':attained,'task_effect':'unknown'}
        src=self.features.items['source'];ref=self.features.items['reference'];fresh=src['last_seen']==self.decision
        if self.stage==2:
            evidence['gripper_reading']=float(state[off+7]);evidence['gripper_attained']=bool(state[off+7]<=float(self.p.get('grip_closed_max',.05)));evidence['measured_attainment']&=evidence['gripper_attained'];evidence['task_effect']='contact_unknown' if not fresh else 'source_observed_near_contact'
        elif self.stage==3:
            displacement=float(np.linalg.norm(src['center']-src['initial_center']))
            evidence['visual_source_displacement_px']=displacement
            if fresh:
                tip=state[off:off+3]+float(self.p['tip_offset'])*M.matrix(state[off+3:off+7])[:,0]
                initial_tip=self.context['grasp']+float(self.p['tip_offset'])*M.matrix(self.context['grasp_q'])[:,0]
                expected_shift=float(np.linalg.norm(M.regress(self.p,'camera',tip)-M.regress(self.p,'camera',initial_tip)))
                evidence['predicted_source_displacement_px']=expected_shift
                if displacement>8:evidence['task_effect']='carried_visual_evidence'
                elif expected_shift>max(12.,src['template']['radius']*.5):evidence['task_effect']='source_still_at_initial_location'
        elif self.stage==6:
            evidence['gripper_open_measured']=bool(state[off+7]>=float(self.p.get('grip_open_min',.95)));evidence['gripper_attained']=evidence['gripper_open_measured'];evidence['measured_attainment']&=evidence['gripper_attained']
            if fresh and ref['last_seen']==self.decision and state[off+7]>.8:
                d=src['center']-ref['center'];evidence['relative_source_reference_px']=d.tolist()
                tip=state[off:off+3]+float(self.p['tip_offset'])*M.matrix(state[off+3:off+7])[:,0]
                expected=M.regress(self.p,'camera',tip)
                residual=float(np.linalg.norm(src['center']-expected));evidence['source_at_release_projection_error_px']=residual
                evidence['task_effect']='placed_visual_evidence' if d[0]>float(self.p['goal_min_lateral_px']) and residual<float(self.p['goal_visual_tolerance_px']) else 'relationship_not_verified'
        return evidence
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be a positive integer')
        state=getattr(observation,'robot_state',None)
        if state is None:raise ValueError('Current measured robot_state is required')
        state=np.asarray(state,float).copy()
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid current RAW16 state')
        for s in (3,11):state[s:s+4]=M.normalize(state[s:s+4])
        state[[7,15]]=np.clip(state[[7,15]],0,1);self.last_state=state.copy();rgb=getattr(observation,'rgb',None)
        if rgb is None:raise ValueError('Current head RGB is required at every decision')
        self.decision+=1
        if self.features is None and not self.block_reason:self._bootstrap(rgb,state)
        if self.features is not None:
            expected=None
            if self.stage>=3 and 'grasp' in self.context:
                off=self.arm*8;tip=state[off:off+3]+float(self.p['tip_offset'])*M.matrix(state[off+3:off+7])[:,0]
                initial_tip=self.context['grasp']+float(self.p['tip_offset'])*M.matrix(self.context['grasp_q'])[:,0]
                expected=self.features.items['source']['initial_center']+M.regress(self.p,'camera',tip)-M.regress(self.p,'camera',initial_tip)
            self.features.update(rgb,self.decision,self.p,expected)
        if self.features is not None and not self.finished and not self.block_reason:
            if self.plan is None:self._entry(state)
            elif self.cursor>=len(self.plan):
                evidence=self._evidence(state);self.effects[M.STAGES[self.stage]]=evidence
                if not evidence['measured_attainment']:
                    err=evidence['measured_position_error_m']+.002*evidence['measured_orientation_error_deg']+(.02*abs(state[self.arm*8+7]-self.plan[-1,self.arm*8+7]) if self.stage in (2,6) else 0.);self.no_progress=self.no_progress+1 if self.last_error is not None and err>=self.last_error*.98 else 0;self.last_error=err
                    # Continue the unfinished segment from measured pose; do not restart its skill.
                    end=self.plan[-1].copy();n=16;t=np.linspace(1/n,1,n);rows=state[None]+t[:,None]*(end-state)[None]
                    for qs in (3,11):rows[:,qs:qs+4]=M.qinterp(state[qs:qs+4],end[qs:qs+4],t)
                    if self.stage in (2,6):rows[:,self.arm*8+7]=end[self.arm*8+7]
                    self.plan=rows;self.cursor=0;self.continuation_rows+=n
                    if self.no_progress*16>max(64,int(np.max(self.p['durations'])*2)):
                        self.block_reason='Measured execution outside demonstrated progress support; no blind restart'
                elif self.stage==3 and evidence['task_effect']=='source_still_at_initial_location':
                    self.block_reason='Reliable source evidence contradicts carrying; no demonstrated recovery from missed grasp'
                elif self.stage==6:self.finished=True
                else:self.stage+=1;self._entry(state)
        if self.block_reason or self.finished or self.features is None:
            rows=np.repeat(state[None],horizon,axis=0);mapping=[None]*horizon
            if self.block_reason and self.stage in (2,6):rows[:,self.arm*8+7]=0. if self.stage==2 else 1.
        else:
            indices=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1);rows=self.plan[indices].copy();mapping=[int(i) if self.cursor+k<len(self.plan) else None for k,i in enumerate(indices)]
        self.pending=rows.copy();self.pending_mapping=mapping;self.pending_cursor=0
        return rows.astype(np.float32)
    def on_action_issued(self,action):
        a=np.asarray(action,float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Invalid issued action')
        if self.pending_cursor>=len(self.pending):raise ValueError('Issued callback without predicted pending row')
        if not np.allclose(a,self.pending[self.pending_cursor],rtol=0,atol=3e-5):raise ValueError('Issued action does not match the pending prediction in order')
        index=self.pending_mapping[self.pending_cursor]
        if index is not None:self.cursor=max(self.cursor,index+1)
        self.pending_cursor+=1;self.issued.append(a.copy())
    def get_debug_state(self):
        return {'skill':M.STAGES[self.stage],'skill_index':self.stage,'cursor':self.cursor,'plan_length':len(self.plan) if self.plan is not None else 0,'issued_count':len(self.issued),'arm':['left','right'][self.arm] if self.arm is not None else None,'role_confidence':self.role_confidence,'finished_motion':self.finished,'task_effect':self.effects.get('release_dwell',{}).get('task_effect','unknown'),'block_reason':self.block_reason,'waiting_reason':self.waiting_reason,'features':self.features.debug(self.decision) if self.features is not None else None,'skill_effects':self.effects,'continuation_rows':self.continuation_rows}

def load_policy(bundle_dir):
    path=Path(bundle_dir);manifest=json.loads((path/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:raise ValueError('Artifact hash mismatch: '+name)
    with np.load(path/'parameters.npz',allow_pickle=False) as data:p={k:data[k].copy() for k in data.files}
    return Policy(p)
