"""Demonstration-fitted classical vision and causal segmented motion policy."""
from pathlib import Path
import json
import numpy as np
import cv2

STAGES = ('reach_tool', 'close_and_lift', 'carry_to_target', 'complete_contact_stroke')
STARTS = (0, 48, 80, 96)

def unit_actions(a):
    a = np.asarray(a, dtype=np.float64).copy()
    for q in (3, 11):
        n = np.linalg.norm(a[..., q:q+4], axis=-1, keepdims=True)
        a[..., q:q+4] /= np.maximum(n, 1e-12)
    a[..., [7,15]] = np.clip(a[..., [7,15]], 0, 1)
    return a

def detect(rgb, method='rgb'):
    """Explicit color components; coordinates are normalized image fractions."""
    if rgb is None:
        return {'red': None, 'yellow': None}
    rgb = np.asarray(rgb, dtype=np.uint8)
    r,g,b = (rgb[...,i].astype(float) for i in range(3))
    if method == 'hsv':
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        red=(((hsv[...,0]<9)|(hsv[...,0]>173))&(hsv[...,1]>150)&(hsv[...,2]>85))
    else:
        red=(r>90)&(r>1.7*g)&(r>1.7*b)
    yellow=(r>80)&(g>65)&(b<.65*np.minimum(r,g))&(r<2.5*g)
    h,w=red.shape
    result={}
    for name,mask in [('red',red),('yellow',yellow)]:
        mask=mask.astype(np.uint8);mask[:int(.16*h)]=0
        n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        candidates=[]
        for i in range(1,n):
            x,y,bw,bh,area=stats[i]
            if name=='red': valid=area>=180 and 9<=bw<=65 and 9<=bh<=60
            else: valid=area>=45 and 4<=bw<=45 and 5<=bh<=45
            if not valid: continue
            # Large saturated regions identify the target; small robot logo marks fail area/shape.
            candidates.append((float(area),i))
        if not candidates:
            result[name]=None;continue
        candidates.sort(reverse=True);area,i=candidates[0]
        x,y,bw,bh,_=stats[i];cx,cy=centers[i]
        contour=cv2.findContours((labels==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0]
        rect=cv2.minAreaRect(contour)
        result[name]={'xy':np.array([cx/w,cy/h]),'box_xy':np.array([(x+bw/2)/w,(y+bh/2)/h]),
                      'area':area/(w*h),'width':bw/w,'height':bh/h,'angle':float(rect[2]),
                      'ambiguous':len(candidates)>1 and candidates[1][0]>.65*area,
                      'source':'current_color_component'}
    return result

class FeatureMemory:
    def __init__(self, config, method='rgb'):
        self.config=config;self.method=method;self.reset()
    def reset(self):
        self.values={};self.initial={};self.age={};self.pending={};self.tick=0;self.events=[]
    def update(self, rgb):
        self.tick+=1;raw=detect(rgb,self.method)
        for name in ('red','yellow'):
            if name in self.values: self.age[name]+=1
            new=raw[name]
            if new is None or new['ambiguous']:
                self.events.append([self.tick,name,'missing_or_ambiguous']);continue
            old=self.values.get(name)
            if name=='red' and old is not None:
                # Retain the last full target through robot occlusion. Never use a clipped centroid as fresh geometry.
                base=self.initial[name]['area']
                if new['area'] < self.config.get('red_full_fraction',.80)*base:
                    self.events.append([self.tick,name,'partial_occlusion']);continue
                jump=np.linalg.norm(new['xy']-old['xy'])
                if jump>self.config.get('red_jump',.035):
                    previous=self.pending.get(name)
                    if previous is None or np.linalg.norm(new['xy']-previous['xy'])>.015:
                        self.pending[name]=new;self.events.append([self.tick,name,'contradiction_pending']);continue
                    self.events.append([self.tick,name,'correction_confirmed'])
            self.values[name]=new;self.age[name]=0;self.pending.pop(name,None)
            if name not in self.initial: self.initial[name]=dict(new)
        return raw
    def vector(self,state,arm,stage,features='xy_state'):
        red=self.values.get('red');yellow=self.values.get('yellow');initial=self.initial.get('yellow')
        uv=red['xy'] if red else np.array([.55,.45])
        if features=='box_state' and red is not None:uv=red['box_xy']
        vals=list(uv)
        if features in ('xy_state','box_state','xy_tool_state') and stage>0:
            vals+=list(np.asarray(state)[arm:arm+3])
        if features=='xy_tool_state' and stage>0:
            vals+=list(yellow['xy'] if yellow else initial['xy'] if initial else [.55,.7])
        return np.asarray(vals,float)
    def diagnostics(self):
        return {name:{'valid':name in self.values,'age_decisions':self.age.get(name),
                      'source':'current_detection' if self.age.get(name)==0 else 'causal_memory',
                      'xy':self.values[name]['xy'].tolist() if name in self.values else None}
                for name in ('red','yellow')}

def design(x,mean,scale,degree):
    z=(np.asarray(x)-mean)/scale
    out=[1.,*z.tolist()]
    if int(degree)==2:
        out.extend((z[i]*z[j] for i in range(len(z)) for j in range(i,len(z))))
    return np.asarray(out)

def resample(a, length):
    a=unit_actions(a);old=np.linspace(0,1,len(a));new=np.linspace(0,1,int(length))
    out=np.stack([np.interp(new,old,a[:,j]) for j in range(16)],axis=-1)
    return unit_actions(out)

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir)
        self.config=json.loads((self.root/'model_config.json').read_text())
        with np.load(self.root/'parameters.npz',allow_pickle=False) as p:self.p={k:p[k] for k in p.files}
        self.reset()
    def reset(self):
        self.memory=FeatureMemory(self.config,self.config['feature_method'])
        self.stage=0;self.arm=None;self.plan=None;self.cursor=0;self.issued=[];self.pending=None
        self.finished=False;self.effects=[];self.measurement=None;self.support={};self.last_debug={};self.last_action=None;self.boundary_wait_until=None;self.boundary_effect=None;self.failure_reason=None;self.entry_measurement=None;self.terminal_state=None
    def _generate(self, state):
        s=self.stage;a=self.arm;key=f'a{a}_s{s}'
        x=self.memory.vector(state,a,s,self.config['features'])
        mean=self.p[key+'_mean'];scale=self.p[key+'_scale']
        phi=design(x,mean,scale,self.config['degree'])
        path=phi@self.p[key+'_coef']
        path=path.reshape(-1,16)
        duration=int(round(float(phi@self.p[key+'_duration']))) if s==3 else (48,32,16)[s]
        bounds=self.p[key+'_duration_support'];duration=int(np.clip(duration,bounds[0],bounds[1]))
        path=resample(path,max(2,duration))
        # Entry residual fades over a fitted skill, preserving the measured start without changing grasp geometry mid-skill.
        expected=self.p[key+'_entry_coef'].T@phi
        residual=np.asarray(state)-expected
        fade=np.maximum(0,1-np.arange(1,len(path)+1)/min(len(path),16.))
        for offset in (0,8):
            if offset==a:path[:,offset:offset+3]+=fade[:,None]*residual[offset:offset+3]
            else:path[:,offset:offset+8]=np.asarray(state)[offset:offset+8]
        self.support={'standardized_feature_radius':float(np.linalg.norm((x-mean)/scale)),
                      'training_radius_max':float(self.p[key+'_support'][0]),
                      'outside_fitted_entry_bounds':bool(np.any(x<self.p[key+'_xmin']) or np.any(x>self.p[key+'_xmax'])),
                      'duration':duration,'entry_feature':x.tolist()}
        self.plan=unit_actions(path);self.cursor=0;self.boundary_wait_until=None;self.boundary_effect=None;self.entry_measurement=np.asarray(state).copy()
    def _verify(self,state):
        a=self.arm;endpoint=self.plan[-1];pos=float(np.linalg.norm(state[a:a+3]-endpoint[a:a+3]))
        tip=self.memory.values.get('yellow');red=self.memory.values.get('red')
        fresh_tip=tip is not None and self.memory.age.get('yellow',99)==0
        evidence={'skill':STAGES[self.stage],'issued_complete':True,'position_error_m':pos,
                  'measured_attainment':'supported' if pos<self.config['attainment_m'] else 'lagging',
                  'task_effect':'unknown','reason':'Visual contact or grasp is occluded or not identifiable.'}
        if self.stage==0:
            evidence['task_effect']='supported' if fresh_tip and state[a+7]>.8 and pos<self.config['attainment_m'] else 'unknown'
            evidence['reason']='Open measured gripper at learned tool approach relation; no grasp claim.'
        elif self.stage==1 and fresh_tip:
            initial=self.memory.initial.get('yellow')
            displacement=float(np.linalg.norm(tip['xy']-initial['xy'])) if initial else 0
            evidence['visible_tool_displacement']=displacement
            if state[a+7]<.2 and displacement>self.config['lift_displacement_min']:
                evidence['task_effect']='supported';evidence['reason']='Closed measured gripper and visible tool displacement support carrying.'
            elif initial is not None and displacement<self.config['stationary_tool_max']:
                wrist_lift=float(state[a+2]-self.entry_measurement[a+2]) if self.entry_measurement is not None else 0.
                evidence['measured_wrist_lift_m']=wrist_lift
                if wrist_lift>=self.config['measured_lift_min_m']:
                    evidence['task_effect']='contradicted';evidence['reason']='Fresh stationary tool despite measured wrist lift contradicts carrying applicability.'
                else:evidence['reason']='Tool and wrist have not visibly lifted; unfinished attainment remains unknown, not a failed-grasp claim.'
        elif self.stage>=2 and fresh_tip and red is not None:
            delta=tip['xy']-red['xy'];key=f'a{a}_s{self.stage}'
            center=self.p[key+'_effect_center'];radius=float(self.p[key+'_effect_radius'][0])
            relation=float(np.linalg.norm(delta-center));evidence['tool_target_relation_error']=relation;evidence['target_reference_age_decisions']=self.memory.age.get('red');evidence['effect_supervision']='terminal RGB frame, within one successor row' if self.stage==3 else 'native cadence boundary'
            if relation<=radius and state[a+7]<.2:
                evidence['task_effect']='supported';evidence['reason']='Visible tool-to-target relation agrees with demonstrated carried/contact configurations; impact remains unobserved.'
            elif self.memory.age.get('red',99)==0:
                evidence['task_effect']='remaining_motion_required' if self.stage==2 else 'contradicted'
                evidence['reason']='Remaining carry/contact skill must finish target-relative motion.' if self.stage==2 else 'Fresh completion geometry disagrees with terminal-frame learned relation.'
        return evidence
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('Positive integer horizon required')
        state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        if state is None:raise ValueError('Current measured RAW16 robot state required')
        state=unit_actions(np.asarray(state,float))
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('Invalid measured RAW16 state')
        self.measurement=state.copy();self.memory.update(observation.rgb)
        if self.arm is None:
            red=self.memory.values.get('red')
            if red is None:raise ValueError('No supported initial target detection')
            self.arm=0 if red['xy'][0]<self.config['arm_split_u'] else 8
        if self.plan is not None and self.cursor>=len(self.plan) and not self.finished:
            effect=self._verify(state)
            # Preserve the native fitted boundary cadence. Measured lag alone does not
            # insert a wait and move the next invocation outside its fitted entry phase.
            self.effects.append(effect);self.boundary_effect=effect;self.pending=None
            if self.stage==1 and effect['task_effect']=='contradicted':
                # No demonstrated regrasp exists. Report a bounded unsupported terminal
                # outcome instead of invoking carry after a reliably failed lift.
                self.failure_reason='unsupported_failed_lift';self.finished=True;self.terminal_state=state.copy()
            elif self.stage<3:self.stage+=1;self.plan=None;self.cursor=0
            else:
                self.finished=True
                if effect['task_effect']=='contradicted':self.failure_reason='unsupported_terminal_relation'
        if self.finished and self.terminal_state is not None:
            actions=np.repeat(self.terminal_state[None],horizon,axis=0)
        else:
            if self.plan is None:self._generate(state)
            start=min(self.cursor,len(self.plan)-1)
            indices=np.minimum(np.arange(start,start+horizon),len(self.plan)-1)
            actions=self.plan[indices].copy()
        self.last_debug={'stage':STAGES[self.stage],'stage_index':self.stage,'arm':'left' if self.arm==0 else 'right',
                         'issued_in_skill':self.cursor,'planned_skill_length':len(self.plan),'issued_total':len(self.issued),
                         'terminal':self.finished,'terminal_outcome':'unsupported_failure' if self.failure_reason else 'nominal_motion_ended' if self.finished else 'running','failure_reason':self.failure_reason,'feature_state':self.memory.diagnostics(),'support':self.support,
                         'latest_verification':self.effects[-1] if self.effects else None,
                         'replan_reason':'unsupported_visual_effect_recorded' if self.effects and self.effects[-1]['task_effect']=='contradicted' else None,
                         'recovery':'Unknown evidence preserves nominal cadence; reliable failed-lift evidence terminates as unsupported. No demonstrated retry primitive.'}
        return unit_actions(actions).astype(np.float32)
    def on_action_issued(self,action):
        action=np.asarray(action,float)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Invalid issued command')
        self.issued.append(action.copy());self.last_action=action.copy()
        if self.plan is not None and self.cursor<len(self.plan):self.cursor+=1
    def get_debug_state(self):return self.last_debug

def load_policy(bundle_dir):return Policy(bundle_dir)
