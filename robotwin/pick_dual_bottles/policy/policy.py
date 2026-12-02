"""Interpretable visual geometry, causal skill-entry regression, and RAW16 execution."""
from pathlib import Path
import json
import numpy as np
import cv2

STAGES = ('approach', 'align_close', 'lift_transport')

def normalize(a):
    a = np.asarray(a, dtype=np.float64).copy()
    for j in (3, 11):
        q=a[...,j:j+4]; n=np.linalg.norm(q,axis=-1,keepdims=True)
        a[...,j:j+4]=q/np.maximum(n,1e-12)
    a[..., [7,15]]=np.clip(a[..., [7,15]],0,1)
    return a

def detect(rgb, variant='silhouette'):
    """Two appearance identities; coordinates are relative to image dimensions."""
    if rgb is None: return [None,None]
    hsv=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2HSV)
    H,W=rgb.shape[:2]; masks=[(((hsv[...,0]<12)|(hsv[...,0]>172))&(hsv[...,1]>100)&(hsv[...,2]>45)), ((hsv[...,0]>34)&(hsv[...,0]<91)&(hsv[...,1]>90)&(hsv[...,2]>35))]
    results=[]
    for identity,mask in enumerate(masks):
        n,l,st,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        ids=[k for k in range(1,n) if st[k,4]>=60]
        if not ids: results.append(None); continue
        largest=max(ids,key=lambda k:st[k,4]); seed=cent[largest]
        ids=[k for k in ids if abs(cent[k,0]-seed[0])<max(30.,st[largest,2]) and abs(cent[k,1]-seed[1])<110.]
        use=np.isin(l,ids)
        if identity==0 and variant=='silhouette':
            # The dark body underneath the red mark provides a less clipped base.
            ys,xs=np.where(use); xmin,xmax=xs.min(),xs.max(); ymin,ymax=ys.min(),ys.max()
            roi=np.zeros_like(use); roi[max(0,ymin-3):min(H,ymax+57),max(0,xmin-5):min(W,xmax+6)]=True
            dark=(hsv[...,2]<100)&roi
            joined=cv2.morphologyEx((use|dark).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            nn,ll,ss,cc=cv2.connectedComponentsWithStats(joined)
            overlaps=[(int(np.sum(use&(ll==k))),k) for k in range(1,nn)]
            if overlaps:
                k=max(overlaps)[1]; comp=ll==k
                # Width guard avoids merging a nearby black gripper into geometry.
                if ss[k,2] <= max(1.8*(xmax-xmin+1),45): use=comp
        ys,xs=np.where(use); area=len(xs)
        if area<100: results.append(None); continue
        low=ys>=np.quantile(ys,.85)
        geom=np.array([np.median(xs[low])/W, np.quantile(ys,.98)/H, np.quantile(ys,.02)/H, (xs.max()-xs.min()+1)/W, (ys.max()-ys.min()+1)/H, area/(H*W)],float)
        # Compact classical appearance descriptor retains label placement and shading.
        crop=rgb[ys.min():ys.max()+1,xs.min():xs.max()+1]
        sat=hsv[ys.min():ys.max()+1,xs.min():xs.max()+1,1]
        gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
        patch=np.r_[cv2.resize(gray,(4,4),interpolation=cv2.INTER_AREA).ravel(),cv2.resize(sat,(4,4),interpolation=cv2.INTER_AREA).ravel()]/255.
        geom=np.r_[geom,patch]
        score=min(1.,area/(250. if identity==0 else 650.))
        results.append({'geometry':geom,'confidence':float(score),'area':area})
    return results

class FeatureState:
    def __init__(self, calibration,variant='silhouette'):
        self.cal=calibration; self.variant=variant
        self.current=[None,None]; self.initial=[None,None]; self.age=[0,0]
        self.pending={}; self.update_count=0
        self.source=['missing','missing']; self.confidence=[0.,0.]; self.contradictions=[0,0]; self.initialized=False
    def update(self,rgb,stage):
        detected=detect(rgb,self.variant);self.update_count+=1
        for k,d in enumerate(detected):
            old=self.current[k]; self.age[k]+=1
            accepted=d is not None and d['confidence']>=self.cal['min_confidence'][k]
            if accepted and old is not None:
                g=d['geometry']; o=old
                # Pre-contact objects are stationary. Later motion is permitted and
                # old world geometry is retained separately from visual identity.
                limit=self.cal['precontact_max_shift'] if stage<2 else self.cal['contact_max_shift']
                dist=float(np.linalg.norm(g[:2]-o[:2]))
                if dist>limit:
                    self.contradictions[k]+=1
                    # Two consistent contradictory observations establish a new
                    # location; a single jump cannot replace reliable geometry.
                    prior=self.pending.get(k)
                    intact=(.8<g[5]/max(self.initial[k][5],1e-8)<1.25 and .8<g[3]/max(self.initial[k][3],1e-8)<1.25)
                    accepted=prior is not None and prior['decision']==self.update_count-1 and np.linalg.norm(g[:2]-prior['geometry'][:2])<self.cal['precontact_max_shift'] and (stage==2 or intact)
                    self.pending[k]={'geometry':g.copy(),'decision':self.update_count}
                else:self.pending.pop(k,None)
            if d is None:self.pending.pop(k,None)
            if accepted:
                self.pending.pop(k,None)
                self.current[k]=d['geometry'].copy(); self.age[k]=0; self.source[k]='current_rgb';self.confidence[k]=d['confidence']
                if self.initial[k] is None: self.initial[k]=d['geometry'].copy()
            elif old is not None: self.source[k]='causal_memory'
            else: self.source[k]='missing'
        self.initialized=True
        return detected
    def geometry(self,k):
        # Missing detections use a fitted population median and are marked missing.
        initial=self.initial[k] if self.initial[k] is not None else np.asarray(self.cal['median_geometry'][k])
        current=self.current[k] if self.current[k] is not None else initial
        return np.r_[initial,current]
    def debug(self):
        return [{'source':self.source[k],'age_decisions':self.age[k], 'valid':self.current[k] is not None,'confidence':self.confidence[k],'contradictions':self.contradictions[k],'pending_age':None if k not in self.pending else self.update_count-self.pending[k]['decision']} for k in range(2)]

def input_vector(fs,state,arm,stage,feature_set):
    g=fs.geometry(arm); other=fs.geometry(1-arm)
    # Coordinates, lower silhouette, and visible extent are explicit geometry.
    v=g[:38] if feature_set=='appearance' and stage==0 else (g[[0,1,2,3]] if feature_set=='geometry' else g[[0,1]])
    if feature_set in ('geometry','appearance'): v=np.r_[v,other[:2]]
    if stage>0:
        j=8*arm; q=state[j+3:j+7].copy()
        if q[0]<0:q=-q
        v=np.r_[v,g[38:42] if feature_set=='geometry' else g[38:40],state[j:j+3],q]
    return np.asarray(v,float)

def expand(x,degree):
    x=np.atleast_2d(x)
    if degree==2:
        # Low order geometry terms only; measured robot state stays linear.
        n=min(4,x.shape[1]); terms=[x[:,i]*x[:,j] for i in range(n) for j in range(i,n)]
        x=np.c_[x,np.stack(terms,axis=1)]
    return x

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir)
        self.cfg=json.loads((self.root/'model.json').read_text())
        self.p=np.load(self.root/'parameters.npz',allow_pickle=False)
        self.reset()
    def reset(self):
        self.fs=FeatureState(self.cfg['calibration'],self.cfg['detector'])
        self.stage=0; self.plan=None; self.cursor=0; self.issued_count=0
        self.issued_history=[]; self.last_observed=None; self.effect_checks=[]
        self.terminal=False; self.pending_prediction=None; self.entry_state=None
        self.plan_entries=[]; self.support=[]; self._last_detected=None
        self.waiting_for_features=False
        self.closure_goal=None;self.closure_continuation=False; self.closure_best=None; self.closure_no_progress=0; self.unsupported_stall=False
    def _predict_model(self,arm,state):
        s=self.stage; key=f's{s}a{arm}'
        x=input_vector(self.fs,state,arm,s,self.cfg['feature_set'])
        z=(x-self.p[key+'_mean'])/self.p[key+'_scale']
        z=expand(z,self.cfg['degree'])[0]
        if self.cfg['controller']=='ridge':
            y=np.r_[1.,z]@self.p[key+'_coef']
        else:
            bank=self.p[key+'_x']; distance=np.sum((bank-z)**2,axis=1)
            ids=np.argsort(distance)[:self.cfg['neighbors']]
            weights=1./np.maximum(distance[ids],1e-5); weights/=weights.sum()
            y=weights@self.p[key+'_y'][ids]
        self.support.append(float(np.min(np.linalg.norm(self.p[key+'_x']-z,axis=1))))
        return y[:-1].reshape(self.cfg['samples'],8), float(y[-1])
    def _make_plan(self,state):
        predicted=[]; durations=[];self.support=[]
        for a in range(2):
            y,d=self._predict_model(a,state);predicted.append(y);durations.append(d)
        n=[48,32,None][self.stage]
        if n is None:n=int(np.clip(np.rint(np.mean(durations)),self.cfg['duration_bounds'][0],self.cfg['duration_bounds'][1]))
        full=np.concatenate(predicted,axis=1)
        old=np.linspace(0,1,len(full)); new=np.linspace(0,1,n+1)
        plan=np.stack([np.interp(new,old,full[:,j]) for j in range(16)],axis=1)
        # A smooth entry correction reconciles independently fitted stages with
        # actual attainment; it is zero before the contact endpoint.
        for a in range(2):
            j=a*8
            decay=(1-new)**3
            plan[:,j:j+3]+=(state[j:j+3]-plan[0,j:j+3])[None,:]*decay[:,None]
            q=state[j+3:j+7].copy()
            if np.dot(q,plan[0,j+3:j+7])<0:q=-q
            plan[:,j+3:j+7]+=(q-plan[0,j+3:j+7])[None,:]*decay[:,None]
        plan=normalize(plan)
        self.plan=plan[1:]; self.cursor=0; self.entry_state=state.copy()
        if self.stage==1:
            self.closure_goal=self.plan[-1].copy();self.closure_continuation=False;self.closure_best=None;self.closure_no_progress=0;self.unsupported_stall=False
        self.plan_entries.append({'stage':STAGES[self.stage],'issued_count':self.issued_count,'support_distance':list(self.support),'feature_state':self.fs.debug()})
    def _effect(self,state):
        endpoint=self.plan[-1]
        e={'stage':STAGES[self.stage], 'issued_progress':self.cursor/len(self.plan),
           'measured_endpoint_position_error_m':float(max(np.linalg.norm(state[:3]-endpoint[:3]),np.linalg.norm(state[8:11]-endpoint[8:11])))}
        if self.stage==0:
            e['outcome']='approach_attained' if e['measured_endpoint_position_error_m']<self.cfg['attainment_tolerance_m'] else 'attainment_uncertain'
        elif self.stage==1:
            e['closed_measured']=bool(np.max(state[[7,15]])<self.cfg['closed_threshold'])
            e['outcome']='closure_observed_contact_unknown' if e['closed_measured'] else 'closure_not_yet_observed'
        else:
            moved=[]
            for k in range(2):
                initial=self.fs.initial[k];cur=self.fs.current[k]
                moved.append(None if initial is None or cur is None or self.fs.age[k]>0 else float(np.linalg.norm(cur[:2]-initial[:2])))
            lift=[float(state[k*8+2]-self.entry_state[k*8+2]) for k in range(2)]
            e.update(visual_displacements=moved,measured_lifts_m=lift)
            visual=all(v is not None and v>=self.cfg['visual_effect_min_displacement'][k] for k,v in enumerate(moved))
            in_region=all(self.fs.current[k] is not None and np.linalg.norm(self.fs.current[k][:2]-np.asarray(self.cfg['terminal_visual_centers'][k]))<=self.cfg['terminal_visual_radii'][k] for k in range(2))
            e['terminal_visual_region_match']=in_region
            e['outcome']='transport_supported' if visual and in_region and all(v>self.cfg['minimum_lift_m'] for v in lift) and np.max(state[[7,15]])<self.cfg['closed_threshold'] and e['measured_endpoint_position_error_m']<self.cfg['attainment_tolerance_m'] else 'transport_unverified'
        return e
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        value=getattr(observation,'robot_state',None)
        if value is None:value=getattr(observation,'initial_state',None)
        if value is None:raise ValueError('current measured RAW16 state required')
        state=normalize(np.asarray(value,float))
        if state.shape!=(16,) or not np.isfinite(state).all():raise ValueError('invalid RAW16 measurement')
        self.last_observed=state.copy()
        self._last_detected=self.fs.update(getattr(observation,'rgb',None),self.stage)
        if self.plan is not None and self.cursor>=len(self.plan):
            e=self._effect(state)
            if self.stage==1 and not e['closed_measured']:
                # Continue the demonstrated closing action from the measured
                # pose; never lift while feedback still shows open grippers.
                aperture=float(np.max(state[[7,15]]))
                if self.closure_best is None or aperture<self.closure_best-.02:
                    self.closure_best=aperture;self.closure_no_progress=0
                else:self.closure_no_progress+=16
                self.closure_continuation=True
                self.unsupported_stall=self.closure_no_progress>=self.cfg['closure_no_progress_budget']
                target=state.copy() if self.unsupported_stall else self.closure_goal.copy()
                if not self.unsupported_stall:
                    target[:7]=state[:7];target[8:15]=state[8:15]
                target[:3]=state[:3];target[8:11]=state[8:11]
                self.plan=np.repeat(target[None],16,axis=0);self.cursor=0
                e['outcome']='unsupported_closure_stall' if self.unsupported_stall else 'continue_closure'
                self.effect_checks.append(e)
            else:
                if self.stage==2 and self.terminal and self.effect_checks and self.effect_checks[-1]['stage']==STAGES[2]:self.effect_checks[-1]=e
                else:self.effect_checks.append(e)
                if self.stage<2:self.stage+=1;self.plan=None
                else:self.terminal=True
        if self.plan is None and self.stage==0 and any(x is None for x in self.fs.initial):
            self.waiting_for_features=True
            return np.repeat(state[None],horizon,axis=0).astype(np.float32)
        self.waiting_for_features=False
        if self.plan is None:self._make_plan(state)
        start=min(self.cursor,len(self.plan)-1)
        ids=np.minimum(np.arange(start,start+horizon),len(self.plan)-1)
        answer=self.plan[ids].copy().astype(np.float32)
        self.pending_prediction=answer.copy()
        return answer
    def on_action_issued(self,action):
        action=np.asarray(action,dtype=np.float64).copy()
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('invalid issued action')
        self.issued_history.append(action.copy());self.issued_history=self.issued_history[-256:]
        self.issued_count+=1
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
    def get_debug_state(self):
        return {'skill':STAGES[self.stage], 'stage_index':self.stage,'skill_issued':self.cursor,
                'skill_length':None if self.plan is None else len(self.plan),'issued_count':self.issued_count,
                'terminal':self.terminal,'feature_state':self.fs.debug(),'effect_checks':self.effect_checks,
                'support_distance':self.support,'history_rows':len(self.issued_history),'closure_continuation':self.closure_continuation,'unsupported_stall':self.unsupported_stall,
                'waiting_for_features':self.waiting_for_features,'tracking_is_measured':True,'target_semantics':'successor_measured_pose',
                'completion': self.effect_checks[-1]['outcome'] if self.terminal and self.effect_checks else 'in_progress'}

def load_policy(bundle_dir):return Policy(bundle_dir)
