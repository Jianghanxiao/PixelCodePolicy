"""Interpretable color geometry and causal, phase-local trajectory policy."""
from pathlib import Path
import json
import cv2
import numpy as np

PHASES = ['reach_red', 'insert_left', 'close_left', 'lift_red', 'present_red',
          'approach_right', 'insert_right', 'close_right', 'release_left',
          'withdraw_left', 'transport_to_blue', 'lower_red', 'release_right']
POS = np.array([0,1,2,8,9,10])
QIDX = [slice(3,7),slice(11,15)]


def normalize(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for sl in QIDX:
        q=a[...,sl]; n=np.linalg.norm(q,axis=-1,keepdims=True)
        if np.any(n<1e-12):raise ValueError('Zero quaternion')
        q=q/n
        # Lexicographic positive hemisphere is invariant to q versus -q.
        # The recorded trajectories stay away from the w=0 discontinuity.
        first=np.argmax(np.abs(q)>1e-12,axis=-1)
        sign=np.take_along_axis(q,first[...,None],axis=-1)
        a[...,sl]=q*np.where(sign<0,-1.,1.)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a


def color_geometry(rgb, mode='edge'):
    """Two color components; pixels use the generic reader's declared RGB order.

    Red geometry uses the robust bottom envelope, so clipping at the image top
    does not invent an unseen top corner. Blue geometry is a support marker.
    """
    if rgb is None:
        return [None,None]
    a=np.asarray(rgb); r,g,b=[a[...,i].astype(float) for i in range(3)]
    masks=[(r>110)&(r>1.7*(g+1))&(r>1.7*(b+1)),
           (b>100)&(b>1.7*(g+1))&(b>1.7*(r+1))]
    out=[]
    for mask in masks:
        n,lab,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        if n<2:
            out.append(None);continue
        order=np.argsort(stats[1:,cv2.CC_STAT_AREA])+1;k=int(order[-1])
        x,y,w,h,area=stats[k]; yy,xx=np.where(lab==k)
        if area<20:
            out.append(None);continue
        # The left silhouette also includes the elevated top. The visible
        # table-side edge runs from the lowest cusp to the rightmost base corner.
        # It is stable when the top is clipped or covered by the open gripper.
        bot=np.full(w,-1.,dtype=float);np.maximum.at(bot,xx-x,yy)
        peak=float(bot.max());cusp=int(np.flatnonzero(bot==peak)[0])
        bx=np.arange(cusp,w,dtype=float)+x;by=bot[cusp:]
        if len(bx)>=4:
            slope,intercept=np.polyfit(bx-bx.mean(),by,1)
        else:slope=0.;intercept=peak
        right_x=float(x+w-1);right_y=float(bot[-1]);cusp_x=float(x+cusp)
        if mode=='centroid':
            v=np.array([*cent[k],w,h,area],float)
        elif len(out)==0:
            hull=cv2.convexHull(np.column_stack([xx,yy]).astype(np.int32))
            polygon=cv2.approxPolyDP(hull,1.2,True).reshape(-1,2).astype(float)
            deepest=int(np.argmax(polygon[:,1]));vertex=polygon[deepest]
            adjacent=[polygon[(deepest-1)%len(polygon)],polygon[(deepest+1)%len(polygon)]]
            neighbor=min(adjacent,key=lambda p:abs(p[1]-vertex[1])/max(abs(p[0]-vertex[0]),1e-6))
            left,right=sorted([vertex,neighbor],key=lambda p:p[0])
            v=np.r_[left,right,right_x,right_y,w,slope]
        else:
            v=np.array([*cent[k],w,h,area,cent[k,1],x,x+w-1],float)
        other=int(stats[int(order[-2]),cv2.CC_STAT_AREA]) if len(order)>1 else 0
        out.append({'v':v,'area':int(area),'purity':float(area/(w*h)),
                    'ambiguity':float(other/area),'bbox':[int(x),int(y),int(w),int(h)],
                    'centroid':cent[k].copy()})
    return out


class FeatureState:
    """Current component evidence and age-labelled last reliable geometry."""
    def __init__(self, config):
        self.config=config;self.clock=0;self.memory=[None,None];self.current=[None,None]
        self.age=[None,None];self.source=['missing','missing'];self.pending=[None,None];self.phase=0
    def update(self,rgb,issued):
        self.clock=int(issued); self.current=color_geometry(rgb)
        for j,det in enumerate(self.current):
            if det is None:
                if self.memory[j] is not None:self.age[j]=self.clock-self.memory[j]['time']
                self.source[j]='history' if self.memory[j] is not None else 'missing';continue
            ok=(det['area']>=self.config['area_min'][j] and
                det['purity']>=self.config['purity_min'][j] and
                det['ambiguity']<=self.config['ambiguity_max'][j])
            if not ok:
                self.source[j]='ambiguous';self.age[j]=None if self.memory[j] is None else self.clock-self.memory[j]['time'];continue
            # Red motion is expected during manipulation. Blue is stationary;
            # a large contradictory shift needs a second agreeing observation.
            old=self.memory[j];jump=0 if old is None else np.linalg.norm(det['centroid']-old['centroid'])
            # Before contact the block and marker are stationary. Preserve their
            # complete silhouette through partial hand occlusion; corroborating
            # observations refresh visibility without inventing moved geometry.
            if old is not None and (j==1 or self.phase<=1) and det['area']<self.config['area_retention_ratio'][j]*old['area']:
                self.source[j]='partial_occlusion';self.age[j]=self.clock-old['time'];continue
            if j==0 and old is not None and self.phase<=1:
                delta=np.linalg.norm(det['v'][:6]-old['v'][:6])
                if delta<=4.:
                    self.source[j]='corroborated_static';self.age[j]=self.clock-old['time'];continue
                pending=self.pending[j]
                if pending is None or np.linalg.norm(det['v'][:6]-pending['v'][:6])>4.:
                    self.pending[j]=det;self.source[j]='contradiction_pending';self.age[j]=self.clock-old['time'];continue
            if j==1 and old is not None and jump>self.config['blue_jump']:
                pending=self.pending[j]
                if pending is None or np.linalg.norm(det['centroid']-pending['centroid'])>self.config['blue_confirm']:
                    self.pending[j]=det;self.source[j]='contradiction_pending';self.age[j]=self.clock-old['time'];continue
            self.memory[j]={**det,'time':self.clock};self.pending[j]=None;self.age[j]=0;self.source[j]='current'
        return self
    def vector(self):
        return np.concatenate([m['v'] if m is not None else np.asarray(self.config['feature_default'][j]) for j,m in enumerate(self.memory)])
    def debug(self):
        return [{'source':self.source[j],'age_actions':self.age[j], 'valid':m is not None,
                 'centroid':None if m is None else m['centroid'].tolist()} for j,m in enumerate(self.memory)]


def design(phase, state, feature):
    """Causal entry predictors; no future measurements enter a controller."""
    s=np.asarray(state);f=np.asarray(feature)
    if phase==0:return f[:8]
    if phase==1:return np.r_[s[:7],f[:8]]
    if phase in (2,3):return s[:7]
    if phase==4:return s[:7]
    if phase in (5,6):
        q=s[3:7];theta=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        if theta>np.pi/3:theta-=np.pi/2
        return np.r_[np.cos(theta),np.sin(theta),s[8:15]]
    if phase in (7,8,9):return np.r_[s[:7],s[8:15]]
    if phase==10:return np.r_[s[:7],s[8:15],f[8:11]]
    if phase==11:return np.r_[s[8:15],f[8:11]]
    return s[8:15]


def effect_design(phase,s):
    """Measured poses predict the visible carried-object region at a boundary."""
    s=normalize(s)
    arms=(0,8) if phase==7 else ((0,) if phase in (3,4) else (8,))
    values=[]
    for i in arms:
        q=s[i+3:i+7]
        yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        values.extend([*s[i:i+3],np.cos(yaw),np.sin(yaw)])
    return np.asarray(values)


class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir)
        self.config=json.loads((self.root/'structure.json').read_text())
        with np.load(self.root/'parameters.npz',allow_pickle=False) as z:self.p={k:z[k] for k in z.files}
        self.reset()
    def reset(self):
        self.features=FeatureState(self.config['vision']);self.stage=None;self.plan=None
        self.cursor=0;self.issued=0;self.history=[];self.last_prediction=None
        self.measured=None;self.attained=0;self.evidence={};self.transitions=[]
        self.replans=0;self.unsupported=False;self.finished=False;self.pending_start=0
        self.motion_complete=False;self.terminal=False;self.task_outcome='unknown'
        self.effect_pending=None;self.last_effect='unknown';self.decision='execute'
    def _estimate_entry(self,s):
        # Restart/reentry uses complete demonstrated paths, not issue count.
        s=normalize(s);bank=self.p['reentry_paths']
        scale=np.array([.08,.10,.08,.2,.1,.1,.2,.2,.08,.10,.08,.2,.1,.1,.2,.2])
        delta=(bank-s)/scale
        for sl in QIDX:
            same=np.sum(delta[...,sl]**2,axis=-1)
            opposite=np.sum(((bank[...,sl]+s[sl])/scale[sl])**2,axis=-1)
            flip=opposite<same
            delta[...,sl]=np.where(flip[...,None],(bank[...,sl]+s[sl])/scale[sl],delta[...,sl])
        dist=np.mean(delta**2,axis=-1)
        ij=np.unravel_index(np.argmin(dist),dist.shape)
        return int(ij[0]),int(ij[1]),int(ij[2]),float(dist[ij])
    def _resume(self,s):
        s=normalize(s)
        phase,example,point,distance=self._estimate_entry(s)
        entry=self.p['entry_states'][phase,example]
        self._make_plan(phase,entry)
        # Crop the already-begun invocation. Current measured pose provides a
        # decaying continuity correction; the current target geometry is retained.
        start=int(round(point/(self.p['reentry_paths'].shape[2]-1)*len(self.plan)))
        start=min(start,len(self.plan)-1)
        prior=self.plan[max(0,start-1)].copy() if start else entry.copy()
        rest=self.plan[start:].copy();weight=(1-np.linspace(0,1,len(rest)))[:,None]
        correction=s-prior;correction[[7,15]]=0
        self.plan=normalize(rest+weight*correction)
        self.unsupported=self.unsupported or distance>self.config['reentry_max_distance']
        self.evidence.update(reentry_supported=distance<=self.config['reentry_max_distance'],reentry_distance=distance,reentry_fraction=float(point/(self.p['reentry_paths'].shape[2]-1)))
    def _make_plan(self,phase,s):
        s=normalize(s);self.effect_pending=None
        x=design(phase,s,self.features.vector());mu=self.p[f'mean_{phase}'];sc=self.p[f'scale_{phase}']
        z=(x-mu)/sc; bank=self.p[f'x_{phase}'];d=np.mean((bank-z)**2,axis=1)
        support=float(d.min());self.unsupported=support>self.config['support_max'][phase]
        kind=self.config['controllers'][phase]
        if kind=='ridge':
            flat=np.r_[1.,z]@self.p[f'coef_{phase}'];traj=flat[:-1].reshape(-1,16)
            duration=float(flat[-1])
        else:
            w=1./np.maximum(d,1e-4); idx=np.argsort(d)[:self.config['neighbors']]
            w=w[idx];w=w/w.sum();traj=np.tensordot(w,self.p[f'traj_{phase}'][idx],axes=1)
            duration=float(w@self.p[f'duration_{phase}'][idx])
        # Outside demonstrated predictor support: nearest demonstrated residual
        # path avoids unbounded linear extrapolation, with measured entry anchor.
        if self.unsupported:
            j=int(np.argmin(d));traj=self.p[f'traj_{phase}'][j].copy();duration=float(self.p[f'duration_{phase}'][j])
        duration=int(np.clip(round(duration),*self.config['duration_bounds'][phase]))
        grid=np.linspace(0,1,len(traj));sample=np.arange(1,duration+1)/duration
        delta=np.column_stack([np.interp(sample,grid,traj[:,k]) for k in range(16)])
        plan=delta+s
        # Gripper curves are absolute measured successor labels, fitted without
        # anchoring; this retains closure/opening through a reentry.
        plan[:,[7,15]]=delta[:,[7,15]]
        # A separate visual endpoint model removes entry-pose/target correlation:
        # imperfect reach tracking must not move the object-relative grasp goal.
        goal_key=f'goal_coef_{phase}'
        q=s[3:7];yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        if goal_key in self.p and (phase!=1 or yaw<np.pi/3):
            f=self.features.vector();gx=f[:8] if phase==1 else f[8:11]
            gz=(gx-self.p[f'goal_mean_{phase}'])/self.p[f'goal_scale_{phase}']
            goal=np.r_[1.,gz]@self.p[goal_key];sl=slice(0,7) if phase==1 else slice(8,15)
            difference=goal-plan[-1,sl];t=np.arange(1,len(plan)+1)/len(plan)
            blend=(3*t*t-2*t*t*t)[:,None];plan[:,sl]+=blend*difference
        self.plan=normalize(plan);self.stage=phase;self.cursor=0;self.attained=0
        self.pending_start=self.issued;self.evidence={'support_distance':support,'controller':kind,'task_effect':'unknown'}
    def _progress(self,s):
        if self.plan is None:return
        # Measurements certify attained path position; issue count certifies only
        # what was sent. Search cannot certify an unsent future command.
        hi=min(self.cursor,len(self.plan));lo=max(0,self.attained-2)
        if hi<=lo:return
        pos=np.linalg.norm((self.plan[lo:hi,POS]-s[POS]).reshape(-1,2,3),axis=-1).max(1)
        grip=np.max(np.abs(self.plan[lo:hi][:,[7,15]]-s[[7,15]]),axis=1)
        distance=pos+self.config['grip_progress_weight']*grip
        best=int(np.argmin(distance))+lo
        if distance[best-lo]<self.config['attainment_tolerance'][self.stage]:self.attained=max(self.attained,best+1)
        self.evidence['measured_path_error']=float(distance[best-lo]);self.evidence['measured_attained']=self.attained
    def _effect(self,s):
        """Check observed geometry, never infer contact from wrist attainment."""
        red,blue=[det if self.features.source[j] in ('current','corroborated_static') else None
                  for j,det in enumerate(self.features.current)]
        if self.stage==12:
            if red is None or blue is None:return 'unknown'
            dx=abs(red['centroid'][0]-blue['centroid'][0])
            dy=abs(max(red['v'][1],red['v'][3])-blue['centroid'][1])
            self.evidence['effect_residual_px']=[float(dx),float(dy)]
            return 'red_over_blue' if dx<self.config['effect_blue_dx'] and dy<self.config['effect_blue_dy'] else 'not_aligned'
        key=f'effect_coef_{self.stage}'
        if key not in self.p or red is None:return 'unknown'
        x=effect_design(self.stage,s);z=(x-self.p[f'effect_mean_{self.stage}'])/self.p[f'effect_scale_{self.stage}']
        distance=float(np.min(np.mean((self.p[f'effect_x_{self.stage}']-z)**2,axis=1)))
        if distance>self.config['effect_support'][str(self.stage)]:return 'unknown'
        predicted=np.r_[1.,z]@self.p[key]
        observed=np.r_[red['centroid'][0],max(red['v'][1],red['v'][3])]
        residual=np.abs(observed-predicted);self.evidence['effect_residual_px']=residual.tolist()
        dimensions=self.config['effect_dimensions'][str(self.stage)]
        self.evidence['effect_checked_dimensions']=dimensions
        return 'geometry_compatible' if np.all(residual[dimensions]<=self.p[f'effect_tolerance_{self.stage}'][dimensions]) else 'geometry_contradicted'
    def _boundary_decision(self,s):
        effect=self._effect(s);self.evidence['task_effect']=effect;self.last_effect=effect
        negative=effect in ('not_aligned','geometry_contradicted')
        if negative:
            self.task_outcome='contradicted'
            prior=self.effect_pending
            # One additional native observation distinguishes a transient bad
            # component from persistent counterevidence; repeated predict calls
            # without issued actions do not count as independent observations.
            if prior is None or prior['stage']!=self.stage:
                self.effect_pending={'stage':self.stage,'issued':self.issued}
                self.decision='reobserve_counterevidence';return
            if self.issued==prior['issued']:
                self.decision='reobserve_counterevidence';return
            self.terminal=True;self.finished=False;self.motion_complete=self.stage==12
            self.decision='terminate_unsupported_effect'
            return
        if self.terminal and self.task_outcome=='contradicted' and effect=='unknown':
            self.decision='terminal_counterevidence_unresolved';return
        if not negative:self.terminal=False
        if effect=='unknown' and self.effect_pending is not None:
            # A transient, unconfirmed contradiction remains visible in the
            # diagnostics but occlusion alone cannot permanently gate execution.
            self.evidence['unconfirmed_counterevidence']=True
        self.effect_pending=None
        if self.stage==12:
            self.motion_complete=True;self.terminal=True;self.finished=True
            self.task_outcome='supported_visual_alignment' if effect=='red_over_blue' else 'unknown'
            self.decision='complete_with_visual_support' if effect=='red_over_blue' else 'complete_unverified'
        else:
            self.task_outcome='unknown'
            self.transitions.append({'from':self.stage,'at_issued':self.issued,'effect':effect})
            self.decision='advance_with_geometry' if effect=='geometry_compatible' else 'advance_unverified'
            self._make_plan(self.stage+1,s)
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be positive integer')
        s=getattr(observation,'robot_state',None)
        if s is None:s=getattr(observation,'initial_state',None)
        if s is None:raise ValueError('Current measured RAW16 state is required')
        s=normalize(s)
        if s.shape!=(16,) or not np.isfinite(s).all():raise ValueError('Invalid measured RAW16')
        self.measured=s;self.features.phase=0 if self.stage is None else self.stage;self.features.update(getattr(observation,'rgb',None),self.issued)
        if self.stage is None:self._resume(s)
        self._progress(s)
        if not self.terminal:self.evidence['task_effect']='not_at_verification_boundary'
        if self.cursor>=len(self.plan):
            poserr=float(np.max(np.linalg.norm((s[POS]-self.plan[-1,POS]).reshape(2,3),axis=1)))
            griperr=float(np.max(np.abs(s[[7,15]]-self.plan[-1,[7,15]])))
            roterr=max(float(2*np.arccos(np.clip(abs(np.dot(s[sl],self.plan[-1,sl])),0,1))*180/np.pi) for sl in QIDX)
            self.evidence.update(endpoint_position_error=poserr,endpoint_grip_error=griperr,endpoint_rotation_error_deg=roterr)
            attained=poserr<=self.config['endpoint_tolerance'][self.stage] and griperr<=self.config['grip_tolerance'] and roterr<=self.config['rotation_tolerance_deg'][self.stage]
            if attained:self._boundary_decision(s)
            # An unfinished endpoint is continued, not restarted. The last target
            # remains the appropriate demonstrated motion goal.
        indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1)
        out=self.plan[indices].astype(np.float32)
        self.last_prediction=out.copy();return out
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('Issued action must be finite RAW16')
        self.issued+=1;self.history.append(a.copy())
        if len(self.history)>32:self.history.pop(0)
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
    def get_debug_state(self):
        return {'stage':None if self.stage is None else PHASES[self.stage], 'phase_index':self.stage,
                'planned_length':None if self.plan is None else len(self.plan),'issued_in_phase':self.cursor,
                'measured_attained':self.attained,'total_issued':self.issued,'features':self.features.debug(),
                'evidence':self.evidence,'unsupported_entry':self.unsupported,'finished':self.finished,'motion_complete':self.motion_complete,'terminal':self.terminal,
                'task_outcome':self.task_outcome,'last_boundary_effect':self.last_effect,'decision':self.decision,
                'transitions':self.transitions[-4:]}


def load_policy(bundle_dir):return Policy(bundle_dir)
