"""Demonstration-fitted, color-geometric transfer skills. No simulator dependencies."""
from pathlib import Path
import hashlib,json
import numpy as np
import cv2

COLORS=('red','green','blue')

def normalize(a):
    a=np.asarray(a,dtype=np.float64).copy()
    for j in (3,11):
        q=a[...,j:j+4];a[...,j:j+4]=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
        if a.ndim==2 and len(a)>1:
            q=a[:,j:j+4];flips=np.r_[1.,np.cumprod(np.where(np.sum(q[1:]*q[:-1],axis=1)<0,-1.,1.))];a[:,j:j+4]=q*flips[:,None]
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a

def extract(rgb,method='hsv'):
    """Return explicit components, shape descriptors and uncertainty; HWC RGB only."""
    if rgb is None:return [None]*3
    im=np.asarray(rgb);hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    h,s,v=[hsv[:,:,k] for k in range(3)];f=im.astype(float)
    roi=np.zeros(h.shape,bool);roi[int(.29*h.shape[0]):int(.96*h.shape[0]),int(.035*h.shape[1]):]=True
    hue=[(h<12)|(h>168),(h>35)&(h<90),(h>95)&(h<135)]
    out=[]
    for k in range(3):
        if method=='opponent':
            other=np.max(np.delete(f,k,axis=2),axis=2);mask=(f[:,:,k]-other>65)&(f[:,:,k]>85)&roi
        elif method=='hsv_strict':mask=hue[k]&(s>190)&(v>115)&roi
        else:mask=hue[k]&(s>130)&(v>70)&roi
        n,labels,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        candidates=[]
        for ii in range(1,n):
            x,y,w,hh,area=stats[ii]
            if area<35 or area>2200 or w<5 or hh<5 or w/hh>3 or hh/w>3:continue
            component=(labels==ii).astype(np.uint8);cnt=max(cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
            hull=cv2.convexHull(cnt);sol=cv2.contourArea(cnt)/max(cv2.contourArea(hull),1)
            rect=cv2.minAreaRect(cnt);theta=np.deg2rad(rect[2]);u,vv=cent[ii]
            purity=float(np.mean(s[labels==ii]))/255
            patch=cv2.resize(component[y:y+hh,x:x+w].astype(float),(5,5),interpolation=cv2.INTER_AREA).ravel()
            pts=cnt[:,0,:].astype(float)-np.array([u,vv]);angs=np.arctan2(pts[:,1],pts[:,0]);r=np.linalg.norm(pts,axis=1)/np.sqrt(area)
            radial=np.zeros(16)
            for b in range(16):
                z=(angs>=-np.pi+b*np.pi/8)&(angs<-np.pi+(b+1)*np.pi/8);radial[b]=np.max(r[z]) if np.any(z) else 0
            desc=np.r_[u,vv,np.sqrt(area),rect[1][0],rect[1][1],np.sin(4*theta),np.cos(4*theta),sol,purity,area/(w*hh),patch,radial]
            score=area*sol*purity
            candidates.append({'desc':desc,'uv':np.array([u,vv]),'area':float(area),'solidity':float(sol),'purity':purity,'score':float(score),'bbox':[int(x),int(y),int(w),int(hh)]})
        candidates.sort(key=lambda d:d['score'],reverse=True)
        if candidates:
            d=candidates[0];d['ambiguity']=float(candidates[1]['score']/d['score']) if len(candidates)>1 else 0.;out.append(d)
        else:out.append(None)
    return out

def geometry_basis(desc):
    d=np.asarray(desc);u=d[...,0]/320.;v=d[...,1]/240.;s=d[...,2]/30.
    return np.stack([u*0+1,u,v,s,u*u,u*v,v*v,u*s,v*s,s*s],axis=-1)

def yaw(q):
    q=np.asarray(q);w,x,y,z=np.moveaxis(q,-1,0)
    return np.arctan2(1-2*(x*x+z*z),2*(x*y-w*z))

def quat_from_yaw(psi):
    theta=(np.asarray(psi)-np.pi/2)/2;c=np.cos(theta)/np.sqrt(2);s=np.sin(theta)/np.sqrt(2)
    return np.stack([c,-s,c,s],axis=-1)

def interp(values,coords):
    coords=np.clip(np.asarray(coords),0,len(values)-1);lo=np.floor(coords).astype(int);hi=np.minimum(lo+1,len(values)-1);w=(coords-lo)[...,None]
    a=values[lo]*(1-w)+values[hi]*w
    return normalize(a)

class FeatureMemory:
    def __init__(self,config):
        self.config=config;self.items=[None]*3;self.pending=[None]*3;self.tick=0
        self.complete_shapes=np.asarray(config.get('confirmation_shape_bank',[]),dtype=float)
    def _confirm(self,k,d,kind):
        previous=self.pending[k]
        consistent=(previous is not None and previous['kind']==kind and previous['tick']==self.tick-1
                    and np.linalg.norm(previous['d']['uv']-d['uv'])<self.config.get('confirmation_uv_tolerance',2.)
                    and abs(previous['d']['area']/d['area']-1)<.04
                    and np.linalg.norm(previous['d']['desc'][10:]-d['desc'][10:])<self.config.get('confirmation_repeat_shape_distance',.25))
        count=previous['count']+1 if consistent else 1
        self.pending[k]={'kind':kind,'tick':self.tick,'count':count,'d':d}
        return count
    def update(self,rgb,active=None,moving=False,expected=None):
        detections=extract(rgb,self.config['feature_method']);self.tick+=1
        for k,d in enumerate(detections):
            old=self.items[k]
            if old is not None:
                old['age']+=1;old['fresh']=False
                if moving and k==active:old['valid']=False
            if d is None:
                self.pending[k]=None
                continue
            basic=(d['solidity']>=self.config['min_solidity'] and d['purity']>=self.config['min_purity'] and d['ambiguity']<.65)
            reliable=basic;refresh_reference=False;source='current_rgb'
            if old is not None:
                ratio=d['area']/old['reference_area'];reliable &= .55<=ratio<=1.9
                ref=old['reference_desc'];static=(active is not None and k>=active and not (moving and k==active))
                shape_matches=(.93<=ratio<=1.12 and np.linalg.norm(d['desc'][35:]-ref[35:])<.14 and np.linalg.norm(d['desc'][10:35]-ref[10:35])<.65)
                jump=float(np.linalg.norm(d['uv']-old['uv']))
                if static and not shape_matches:
                    # A changed full component is judged against complete shapes
                    # from fit observations, rather than the permanent first shape.
                    distance=float(np.min(np.linalg.norm(self.complete_shapes-d['desc'][10:],axis=1))) if len(self.complete_shapes) else float('inf')
                    lo,hi=self.config.get('confirmation_area_ratio',[.80,1.23])
                    strong=(basic and d['ambiguity']<.2 and d['solidity']>=self.config.get('confirmation_min_solidity',.93)
                            and d['purity']>=self.config.get('confirmation_min_purity',.92) and lo<=ratio<=hi)
                    supported=strong and distance<=self.config.get('confirmation_shape_distance',.46)
                    if supported:
                        count=self._confirm(k,d,'complete_changed_shape')
                        # Two strong contradictions make the old source unusable;
                        # a third consistent complete observation establishes it.
                        if count>=2:old['valid']=False
                        reliable=count>=self.config.get('confirmation_count',3)
                        refresh_reference=reliable;source='confirmed_current_rgb'
                    else:
                        reliable=False
                        if strong and jump>self.config['static_jump_pixels']:
                            count=self._confirm(k,d,'unsupported_changed_shape')
                            if count>=self.config.get('confirmation_count',3):old['valid']=False
                        else:self.pending[k]=None
                elif jump>self.config['static_jump_pixels']:
                    count=self._confirm(k,d,'same_shape_translation')
                    destination_match=expected is not None and k==active and np.linalg.norm(d['uv']-expected)<14
                    reliable &= count>=2 or destination_match
                    refresh_reference=bool(reliable)
                elif not reliable:self.pending[k]=None
            if moving and k==active:
                reliable &= old is None or d['area']>=.72*old['reference_area']
            if reliable:
                refarea=d['area'] if old is None or refresh_reference else old['reference_area']
                refdesc=d['desc'].copy() if old is None or refresh_reference else old['reference_desc']
                self.items[k]={'desc':d['desc'].copy(),'uv':d['uv'].copy(),'area':d['area'],'reference_area':refarea,'reference_desc':refdesc,'confidence':float(min(d['solidity'],d['purity'])*(1-d['ambiguity'])),'age':0,'fresh':True,'valid':True,'source':source}
                self.pending[k]=None
            elif old is not None and moving and k==active:old['valid']=False
        return detections
    def debug(self):
        return [None if x is None else {'uv':x['uv'].tolist(),'confidence':x['confidence'],'age_decisions':x['age'],'fresh':x['fresh'],'valid':x['valid'],'source':x['source'],'pending_confirmation_count':0 if self.pending[k] is None else self.pending[k]['count']} for k,x in enumerate(self.items)]

class Policy:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.cfg=json.loads((self.bundle/'model_config.json').read_text());self.p=dict(np.load(self.bundle/'parameters.npz',allow_pickle=False));self.reset()
    def reset(self):
        self.features=FeatureMemory(self.cfg);self.stage=0;self.plan=None;self.cursor=0;self.issued=[];self.plan_issued=0;self.finished=False;self.effects=[];self.last_release=None;self.entry=None;self.last_state=None;self.pending=None;self.skill_id=0;self.source=None;self.destination=None;self.arm=None;self.retries=0;self.reason='reset';self.predicted_rows=0;self.support={};self.attempt_sources=[];self.budget_exhausted=False;self.final_goal={'evidence':'unknown'};self.previous_arm=-1;self.release_observed=None
    def _xy(self,desc):return geometry_basis(desc)@self.p['geometry_coef']
    def _psi(self,desc,arm,reference):
        x=(np.r_[desc[:7]/np.array([320,240,30,30,30,1,1]),desc[10:]]-self.p['angle_mean'])/self.p['angle_scale']
        out=np.r_[1.,x]@self.p['angle_coef'];base=np.arctan2(out[1],out[0])/4
        choices=base+np.arange(-4,5)*np.pi/2
        return float(choices[np.argmin(np.abs(choices-reference))])
    def _make_plan(self,state):
        item=self.features.items[self.stage]
        if item is None or not item['valid']:
            self.reason='missing_or_contradicted_source_geometry';return False
        source=self._xy(item['desc']);arm=int(source[0]>self.cfg['arm_split_x']);self.arm=arm
        if np.any(source<self.p['source_min'][arm]-.02) or np.any(source>self.p['source_max'][arm]+.02):
            self.reason='source_outside_demonstrated_support';return False
        target=self.p['destination_mean'][self.stage,arm].copy()
        if self.stage>0:
            red=self.features.items[0]
            if red is not None and red['valid'] and red['age']==0 and (self.last_release is None or np.linalg.norm(self._xy(red['desc'])-self.last_release)<.05):
                target[1]=self._xy(red['desc'])[1]+self.p['row_y_offsets'][self.stage,arm]
            elif self.last_release is not None:target[1]=self.last_release[1]+self.p['release_y_offsets'][self.stage,arm]
        eligible=(self.p['bank_stage']==self.stage)&(self.p['bank_arm']==arm)
        if self.stage>0 and self.previous_arm>=0:eligible &= self.p['bank_previous_arm']==self.previous_arm
        inds=np.where(eligible)[0]
        if len(inds)==0:self.reason='unsupported_arm_transition';return False
        # Geometry and current measured entry select compatible demonstrated motion.
        distance=np.linalg.norm((self.p['bank_source'][inds]-source)/np.array([.15,.10]),axis=1)
        distance+=.3*np.linalg.norm((self.p['bank_entry'][inds][:,[0,1,2,8,9,10]]-state[[0,1,2,8,9,10]])/.15,axis=1)
        reference=self.p['bank_yaw'][inds[np.argmin(distance)]]
        psi=self._psi(item['desc'],arm,reference)
        angular=((self.p['bank_yaw'][inds]-psi+np.pi/4)%(np.pi/2)-np.pi/4)
        distance+=self.cfg['angular_retrieval_weight']*np.abs(angular)/.5
        index=int(inds[np.argmin(distance)]);base=self.p['bank_path'][index].copy();duration=int(self.p['bank_duration'][index]);plan=interp(base,np.linspace(0,len(base)-1,duration))
        weights=self.p['bank_blend_weights'][index];ws=np.interp(np.linspace(0,len(base)-1,duration),np.arange(len(base)),weights[:,0]);wd=np.interp(np.linspace(0,len(base)-1,duration),np.arange(len(base)),weights[:,1]);we=np.interp(np.linspace(0,len(base)-1,duration),np.arange(len(base)),weights[:,2])
        b=arm*8;delta_source=source-self.p['bank_source'][index];delta_dest=target-self.p['bank_destination'][index]
        plan[:,b:b+2]+=ws[:,None]*delta_source+wd[:,None]*delta_dest
        # Same grasp transform persists through the carry; yaw correction is released
        # gradually during transfer as the block rotates to its demonstrated target.
        old_yaw=self.p['bank_yaw'][index];delta_psi=(psi-old_yaw+np.pi/4)%(np.pi/2)-np.pi/4
        q=plan[:,b+3:b+7];half=ws*delta_psi/2;cw=np.cos(half);sz=np.sin(half)
        qnew=np.stack([cw*q[:,0]-sz*q[:,3],cw*q[:,1]-sz*q[:,2],cw*q[:,2]+sz*q[:,1],cw*q[:,3]+sz*q[:,0]],axis=1);plan[:,b+3:b+7]=qnew
        # Current measured entry is used for both arms. Blend vanishes before contact.
        start=self.p['bank_entry'][index].copy()
        other=(1-arm)*8
        # The preceding arm may already have attained part of its retreat. Match
        # that measured progress once at entry, then execute its remaining trace.
        window=max(1,min(len(plan),int(.55*len(plan))))
        costs=np.linalg.norm(plan[:window,other:other+3]-state[other:other+3],axis=1)
        retreat_index=int(np.argmin(costs))
        shifted=interp(plan,np.minimum(np.arange(len(plan))+retreat_index,len(plan)-1))
        plan[:,other:other+8]=shifted[:,other:other+8]
        start[other:other+8]=plan[0,other:other+8]
        for j in (0,8):
            plan[:,j:j+3]+=we[:,None]*(state[j:j+3]-start[j:j+3])
            qstart=state[j+3:j+7].copy()
            if np.dot(qstart,plan[0,j+3:j+7])<0:qstart=-qstart
            plan[:,j+3:j+7]=(1-we[:,None])*plan[:,j+3:j+7]+we[:,None]*qstart
        plan=normalize(plan)
        self.plan=plan;g=plan[:,b+7];self.open_step=int(np.where((g[:-1]<=.5)&(g[1:]>.5))[0][0]+1);self.release_observed=None;self.cursor=0;self.plan_issued=0;self.entry=state.copy();self.source=source;self.destination=target;self.skill_id+=1;self.reason='fresh_causal_skill_entry';self.attempt_sources.append(source.copy());self.support={'template_episode':int(self.p['bank_episode'][index]),'template_index':index,'retrieval_distance':float(np.min(distance)),'source_delta_m':delta_source.tolist(),'yaw_delta_rad':float(delta_psi),'duration':duration,'source_feature_age':int(item['age']),'source_in_fit_box':bool(np.all(source>=self.p['source_min'][arm]-.02)&np.all(source<=self.p['source_max'][arm]+.02))};return True
    def _effect(self,state):
        item=self.features.items[self.stage];pose_error=float(np.linalg.norm(state[self.arm*8:self.arm*8+3]-self.plan[-1,self.arm*8:self.arm*8+3]));result='unknown';distance=None
        if item is not None and item['valid'] and item['age']==0:
            distance=float(np.linalg.norm(self._xy(item['desc'])-self.destination))
            if distance<self.cfg['effect_tolerance_m']:result='supported'
            elif distance>self.cfg['failure_distance_m']:result='contradicted'
        return {'object':COLORS[self.stage],'evidence':result,'distance_to_wrist_target_m':distance,'measured_endpoint_error_m':pose_error,'open_measured':bool(state[self.arm*8+7]>.65),'issued_skill_actions':self.plan_issued,'task_effect_is_not_endpoint':True}
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1:raise ValueError('horizon must be a positive integer')
        rgb=getattr(observation,'rgb',None)
        if rgb is not None and (np.asarray(rgb).shape!=tuple(self.cfg['image_shape']) or np.asarray(rgb).dtype!=np.uint8):raise ValueError('policy expects the demonstrated 240x320 uint8 RGB head image')
        state=getattr(observation,'robot_state',None)
        if state is None:state=getattr(observation,'initial_state',None)
        if state is None:raise ValueError('current measured RAW16 is required')
        state=normalize(state);self.last_state=state.copy()
        moving=self.plan is not None and self.cursor>.25*len(self.plan)
        self.features.update(getattr(observation,'rgb',None),self.stage if self.stage<3 else None,moving)
        if len(self.issued)>=self.cfg['execution_budget']:
            self.budget_exhausted=True;self.reason='demonstration_derived_execution_budget';self.pending=np.repeat(state[None,:],horizon,axis=0);return self.pending.astype(np.float32)
        if self.plan is not None and self.open_step+3<=self.cursor<=self.open_step+24 and state[self.arm*8+7]>.65 and state[self.arm*8+2]<.94:
            self.release_observed=state[self.arm*8:self.arm*8+2].copy()
        if self.plan is not None and self.cursor>=len(self.plan):
            end_error=max(np.linalg.norm(state[:3]-self.plan[-1,:3]),np.linalg.norm(state[8:11]-self.plan[-1,8:11]))
            if end_error>self.cfg['tracking_delay_m'] or np.max(np.abs(state[[7,15]]-self.plan[-1,[7,15]]))>.2:
                self.reason='continue_unattained_boundary';self.pending=np.repeat(self.plan[-1][None,:],horizon,axis=0).astype(np.float32);return self.pending.copy()
            effect=self._effect(state);self.effects.append(effect);self.last_release=self.release_observed.copy() if self.release_observed is not None else state[self.arm*8:self.arm*8+2].copy()
            # Complete nominal motion on unknown evidence. A reliable contradiction
            # permits a fresh invocation only from a detected, open, supported source.
            current=self.features.items[self.stage]
            retry=effect['evidence']=='contradicted' and effect['open_measured'] and current is not None and current['valid'] and self.support.get('source_in_fit_box',False)
            progress=not self.attempt_sources or np.linalg.norm(self._xy(current['desc'])-self.attempt_sources[-1])>.01 if current is not None else False
            if retry and len(self.issued)<self.cfg['execution_budget']:
                self.plan=None;self.retries+=1;self.reason='reinvoke_from_observed_ungrasped_source' if progress else 'reinvoke_after_no_progress_within_execution_budget'
            else:
                self.previous_arm=self.arm;self.stage+=1;self.plan=None;self.retries=0;self.attempt_sources=[];self.reason='verified_effect' if effect['evidence']=='supported' else 'nominal_boundary_with_'+effect['evidence']
        if self.stage>=3:
            known=[x is not None and x['valid'] and x['age']==0 for x in self.features.items]
            if all(known):
                xy=np.stack([self._xy(x['desc']) for x in self.features.items]);gaps=np.diff(xy[:,0]);spread=float(np.ptp(xy[:,1]));ordered=bool(np.all(gaps>.035) and np.all(gaps<.14));self.final_goal={'evidence':'supported' if ordered and spread<.045 else 'contradicted','ordered_red_green_blue':ordered,'row_spread_m':spread,'rank_gaps_m':gaps.tolist()}
            else:self.final_goal={'evidence':'unknown','visible_current_objects':known}
            self.finished=True;self.pending=np.repeat(state[None,:],horizon,axis=0);return self.pending.astype(np.float32)
        if self.plan is None and not self._make_plan(state):
            self.pending=np.repeat(state[None,:],horizon,axis=0);return self.pending.astype(np.float32)
        # Issued-command progress is bounded by measured tracking. Large discrepancies
        # retain progress and slow the next target; no skill restart or nearest-state jump.
        inds=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);chunk=self.plan[inds].copy()
        self.reason='execute_remaining_motion'
        if self.cursor>0:
            previous=self.plan[min(self.cursor-1,len(self.plan)-1)];err=max(np.linalg.norm(state[:3]-previous[:3]),np.linalg.norm(state[8:11]-previous[8:11]))
            if err>self.cfg['tracking_delay_m']:
                self.reason='tracking_delay_continue_remaining';chunk=np.repeat(self.plan[min(self.cursor,len(self.plan)-1)][None,:],horizon,axis=0)
        self.pending=normalize(chunk).astype(np.float32);self.predicted_rows=len(self.pending);return self.pending.copy()
    def on_action_issued(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(16,) or not np.isfinite(a).all():raise ValueError('issued action must be finite RAW16')
        self.issued.append(a.copy())
        if self.plan is not None and self.cursor<len(self.plan):
            # Only accepted prefix actions advance. Repeated tracking-delay targets
            # are a dwell until measured feedback catches up at the next decision.
            if self.reason!='tracking_delay_continue_remaining':self.cursor+=1
            self.plan_issued+=1
    def get_debug_state(self):
        return {'stage':'done' if self.finished else COLORS[min(self.stage,2)]+'_transfer','stage_index':self.stage,'skill_invocation':self.skill_id,'progress':self.cursor,'planned_length':None if self.plan is None else len(self.plan),'issued_actions':len(self.issued),'reason':self.reason,'features':self.features.debug(),'support':self.support,'effects':self.effects[-4:],'retry_count':self.retries,'terminal':self.finished,'budget_exhausted':self.budget_exhausted,'final_goal':self.final_goal}

def load_policy(bundle_dir):
    bundle=Path(bundle_dir);manifest=json.loads((bundle/'manifest.json').read_text())
    for name,digest in manifest['artifacts'].items():
        if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch: '+name)
    return Policy(bundle)
