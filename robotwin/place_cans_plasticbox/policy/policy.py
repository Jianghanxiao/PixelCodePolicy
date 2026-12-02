"""Interpretable event-aligned dual-arm manipulation policy; no simulator imports."""
from pathlib import Path
import json
import cv2
import numpy as np


def normalize(a):
    a=np.asarray(a,dtype=float).copy()
    for q in (3,11):
        n=np.linalg.norm(a[...,q:q+4],axis=-1,keepdims=True)
        a[...,q:q+4]/=np.maximum(n,1e-12)
    a[...,[7,15]]=np.clip(a[...,[7,15]],0,1)
    return a


def interpolate(a,n):
    a=normalize(a); old=np.linspace(0,1,len(a)); new=np.linspace(0,1,n)
    for q in (3,11):
        for t in range(1,len(a)):
            if np.dot(a[t-1,q:q+4],a[t,q:q+4])<0: a[t,q:q+4]*=-1
    return normalize(np.stack([np.interp(new,old,a[:,c]) for c in range(16)],axis=-1))


def extract(rgb, method='chroma'):
    """Head-only object geometry. Coordinates are normalized to image width/height."""
    rgb=cv2.resize(np.asarray(rgb),(320,240)); hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mask=((hsv[:,:,0]>=85)&(hsv[:,:,0]<=140)&(hsv[:,:,1]>55)&(hsv[:,:,2]>45)).astype('uint8')
    mask[:70]=0; mask[:,:100]=0; mask[:,250:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,lab,stats,cents=cv2.connectedComponentsWithStats(mask)
    comps=[i for i in range(1,count) if stats[i,4]>500]
    box=None
    if comps:
        i=max(comps,key=lambda j:stats[j,4]); x,y,w,h,area=stats[i]
        if 45<w<125 and 50<h<150:
            box={'value':np.array([(x+w/2)/320,(y+h)/240,w/320,h/240]),'confidence':float(min(1,area/(w*h))),'bbox':[int(x),int(y),int(w),int(h)]}
    objs=[]
    for x0,x1 in ((15,115),(240,320)):
        y0,y1=105,215
        crop=rgb[y0:y1,x0:x1]; hh=hsv[y0:y1,x0:x1]
        # Printed surface colors and dark lids distinguish cylinders from white table.
        fg=((hh[:,:,1]>50)&(hh[:,:,2]>45)).astype('uint8')
        fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        nc,ll,ss,cc=cv2.connectedComponentsWithStats(fg)
        if method=='union' and nc>1:
            big=1+np.argmax(ss[1:,4]); center=cc[big]
            use=[j for j in range(1,nc) if ss[j,4]>=5 and np.linalg.norm(cc[j]-center)<=35]
            fg=np.isin(ll,use).astype('uint8')
            yy,xx=np.where(fg)
            if len(xx):
                # Merge selected appearance fragments as one identity hypothesis.
                xx0,yy0,xx1,yy1=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
                ss=np.array([[0,0,0,0,0],[xx0,yy0,xx1-xx0,yy1-yy0,len(xx)]])
                cc=np.array([[0,0],[xx.mean(),yy.mean()]]); nc=2
        cs=[]
        for j in range(1,nc):
            x,y,w,h,area=ss[j]
            if 30<area<2200 and 7<w<55 and 8<h<80:
                cs.append((j,float(area)))
        obj=None
        if cs:
            j=max(cs,key=lambda z:z[1])[0]; x,y,w,h,area=ss[j]; cx,cy=x+w/2,y+h/2
            if method=='top': cy=y+.2*w
            if method=='hough':
                circles=cv2.HoughCircles(cv2.GaussianBlur(gray[y0:y1,x0:x1],(3,3),.7),cv2.HOUGH_GRADIENT,1,15,param1=70,param2=12,minRadius=7,maxRadius=17)
                if circles is not None:
                    valid=[c for c in circles[0] if x-6<c[0]<x+w+6 and y-8<c[1]<y+h]
                    if valid: cx,cy,_=min(valid,key=lambda c:np.linalg.norm(np.array(c[:2])-np.array([x+w/2,y+.2*w])))
                    else: cs=[]
                else: cs=[]
            if cs:
                obj={'value':np.array([(cx+x0)/320,(cy+y0)/240]),'confidence':float(min(1,area/max(w*h,1))),'bbox':[int(x+x0),int(y+y0),int(w),int(h)]}
        objs.append(obj)
    # Circle evidence is used for outcomes only, never for trajectory geometry.
    circles=[]
    if box is not None:
        x,y,w,h=box['bbox']; crop=gray[y:y+h,x:x+w]
        found=cv2.HoughCircles(cv2.GaussianBlur(crop,(3,3),.8),cv2.HOUGH_GRADIENT,1,18,param1=75,param2=16,minRadius=7,maxRadius=17)
        if found is not None:
            for cx,cy,r in found[0]:
                if r<cx<w-r and r<cy<h-r:
                    yy,xx=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
                    disk=(xx-(cx+x))**2+(yy-(cy+y))**2<(.65*r)**2
                    # Printed lids/bodies differ from the blue/cyan receptacle.
                    non_container=float(np.mean(mask[disk]==0)) if np.any(disk) else 0.
                    if non_container>.7: circles.append([(float(cx)+x)/320,(float(cy)+y)/240,float(r)/320])
    return {'objects':objs,'box':box,'inside_circles':circles}


class FeatureState:
    def __init__(self,config):
        self.config=config; self.records={}; self.pending={}; self.tick=0; self.inside=[]; self.status={}
    def update(self,rgb,state,skill):
        self.tick+=1; self.inside=[]
        for rec in self.records.values(): rec['age']+=1
        if rgb is None:
            self.pending.clear()
            for name,rec in self.records.items(): self.status[name]='reliable_history_occluded' if rec['valid_for_current_object'] else 'historical_after_interaction'
            return
        detections=extract(rgb,self.config['feature_method']); self.inside=detections['inside_circles']
        for name,det in [('source_left',detections['objects'][0]),('source_right',detections['objects'][1]),('container',detections['box'])]:
            old=self.records.get(name)
            if name.startswith('source') and (skill>0 or state[7 if name.endswith('left') else 15]<.8):
                if old is not None: old['valid_for_current_object']=False
                self.status[name]='historical_after_interaction' if old is not None else 'never_observed'
                self.pending.pop(name,None); continue
            if det is None or det['confidence']<self.config['min_confidence']:
                self.pending.pop(name,None); self.status[name]='reliable_history_occluded' if old is not None else 'never_observed'; continue
            value=det['value'].copy()
            if name=='container' and old is not None: value[2:]=old['value'][2:]
            if old is not None and np.linalg.norm(value[:2]-old['value'][:2])>self.config['update_jump']:
                previous=self.pending.get(name)
                shape_ratio=np.asarray(det['bbox'][2:])/np.maximum(old['bbox'][2:],1)
                shape_ok=bool(np.all((shape_ratio>=.65)&(shape_ratio<=1.55))) if name!='container' else bool(.8<=shape_ratio[0]<=1.25)
                confidence_ok=det['confidence']>=.8*old['confidence']
                if not shape_ok or not confidence_ok:
                    self.pending.pop(name,None); self.status[name]='ambiguous_shape_or_confidence'; continue
                consistent=previous is not None and self.tick-previous['tick']==1 and np.linalg.norm(value[:2]-previous['value'][:2])<=self.config['update_confirm']
                if not consistent:
                    self.pending[name]={'value':value.copy(),'tick':self.tick}; self.status[name]='contradictory_update_pending'; continue
            self.records[name]={'value':value.copy(),'confidence':det['confidence'],'age':0,'source':'current_head_rgb','valid_for_current_object':True,'bbox':det['bbox']}
            self.status[name]='currently_observed'; self.pending.pop(name,None)
    def supported(self):
        return all(k in self.records for k in ('source_left','source_right','container'))
    def vector(self,state):
        values=[]; names=('source_left','source_right','container')
        for j,name in enumerate(names):
            values.extend(self.records[name]['value'] if name in self.records else self.config['feature_default'][j])
        return np.r_[values,np.asarray(state)[[0,1,2,8,9,10]]]
    def debug(self):
        out={}
        for name in ('source_left','source_right','container'):
            v=self.records.get(name)
            out[name]={'status':self.status.get(name,'never_observed'),'reliable_history':v is not None,'default_only':v is None}
            if v is not None:out[name].update({**v,'value':v['value'].tolist()})
        return out


def model_predict(params,skill,features,method=None):
    method=method or str(params['methods'][skill]); x=(features-params['x_mean'][skill])/params['x_scale'][skill]
    if method=='ridge':
        pred=np.r_[1,x]@params['weights'][skill]
    elif method.startswith('knn'):
        k=int(method[3:]); d=np.mean((params['train_x'][skill]-x)**2,axis=1); ids=np.argsort(d)[:k]
        w=1/(d[ids]+.1); w/=w.sum(); pred=np.einsum('i,ijk->jk',w,params['train_y'][skill][ids]).reshape(-1)
    else: pred=params['mean_y'][skill].reshape(-1)
    return normalize(pred.reshape(-1,16))


class Policy:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir); self.config=json.loads((self.bundle_dir/'task_structure.json').read_text())
        self.params=np.load(self.bundle_dir/'parameters.npz',allow_pickle=False); self.reset()
    def reset(self):
        self.skill=0; self.plan=None; self.cursor=0; self.issued_count=0; self.last_issued=None; self.history=[]; self.features=FeatureState(self.config)
        self.effects=['unknown']*4; self.reason='reset'; self.measured=None; self.extension=0; self.terminal=False; self.out_of_support=False; self.last_prediction=None
        self.unsupported_boundary=False; self.attainment={}; self.closed_seen=[False,False]; self.release_seen=[False,False]; self.last_update_issued=-1; self.last_rgb=None; self.last_state=None
    def _plan(self,state):
        if not self.features.supported():
            self.out_of_support=True; self.reason='missing_initial_geometry'; return False
        f=self.features.vector(state); normalized=(f-self.params['x_mean'][self.skill])/self.params['x_scale'][self.skill]
        self.out_of_support=bool(np.any(np.abs(normalized)>self.config['support_z_max']))
        trajectory=model_predict(self.params,self.skill,f)
        n=int(self.params['durations'][self.skill]); trajectory=interpolate(trajectory,n)
        for arm in (0,8):
            delta=state[arm:arm+3]-trajectory[0,arm:arm+3]
            fade=np.maximum(0,1-np.arange(n)/min(16,max(4,n//3)))[:,None]
            trajectory[:,arm:arm+3]+=fade*delta
            q=arm+3; measured=state[q:q+4].copy()
            if np.dot(measured,trajectory[0,q:q+4])<0: measured=-measured
            trajectory[:,q:q+4]=normalize_quats(fade*measured+(1-fade)*trajectory[:,q:q+4])
            # Preserve measured finger continuity at entry, including retained grasps.
            trajectory[:,arm+7]=fade[:,0]*state[arm+7]+(1-fade[:,0])*trajectory[:,arm+7]
        self.plan=normalize(trajectory); self.cursor=0; self.extension=0; return True
    def _effect(self,state):
        # Counts can include a lid and body of one object. Never certify identity,
        # grasp, distinct-object count or physical containment from these circles.
        count=len(self.features.inside)
        released=self.release_seen[0] if self.skill==1 else all(self.release_seen)
        return 'weak_projected_evidence' if self.skill>0 and released and count>0 else 'unknown'
    def _attained(self,state):
        endpoint=self.plan[-1]
        xyz=[float(np.linalg.norm(state[a:a+3]-endpoint[a:a+3])) for a in (0,8)]
        angles=[float(2*np.arccos(np.clip(abs(np.dot(state[q:q+4],endpoint[q:q+4])),0,1))) for q in (3,11)]
        grip=np.abs(state[[7,15]]-endpoint[[7,15]]).tolist()
        ok=max(xyz)<=self.config['attainment_tolerance'] and max(angles)<=self.config['orientation_attainment_rad'] and max(grip)<=self.config['gripper_attainment_tolerance']
        self.attainment={'xyz_error_m':xyz,'orientation_error_rad':angles,'gripper_error':grip,'attained':bool(ok)}
        return bool(ok)
    def predict(self,observation,horizon=16):
        if type(horizon) is not int or horizon<1: raise ValueError('positive integer horizon required')
        raw=getattr(observation,'robot_state',None)
        if raw is None: raw=getattr(observation,'initial_state',None)
        if raw is None: raise ValueError('current measured RAW16 required')
        state=normalize(raw); self.measured=state.copy()
        for j,c in enumerate((7,15)):
            if state[c]<.2:self.closed_seen[j]=True
            if self.closed_seen[j] and state[c]>.8:self.release_seen[j]=True
        same=self.last_update_issued==self.issued_count and self.last_state is not None and np.array_equal(state,self.last_state) and ((observation.rgb is None and self.last_rgb is None) or (observation.rgb is not None and self.last_rgb is not None and np.array_equal(observation.rgb,self.last_rgb)))
        if not same:
            self.features.update(observation.rgb,state,self.skill); self.last_update_issued=self.issued_count; self.last_state=state.copy(); self.last_rgb=None if observation.rgb is None else observation.rgb.copy()
        if self.plan is None and not self._plan(state):
            result=np.repeat(state[None],horizon,axis=0).astype(np.float32); self.last_prediction=result.copy(); return result
        if self.cursor>=len(self.plan):
            self.effects[self.skill]=self._effect(state); self.extension=max(0,self.cursor-len(self.plan))
            if not self._attained(state):
                self.unsupported_boundary=self.extension>=self.config['max_extension']
                self.reason='unsupported_boundary_state' if self.unsupported_boundary else 'continue_unfinished_endpoint'
                # Continue the same endpoint; resume automatically on later measured
                # attainment. There is no supported recovery or skill restart.
            elif self.skill<3:
                self.unsupported_boundary=False; self.reason='measured_attainment_effect_'+self.effects[self.skill]
                self.skill+=1; self._plan(state)
            else:
                self.unsupported_boundary=False; self.terminal=True; self.reason='motion_finished_task_effect_unknown'
        ids=np.minimum(self.cursor+np.arange(horizon),len(self.plan)-1)
        result=normalize(self.plan[ids]).astype(np.float32); self.last_prediction=result.copy(); return result
    def on_action_issued(self,action):
        a=normalize(action)
        if a.shape!=(16,) or not np.isfinite(a).all(): raise ValueError('issued action must be finite RAW16')
        if self.plan is not None:
            self.cursor+=1; self.extension=max(0,self.cursor-len(self.plan))
        self.issued_count+=1; self.last_issued=a.copy()
        self.history.append(a.tolist()); self.history=self.history[-32:]
    def get_debug_state(self):
        return {'skill':self.config['skills'][self.skill]['name'],'skill_index':self.skill,'issued_cursor':self.cursor,'skill_length':None if self.plan is None else len(self.plan),'issued_total':self.issued_count,'accepted_endpoint_continuation_commands':self.extension,'effects':self.effects.copy(),'effect_evidence_level':'unassociated_current_image_circles_only','reason':self.reason,'terminal':self.terminal,'unsupported_boundary':self.unsupported_boundary,'measured_attainment':self.attainment,'out_of_support':self.out_of_support,'feature_history_supported':self.features.supported(),'features':self.features.debug(),'inside_circle_count':len(self.features.inside),'measured_closed_seen':self.closed_seen.copy(),'measured_release_seen':self.release_seen.copy(),'last_issued':None if self.last_issued is None else self.last_issued.tolist(),'measured_state':None if self.measured is None else self.measured.tolist()}


def normalize_quats(q):
    q=np.asarray(q,dtype=float); return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)


def load_policy(bundle_dir): return Policy(bundle_dir)
