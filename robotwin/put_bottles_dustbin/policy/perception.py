"""Appearance/body geometry, reliable current updates and explicit stale memory."""
from pathlib import Path
import importlib.util
import numpy as np
import cv2
_spec=importlib.util.spec_from_file_location('_put_bottles_dustbin_visual_'+str(abs(hash(str(Path(__file__).parent)))),Path(__file__).with_name('visual.py'))
visual=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(visual)


def detect(rgb):
    f,d=visual.extract_with_fallback(rgb,'normalized_rgb')
    h,_=visual.extract_with_fallback(rgb,'hsv')
    return f,h,d


class FeatureMemory:
    def __init__(self,config):
        self.config=config;self.values=np.full((3,12),np.nan);self.current=self.values.copy()
        self.valid=np.zeros(3,bool);self.spatial_valid=np.zeros(3,bool);self.fresh=np.zeros(3,bool)
        self.missing=np.ones(3,bool);self.seen=np.zeros(3,int);self.revision=np.zeros(3,int)
        self.source_mode=['unknown']*3;self.confidence=['unknown']*3

    def update(self,rgb,tick,completed=(),interacted=None):
        f,h,details=detect(rgb);self.fresh[:]=False;self.current[:]=np.nan
        for k in range(3):
            if k in completed:self.valid[k]=False;self.spatial_valid[k]=False;continue
            finite=np.isfinite(f[k]).all() and np.isfinite(h[k]).all()
            mode=details[k].get('source_mode','unknown') if details[k] else 'unknown'
            agreement=finite and np.linalg.norm(f[k,:2]-h[k,:2])<=self.config['method_agreement_px'][k]
            area=finite and f[k,8]>=self.config['min_area'][k]
            if mode=='lower_border':
                area=finite and details[k].get('fragment_count',0)>=2
            reliable=bool(agreement and area)
            self.missing[k]=not reliable
            if not reliable:
                self.confidence[k]='historical' if self.valid[k] else 'unknown';continue
            self.current[k]=f[k];self.fresh[k]=True;self.confidence[k]='two_color_models_and_body'
            self.source_mode[k]=mode
            if k==interacted:
                # Current dynamic observations remain available for verification;
                # they do not relabel the acquisition geometry as a fresh source.
                self.spatial_valid[k]=False;continue
            if self.valid[k] and np.linalg.norm(f[k,:2]-self.values[k,:2])>self.config['revision_radius_px'][k]:
                self.revision[k]+=1
            self.values[k]=f[k];self.valid[k]=True;self.spatial_valid[k]=True;self.seen[k]=tick

    def debug(self,tick):
        return [{'identity':int(k),'valid_history':bool(self.valid[k]),'source_geometry_valid':bool(self.spatial_valid[k]),'fresh_detection':bool(self.fresh[k]),'age_issued_commands':int(tick-self.seen[k]),'revision':int(self.revision[k]),'confidence':self.confidence[k],'source_mode':self.source_mode[k],'geometry':self.values[k].tolist() if self.valid[k] else None} for k in range(3)]


def patch_measure(rgb,k,source):
    masks=visual.color_masks(rgb,'normalized_rgb',roi_bottom=rgb.shape[0])
    x0,y0,x1,y1=np.rint(source[[2,3,4,5]]).astype(int)
    x0=max(0,x0);x1=min(rgb.shape[1]-1,x1);y0=max(0,y0);y1=min(rgb.shape[0]-1,y1)
    patch=masks[k][y0:y1+1,x0:x1+1]
    ratio=float(patch.sum()/max(1,source[8]))
    dark=float(np.mean(cv2.cvtColor(rgb[y0:y1+1,x0:x1+1],cv2.COLOR_RGB2HSV)[:,:,2]<55)) if patch.size else 1
    return ratio,dark


def effect(rgb,k,source,config):
    ratio,dark=patch_measure(rgb,k,source)
    lower=config['departure_absent_max'][k];upper=config['departure_present_min'][k]
    if dark>config['departure_occlusion_max'][k]:status='unknown'
    elif ratio<=lower:status='supported'
    elif ratio>=upper:status='contradicted'
    else:status='unknown'
    f,h,details=detect(rgb)
    current_tabletop=False
    if details[k] and details[k].get('source_mode')=='tabletop' and np.isfinite(f[k]).all() and np.isfinite(h[k]).all():
        point=f[k,[0,1,6,7]]
        current_tabletop=bool(f[k,8]>=config['min_area'][k] and np.linalg.norm(f[k,:2]-h[k,:2])<=config['method_agreement_px'][k] and np.all(point>=config['source_geometry_low'][k]) and np.all(point<=config['source_geometry_high'][k]))
    if current_tabletop:status='contradicted'
    return {'source_departure':status,'same_identity_still_in_supported_tabletop_region':current_tabletop,'source_color_fraction':ratio,'source_dark_occlusion_fraction':dark,'containment':'unknown','evidence':'source appearance change plus separately measured release; head view cannot certify destination containment'}
