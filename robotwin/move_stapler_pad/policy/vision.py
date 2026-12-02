"""Source-only classical detector. No production import dependencies.
Coordinates are the supplied 320x240 RGB image coordinates. Background is fitted
on fit-partition initial images only. All returned current detections need causal
identity/occlusion gating before a controller treats them as reliable.
"""
import cv2
import numpy as np

def _contours(mask):
    return cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]

def _shape(c):
    area=float(cv2.contourArea(c)); rect=cv2.minAreaRect(c)
    center=np.array(rect[0],float); dims=np.array(rect[1],float)
    theta=np.deg2rad(rect[2]+(90 if dims[0]<dims[1] else 0))
    axis=np.array([np.cos(theta),np.sin(theta)])
    if axis[0]<0:axis=-axis
    return area,center,float(max(dims)),float(min(dims)),axis,area/max(1,np.prod(dims))

def detect(rgb,background=None):
    hsv=cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2HSV)
    H,S,V=np.moveaxis(hsv,-1,0); h,w=H.shape
    roi=np.zeros((h,w),bool);roi[80:min(h,237),22:w]=True
    # Hue bins keep differently colored touching entities separate.
    candidates=[]
    masks=[((V<25),'black'),((S<55)&(V>130)&(V<218),'gray')]
    for lo,hi,name in [(0,10,'red'),(10,40,'yellow'),(40,85,'green'),(85,105,'cyan'),(105,135,'blue'),(135,175,'magenta'),(175,180,'red2')]:
        masks.append(((H>=lo)&(H<hi)&(S>130)&(V>80),name))
    for mask,name in masks:
        for c in _contours(mask&roi):
            a,p,L,W,u,ext=_shape(c);x,y,bw,bh=cv2.boundingRect(c)
            if 850<a<2350 and 48<L<76 and 18<W<38 and ext>.82 and bw>1.6*bh:
                candidates.append((ext+.00005*a,c,name))
    pad=None
    if candidates:
        _,pc,name=max(candidates,key=lambda x:x[0]);a,p,L,W,u,ext=_shape(pc)
        pad={'xy':p,'axis':u,'length':L,'width':W,'area':a,'extent':ext,'confidence':min(1.,ext),'source':name,'contour':pc}
    exclusion=np.zeros((h,w),np.uint8)
    if pad:
        cv2.drawContours(exclusion,[pad['contour']],-1,1,-1)
        exclusion=cv2.dilate(exclusion,np.ones((3,3),np.uint8))
    strong=(((S>70)&(V>35))|((S<85)&(V<150)))&roi&~exclusion.astype(bool)
    strong=cv2.morphologyEx(strong.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    objs=[]
    for c in _contours(strong):
        a,p,L,W,u,ext=_shape(c)
        if 135<a<1350 and 28<L<67 and 7<W<32 and ext>.35:
            objs.append((a,c,'strong'))
    if not objs and background is not None:
        diff=np.max(abs(rgb.astype(float)-background.astype(float)),axis=2)
        weak=(diff>18)&roi&~exclusion.astype(bool)
        weak=cv2.morphologyEx(weak.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for c in _contours(weak):
            a,p,L,W,u,ext=_shape(c)
            if 120<a<2300 and 26<L<80 and 6<W<55 and ext>.3:
                objs.append((a,c,'background'))
    obj=None
    if objs:
        _,oc,source=max(objs,key=lambda x:x[0]);a,p,L,W,u,ext=_shape(oc)
        obj={'xy':p,'axis':u,'length':L,'width':W,'area':a,'extent':ext,'confidence':.90 if source=='strong' else .55,'source':source,'contour':oc}
    return {'object':obj,'pad':pad}

def serializable(features):
    return {k:None if v is None else {kk:(vv.tolist() if isinstance(vv,np.ndarray) else vv) for kk,vv in v.items() if kk!='contour'} for k,v in features.items()}

def refine_white_axis(rgb,features):
    """Optional orientation refinement for low-contrast background fallbacks.

    Long local Canny/Hough lines suppress broad object-shadow contamination.
    Returns a copied object record; all other detector fields stay unchanged.
    """
    obj=features.get('object')
    if obj is None or obj['source']!='background':
        return obj
    obj=dict(obj);p=np.asarray(obj['xy']);u=np.asarray(obj['axis']);v=np.array([-u[1],u[0]])
    yy,xx=np.indices(rgb.shape[:2]);d=np.stack([xx-p[0],yy-p[1]],axis=-1)
    mask=(abs(d@u)<max(30,obj['length']*.65))&(abs(d@v)<min(20,max(10,obj['width']*.75)))
    if features.get('pad'):
        exclusion=np.zeros(mask.shape,np.uint8)
        cv2.drawContours(exclusion,[features['pad']['contour']],-1,1,-1)
        mask&=cv2.dilate(exclusion,np.ones((3,3),np.uint8))==0
    edges=cv2.Canny(rgb,25,65);edges[~mask]=0
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=8,minLineLength=12,maxLineGap=4)
    directions=[];weights=[]
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0]:
            delta=np.array([x2-x1,y2-y1],float);length=np.linalg.norm(delta);delta/=length
            if abs(delta@u)>np.cos(np.deg2rad(35)):
                if delta@u<0:delta=-delta
                directions.append(delta);weights.append(length)
    if directions:
        new=np.average(directions,axis=0,weights=weights);new/=np.linalg.norm(new)
        obj['axis']=new;obj['axis_source']='local_hough'
        obj['axis_line_count']=len(directions)
    return obj


_raw_detect=detect

def appearance(rgb,obj):
    """Directed, color-normalized classical templates in an undirected axis frame."""
    c=np.asarray(obj['xy']);u=np.asarray(obj['axis']);v=np.array([-u[1],u[0]])
    X,Y=np.meshgrid(np.linspace(-30,30,64),np.linspace(-17,17,32))
    xx=(c[0]+X*u[0]+Y*v[0]).astype('float32');yy=(c[1]+X*u[1]+Y*v[1]).astype('float32')
    patch=cv2.remap(rgb,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV).astype(float);dark=1-hsv[...,2]/255;sat=hsv[...,1]/255
    maps=(dark,sat,np.maximum(dark,sat),np.std(patch.astype(float),axis=2)/100)
    fs=[]
    for im in maps:
        sm=cv2.resize(im/(np.percentile(im,95)+.05),(12,6),interpolation=cv2.INTER_AREA)
        fs.extend([sm.ravel(),sm.mean(0),sm.max(0)])
    return np.concatenate(fs).astype('float32')

def detect(rgb,background=None):
    if rgb is None:return {'object':None,'pad':None}
    out=_raw_detect(np.asarray(rgb,dtype=np.uint8),background)
    out['object']=refine_white_axis(rgb,out)
    for name,d in out.items():
        if d is None:continue
        d.pop('contour',None)
        d['angle']=float(np.arctan2(d['axis'][1],d['axis'][0]))
        if name=='object':d['descriptor']=appearance(rgb,d)
    return out
