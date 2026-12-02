"""Interpretable classical RGB features derived from this candidate's demonstrations.
Only caller-provided image enters extraction. Geometry is weak under occlusion;
geometry confidence is for image edge support, never physical contact certainty.
"""
from __future__ import annotations
import cv2
import numpy as np
CROP=(80,70,260,210)
def extract(rgb):
    im=np.asarray(rgb,dtype=np.uint8)
    if im.shape!=(240,320,3): im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
    x0,y0,x1,y1=CROP;roi=im[y0:y1,x0:x1]
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    gc=gray[y0:y1,x0:x1]
    small=cv2.resize(roi,(24,20),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    gsmall=cv2.resize(gc,(32,24),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    # Darkness moments retain meaningful statistics without requiring a hard component.
    yy,xx=np.mgrid[y0:y1,x0:x1];weight=np.maximum(235-gc.astype(float),0)
    sw=max(weight.sum(),1);cx=(weight*xx).sum()/sw;cy=(weight*yy).sum()/sw
    dx=xx-cx;dy=yy-cy;cxx=(weight*dx*dx).sum()/sw;cyy=(weight*dy*dy).sum()/sw;cxy=(weight*dx*dy).sum()/sw
    sat=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)[...,1].astype(float)/255
    edge=cv2.Canny(gray,10,35);edge[:75]=0;edge[195:]=0;edge[:,:88]=0;edge[:,255:]=0
    lines=cv2.HoughLinesP(edge,1,np.pi/360,threshold=20,minLineLength=25,maxLineGap=7)
    retained=[]
    if lines is not None:
        for x1l,y1l,x2l,y2l in lines[:,0]:
            theta=(np.arctan2(y2l-y1l,x2l-x1l)+np.pi/2)%np.pi-np.pi/2
            length=np.hypot(x2l-x1l,y2l-y1l)
            if abs(theta)<np.radians(70): retained.append([(x1l+x2l)/2,(y1l+y2l)/2,theta,length])
    if retained:
        ll=np.array(retained);weights=ll[:,3]**2
        # Smoothed dominant orientation avoids averaging perpendicular panel edges.
        grid=np.linspace(-np.pi/2,np.pi/2,181);kernel=np.exp(-(((grid[:,None]-ll[:,2]+np.pi/2)%np.pi-np.pi/2)/np.radians(7))**2/2)
        peak=grid[np.argmax(kernel@weights)]
        agree=np.abs((ll[:,2]-peak+np.pi/2)%np.pi-np.pi/2)<np.radians(12)
        l=ll[agree];ww=l[:,3]**2;theta=np.arctan2(np.sum(ww*np.sin(2*l[:,2])),np.sum(ww*np.cos(2*l[:,2])))/2
        ecx=np.sum(ww*l[:,0])/sum(ww);ecy=np.sum(ww*l[:,1])/sum(ww)
        edgegeom=np.array([ecx/320,ecy/240,np.cos(2*theta),np.sin(2*theta),np.sqrt(sum(ww))/200,sum(ww)/sum(weights),len(l)/20],np.float32)
    else:
        edgegeom=np.array([.5,.5,1,0,0,0,0],np.float32)
    moments=np.array([cx/320,cy/240,cxx/10000,cyy/10000,cxy/10000,sw/1e6,sat.mean(),np.mean(gc<90),np.mean(gc<160)],np.float32)
    # Local edge orientation counts help retain shape and appearance identity.
    gx=cv2.Sobel(gc,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gc,cv2.CV_32F,0,1,ksize=3)
    mag=np.hypot(gx,gy);ang=np.arctan2(gy,gx)%np.pi
    hog=[]
    for iy in range(4):
        for ix in range(5):
            ys=slice(iy*gc.shape[0]//4,(iy+1)*gc.shape[0]//4);xs=slice(ix*gc.shape[1]//5,(ix+1)*gc.shape[1]//5)
            v=np.bincount(np.minimum((ang[ys,xs]*8/np.pi).astype(int),7).ravel(),weights=mag[ys,xs].ravel(),minlength=8)
            hog.extend(v/(np.linalg.norm(v)+20))
    return {'rgb_patch':small.ravel(),'gray_patch':gsmall.ravel(),'hog':np.array(hog,np.float32),'geometry':np.r_[moments,edgegeom].astype(np.float32)}
"""Candidate dominant parallel-line distribution for initial geometry.
No files, fitted labels, future frames, or robot data are read by this module.
"""
def line_features(rgb):
    image=np.asarray(rgb,dtype=np.uint8)
    if image.shape!=(240,320,3):image=cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    edge=cv2.Canny(gray,10,35)
    edge[:75]=0;edge[195:]=0;edge[:,:88]=0;edge[:,255:]=0
    lines=cv2.HoughLinesP(edge,1,np.pi/360,threshold=20,minLineLength=25,maxLineGap=7)
    retained=[]
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0]:
            theta=(np.arctan2(y2-y1,x2-x1)+np.pi/2)%np.pi-np.pi/2
            length=np.hypot(x2-x1,y2-y1)
            if abs(theta)<np.radians(70):retained.append([(x1+x2)/2,(y1+y2)/2,theta,length,x1,y1,x2,y2])
    if not retained:return np.zeros(15,dtype=np.float32)
    ll=np.array(retained,dtype=float);weights=ll[:,3]**2;grid=np.linspace(-np.pi/2,np.pi/2,181)
    kernel=np.exp(-(((grid[:,None]-ll[:,2]+np.pi/2)%np.pi-np.pi/2)/np.radians(7))**2/2)
    peak=grid[np.argmax(kernel@weights)]
    ll=ll[np.abs((ll[:,2]-peak+np.pi/2)%np.pi-np.pi/2)<np.radians(12)]
    theta=np.arctan2(np.sum(ll[:,3]**2*np.sin(2*ll[:,2])),np.sum(ll[:,3]**2*np.cos(2*ll[:,2])))/2
    normal=np.array([-np.sin(theta),np.cos(theta)]);tangent=np.array([np.cos(theta),np.sin(theta)])
    idx=np.argsort(ll[:,:2]@normal);ll=ll[idx];cum=np.cumsum(ll[:,3]**2);cum/=cum[-1]
    features=[]
    for quantile in [.1,.25,.5,.75,.9]:
        line=ll[np.searchsorted(cum,quantile)];features.extend([line[0]/320,line[1]/240])
    endpoints=ll[:,4:].reshape(-1,2)@tangent
    features.extend([np.quantile(endpoints,.1)/320,np.quantile(endpoints,.5)/320,np.quantile(endpoints,.9)/320,np.cos(2*theta),np.sin(2*theta)])
    return np.array(features,dtype=np.float32)

def observe(rgb):
    data = extract(rgb)
    base=np.r_[data['geometry'], line_features(rgb)].astype(np.float64)
    theta=.5*np.arctan2(base[12],base[11])
    data['initial_geometry'] = np.r_[base,np.sin(theta),np.cos(theta),theta,theta*theta]
    data['geometry_available'] = bool(np.isfinite(base).all() and np.linalg.norm(base[16:31])>0)
    data['scene_available'] = bool(np.std(rgb)>1)
    # A compact explicit appearance descriptor, used for effect evidence.
    data['scene'] = np.r_[data['hog'], data['rgb_patch'].reshape(20,24,3)[::4,::4].ravel()]
    return data
