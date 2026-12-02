"""Planar camera proxy, local texture registration, and grasp endpoint adaptation."""
import cv2
import numpy as np
from controller import normalized,aligned,Q,XYZ


def project(H,xy):
    xy=np.asarray(xy);z=np.c_[xy.reshape(-1,2),np.ones(xy.size//2)]@H.T
    return (z[:,:2]/z[:,2:]).reshape(xy.shape)


def ray(rgb,p):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);V=hsv[:,:,2].astype('float32');h,w=V.shape;c=np.asarray(p['center'])*[w,h];rx,ry=np.asarray(p['bbox'][2:])/2
    scores=[]
    for deg in range(25,156):
        th=np.deg2rad(deg);u=np.array([np.cos(th),np.sin(th)]);perp=np.array([-u[1],u[0]])
        boundary=1/np.sqrt((u[0]/rx)**2+(u[1]/ry)**2);ds=np.arange(boundary+5,boundary+40)
        xy=c+ds[:,None]*u
        def sample(off):
            z=xy[:,None,:]+np.array(off)[None,:,None]*perp;x,y=z[:,:,0],z[:,:,1]
            valid=((x>=1)&(x<w-1)&(y>=1)&(y<h-1)).all(1)
            v=cv2.remap(V,x.astype('float32'),y.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
            return v.mean(1),valid
        cc,v=sample([-3,-2,-1,0,1,2,3]);ff,f=sample([-12,-10,-8,8,10,12]);contrast=np.maximum((ff-cc)[v&f],-15)
        scores.append(float(contrast[:25].mean()+.2*np.quantile(contrast,.8)) if len(contrast)>=6 else -999)
    i=int(np.argmax(scores));th=np.deg2rad(25+i);direction=np.array([np.cos(th),np.sin(th)])
    if scores[i]<25:
        direction=np.array([0.,1.])
    return direction/np.array([w,h]),float(scores[i])


def pan_feature(rgb,p,H):
    cen=project(np.linalg.inv(H),p['center']);u,score=ray(rgb,p);tip=project(np.linalg.inv(H),p['center']+u*30)-cen;tip/=max(np.linalg.norm(tip),1e-9)
    return np.r_[cen,tip,p['feature'][2],p['feature'][5:8]],score


def crop(rgb,b,H):
    # Fixed metric footprint in the proxy plane; whiten non-object pixels.
    world=project(np.linalg.inv(H),b['center']);grid=np.indices((40,40)).transpose(1,2,0)[...,[1,0]]
    points=(grid-19.5)*.0025+world;px=project(H,points)*[rgb.shape[1],rgb.shape[0]]
    img=cv2.remap(rgb,px[:,:,0].astype('float32'),px[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV);mask=(hsv[:,:,0]<42)&(hsv[:,:,1]>65)&(hsv[:,:,2]>85)
    img=np.where(mask[:,:,None],img,255)
    return img.astype('float32')/255


def qmul(a,b):
    w,x,y,z=a;W,X,Y,Z=b
    return np.array([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W])


def texture_pose(rgb,b,food,geo):
    img=crop(rgb,b,geo['H']);bank=geo['rotated'];scores=np.mean((bank-img)**2,axis=(1,2,3))
    j=int(np.argmin(scores));idx=int(geo['rot_index'][j]);deg=float(geo['rot_angle'][j]);phi=-np.deg2rad(deg)
    R=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    center=project(np.linalg.inv(geo['H']),b['center']);oldcenter=geo['bread_world'][idx]
    target=geo['contact'][idx].copy();s=int(geo['food'][idx])*8
    target[s:s+2]=center+R@(target[s:s+2]-oldcenter)
    target[s+3:s+7]=qmul(np.array([np.cos(phi/2),0,0,np.sin(phi/2)]),target[s+3:s+7])
    # A parallel-jaw contact is invariant to a half turn; use the demonstrated branch.
    branch=2*np.arctan2(target[s+6],target[s+3])
    if branch<0 or branch>np.pi:
        target[s+3:s+7]=qmul(np.array([0.,0.,0.,1.]),target[s+3:s+7])
    return target[s:s+8],float(scores[j]),idx,deg


def endpoints(rgb,det,food,geo,hint=None):
    bread,score,idx,deg=texture_pose(rgb,det['bread'],food,geo)
    if hint is not None and score>float(geo['registration_threshold']):
        bread[3:7]=hint[food*8+3:food*8+7]
    f,ray_score=pan_feature(rgb,det['pan'],geo['H']);z=np.r_[1,(f-geo['pan_mean'])/geo['pan_std']]
    pan=z@geo['pan_coef'];pan=np.r_[pan[:3],pan[3:7]/max(np.linalg.norm(pan[3:7]),1e-9),1.]
    p=det['pan'];bx,by,bw,bh=p['bbox'];h,w=rgb.shape[:2]
    clipped=bool(bx<=2 or bx+bw>=w-2 or by+bh*.65+bh>=h-2)
    support_distance=float(np.min(np.mean((geo['pan_features']-z[1:])**2,axis=1)))
    reliable=bool(ray_score>=25 and not clipped and support_distance<=float(geo['pan_support_threshold']))
    if hint is not None and not reliable:pan=hint[(1-food)*8:(1-food)*8+8].copy()
    out=np.r_[bread,pan] if food==0 else np.r_[pan,bread]
    return normalized(out),{'texture_mse':score,'template_index':idx,'angle_deg':deg,'handle_contrast':ray_score,'handle_clipped':clipped,'handle_support_distance':support_distance,'handle_reliable':reliable,'support_target_source':'qualified_geometry' if reliable else 'fitted_acquisition_prior' if hint is not None else 'unqualified_geometry_diagnostic'}


def adapt(p,target):
    p=aligned(p,target);end=p[-1].copy();t=np.linspace(0,1,len(p));w=(t*t*(3-2*t))[:,None]
    p[:,XYZ]+=w*(target[XYZ]-end[XYZ])
    for q in Q:
        delta=qmul(target[q],end[q]*np.array([1,-1,-1,-1]));delta*=1 if delta[0]>=0 else -1
        for i,v in enumerate(w[:,0]):
            angle=np.arccos(np.clip(delta[0],-1,1));vec=delta[1:]/max(np.sin(angle),1e-9)
            dq=np.r_[np.cos(angle*v),vec*np.sin(angle*v)];p[i,q]=qmul(dq,p[i,q])
    return normalized(p)
