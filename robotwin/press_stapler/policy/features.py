"""Native RGB blackhat components and interpretable aligned appearance descriptors."""
import numpy as np
import cv2

def detect(rgb, mode='edge', prior=None):
    h,w=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    if mode=='color':mask=((hsv[:,:,1]>65)&(hsv[:,:,2]>70)).astype(np.uint8)*255
    elif mode=='dark':mask=(gray<160).astype(np.uint8)*255
    elif mode=='edge':mask=cv2.Canny(gray,30,90)
    elif mode=='blackhat':mask=(cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))>24).astype(np.uint8)*255
    mask[:int(.2*h)]=0; mask[int(.85*h):]=0; mask[:,:int(.1*w)]=0;mask[:,int(.95*w):]=0
    if prior is not None:
        yy,xx=np.indices(mask.shape);mask[(xx-prior[0])**2+(yy-prior[1])**2>60**2]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    num,lab,stats,cents=cv2.connectedComponentsWithStats(mask)
    ds=[]
    for i in range(1,num):
        x,y,bw,bh,area=stats[i]
        if area<15 or area>1500 or bw>80 or bh>80:continue
        ys,xs=np.where(lab==i);pts=np.column_stack((xs,ys)).astype(np.float32)
        eig,evec=np.linalg.eigh(np.cov(pts.T));ratio=eig[1]/max(eig[0],1)
        theta=float(np.arctan2(evec[1,1],evec[0,1])); centroid=pts.mean(0)
        ds.append(dict(x=float(centroid[0]),y=float(centroid[1]),theta=theta,area=int(area),ratio=float(ratio),bbox=[int(x),int(y),int(bw),int(bh)]))
    return sorted(ds,key=lambda x:x['area'],reverse=True),mask

def extract(rgb, prior=None):
    """Interpretable candidate measurements; no trained constants or pose inputs.

    This function returns an observation, not a certified correspondence. A caller
    should gate updates against its stored geometry and descriptor, retaining stale
    history with explicit age through occlusion. Initial component selection needs
    the shape and identity audit in feature_report.json.
    """
    ds,mask=detect(rgb,'blackhat',prior)
    if not ds:return {'valid':False,'reason':'no_component','candidates':[]}
    d=ds[0].copy();theta=d['theta']
    if np.cos(theta)<0:theta+=np.pi
    theta=float((theta+np.pi)%(2*np.pi)-np.pi)
    x,y=d['x'],d['y'];mat=cv2.getRotationMatrix2D((x,y),np.degrees(theta),1.)
    mat[:,2]+=np.array([32-x,16-y])
    aligned=cv2.warpAffine(rgb,mat,(64,32),borderValue=(255,255,255))
    gray=cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY).astype(float)/255
    hsv=cv2.cvtColor(aligned,cv2.COLOR_RGB2HSV)
    colored=hsv[:,:,1]>65
    red=colored&((hsv[:,:,0]<15)|(hsv[:,:,0]>165))
    blue=colored&(hsv[:,:,0]>85)&(hsv[:,:,0]<135)
    if red.sum()>40:appearance='red'
    elif blue.sum()>40:appearance='blue'
    else:appearance='achromatic'
    small=aligned.astype(float)/255
    d.update(valid=True,center=[x,y],theta=theta,axis=[float(np.cos(theta)),float(np.sin(theta))],
             appearance=appearance,patch=small,profile_rgb=small.mean(0),profile_gray=small.mean((0,2)),
             confidence={'component_area':d['area'],'axis_eigenvalue_ratio':d['ratio'],
                         'second_component_area_ratio':ds[1]['area']/d['area'] if len(ds)>1 else 0.,
                         'geometric_correspondence':'unverified'},candidates=ds)
    return d

