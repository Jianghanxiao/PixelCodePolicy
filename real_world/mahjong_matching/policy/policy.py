"""Classical tile correspondence and committed, geometry-adapted RAW16 skills."""
import hashlib,json,itertools
from pathlib import Path
import cv2
import numpy as np

PREFIX=8
XYZ=[0,1,2,8,9,10]

def residual_boxes(rgb):
    gray=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2GRAY)
    residual=cv2.GaussianBlur(gray,(41,41),0).astype(float)-gray
    mask=(residual>4).astype('uint8')*255
    mask[:108]=0;mask[222:]=0;mask[:,:40]=0;mask[:,275:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bb=[]
    for c in cs:
        x,y,w,h=cv2.boundingRect(c)
        if 5<=w<=65 and 7<=h<=40 and cv2.contourArea(c)>=16:bb.append([x,y,w,h])
    # Exterior and disconnected markings may overlap. Merge only overlapping boxes.
    changed=True
    while changed:
        changed=False
        for i in range(len(bb)):
            for j in range(i):
                a,b=bb[i],bb[j]
                if min(a[0]+a[2],b[0]+b[2])>=max(a[0],b[0]) and min(a[1]+a[3],b[1]+b[3])>=max(a[1],b[1]):
                    x=min(a[0],b[0]);y=min(a[1],b[1]);bb[j]=[x,y,max(a[0]+a[2],b[0]+b[2])-x,max(a[1]+a[3],b[1]+b[3])-y];bb.pop(i);changed=True;break
            if changed:break
    result=[]
    for x,y,w,h in bb:
        if w<=32 and h>=26:
            # Split vertically touching source silhouettes at their two face rows.
            for k in range(2):
                yy=y+k*h//2;hh=h//2 if k==0 else h-h//2
                sub=mask[yy:yy+hh,x:x+w];xs=np.where(sub.any(0))[0]
                if len(xs):result.append([x+int(xs.min()),yy,int(xs.max()-xs.min()+1),hh])
        else:result.append([x,y,w,h])
    return result

def rectify(rgb,b,width=12,height=20):
    x,y,w,h=map(int,b);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);residual=cv2.GaussianBlur(gray,(41,41),0).astype(float)-gray
    mask=(residual[y:y+h,x:x+w]>4).astype('uint8')*255;mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return cv2.resize(rgb[y:y+h,x:x+w],(width,height))
    c=max(contours,key=cv2.contourArea);pts=cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32);pts+=np.array([x,y],np.float32)
    order=np.empty((4,2),np.float32);summ=pts.sum(1);diff=np.diff(pts,axis=1).ravel();order[0]=pts[np.argmin(summ)];order[2]=pts[np.argmax(summ)];order[1]=pts[np.argmin(diff)];order[3]=pts[np.argmax(diff)]
    if len(np.unique(order,axis=0))<4:return cv2.resize(rgb[y:y+h,x:x+w],(width,height))
    matrix=cv2.getPerspectiveTransform(order,np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]]))
    return cv2.warpPerspective(rgb,matrix,(width,height),flags=cv2.INTER_LINEAR)

def patch_descriptor(rgb,b,kind='hybrid'):
    x,y,w,h=map(int,b)
    # Upper face carries identity; bottom bevel and cast shadow do not.
    im=cv2.resize(rgb[y:y+max(5,int(h*.75)),x:x+w],(12,16),interpolation=cv2.INTER_LINEAR)
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB).astype(float)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(float)
    contrast=(gray-gray.mean())/(gray.std()+6)
    color=(lab[:,:,1:]-128)/24
    if kind in ['glyph','glyph4']:
        # Canonical saturated glyph support suppresses paper edges and bevels.
        im2=cv2.resize(rgb[y+max(1,round(h*.06)):y+max(6,round(h*.78)),x+1:x+w-1],(24,32))
        hsv=cv2.cvtColor(im2,cv2.COLOR_RGB2HSV).astype(float)
        lab2=cv2.cvtColor(im2,cv2.COLOR_RGB2LAB).astype(float)
        ink=(hsv[:,:,1]>42)&(hsv[:,:,2]<210)
        if ink.sum()<12:
            g=cv2.cvtColor(im2,cv2.COLOR_RGB2GRAY);ink=g<np.quantile(g,.2)
        ys,xs=np.where(ink)
        x0,x1=int(xs.min()),int(xs.max())+1;y0,y1=int(ys.min()),int(ys.max())+1
        channels=np.stack([np.maximum(lab2[:,:,1]-132,0),np.maximum(128-lab2[:,:,2],0),ink.astype(float)*10],axis=-1) if kind=='glyph' else np.stack([np.maximum(lab2[:,:,1]-132,0),np.maximum(127-lab2[:,:,1],0),np.maximum(128-lab2[:,:,2],0),ink.astype(float)*10],axis=-1)
        z=cv2.resize(channels[y0:y1,x0:x1],(6,8))/20
        return z.ravel()
    if kind=='ink':
        hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV).astype(float)
        ink=(hsv[:,:,1]>65)&(hsv[:,:,2]<210)
        if ink.sum()<4:ink=gray<np.quantile(gray,.25)
        ys,xs=np.where(ink)
        if len(xs)==0:return np.zeros(6*8*3)
        x0,x1=max(0,int(xs.min())-1),min(12,int(xs.max())+2);y0,y1=max(0,int(ys.min())-1),min(16,int(ys.max())+2)
        col=cv2.resize(color[y0:y1,x0:x1],(6,8))
        dark=cv2.resize(contrast[y0:y1,x0:x1],(6,8))
        return np.r_[dark.ravel()*.3,col.ravel()]
    if kind=='color_invariant':
        f=im.astype(float);r,g,b=f[:,:,0],f[:,:,1],f[:,:,2]
        masks=[(r-g>10)&(r-b>8)&(g<170),(g-r>3)&(g-b>1)&(g<170),(b-r>5)&(b-g>0)&(b<170)]
        parts=[]
        for mask in masks:
            yy,xx=np.where(mask)
            if len(xx)>=2:
                x0,x1=int(xx.min()),int(xx.max())+1;y0,y1=int(yy.min()),int(yy.max())+1
                shape=cv2.resize(mask[y0:y1,x0:x1].astype(float),(6,4))
                parts.extend([float(mask.mean())*5,float((x1-x0)/(y1-y0+1))*.2]);parts.extend(shape.ravel())
            else:parts.extend([0.]*26)
        return np.array(parts)
    if kind=='finecolor':return cv2.resize(color,(6,8)).ravel()
    if kind=='color':return cv2.resize(color,(4,4)).ravel()
    if kind=='gray':return cv2.resize(contrast,(6,8)).ravel()
    return np.r_[cv2.resize(contrast,(6,8)).ravel()*.55,cv2.resize(color,(4,4)).ravel()]

def split_silhouette_ink_center(rgb,box):
    """Separate a printed face from a touching neighbor's silhouette fragment."""
    x,y,w,h=map(int,box);roi=rgb[y:y+h,x:x+w];lab=cv2.cvtColor(roi,cv2.COLOR_RGB2LAB).astype(float);gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype(float)
    interior=np.zeros((h,w),bool);interior[2:max(3,h-2)]=True;paper=np.median(lab[(gray>=np.median(gray))&interior,1:],axis=0);distance=np.linalg.norm(lab[:,:,1:]-paper,axis=2);ink=(distance>=max(6.,float(np.quantile(distance[interior],.7))))&(gray<np.quantile(gray[interior],.85))&interior
    count,labels,_,_=cv2.connectedComponentsWithStats(cv2.dilate(ink.astype('uint8'),np.ones((3,3),np.uint8)))
    if count<=1:return None
    masses=[int(np.sum(ink&(labels==i))) for i in range(1,count)];chosen=1+int(np.argmax(masses));yy,xx=np.where(ink&(labels==chosen))
    if len(xx)<3:return None
    seed=np.r_[np.median(xx),np.median(yy)];yy,xx=np.where(ink);keep=(xx-seed[0])**2+(yy-seed[1])**2<=(h*.7)**2;xx=xx[keep];yy=yy[keep]
    if len(xx)<3:return None
    return np.r_[x+(xx.min()+xx.max())/2,y+(yy.min()+yy.max())/2]

def object_image_frame(rgb,box,group=False):
    """Observable planar body/glyph frame; unknown physical depth is not inferred."""
    x,y,w,h=map(int,box);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);res=cv2.GaussianBlur(gray,(41,41),0).astype(float)-gray
    mask=(res[y:y+h,x:x+w]>4);yy,xx=np.where(mask)
    center=np.array([x+w/2,y+h*.4],float)
    if len(xx)<6:return {'center_uv':center.tolist(),'axis_uv':[0.,1.],'axis_source':'unknown','corners_uv':[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],'extent_px':[w,h]}
    points=np.c_[xx,yy].astype(float);origin_kind='visible_box_topface_reference'
    if not group and w>h:
        ink_center=split_silhouette_ink_center(rgb,box)
        if ink_center is not None:
            center=ink_center;world_points=points+np.r_[x,y];keep=(np.abs(world_points[:,0]-center[0])<=h*.55)&(np.abs(world_points[:,1]-center[1])<=h*.8)
            if keep.sum()>=6:points=points[keep]
            origin_kind='printed_topface_center_in_split_silhouette'
    cov=np.cov(points.T);values,vectors=np.linalg.eigh(cov)
    if group:
        across=vectors[:,np.argmax(values)];axis=np.array([-across[1],across[0]])
    else:
        rect_points=cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)));edges=np.roll(rect_points,-1,axis=0)-rect_points;edges/=np.maximum(np.linalg.norm(edges,axis=1,keepdims=True),1e-9);axis=edges[np.argmax(np.abs(edges[:,1]))]
    axis*=1 if axis[1]>=0 else -1;method='body_foreground_PCA' if group else 'silhouette_minrect'
    if not group and w>h:
        roi=rgb[y:y+max(6,int(h*.8)),x:x+w];lab=cv2.cvtColor(roi,cv2.COLOR_RGB2LAB).astype(float);rr,gg,bb=roi[:,:,0].astype(float),roi[:,:,1].astype(float),roi[:,:,2].astype(float)
        red=(lab[:,:,1]>133)&(rr-gg>7)&(gg<180);green=(lab[:,:,1]<126)&(gg-rr>1)&(gg-bb>=0)&(gg<180)
        if red.sum()>=3 and green.sum()>=3:
            ry,rx=np.where(red);gy,gx=np.where(green);v=np.r_[gx.mean()-rx.mean(),gy.mean()-ry.mean()]
            if np.linalg.norm(v)>2 and abs(v[1])>abs(v[0]):axis=v/np.linalg.norm(v);axis*=1 if axis[1]>=0 else -1;method='red_green_glyph_axis'
    # The whole foreground extent, rather than a single printed component,
    # bounds the visible body. The physical rectangle is an inferred footprint.
    across=np.array([axis[1],-axis[0]]);relative=points+np.r_[x,y]-center;u=relative@across;v=relative@axis
    limits=[float(u.min()),float(u.max()),float(v.min()),float(v.max())]
    corners=[center+across*a+axis*b for a,b in [(limits[0],limits[2]),(limits[1],limits[2]),(limits[1],limits[3]),(limits[0],limits[3])]]
    hsv=cv2.cvtColor(rgb[y:y+h,x:x+w],cv2.COLOR_RGB2HSV);colored=(hsv[:,:,1]>40)&(hsv[:,:,2]<210);cy,cx=np.where(colored);bins=np.clip((cx*3/max(1,w)).astype(int),0,2);counts=np.bincount(bins,minlength=3);balance=float(counts.min()/max(1,counts.max()));coverage=float(colored.mean())
    return {'center_uv':center.tolist(),'axis_uv':axis.tolist(),'axis_source':method,'origin_source':origin_kind,'corners_uv':np.asarray(corners).tolist(),'extent_px':[limits[1]-limits[0],limits[3]-limits[2]],'PCA_eigenvalues':values.tolist(),'three_face_color_counts':counts.tolist(),'three_face_balance':balance,'colored_coverage':coverage}

def yaw_delta(source_axis,target_axis,jacobian):
    a=jacobian@np.asarray(source_axis);b=jacobian@np.asarray(target_axis)
    return float(np.arctan2(a[0]*b[1]-a[1]*b[0],np.dot(a,b)))

def quat_multiply(a,b):
    a=np.asarray(a);b=np.asarray(b);aw,av=a[...,0:1],a[...,1:];bw,bv=b[...,0:1],b[...,1:]
    return np.concatenate([aw*bw-np.sum(av*bv,axis=-1,keepdims=True),aw*bv+bw*av+np.cross(av,bv)],axis=-1)

def quat_power_shortest(q,powers):
    q=np.asarray(q,dtype=float);q=q/np.linalg.norm(q)
    if q[0]<0:q=-q
    theta=float(np.arccos(np.clip(q[0],-1.,1.)));axis=q[1:]/max(1e-12,float(np.sin(theta)));powers=np.asarray(powers,dtype=float)
    return np.c_[np.cos(theta*powers),np.sin(theta*powers)[:,None]*axis]

def rotate_xy(points,angles):
    p=np.asarray(points);c=np.cos(angles);ss=np.sin(angles);out=p.copy();out[:,0]=c*p[:,0]-ss*p[:,1];out[:,1]=ss*p[:,0]+c*p[:,1];return out

def pair_features(rgb,sources,target):
    x,y,w,h=target;targets=[]
    for kind in ['color','gray']:
        targets.append(np.median([patch_descriptor(rgb,[round(x+j*w/3),y,round(w/3),h],kind) for j in range(3)],axis=0))
    result=[]
    for box in sources:
        parts=[]
        for kind,tar in zip(['color','gray'],targets):
            src=patch_descriptor(rgb,box,kind);parts.extend(np.r_[src,tar,src-tar])
        result.append(parts)
    return np.asarray(result,dtype=float)

def boxes(rgb):
 bb=residual_boxes(rgb);out=[]
 for x,y,w,h in bb:
  if y<157 and 26<w<=42 and h<=30:
   # Two touching faces above the repeated support row: split their silhouettes,
   # preserving the individual printed faces rather than dropping the pair.
   roi=rgb[y:y+h,x:x+w].astype(float);r,g,b=np.moveaxis(roi,-1,0);ink=(np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])>12)&(np.minimum.reduce([r,g,b])<170)
   lo,hi=max(7,int(w*.32)),min(w-7,int(w*.68));projection=ink[:max(5,int(h*.75))].sum(0).astype(float);cut=lo+int(np.argmin(projection[lo:hi]+.01*np.abs(np.arange(lo,hi)-w/2)))
   for a,z in [(0,cut),(cut,w)]:
    if z-a>=6:out.append([x+a,y,z-a,h])
  else:out.append([x,y,w,h])
 return out

def glyph_descriptor(rgb,b,mode='ink'):
 x,y,w,h=map(int,b)
 if w>h:
  center=split_silhouette_ink_center(rgb,b)
  if center is not None:
   x=max(x,int(round(center[0]-h*.4)));w=min(int(round(h*.8)),rgb.shape[1]-x)
 roi=rgb[y:y+max(5,int(h*.78)),x:x+w].copy();roi=cv2.resize(roi,(w*4,max(5,int(h*.78))*4));f=roi.astype(float);gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype(float);lab=cv2.cvtColor(roi,cv2.COLOR_RGB2LAB).astype(float);paper=np.median(lab[gray>=np.quantile(gray,.7),1:],axis=0);a=lab[:,:,1]-paper[0];bb=lab[:,:,2]-paper[1]
 red=np.maximum(a,0);blue=np.maximum(-bb,0);green=np.maximum(-a,0);channels=np.stack([red,green,blue],-1);strength=np.linalg.norm(channels,axis=-1);mask=(strength>max(5,np.quantile(strength,.65)))&(gray<np.quantile(gray,.88));mask[:2]=False;mask[-2:]=False;mask[:,:2]=False;mask[:,-2:]=False
 # Discard isolated interpolation/noise components, then normalize the ink
 # support itself. Dot count and layout survive without paper/bevel offset.
 n,labels,stats,cents=cv2.connectedComponentsWithStats(mask.astype('uint8'));keep=np.zeros(mask.shape,bool)
 for k in range(1,n):
  if stats[k,cv2.CC_STAT_AREA]>=max(4,mask.sum()*.025):keep|=labels==k
 yy,xx=np.where(keep)
 if len(xx)<4:return np.zeros(8*12*3+6),{'ink_pixels':0,'valid':False}
 x0,x1=xx.min(),xx.max()+1;y0,y1=yy.min(),yy.max()+1;col=channels[y0:y1,x0:x1];col*=keep[y0:y1,x0:x1,None];col/=max(5,np.quantile(strength[keep],.75));grid=cv2.resize(col,(8,12),interpolation=cv2.INTER_AREA);means=channels[keep].sum(0);means/=max(1,means.sum());aspect=(x1-x0)/(y1-y0);extra=np.r_[means*2,keep.mean()*2,min(aspect,2)*.3,len(xx)/(roi.shape[0]*roi.shape[1])]
 return np.r_[grid.ravel(),extra],{'ink_pixels':int(len(xx)),'valid':True,'ink_aspect':float(aspect),'color':means.tolist(),'box':[x,y,w,h]}



def topology(rgb,b):
 x,y,w,h=map(int,b);roi=rgb[y:y+max(5,int(h*.78)),x:x+w];roi=cv2.resize(roi,(w*4,max(5,int(h*.78))*4));lab=cv2.cvtColor(roi,cv2.COLOR_RGB2LAB).astype(float);gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype(float);paper=np.median(lab[gray>=np.quantile(gray,.7),1:],axis=0);channels=np.stack([np.maximum(lab[:,:,1]-paper[0],0),np.maximum(paper[0]-lab[:,:,1],0),np.maximum(paper[1]-lab[:,:,2],0)],-1);features=[]
 for c in range(3):
  a=channels[:,:,c];maximum=max(5.,float(np.quantile(a,.98)));a=a/maximum;im=cv2.resize(a,(12,16));mask=a>.4;yy,xx=np.where(mask)
  if len(xx)>3:
   x0,x1=xx.min(),xx.max()+1;y0,y1=yy.min(),yy.max()+1;norm=cv2.resize(a[y0:y1,x0:x1],(6,8));cov=np.linalg.eigvalsh(np.cov(np.c_[xx,yy].T));ratio=float(cov[0]/max(1.,cov[1]));aspect=(x1-x0)/(y1-y0)
  else:norm=np.zeros((8,6));ratio=0.;aspect=0.
  stats=[]
  for threshold in [.25,.4,.6,.8]:
   m=(im>threshold).astype('uint8');n,l,s,cent=cv2.connectedComponentsWithStats(m);areas=[s[k,cv2.CC_STAT_AREA] for k in range(1,n) if s[k,cv2.CC_STAT_AREA]>=2];stats.extend([len(areas)/8,m.mean(),max(areas,default=0)/max(1,int(m.sum()))])
  smooth=cv2.GaussianBlur(im,(3,3),0);peaks=(smooth>=cv2.dilate(smooth,np.ones((3,3),np.uint8))-1e-7)&(smooth>.5);n,labp,sp,cp=cv2.connectedComponentsWithStats(peaks.astype('uint8'));stats.extend([(n-1)/8,ratio,min(aspect,4)/4,float(mask.mean()),float(np.mean(a)),float(np.std(a))]);features.extend(norm.ravel());features.extend(stats)
 return np.array(features)

def kernel_pair_features(rgb,sources,target):
    # Relative cross-view discrepancy and interaction of explicit colored-ink
    # layout, normalized Lab ink and fine spatial color texture.
    x,y,w,h=target;parts=[];source_glyph=None;target_glyph=None
    for kind in ['normalized','ink','finecolor','topology']:
        descriptor=lambda box:glyph_descriptor(rgb,box)[0] if kind=='normalized' else topology(rgb,box) if kind=='topology' else patch_descriptor(rgb,box,kind)
        T=np.median([descriptor([round(x+j*w/3),y,round(w/3),h]) for j in range(3)],axis=0);S=np.array([descriptor(b) for b in sources]);parts.extend([np.abs(S-T),S*T])
        if kind=='normalized':source_glyph=S;target_glyph=T
    return np.concatenate(parts,axis=1),source_glyph,target_glyph

def kernel_decision(features,bank):
    z=features/bank['pair_scale'];support=bank['kernel_support'];distance=np.maximum((z*z).sum(1)[:,None]+(support*support).sum(1)[None]-2*z@support.T,0)
    return np.exp(-bank['kernel_gamma']*distance)@bank['kernel_dual']+bank['kernel_intercept']

def positive_negative_support(features,bank):
    z=features/bank['pair_scale'];out=[]
    for key in ['positive_pairs','negative_pairs']:
        points=bank[key];d=np.maximum((z*z).sum(1)[:,None]+(points*points).sum(1)[None]-2*z@points.T,0)/z.shape[1];out.append(d.min(1))
    return out[0]/np.maximum(out[1],1e-12)

def scene(rgb,kind='hybrid',identity_bank=None):
    bb=boxes(rgb)
    groups=[b for b in bb if b[2]>=26 and b[1]>=157 and b[2]/b[3]>1.15]
    target=max(groups,key=lambda b:b[2]*b[3]) if groups else None
    singles=[b for b in bb if b[2]<=26 and b[3]<=30 and (target is None or b[1]+b[3]<target[1]+2)]
    singles=sorted(singles,key=lambda b:b[0]);source_frames=[object_image_frame(rgb,b) for b in singles]
    if target is None:return {'valid':False,'sources':singles,'source_frames':source_frames,'target':None,'confidence':0.,'reason':'target_occluded'}
    x,y,w,h=target
    if kind=='adaptive':
        roi=rgb[y:y+max(6,int(h*.75)),x:x+w].astype(float);rr,gg,bb=roi[:,:,0],roi[:,:,1],roi[:,:,2]
        red=((rr>gg*1.35)&(rr>bb*1.35)&(gg<170)).sum();green=((gg>rr*1.1)&(gg>bb*1.05)&(gg<170)).sum()
        touching=any(abs((a[0]+a[2]/2)-(b[0]+b[2]/2))<(a[2]+b[2])*.4 and 8<abs((a[1]+a[3]/2)-(b[1]+b[3]/2))<22 for i,a in enumerate(singles) for b in singles[:i])
        kind=('color_invariant' if touching else 'hybrid') if red>=3 and green>=3 and red>green*1.5 else 'color'
    if kind.startswith('warped_'):
        basekind=kind[7:];group=rectify(rgb,target,36,20);td=[patch_descriptor(group,[k*12,0,12,20],basekind) for k in range(3)]
    else:td=[patch_descriptor(rgb,[round(x+k*w/3),y,round(w/3),h],kind) for k in range(3)]
    ds=[]
    for b in singles:
        d=patch_descriptor(rectify(rgb,b),[0,0,12,20],kind[7:]) if kind.startswith('warped_') else patch_descriptor(rgb,b,kind);ds.append(float(np.median([np.mean((d-t)**2) for t in td])))
    if identity_bank is not None and len(identity_bank['target']):
        current=np.median(td,axis=0)
        target_dist=np.mean((identity_bank['target']-current)**2,axis=1)
        order_target=np.argsort(target_dist)[:min(1,len(target_dist))]
        # Paired exemplars connect source-view faces to group-view faces without a pretrained identity model.
        ds=[]
        for b in singles:
            desc=patch_descriptor(rgb,b,kind)
            dd=np.mean((identity_bank['source'][order_target]-desc)**2,axis=1)
            ds.append(float(np.min(dd+target_dist[order_target]*.3)))
    if singles and identity_bank is not None and 'kernel_support' not in identity_bank and 'positive_pairs' in identity_bank and len(identity_bank['positive_pairs']):
        pairs=pair_features(rgb,singles,target)/identity_bank['pair_scale']
        distance=np.min(np.mean((pairs[:,None]-identity_bank['positive_pairs'][None])**2,axis=2),axis=1)
        if len(distance) and float(distance.min())<=identity_bank['pair_radius']:
            ds=distance.tolist();kind='paired_visual_exemplar'
    semantic_supported=True;kernel_scores=None;positive_ratios=None;source_glyphs=[glyph_descriptor(rgb,b)[0].tolist() for b in singles];target_glyph=np.median([glyph_descriptor(rgb,[round(x+j*w/3),y,round(w/3),h])[0] for j in range(3)],axis=0);static_choice=int(np.argmin(ds)) if ds else None;ink_choice=None
    if identity_bank is not None and 'kernel_support' in identity_bank and singles:
        features,source_descriptors,target_descriptor=kernel_pair_features(rgb,singles,target)
        kernel_scores=kernel_decision(features,identity_bank);chosen=int(np.argmax(kernel_scores));ink_choice=int(np.argmin(np.mean((source_descriptors-target_descriptor)**2,axis=1)))
        if 'negative_pairs' in identity_bank:positive_ratios=positive_negative_support(features,identity_bank)
        kernel_scores=kernel_scores-float(np.mean(kernel_scores))
        semantic_supported=bool(glyph_descriptor(rgb,singles[chosen])[1]['valid'])
        ds=(-kernel_scores).tolist();kind='contrastive_scene_rank'
    order=np.argsort(ds)
    if len(order)<2:return {'valid':False,'sources':singles,'source_frames':source_frames,'target':target,'confidence':0.,'reason':'sources_occluded'}
    i=int(order[0]);margin=float(ds[order[1]]-ds[i]);b=singles[i];source_frame=source_frames[i];target_frame=object_image_frame(rgb,target,True)
    return {'valid':len(singles)==3 and semantic_supported,'semantic_supported':semantic_supported,'positive_negative_ratios':None if positive_ratios is None else positive_ratios.tolist(),'source_glyphs':source_glyphs,'target_glyph':target_glyph.tolist(),'static_choice':static_choice,'ink_choice':ink_choice,'kernel_scores':None if kernel_scores is None else kernel_scores.tolist(),'sources':singles,'source_frames':source_frames,'target':target,'chosen':i,'pick_uv':source_frame['center_uv'], 'place_uv':[x+w/2,y+h*.4], 'confidence':margin,'score':ds[i],'distances':ds,'descriptor_used':kind,'object_frame':source_frame,'target_frame':target_frame,'reason':'detected'}

class FeatureState:
    def __init__(self,calibration,identity_bank=None):self.cal=calibration;self.identity_bank=identity_bank;self.reset()
    def reset(self):self.identity_proposal=None;self.bootstrap_context=None;self.data=None;self.age=0;self.version=0;self.observations=0;self.last_fingerprint=None;self.last_raw=None;self.event='empty';self.interaction_invalid=False
    def update(self,rgb,measured,stage=0,metadata=None):
        fingerprint=hashlib.sha256(np.asarray(rgb).tobytes()+np.asarray(measured,dtype=np.float32).tobytes()+str(metadata).encode()).hexdigest()
        if fingerprint==self.last_fingerprint:self.event='duplicate';return self.data
        self.last_fingerprint=fingerprint;self.observations+=1;self.age+=1
        raw=scene(rgb,self.cal['descriptor'],self.identity_bank);self.last_raw=raw
        centers=[np.asarray(f['center_uv']) for f in raw.get('source_frames',[])]
        if self.bootstrap_context is None and len(centers)==3:self.bootstrap_context=[z.copy() for z in centers]
        if self.data is None and self.bootstrap_context is not None and len(centers)==3:
            shifts=np.array([min((z-b for z in centers),key=lambda v:np.linalg.norm(v)) for b in self.bootstrap_context]);common=np.median(shifts,axis=0)
            coherent=np.max(np.linalg.norm(shifts-common,axis=1))<=self.cal['geometry_tolerance_px']*1.5
            selected=np.asarray(raw.get('pick_uv',[1e6,1e6]));known=min(np.linalg.norm(selected-b-common) for b in self.bootstrap_context)<=self.cal['geometry_tolerance_px']*1.5
            if not coherent or not known:
                self.event='unknown_unsupported_new_entity_context';return None
        threshold=dict(self.cal.get('thresholds_by_descriptor',{}).get(raw.get('descriptor_used'),self.cal))
        if raw.get('descriptor_used')=='contrastive_scene_rank':
            raw['confidence_margin_required']=threshold['margin_min'];raw['confidence_scope']='training-only whole-episode crossfit relative-match margin; final admission includes complete scene/entity context'

        reliable=raw.get('valid',False) and raw.get('confidence',0)>=threshold['margin_min'] and raw.get('score',1e9)<=threshold['score_max']
        if self.data is None and raw.get('valid') and raw.get('positive_negative_ratios') is not None:
            ratio=raw['positive_negative_ratios'][raw['chosen']];raw['bootstrap_positive_ratio_required']=self.cal.get('bootstrap_positive_ratio_max',0.);raw['bootstrap_positive_ratio']=ratio
            if ratio<self.cal.get('bootstrap_positive_ratio_max',0.):reliable=True;raw['admission_basis']='training_positive_closer_than_contradictory_pair_with_calibrated_guard'
        if reliable and 'admission_basis' not in raw:raw['admission_basis']='crossfit_relative_rank_margin'
        if stage>0 and self.data is not None:
            self.enter_skill(stage)
            return self.data
        changed_identity=False
        if reliable and self.data is not None:
            old_centers=[np.asarray(f['center_uv']) for f in self.data.get('source_frames',[])];new_centers=[np.asarray(f['center_uv']) for f in raw.get('source_frames',[])]
            if len(old_centers)!=len(new_centers) or not old_centers:
                self.event='preserved_inconsistent_context';self.data['source']='causal_memory';return self.data
            # Associate the complete set of physical body footprints, separately
            # from the selected matching face and from a noisy segmentation UV.
            old_boxes=self.data['sources'];new_boxes=raw['sources'];distance=np.linalg.norm(np.asarray(old_centers)[:,None]-np.asarray(new_centers)[None],axis=2)
            def overlap(a,b):
                ax,ay,aw,ah=a;bx,by,bw,bh=b;area=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by));return area/max(1.,aw*ah+bw*bh-area)
            iou=np.array([[overlap(a,b) for b in new_boxes] for a in old_boxes]);cost=distance**2+self.cal['geometry_tolerance_px']**2*(1-iou)
            mapping=min(itertools.permutations(range(len(new_centers))),key=lambda v:sum(cost[i,j] for i,j in enumerate(v)))
            context_error=max(distance[i,j] for i,j in enumerate(mapping))
            if context_error>self.cal['geometry_tolerance_px']*1.5:
                self.event='preserved_inconsistent_context';self.data['source']='causal_memory';return self.data
            previous_ids=self.data.get('entity_ids',list(range(len(old_centers))));current_ids=[None]*len(new_centers)
            for i,j in enumerate(mapping):current_ids[j]=previous_ids[i]
            previous_id=self.data.get('entity_id',previous_ids[self.data['chosen']]);current_id=current_ids[raw['chosen']]
            raw['entity_ids']=current_ids;raw['entity_id']=current_id;raw['body_association']={'previous_to_current':list(mapping),'selected_same_body':current_id==previous_id,'max_center_change_px':float(context_error),'selected_footprint_iou':float(iou[previous_ids.index(previous_id),raw['chosen']])}
            changed_identity=current_id!=previous_id
            if changed_identity:
                stronger=bool(raw.get('semantic_supported') and raw.get('score',1e9)<self.data.get('score',1e9) and raw.get('confidence',0)>self.data.get('confidence',0))
                if not stronger:
                    self.identity_proposal=None;self.event='preserved_identity_conflict';self.data['source']='causal_memory';return self.data
                old_threshold=self.cal.get('thresholds_by_descriptor',{}).get(self.data.get('descriptor_used'),self.cal)
                old_unsupported=self.data.get('confidence',0)<old_threshold['margin_min'] and self.data.get('admission_basis')!='training_positive_closer_than_contradictory_pair_with_calibrated_guard'
                appearance=np.r_[np.asarray(raw['source_glyphs'])[raw['chosen']],raw['target_glyph']];appearance_hash=hashlib.sha256(appearance.astype(np.float64).tobytes()).hexdigest();proposal=self.identity_proposal
                corroborated=proposal is not None and proposal.get('entity_id')==current_id and proposal['appearance_hash']!=appearance_hash
                if not old_unsupported and not corroborated:
                    self.identity_proposal={'entity_id':current_id,'pick_uv':list(raw['pick_uv']),'appearance_hash':appearance_hash,'source_observation':self.observations};self.event='preserved_pending_identity_evidence';self.data['source']='causal_memory';return self.data
                self.identity_proposal=None
        if reliable:
            self.identity_proposal=None
            if self.data is None:raw['entity_ids']=list(range(len(raw['source_frames'])));raw['entity_id']=raw['chosen']
            changed=changed_identity
            self.data=dict(raw,source='current_rgb',observation=self.observations,valid=True);self.age=0;self.version+=1;self.event='contradictory_correction' if changed else 'reliable_update'
            self.interaction_invalid=False
        elif self.data is not None:
            self.identity_proposal=None
            self.event='preserved_ambiguous_or_occluded';self.data['source']='causal_memory'
            # After grasp, old source location is historical geometry, never fresh.
            if stage>0:self.interaction_invalid=True
        else:self.event='unknown'
        return self.data
    def enter_skill(self,stage):
        """Consume the already-current raw observation for a genuinely entered skill.

        This is called after current-observation verification and accepted-plan
        completion. It neither extracts another frame nor advances observation
        age/history. Post-grasp source geometry becomes historical; compatible
        current destination geometry remains available to the new complete plan.
        """
        if stage<=0 or self.data is None:return self.data
        self.interaction_invalid=True;self.data['source']='causal_memory'
        self.event='source_invalidated_by_interaction_preserved_reference'
        target=(self.last_raw or {}).get('target')
        if target is not None:
            x,y,w,h=target;uv=np.array([x+w/2,y+h*.4]);old=np.array(self.data['place_uv'])
            if np.linalg.norm(uv-old)<=self.cal['geometry_tolerance_px']*3:
                fresh=self.data.get('target_observation')!=self.observations or not np.array_equal(old,uv)
                self.data['place_uv']=uv.tolist();self.data['target']=target;self.data['target_source']='current_rgb';self.data['target_observation']=self.observations
                current_frame=(self.last_raw or {}).get('target_frame')
                if current_frame is not None and current_frame.get('three_face_balance',0)>=self.cal.get('target_frame_min_balance',0) and current_frame.get('colored_coverage',0)>=self.cal.get('target_frame_min_coverage',0):
                    self.data['target_frame']=current_frame;self.data['target_frame_source']='current_rgb';self.data['target_frame_observation']=self.observations
                else:self.data['target_frame_source']='causal_geometry_memory'
                self.event='target_updated_source_historical'
                if fresh:self.version+=1
        return self.data
    def vector(self):
        if self.data is None:return None
        return np.r_[self.data['pick_uv'],self.data['place_uv']].astype(float)
    def debug(self):return {'event':self.event,'age_decisions':self.age,'version':self.version,'source':None if self.data is None else self.data['source'],'valid':self.data is not None,'source_location_historical_after_interaction':self.interaction_invalid,'pending_identity_evidence':self.identity_proposal,'selected_entity_id':None if self.data is None else self.data.get('entity_id'),'current_detection':self.last_raw}

def normalize(actions):
    a=np.asarray(actions,dtype=np.float32).copy()
    for o in [3,11]:a[:,o:o+4]/=np.linalg.norm(a[:,o:o+4],axis=1,keepdims=True)
    a[:,[7,15]]=np.clip(a[:,[7,15]],0,1)
    return a

def geom_predict(uv,coef):return np.r_[1.,(np.asarray(uv)-160)/80]@coef

def effect(raw,initial,stage,measured,arm,cal):
    """Task effects are visual disappearance / target appearance, never wrist attainment alone."""
    if initial is None or not initial.get('semantic_supported',False):return {'status':'unknown','reason':'no_supported_matching_identity_geometry'}
    src=np.asarray(initial['pick_uv']);dst=np.asarray(initial['place_uv']);near_src=[]
    for f in raw.get('source_frames',[]):near_src.append(float(np.linalg.norm(np.asarray(f['center_uv'])-src)))
    remaining_expected=[]
    for k,f in enumerate(initial.get('source_frames',[])):
        if k!=initial.get('chosen'):remaining_expected.append(np.asarray(f['center_uv']))
    current_centers=[np.asarray(f['center_uv']) for f in raw.get('source_frames',[])]
    matching_context=[]
    for k,f in enumerate(initial.get('source_frames',[])):
        if k==initial.get('chosen'):continue
        c=np.asarray(f['center_uv']);candidates=[j for j,z in enumerate(current_centers) if np.linalg.norm(c-z)<cal['geometry_tolerance_px']]
        matching_context.append(bool(candidates and initial.get('source_glyphs') and raw.get('source_glyphs') and min(np.mean((np.asarray(initial['source_glyphs'][k])-np.asarray(raw['source_glyphs'][j]))**2) for j in candidates)<=cal.get('entity_appearance_tolerance',0.)))
    remaining_context_supported=len(matching_context)==2 and all(matching_context)
    disappeared=bool(remaining_context_supported and near_src and min(near_src)>cal['geometry_tolerance_px'])
    visible_source=bool(near_src and min(near_src)<cal['geometry_tolerance_px'])
    if stage==0:
        if disappeared and measured[arm*8+7]<cal['grip_closed_max']:return {'status':'supported','reason':'selected_source_disappeared_with_closed_measured_gripper'}
        if visible_source and measured[arm*8+7]>cal['grip_open_min']:return {'status':'contradicted','reason':'selected_source_remains_and_measured_gripper_open'}
        return {'status':'unknown','reason':'grasp_occlusion_or_ambiguous_source_or_incomplete_identity_context'}
    t=raw.get('target')
    height_gain=initial['target'][1]-t[1] if t is not None else None
    if t is not None and height_gain>=max(1.,cal.get('target_height_gain_lower_px',1.)) and np.linalg.norm(np.array([t[0]+t[2]/2,t[1]+t[3]*.4])-dst)<cal['geometry_tolerance_px'] and disappeared and measured[arm*8+7]>cal['grip_open_min']:
        return {'status':'supported','reason':'source_absent_target_group_retained_after_release','target_upward_extent_gain_px':height_gain,'limitation':'image extension supports stacking; contact force is not measured'}
    return {'status':'unknown','reason':'placement_occlusion_or_unresolved_height'}

class Policy:
    def __init__(self,bundle_dir):
        self.root=Path(bundle_dir);self.manifest=json.loads((self.root/'manifest.json').read_text())
        for name,digest in self.manifest['artifacts'].items():
            if hashlib.sha256((self.root/name).read_bytes()).hexdigest()!=digest:raise ValueError('artifact hash mismatch '+name)
        self.cal=json.loads((self.root/'calibration.json').read_text());self.bank=np.load(self.root/'parameters.npz',allow_pickle=False);self.identity_bank={'source':self.bank['identity_source'],'target':self.bank['identity_target'],'positive_pairs':self.bank['identity_pair_positive'],'pair_scale':self.bank['identity_pair_scale'],'pair_radius':float(self.bank['identity_pair_radius'])}
        if 'identity_pair_negative' in self.bank:self.identity_bank['negative_pairs']=self.bank['identity_pair_negative']
        if 'kernel_support' in self.bank:self.identity_bank.update(kernel_support=self.bank['kernel_support'],kernel_dual=self.bank['kernel_dual'],kernel_gamma=float(self.bank['kernel_gamma']),kernel_intercept=float(self.bank['kernel_intercept']))
        self.reset()
    def reset(self):
        self.features=FeatureState(self.cal,self.identity_bank);self.stage=0;self.arm=None;self.plan=None;self.cursor=0;self.issued=[];self.terminal=False;self.sequence_end=False;self.initial_features=None;self.effects=[];self.plan_serial=0;self.last_chunk=None;self.last_chunk_cursor=0;self.history=[];self.retry_pending=False;self.previous_boundary=None;self.donor_id=None;self.acquired_reference=None;self.placement_reference=None;self.plan_transform=None;self.identity_revision_pending=False
    def _select_arm(self,v):
        # The two demonstrated modes occupy separated image-workspaces; nearest learned mode centre.
        return int(np.argmin(np.linalg.norm(self.bank['arm_centers']-np.asarray(v[:2]),axis=1)))
    def _make_plan(self,state):
        if self.stage==0 and self.features.data is not None:self.initial_features=dict(self.features.data)
        v=self.features.vector();entries=self.bank['entry_features'];candidates=np.where((self.bank['arms']==self.arm)&(self.bank['stages']==self.stage))[0]
        if v is None:v=self.bank['fallback_feature'][self.arm]
        scale=self.bank['feature_scale'];d=np.sum(((entries[candidates]-v)/scale)**2,axis=1);md=np.linalg.norm(self.bank['entry_states'][candidates][:,XYZ]-state[XYZ],axis=1)
        if self.stage>0 and self.donor_id is not None:
            compatible=candidates[self.bank['episode_ids'][candidates]==self.donor_id]
            if len(compatible)!=1:raise ValueError('Incomplete compatible donor skill sequence')
            idx=int(compatible[0])
        else:idx=int(candidates[np.argmin(d+md*2)])
        n=int(self.bank['lengths'][idx]);p=self.bank['motions'][idx,:n].copy();src=self.bank['anchor_features'][idx];o=self.arm*8
        if self.stage==0:
            self.donor_id=str(self.bank['episode_ids'][idx]);self.acquired_reference={'entity_id':self.features.data['entity_id'],'pick_uv':v[:2].tolist(),'axis_uv':self.features.data['object_frame']['axis_uv']};self.placement_reference=None
        if self.stage==1:
            self.placement_reference={'place_uv':v[2:].tolist(),'axis_uv':self.features.data['target_frame']['axis_uv']}
        pick_uv=np.asarray(self.acquired_reference['pick_uv']);place_uv=np.asarray(v[2:] if self.placement_reference is None else self.placement_reference['place_uv'])
        source_pick=geom_predict(src[:2],self.bank['pick_coef'][self.arm]);query_pick=geom_predict(pick_uv,self.bank['pick_coef'][self.arm]);source_place=geom_predict(src[2:],self.bank['place_coef'][self.arm]);query_place=geom_predict(place_uv,self.bank['place_coef'][self.arm])
        # The table-object frame moves in XY. Source contact/lift/support heights
        # are retained; absolute EE-regression residuals never replace a grasp.
        source_pick[2]=query_pick[2]=source_place[2]=query_place[2]=0.
        J=self.bank['pick_coef'][self.arm][1:,:2].T/80
        delta_pick=yaw_delta(self.bank['anchor_source_axis_uv'][idx],self.acquired_reference['axis_uv'],J)
        dest_axis=self.features.data['target_frame']['axis_uv'] if self.placement_reference is None else self.placement_reference['axis_uv']
        delta_place=yaw_delta(self.bank['anchor_target_axis_uv'][idx],dest_axis,J)
        begin=int(self.bank['starts'][idx]);close=int(self.bank['source_close_rows'][idx]);release=int(self.bank['source_release_rows'][idx]);row=np.arange(n,dtype=float)
        def transition(a,b):
            t=np.clip((row-a)/max(1.,b-a),0.,1.);return t*t*(3-2*t)
        if self.stage==0:
            w=transition(0,max(1,close-8-begin));angle=w*delta_pick;origin=source_pick;destination=source_pick[None]+w[:,None]*(query_pick-source_pick)
        elif self.stage==1:
            w=transition(max(0,close+8-begin),max(1,release-8-begin));angle=(1-w)*delta_pick+w*delta_place;origin=(1-w[:,None])*source_pick+w[:,None]*source_place;destination=(1-w[:,None])*query_pick+w[:,None]*query_place
        else:
            w=transition(max(0,release+8-begin),max(1,n-1));angle=(1-w)*delta_place;origin=(1-w[:,None])*source_place;destination=(1-w[:,None])*query_place
        if np.asarray(origin).ndim==1:origin=np.repeat(np.asarray(origin)[None],n,axis=0)
        trans=destination-rotate_xy(origin,angle);p[:,o:o+3]=rotate_xy(p[:,o:o+3],angle)+trans
        yaw=np.c_[np.cos(angle/2),np.zeros(n),np.zeros(n),np.sin(angle/2)];p[:,o+3:o+7]=quat_multiply(yaw,p[:,o+3:o+7])
        entry_delta=np.zeros(3);rotation_bootstrap=np.tile(np.array([1.,0.,0.,0.]),(n,1));rotation_delta=np.array([1.,0.,0.,0.])
        if self.stage==0:
            entry_delta=state[o:o+3]-p[0,o:o+3];p[:,o:o+3]+=(1-w[:,None])*entry_delta
            measured_q=state[o+3:o+7].astype(float);measured_q/=np.linalg.norm(measured_q);first_q=p[0,o+3:o+7].astype(float);first_q/=np.linalg.norm(first_q);inverse_first=first_q*np.array([1.,-1.,-1.,-1.]);rotation_delta=quat_multiply(measured_q,inverse_first);rotation_bootstrap=quat_power_shortest(rotation_delta,1-w);p[:,o+3:o+7]=quat_multiply(rotation_bootstrap,p[:,o+3:o+7])
        # Carry and retraction continue their actually issued compatible donor
        # command sequence. Measured tracking lag is observed, not a restart.
        inactive=(1-self.arm)*8;passive=self.issued[-1][inactive:inactive+8] if self.issued else state[inactive:inactive+8];p[:,inactive:inactive+8]=passive
        self.plan=normalize(p);self.plan_transform={'yaw':angle,'translation':trans,'rotation_bootstrap':rotation_bootstrap,'bootstrap_rotation_delta':rotation_delta,'bootstrap_entry_delta':entry_delta,'bootstrap_weight':1-w if self.stage==0 else np.zeros(n),'source_episode':str(self.bank['episode_ids'][idx]),'source_start':begin}
        self.cursor=0;self.plan_serial+=1
        self.history.append({'stage':self.stage,'plan_serial':self.plan_serial,'source_episode':str(self.bank['episode_ids'][idx]),'source_start':begin,'complete_rows':n,'entry_feature_version':self.features.version,'entry_feature_age':self.features.age,'entry_features':v.tolist(),'retrieval_distance':float(d.min()),'measured_entry_state':state.tolist(),'acquired_pick_uv':pick_uv.tolist(),'committed_place_uv':place_uv.tolist(),'pick_yaw_delta_deg':float(np.degrees(delta_pick)),'place_yaw_delta_deg':float(np.degrees(delta_place)),'entry_object_frame':self.features.data['object_frame'],'entry_target_frame':self.features.data['target_frame'],'target_frame_source':self.features.data.get('target_frame_source','initial_current_rgb'),'geometry_method':'compatible donor, planar object-frame transfer; critical intervals finish adaptation before close/open','donor_bound_across_skills':self.stage>0,'measured_entry_vs_command_first_SO3_deg':float(np.degrees(2*np.arccos(np.clip(abs(np.dot(state[o+3:o+7],self.plan[0,o+3:o+7]))/(np.linalg.norm(state[o+3:o+7])*np.linalg.norm(self.plan[0,o+3:o+7])),0.,1.)))),'measured_entry_vs_command_first_xyz_m':float(np.linalg.norm(state[o:o+3]-self.plan[0,o:o+3])),'previous_issued_active_target':None if not self.issued else self.issued[-1][o:o+8].tolist()})
    def predict(self,observation,horizon=16):
        state=np.asarray(observation.robot_state,dtype=np.float32)
        rgb=np.asarray(observation.rgb);self.features.update(rgb,state,self.stage,(observation.get('timestamp'),observation.get('action_index')))
        if self.stage==0 and self.acquired_reference is not None and self.features.data is not None:
            self.identity_revision_pending=bool(self.features.data['entity_id']!=self.acquired_reference['entity_id'])
        if self.terminal:return normalize(np.repeat(state[None],horizon,axis=0))
        if self.arm is None:
            v=self.features.vector()
            if v is None:
                self.last_chunk=normalize(np.repeat(state[None],horizon,axis=0));self.last_chunk_cursor=0;return self.last_chunk.copy()
            self.arm=self._select_arm(v);self.initial_features=dict(self.features.data)
        if self.plan is not None and self.cursor>=len(self.plan):
            ev=effect(self.features.last_raw or {},self.initial_features,self.stage,state,self.arm,self.cal);ev.update(stage=self.stage,issued=len(self.issued),measured_endpoint_distance=float(np.linalg.norm(state[XYZ]-self.plan[-1,XYZ])))
            if self.identity_revision_pending:
                ev={'status':'contradicted','reason':'supported_identity_revision_invalidates_old_matching_invocation','stage':self.stage,'issued':len(self.issued)};self.effects.append(ev);self.terminal=True;self.plan=None;self.last_chunk=normalize(np.repeat(state[None],horizon,axis=0));self.last_chunk_cursor=0;return self.last_chunk.copy()
            self.effects.append(ev)
            # A reliable observed failed grasp can reinvoke approach from fresh geometry; unknown proceeds nominally.
            if self.stage==0 and ev['status']=='contradicted' and self.features.age==0:
                signature=(tuple(np.round(self.features.vector(),1)),tuple(np.round(state[XYZ],3)))
                if signature!=self.previous_boundary:self.previous_boundary=signature;self.plan=None;self.retry_pending=True
                else:self.terminal=True;self.plan=None;self.retry_pending=False;self.effects[-1]['reason']='repeated_same_observed_no_progress_after_complete_retry'
            else:self.stage+=1;self.plan=None
            if self.stage>=3:self.sequence_end=True;self.terminal=True
            elif not self.terminal:self.features.enter_skill(self.stage)
        if self.terminal:self.last_chunk=normalize(np.repeat(state[None],horizon,axis=0))
        else:
            if self.plan is None:self._make_plan(state)
            indices=np.minimum(np.arange(self.cursor,self.cursor+horizon),len(self.plan)-1);self.last_chunk=self.plan[indices].copy()
        self.last_chunk_cursor=0
        return self.last_chunk.copy()
    def on_action_issued(self,action):
        if self.terminal:raise RuntimeError('issued after terminal')
        a=np.asarray(action,dtype=np.float32)
        if self.last_chunk is None or self.last_chunk_cursor>=len(self.last_chunk):raise ValueError('issued without prediction')
        # Bridge validates exact identified sent receipts. Native callback permits actuator-adjusted gripper targets.
        self.issued.append(a.copy());self.last_chunk_cursor+=1
        if self.plan is not None:self.cursor=min(self.cursor+1,len(self.plan))
    def get_debug_state(self):
        return {'terminal':bool(self.terminal),'sequence_end':bool(self.sequence_end),'task_effect':self.effects[-1]['status'] if self.effects else 'unknown','stage':int(self.stage),'arm':self.arm,'issued_count':len(self.issued),'plan_rows':0 if self.plan is None else len(self.plan),'plan_cursor':self.cursor,'feature_state':self.features.debug(),'plan_history':self.history,'boundary_effects':self.effects,'retry_pending':self.retry_pending,'identity_revision_pending':self.identity_revision_pending}

def load_policy(bundle_dir):return Policy(bundle_dir)
