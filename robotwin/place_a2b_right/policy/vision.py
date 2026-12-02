"""Interpretable background/edge proposals and causal appearance memory."""
import cv2
import numpy as np


def _object(mask, rgb):
    yy,xx=np.nonzero(mask)
    if len(xx)<15:return None
    # Robust extent resists isolated JPEG pixels without hiding object edges.
    x0,x1=np.quantile(xx,[.01,.99]);y0,y1=np.quantile(yy,[.01,.99])
    cx,cy=np.mean(xx),np.mean(yy)
    cov=np.cov(np.stack([xx,yy]));ev,vec=np.linalg.eigh(cov)
    v=vec[:,-1]; anis=(ev[-1]-ev[0])/max(ev.sum(),1.)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    colors=rgb[mask].mean(0)/255.
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(float)
    gx=cv2.Scharr(gray,cv2.CV_64F,1,0);gy=cv2.Scharr(gray,cv2.CV_64F,0,1)
    theta=np.arctan2(gy,gx)+np.pi/2;weight=np.hypot(gx,gy)*mask
    c4=float(np.sum(weight*np.cos(4*theta))/max(np.sum(weight),1));s4=float(np.sum(weight*np.sin(4*theta))/max(np.sum(weight),1))
    feat=np.array([cx,cy,x0,x1,y0,y1,x1-x0,y1-y0,np.sqrt(len(xx)),anis,anis*(v[0]**2-v[1]**2),anis*2*v[0]*v[1],*colors,np.mean(hsv[:,:,1][mask])/255.,c4,s4],float)
    return {'center':np.array([cx,cy]),'box':np.array([x0,y0,x1,y1]),'feature':feat,'mask':mask,'area':len(xx),'confidence':min(1.,len(xx)/150.)}


def extract_scene(rgb, background, method='hybrid'):
    """Two non-background table entities, ordered by image depth, without labels."""
    rgb=np.asarray(rgb,dtype=np.uint8);h,w=rgb.shape[:2]
    smooth=cv2.GaussianBlur(rgb,(3,3),0); base=cv2.GaussianBlur(background,(3,3),0)
    diff=np.max(np.abs(smooth.astype(float)-base.astype(float)),axis=2)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    if method=='appearance':
        fg=(diff>30)&((hsv[:,:,1]>30)|(hsv[:,:,2]<165))
    elif method=='difference': fg=diff>24
    else:
        edge=cv2.Canny(rgb,35,90)>0
        edge_bg=cv2.dilate(cv2.Canny(background,35,90),np.ones((3,3),np.uint8))>0
        residual=edge&(~edge_bg)&(cv2.dilate((diff>12).astype(np.uint8),np.ones((3,3),np.uint8))>0)
        fg=(diff>24)| (cv2.dilate(residual.astype(np.uint8),np.ones((3,3),np.uint8))>0)
    fg[:int(h*.17)]=False;fg[:,:int(w*.075)]=False
    # Exclude the fixed image-edge robot, preserving objects clipped at right.
    fg=cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(fg)
    parts=[]
    for k in range(1,n):
        if stats[k,4]>=28:parts.append({'mask':labels==k,'area':stats[k,4],'center':centers[k]})
    # Join fragments belonging to one object; distinct entities have >30 px depth separation.
    changed=True
    while changed:
        changed=False
        for i in range(len(parts)):
            for j in range(i+1,len(parts)):
                dist=np.linalg.norm(parts[i]['center']-parts[j]['center'])
                if dist<24 and abs(parts[i]['center'][1]-parts[j]['center'][1])<22:
                    a=parts[i]['mask']|parts[j]['mask']; yy,xx=np.nonzero(a)
                    parts[i]={'mask':a,'area':len(xx),'center':np.array([xx.mean(),yy.mean()])};parts.pop(j);changed=True;break
            if changed:break
    best=None
    for i,a in enumerate(parts):
        for j,b in enumerate(parts[i+1:],i+1):
            dy=abs(a['center'][1]-b['center'][1])
            if dy<28:continue
            score=np.sqrt(a['area']*b['area'])*min(dy/45.,1.)
            if best is None or score>best[0]:best=(score,i,j)
    if best is not None:
        pair=[parts[i] for i in best[1:]]
        big=max(pair,key=lambda p:p['area']); small=min(pair,key=lambda p:p['area'])
        yy,_=np.nonzero(big['mask'])
        if big['area']>8*small['area'] and np.ptp(yy)>75:
            parts=[big];best=None
    if best is not None:
        a,b=[parts[i]['mask'].copy() for i in best[1:]]
        # Attach small edge fragments only to an unambiguous nearby object.
        for i,p in enumerate(parts):
            if i in best[1:]:continue
            ds=[np.linalg.norm(p['center']-parts[j]['center']) for j in best[1:]]
            if min(ds)<32 and max(ds)-min(ds)>8:
                if ds[0]<ds[1]:a|=p['mask']
                else:b|=p['mask']
    elif parts:
        a=max(parts,key=lambda p:p['area'])['mask']; row=a.sum(1).astype(float)
        ys=np.flatnonzero(row);bestcut=None
        for cut in range(int(ys[0]+20),int(ys[-1]-20)):
            na=a[:cut].sum();nb=a[cut:].sum()
            if min(na,nb)<90:continue
            local=row[max(0,cut-2):cut+3].mean()
            score=local/(np.sqrt(na*nb)+1)
            if bestcut is None or score<bestcut[0]:bestcut=(score,cut)
        if bestcut is None:return None
        cut=bestcut[1]; b=a.copy();a=a.copy();a[cut:]=False;b[:cut]=False
    else:return None
    objs=[_object(a.astype(bool),rgb),_object(b.astype(bool),rgb)]
    if any(x is None for x in objs):return None
    objs.sort(key=lambda x:x['center'][1])
    return {'reference':objs[0],'source':objs[1]}


def make_template(rgb,obj):
    x0,y0,x1,y1=np.rint(obj['box']).astype(int);h,w=rgb.shape[:2]
    x0=max(x0-3,0);y0=max(y0-3,0);x1=min(x1+4,w);y1=min(y1+4,h)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    chromatic=obj['mask']&(hsv[:,:,1]>=90)&(hsv[:,:,2]>=50)
    hist=np.bincount((hsv[:,:,0][chromatic]//6).astype(int),minlength=30).astype(float)
    bins=np.flatnonzero(hist>max(8,hist.max()*.2))
    palette=np.zeros(30,bool)
    for k in bins:
        palette[(np.arange(k-1,k+2)%30)]=True
    return {'rgb':rgb[y0:y1,x0:x1].copy(),'mask':obj['mask'][y0:y1,x0:x1].astype(np.uint8),'offset':obj['center']-np.array([x0,y0]),'origin':np.array([x0,y0]),'palette':palette,'chromatic_count':int(chromatic.sum()),'chromatic_fraction':float(chromatic.sum()/max(1,obj['area'])),'radius':float(np.hypot(x1-x0,y1-y0)/2)}


def match_chromatic_source(rgb,template,expected):
    """Visible, distinctive source colors near predicted carrying geometry.

    Neutral/transparent objects deliberately yield unknown. This is appearance
    evidence from current pixels, never a synthetic observation from the wrist.
    """
    if template['chromatic_count']<40 or template['chromatic_fraction']<.2:return None
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);h,w=hsv.shape[:2]
    radius=max(24.,template['radius']*1.2);cx,cy=np.asarray(expected)
    x0=max(0,int(cx-radius));x1=min(w,int(cx+radius+1));y0=max(0,int(cy-radius));y1=min(h,int(cy+radius+1))
    if x0>=x1 or y0>=y1:return None
    roi=hsv[y0:y1,x0:x1]
    mask=(template['palette'][roi[:,:,0]//6]&(roi[:,:,1]>=100)&(roi[:,:,2]>=55)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for stat,center in zip(stats[1:],centers[1:]):
        area=int(stat[4]);center=center+np.array([x0,y0]);distance=np.linalg.norm(center-expected)
        if area<max(35,.16*template['chromatic_count']) or area>3*template['chromatic_count']:continue
        if distance>max(18.,template['radius']*.6):continue
        candidates.append((distance,area,center))
    if not candidates:return None
    candidates.sort(key=lambda t:t[0]);distance,area,center=candidates[0]
    if len(candidates)>1 and candidates[1][0]-distance<6:return None
    return {'center':center,'confidence':float(min(.9,.55+.25*min(area/template['chromatic_count'],1))),'error':None,'source':'fresh_chromatic_source_pixels'}


def match_template(rgb,template,expected,search_radius=18):
    """Same-appearance translation evidence; low score means occlusion, never success."""
    patch=template['rgb'];ph,pw=patch.shape[:2];h,w=rgb.shape[:2]
    expected=np.asarray(expected)-template['offset']
    x0=max(0,int(expected[0]-search_radius));y0=max(0,int(expected[1]-search_radius))
    x1=min(w,int(expected[0]+pw+search_radius+1));y1=min(h,int(expected[1]+ph+search_radius+1))
    if x1-x0<pw or y1-y0<ph:return None
    # Masked mean absolute color error is explicit and remains interpretable on flat objects.
    m=template['mask'].astype(float)
    if m.sum()<15:return None
    roi=rgb[y0:y1,x0:x1].astype(np.float32)/255.
    p=patch.astype(np.float32)/255.
    sq=cv2.matchTemplate(roi,p,cv2.TM_SQDIFF,mask=template['mask'])
    err=np.maximum(sq,0)/(m.sum()*3)
    _,v,_,loc=cv2.minMaxLoc(-err)
    errbest=-v
    return {'center':np.array([x0+loc[0],y0+loc[1]])+template['offset'],'error':float(np.sqrt(errbest)),'confidence':float(np.exp(-errbest/.02))}
