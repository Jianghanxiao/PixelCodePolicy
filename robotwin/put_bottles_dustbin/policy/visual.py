"""Interpretable source-only detector experiments; no reserved data access."""
import numpy as np, cv2
NAMES=('blue','red','gold')
def color_masks(rgb,method='hsv',roi_bottom=140):
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); h,s,v=cv2.split(hsv)
 if method=='hsv':
  masks=[(h>90)&(h<132)&(s>60)&(v>50),((h<12)|(h>170))&(s>95)&(v>55),(h>18)&(h<43)&(s>75)&(v>55)]
 elif method=='normalized_rgb':
  a=rgb.astype(float); su=a.sum(2)+1; r,g,b=[a[:,:,i]/su for i in range(3)]
  masks=[(b-r>.045)&(b-g>.015)&(a[:,:,2]>60),(r-g>.16)&(r-b>.13)&(a[:,:,0]>70),(r-b>.15)&(g-b>.12)&(abs(r-g)<.16)&(a[:,:,0]>65)]
 else: raise ValueError(method)
 for m in masks:m[roi_bottom:]=False
 return masks

def extract(rgb,method='hsv',roi_bottom=140):
 masks=color_masks(rgb,method,roi_bottom); out=np.full((3,12),np.nan); details=[]
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
 for k,m in enumerate(masks):
  n,l,stats,cents=cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,5),'uint8')))
  candidates=[]
  for j in range(1,n):
   x,y,w,hh,area=stats[j]
   if area<15:continue
   # Red bottle label is broad; robot red insignia is often tiny or vertical.
   score=area*(min(w/15,1) if k==1 else 1)
   candidates.append((score,j))
  if not candidates: details.append(None);continue
  _,j=max(candidates);x,y,w,hh,area=stats[j]
  if k==0:
   # Rejoin the broken blue ink within the selected label's vertical band.
   yy,xx=np.where(m & (np.indices(m.shape)[1]>=x-13)&(np.indices(m.shape)[1]<=x+w+13)&(np.indices(m.shape)[0]>=y-3)&(np.indices(m.shape)[0]<=y+hh+3))
  else: yy,xx=np.where((l==j)&m)
  cx,cy=float(xx.mean()),float(yy.mean()); x0,x1,y0,y1=int(xx.min()),int(xx.max()),int(yy.min()),int(yy.max())
  if k==2:
   body=(l==j); by,bx=np.where(body)
  else:
   Y,X=np.indices(m.shape); xx0=max(0,int(cx)-26);xx1=min(320,int(cx)+27)
   yy0=max(0,y0-2);yy1=min(roi_bottom,y1+58)
   if k==1:body=(hsv[:,:,2]<185)
   else:body=(hsv[:,:,2]<220)&(hsv[:,:,1]<85)
   body &= (X>=xx0)&(X<xx1)&(Y>=yy0)&(Y<yy1)
   body=cv2.morphologyEx(body.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
   nn,ll,ss,cc=cv2.connectedComponentsWithStats(body)
   if nn>1:
    inds=np.arange(1,nn);scores=[]
    for ii in inds:
     # Reward appearance-supported connected body adjacent/below label.
     pix=(ll==ii); overlap=np.count_nonzero(pix&m)
     scores.append(overlap+min(ss[ii,4],1000)*.02)
    chosen=inds[np.argmax(scores)];body=ll==chosen
   by,bx=np.where(body)
  if len(by):
   bottom=float(np.quantile(by,.99)); use=(by>=bottom-4); base_x=float(np.median(bx[use])); bmin=float(by.min());bmax=float(by.max())
  else:base_x,bottom,bmin,bmax=cx,float(y1),float(y0),float(y1)
  # centroid uv, chromatic bbox, body bottom xy, color count, body bbox height.
  out[k]=[cx,cy,x0,y0,x1,y1,base_x,bottom,len(xx),bmin,bmax,len(by)]
  details.append({'color_area':int(len(xx)),'color_bbox':[x0,y0,x1,y1]})
 return out,details

def shapes(rgb,method='hsv'):
 """Full local appearance component/PCA; supports upright-vs-lying comparisons."""
 f,_=extract(rgb,method); masks=color_masks(rgb,method);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);Y,X=np.indices(hsv.shape[:2]);out=np.full((3,12),np.nan)
 for k,a in enumerate(f):
  if not np.isfinite(a).all():continue
  cx,cy=a[:2];local=(abs(X-cx)<75)&(abs(Y-cy)<80)&(Y<140)
  if k==2:body=masks[k]
  elif k==1:body=(hsv[:,:,2]<185)|masks[k]
  else:body=((hsv[:,:,2]<211)&(hsv[:,:,1]<90))|masks[k]
  body=cv2.morphologyEx((body&local).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
  n,l,s,c=cv2.connectedComponentsWithStats(body)
  if n<2:continue
  scores=[np.count_nonzero((l==j)&masks[k]) for j in range(1,n)];j=1+int(np.argmax(scores));yy,xx=np.where(l==j)
  p=np.stack([xx,yy],1).astype(float);center=p.mean(0);cov=np.cov(p,rowvar=False);ev,vec=np.linalg.eigh(cov);v=vec[:,-1];cos2=v[0]**2-v[1]**2;sin2=2*v[0]*v[1]
  x,y,w,hh,area=s[j]
  out[k]=[center[0],center[1],x,y,x+w-1,y+hh-1,w,hh,cos2,sin2,ev[-1],ev[0]]
 return out

def extract_with_fallback(rgb,method='hsv'):
 """Normal source geometry plus conservative full-frame lower-border identity.

 The rare fallback is an appearance/mode cue. Its body base is not calibrated
 object geometry: the only source example is partly clipped next to a discarded
 gold bottle. Use a separately fitted low-support segment branch.
 """
 f,details=extract(rgb,method)
 masks=color_masks(rgb,method,roi_bottom=rgb.shape[0]);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
 for k in range(3):
  if np.isfinite(f[k]).all():
   details[k]['source_mode']='tabletop';continue
  m=masks[k].copy();m[:140]=False
  n,l,s,c=cv2.connectedComponentsWithStats(m.astype('uint8'))
  candidates=[j for j in range(1,n) if s[j,4]>=20]
  if not candidates:continue
  main=max(candidates,key=lambda j:s[j,4]);mx,my=c[main]
  selected=[j for j in range(1,n) if s[j,4]>=5 and abs(c[j,0]-mx)<20 and abs(c[j,1]-my)<45]
  # Red has one cap and one separated label fragment in the available example.
  # Two fragments reject a lone small robot insignia or stray saturated pixels.
  if k==1 and len(selected)<2:continue
  support=np.isin(l,selected);yy,xx=np.where(support)
  if not len(xx):continue
  cx,cy=float(xx.mean()),float(yy.mean());x0,x1,y0,y1=int(xx.min()),int(xx.max()),int(yy.min()),int(yy.max())
  Y,X=np.indices(m.shape)
  body=(hsv[:,:,2]<195)&(X>=max(0,x0-6))&(X<=min(rgb.shape[1]-1,x1+6))&(Y>=max(140,y0-6))&(Y<=min(rgb.shape[0]-1,y1+8))
  by,bx=np.where(body)
  if len(by):
   bottom=float(np.quantile(by,.99));base_x=float(np.median(bx[by>=bottom-4]));bmin=float(by.min());bmax=float(by.max())
  else:base_x,bottom,bmin,bmax=cx,float(y1),float(y0),float(y1)
  f[k]=[cx,cy,x0,y0,x1,y1,base_x,bottom,len(xx),bmin,bmax,len(by)]
  details[k]={'source_mode':'lower_border','color_area':len(xx),'color_bbox':[x0,y0,x1,y1],'fragment_count':len(selected),'geometry_reliability':'One clipped FIT source; adjacent object can contaminate body base. Identity/mode evidence, not calibrated general lower-image geometry.'}
 return f,details
