"""Localized, illumination-tolerant object identity. No global appearance veto."""
import cv2
import numpy as np

def unit_patch(patch):
    a=np.asarray(patch,dtype=np.float32);a=a-a.mean();return a/max(float(np.linalg.norm(a)),1e-8)

class LocalGeometry:
    def __init__(self,assets,config):
        self.p=assets;self.c=config
        self.effect_detail={name:np.stack([unit_patch(t-cv2.GaussianBlur(t,(0,0),3.)) for t in assets[name]]) for name in ['empty_templates','occupied_templates']}
    def effect_scores(self,patch):
        vector=unit_patch(patch);detail=unit_patch(patch-cv2.GaussianBlur(patch,(0,0),3.))
        return [max(float(np.max(np.sum(self.p[name]*vector,axis=(1,2)))),float(np.max(np.sum(self.effect_detail[name]*detail,axis=(1,2))))) for name in ['empty_templates','occupied_templates']]
    def _matches(self,gray,bank,roi,highpass=False):
        x0,y0,x1,y1=roi;area=np.ascontiguousarray(gray[y0:y1,x0:x1],dtype=np.float32)
        detail=gray-cv2.GaussianBlur(gray,(0,0),3.) if highpass else None
        best=None
        for i,template in enumerate(bank):
            score=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
            if highpass:
                texture=template-cv2.GaussianBlur(template,(0,0),3.)
                shape_score=cv2.matchTemplate(detail[y0:y1,x0:x1],texture,cv2.TM_CCOEFF_NORMED)
                np.maximum(score,shape_score,out=score)
            if best is None:best=score
            else:np.maximum(best,score,out=best)
        return best,(x0,y0)
    def extract(self,image):
        image=np.asarray(image)
        if image.shape!=(240,320,3) or image.dtype!=np.uint8:raise ValueError('Current head must be uint8 240x320 RGB')
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float32)
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
        fixturemap,offset=self._matches(gray,self.p['fixture_templates'],self.c['fixture_roi'])
        # A fixture face must agree with its local hole/occupied identity.
        # This rejects rectangular robot links without using scene similarity.
        scan=fixturemap.copy();fixture=np.array([152.,126.]);fs=0.;valid=False
        for _ in range(15):
            _,score,_,fl=cv2.minMaxLoc(scan)
            if score<self.c['fixture_score_min']:break
            x,y=fl;scan[max(0,y-5):y+6,max(0,x-8):x+9]=-1
            xy=np.array(fl,dtype=float)+offset+[13.,-4.];fx,fy=np.rint(xy).astype(int)
            patch=gray[fy-12:fy+10,fx-8:fx+9]
            if patch.shape!=(22,17):continue
            evidence=max(self.effect_scores(patch))
            if evidence>=self.c['effect_score_min']:
                fixture=xy;fs=float(score);valid=True;break
        pegmap,po=self._matches(gray,self.p['peg_templates'],self.c['workspace_roi'],highpass=True);working=pegmap.copy();candidates=[]
        # All strong peaks are identity-checked and separated; distractors cannot
        # be silently replaced by a single favored global-scene match.
        for _ in range(8):
            _,score,_,loc=cv2.minMaxLoc(working)
            if score<self.c['peg_score_min']:break
            x,y=loc;cx=x+po[0]+8;cy=y+po[1]+13
            working[max(0,y-8):y+9,max(0,x-6):x+7]=-1
            if valid and abs(cx-fixture[0])<17 and -10<cy-fixture[1]<25:continue
            patch=gray[cy-13:cy+14,cx-8:cx+9]
            if patch.shape!=(27,17):continue
            hue=hsv[cy-13:cy+14,cx-8:cx+9]
            core=hue[5:22,5:12]
            orange=float(np.mean((core[...,1]>110)&(core[...,0]<45)))
            contrast=float(np.std(patch))
            if orange>self.c['orange_fraction_max'] or contrast<self.c['minimum_std']:continue
            # Fit illumination on the local border, then require a compact
            # upright cylinder silhouette. Shadows/links touching the crop edge
            # cannot count as an actionable peg even if their texture correlates.
            yy,xx=np.mgrid[:27,:17];border=(xx<2)|(xx>14)|(yy<2)|(yy>24)
            design=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
            plane=design@np.linalg.lstsq(design[border],patch[border],rcond=None)[0]
            detail=gray-cv2.GaussianBlur(gray,(0,0),3.)
            local_detail=detail[cy-13:cy+14,cx-8:cx+9]
            masks=[(patch-plane)<-max(.65,.40*contrast),local_detail<-max(.65,.40*float(local_detail.std()))]
            shape_found=False
            for dark in masks:
                count,labels,stats,centers=cv2.connectedComponentsWithStats(dark.astype('uint8'))
                for label in range(1,count):
                    bx,by,bw,bh,area=stats[label]
                    if 40<=area<=195 and 4<=bw<=17 and 11<=bh<=24 and bh/bw>=1.0 and by>=2:
                        pixels=np.column_stack(np.where(labels==label)[::-1]);eigen,axes=np.linalg.eigh(np.cov(pixels.T))
                        if eigen[0]<=0 or eigen[1]/eigen[0]<1.4 or abs(axes[1,-1])<.85:continue
                        center=centers[label]
                        if abs(center[0]-8)<4 and abs(center[1]-13)<6:shape_found=True
            if not shape_found:continue
            # Geometry anchor is the source template's cylinder center/lower tip.
            candidates.append({'xy':[float(cx),float(cy)],'tip_xy':[float(cx),float(cy+7)],'score':float(score),'orange_fraction':orange})
        # Nearby maxima from appearance templates belong to the same object.
        unique=[]
        for candidate in candidates:
            if all(np.linalg.norm(np.array(candidate['xy'])-x['xy'])>8 for x in unique):unique.append(candidate)
        peg=unique[0] if len(unique)==1 else None
        effect='unknown';effect_scores=None
        if valid:
            fx,fy=np.rint(fixture).astype(int);patch=gray[fy-12:fy+10,fx-8:fx+9]
            sat=hsv[fy-12:fy+10,fx-8:fx+9]
            if patch.shape==(22,17) and float(np.std(patch))>=self.c['minimum_std']:
                orange=float(np.mean((sat[...,1]>110)&(sat[...,0]<45)))
                es,os=self.effect_scores(patch)
                effect_scores=[es,os]
                if orange<=self.c['effect_orange_max'] and max(es,os)>=self.c['effect_score_min'] and abs(es-os)>=self.c['effect_margin']:
                    effect='object_over_fixture' if os>es else 'empty_fixture'
        return {'fixture':{'xy':fixture.tolist(),'score':float(fs),'valid':valid},'peg':peg,'candidate_count':len(unique),'candidates':unique,'effect':effect,'effect_scores':effect_scores,'admitted':bool(valid and peg is not None),'appearance_scope':'local identities only; unrelated scene is never a veto'}
