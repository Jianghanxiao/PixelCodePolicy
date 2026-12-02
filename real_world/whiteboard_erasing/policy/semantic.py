"""Classical lettering/planar correspondence for the demonstrated green eraser."""
import cv2
import hashlib
from collections import OrderedDict
import numpy as np
cv2.setNumThreads(2)
_descriptor_cache = OrderedDict()


class ToolMatcher:
    def __init__(self, template, options=None):
        self.template=np.asarray(template,dtype=np.uint8)
        self.options=options or {}
        self.sift=cv2.SIFT_create(contrastThreshold=.01,edgeThreshold=12)
        self.keypoints,self.descriptors=self.sift.detectAndCompute(cv2.cvtColor(self.template,cv2.COLOR_RGB2GRAY),None)
        if self.descriptors is None or len(self.keypoints)<8:
            raise ValueError('The observed tool reference has insufficient texture')
        self.matcher=cv2.BFMatcher()

    def describe(self,rgb):
        gray=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2GRAY)
        key=hashlib.sha256(gray[25:220,75:250].tobytes()).digest()
        if key in _descriptor_cache:
            _descriptor_cache.move_to_end(key)
            return _descriptor_cache[key]
        keypoints,descriptors=self.sift.detectAndCompute(gray[25:220,75:250],None)
        points=np.asarray([[keypoint.pt[0]+75,keypoint.pt[1]+25] for keypoint in keypoints],dtype=np.float32).reshape(-1,2)
        result=points,descriptors
        _descriptor_cache[key]=result
        if len(_descriptor_cache)>1024:_descriptor_cache.popitem(last=False)
        return result

    def observe(self,rgb,described=None):
        image=np.asarray(rgb,dtype=np.uint8)
        points,descriptors=self.describe(image) if described is None else described
        result={'verified':False,'matches':0,'inliers':0,'confidence':0.0,'quad':None,
                'identity_evidence':'source tool lettering and planar keypoint correspondence'}
        if descriptors is None or len(descriptors)<2:return result
        matches=[first for first,second in self.matcher.knnMatch(self.descriptors,descriptors,k=2)
                 if first.distance<.72*second.distance]
        result['matches']=len(matches)
        if len(matches)<4:return result
        source=np.float32([self.keypoints[match.queryIdx].pt for match in matches])
        target=np.float32([points[match.trainIdx] for match in matches])
        homography,mask=cv2.findHomography(source,target,cv2.RANSAC,3)
        if homography is None:return result
        height,width=self.template.shape[:2]
        quad=cv2.perspectiveTransform(np.float32([[[0,0],[width,0],[width,height],[0,height]]]),homography)[0]
        inliers=int(mask.sum());area=abs(float(cv2.contourArea(quad)))
        valid_geometry=(cv2.isContourConvex(quad) and 500<area<25000
                        and np.all(quad[:,0]>-15) and np.all(quad[:,0]<335)
                        and np.all(quad[:,1]>-15) and np.all(quad[:,1]<255))
        if not valid_geometry:return result
        region=np.zeros(image.shape[:2],np.uint8);cv2.fillConvexPoly(region,np.rint(quad).astype(int),1)
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
        green=((hsv[:,:,0]>=35)&(hsv[:,:,0]<=85)&(hsv[:,:,1]>35))
        green_fraction=float(np.mean(green[region>0]))
        reprojection=cv2.perspectiveTransform(source.reshape(-1,1,2),homography).reshape(-1,2)
        error=np.linalg.norm(reprojection-target,axis=1)[mask.ravel()>0]
        confidence=float(inliers/len(matches)*min(1,inliers/20)*green_fraction)
        result.update(inliers=inliers,quad=quad.tolist(),green_fraction=green_fraction,
                      reprojection_error_px=float(np.median(error)),confidence=confidence,
                      verified=bool(inliers>=8 and green_fraction>.45),
                      center=quad.mean(axis=0).tolist(),area_px=area)
        return result

    def observe_views(self,views,described=None):
        return {name:self.observe(image,None if described is None else described[name]) for name,image in views.items() if name in ('wrist_1','wrist_2')}


def choose_template(extracted):
    """Choose a large visible filled object at a demonstrated closed-grasp interval."""
    for episode in extracted:
        labels=episode['holders']
        for arm in (0,1):
            rows=episode['sample_rows'][labels[episode['sample_rows']]==arm]
            if not len(rows):continue
            heights=episode['actions'][rows,8*arm+2]
            selected=rows[np.argsort(heights)[:max(1,len(rows)//3)]]
            row=int(selected[len(selected)//2])
            candidates=[]
            for camera in ('wrist_1','wrist_2'):
                image=episode['view_frames'][camera][row]
                hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
                mask=((hsv[:,:,0]>=35)&(hsv[:,:,0]<=85)&(hsv[:,:,1]>50)&(hsv[:,:,2]>40)).astype(np.uint8)
                mask[:30]=0;mask[215:]=0;mask[:,:80]=0;mask[:,240:]=0
                count,labels_image,components,centers=cv2.connectedComponentsWithStats(mask)
                for index in range(1,count):
                    x,y,width,height,area=components[index]
                    if area>600 and width>25 and height>45 and area/(width*height)>.5:
                        crop=image[max(0,y-2):min(240,y+height+2),max(0,x-2):min(320,x+width+2)].copy()
                        candidates.append((int(area),crop,{'episode_id':episode['record']['id'],'row':row,'camera':camera,
                                                         'bbox':[int(x),int(y),int(width),int(height)],'arm':arm}))
            if candidates:
                _,crop,source=max(candidates,key=lambda item:item[0])
                return crop,source
    raise ValueError('No independently textured observed tool reference was found')


def fit_held_support(observations):
    areas=np.asarray([item['area_px'] for item in observations],dtype=float)
    centers=np.asarray([item['center'] for item in observations],dtype=float)
    quads=np.asarray([item['quad'] for item in observations],dtype=float)
    axes=quads[:,3]-quads[:,0]
    angles=np.arctan2(axes[:,1],axes[:,0])
    center_angle=float(np.arctan2(np.sin(angles).mean(),np.cos(angles).mean()))
    deviations=np.abs(np.angle(np.exp(1j*(angles-center_angle))))
    median=float(np.median(areas));mad=float(np.median(np.abs(areas-median)))
    center=np.median(centers,axis=0);spread=np.median(np.abs(centers-center),axis=0)
    return {'area_min':max(500,median-3*1.4826*mad),'area_max':median+3*1.4826*mad,
            'center_min':(center-3*1.4826*spread).tolist(),'center_max':(center+3*1.4826*spread).tolist(),
            'axis_angle_rad':center_angle,'axis_angle_deviation_rad':float(np.median(deviations)+3*1.4826*np.median(np.abs(deviations-np.median(deviations))))}


def held_geometry_compatible(evidence,support):
    if not evidence.get('verified'):return False
    center=np.asarray(evidence['center']);quad=np.asarray(evidence['quad'])
    axis=quad[3]-quad[0];angle=float(np.arctan2(axis[1],axis[0]))
    deviation=abs(float(np.angle(np.exp(1j*(angle-support['axis_angle_rad'])))))
    return bool(support['area_min']<=evidence['area_px']<=support['area_max']
                and np.all(center>=support['center_min']) and np.all(center<=support['center_max'])
                and deviation<=support['axis_angle_deviation_rad'])
