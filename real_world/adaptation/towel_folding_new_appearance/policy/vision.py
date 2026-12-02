"""Classical, fitted head-camera foreground geometry and causal feature memory."""
import cv2
import numpy as np


GEOMETRY_NAMES = ["center_x", "center_y", "width", "height", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y", "area", "axis_x", "axis_y"]


def fit_color(images, method):
    seeds = []
    for image in images:
        height, width = image.shape[:2]
        patch = image[int(height * .40):int(height * .52), int(width * .41):int(width * .53)]
        seeds.append(patch.reshape(-1, 3))
    rgb = np.concatenate(seeds).astype(np.uint8).reshape(1, -1, 3)
    if method == "hsv":
        colors = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        low, q1, q3, high = np.quantile(colors, [.001, .25, .75, .999], axis=0)
        spread = np.maximum(q3 - q1, [2, 6, 5])
        lower = low - 2 * spread
        upper = high + 2 * spread
        lower[1] = max(20., lower[1])
        lower[2] = 0.
        upper[1] = 255.
        return {"method": method, "lower": lower.tolist(), "upper": upper.tolist(), "roi": [.04, .24, .96, .92]}
    colors = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    mean = np.median(colors, axis=0)
    covariance = np.cov(colors.T) + np.eye(3) * 4.
    inverse = np.linalg.inv(covariance)
    distance = np.einsum('ij,jk,ik->i', colors - mean, inverse, colors - mean)
    radius = max(float(np.quantile(distance, .999)) * 2, 16.)
    return {"method": method, "mean": mean.tolist(), "inverse": inverse.tolist(), "radius": radius, "roi": [.04, .24, .96, .92]}


def legacy_extract(image, config):
    if image is None:
        return None
    image = np.asarray(image, dtype=np.uint8)
    height, width = image.shape[:2]
    if config["method"] in ("hsv", "hsv_union"):
        colors = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        gates = config.get("gates", [config])
        mask = np.zeros((height, width), dtype=bool)
        for gate in gates:
            mask |= np.all((colors >= np.asarray(gate["lower"])) & (colors <= np.asarray(gate["upper"])), axis=2)
    else:
        colors = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(float)
        centered = colors - np.asarray(config["mean"])
        distance = np.einsum('...i,ij,...j->...', centered, np.asarray(config["inverse"]), centered)
        mask = distance <= config["radius"]
    x0, y0, x1, y1 = config["roi"]
    roi = np.zeros((height, width), dtype=np.uint8)
    roi[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = 1
    mask = (mask.astype(np.uint8) * roi) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component_mask = (labels == component).astype(np.uint8)
    contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < 9:
        return None
    hull = cv2.convexHull(contour)
    hull_area = max(float(cv2.contourArea(hull)), 1.)
    rect = cv2.minAreaRect(hull)
    points = cv2.boxPoints(rect).astype(float)
    # Sort corners in image coordinates, independently of OpenCV's angle convention.
    order = np.argsort(points[:, 1])
    upper = points[order[:2]][np.argsort(points[order[:2], 0])]
    lower = points[order[2:]][np.argsort(points[order[2:], 0])]
    corners = np.stack([upper[0], upper[1], lower[1], lower[0]])
    axis = corners[1] - corners[0]
    axis /= max(np.linalg.norm(axis), 1e-9)
    center = np.mean(corners, axis=0)
    dimensions = [np.linalg.norm(corners[1] - corners[0]) / width, np.linalg.norm(corners[3] - corners[0]) / height]
    normalized = corners / [width, height]
    geometry = np.r_[center / [width, height], dimensions, normalized.ravel(), area / (width * height), axis]
    purity = float(stats[component, cv2.CC_STAT_AREA]) / max(float(np.count_nonzero(mask)), 1.)
    solidity = area / hull_area
    return {"geometry": geometry, "quality": float(purity * solidity), "purity": purity, "solidity": solidity, "pixels": int(stats[component, cv2.CC_STAT_AREA])}


def design(height, width):
    y,x=np.indices((height,width),dtype=float);x/=width;y/=height
    return np.stack([x*0+1,x,y,x*x,x*y,y*y],-1)


def fit_surface(image, cloth_color):
    """Surface illumination only. No full-scene match and no runtime hue gate."""
    image=np.asarray(image,np.uint8);h,w=image.shape[:2]
    colors=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    seed=np.all((colors>=cloth_color['lower'])&(colors<=cloth_color['upper']),2)
    excluded=cv2.dilate(seed.astype(np.uint8),np.ones((15,15),np.uint8))>0
    yy,xx=np.indices((h,w));table=(xx>w*.18)&(xx<w*.82)&(yy>h*.27)&(yy<h*.9)&~excluded
    lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB).astype(float);basis=design(h,w)
    coefficient=np.linalg.lstsq(basis[table],lab[table],rcond=None)[0]
    residual=lab[table]-basis[table]@coefficient
    scale=np.maximum(np.quantile(abs(residual),.99,axis=0),[8.,2.5,2.5])
    return {'method':'surface_contrast','coefficient':coefficient.tolist(),'scale':scale.tolist(),
        'threshold':2.8,'roi':[.12,.24,.88,.92],'minimum_area':.0015,'minimum_solidity':.56,
        'minimum_fill':.42,'max_circularity':.86,'area_max':.30,
        'minimum_material_occupancy':.72,'maximum_internal_hole_fraction':.12,
        'minimum_contact_coverage':.55,'minimum_fold_coverage':.72,
        'coverage_semantics':'Actual contrasted foreground only; exterior contour is an envelope, never filled material. Interior voids and required contact/fold footprints remain unknown.',
        'learned_background_pixels':int(table.sum()),
        'source':'support initial-frame surface; HSV seed only excludes cloth from the surface fit'}


def material_coverage(material,envelope,landmarks):
    """Measure visible body, grasp footprints and both retained fold corridors.

    A silhouette's empty interior is not material. Small noncritical holes are
    permitted; evidence for the actual grasp/fold regions determines admission.
    All samples are in the currently detected quadrilateral, never a stored
    outline or a hue-dependent mask.
    """
    material=material.astype(np.uint8);envelope=envelope.astype(np.uint8)
    total=max(int(envelope.sum()),1);count=int(material.sum())
    missing=envelope*(1-material);n,labels,stats,_=cv2.connectedComponentsWithStats(missing)
    rim=envelope-cv2.erode(envelope,np.ones((3,3),np.uint8))
    holes=[int(stats[i,cv2.CC_STAT_AREA]) for i in range(1,n) if not np.any((labels==i)&(rim>0))]
    center=np.mean(landmarks,axis=0);minside=min(np.linalg.norm(np.roll(landmarks,-1,axis=0)-landmarks,axis=1))
    contacts=[]
    for point in landmarks:
        direction=center-point;direction/=max(np.linalg.norm(direction),1e-9)
        inner=point+direction*np.clip(minside*.06,2.5,4.)
        xx,yy=np.rint(inner).astype(int);patch=material[max(0,yy-2):yy+3,max(0,xx-2):xx+3]
        contacts.append(float(patch.mean()) if patch.size else 0.)
    def corridor(axis):
        across=np.linspace(.10,.90,33);bands=np.array([.44,.50,.56])
        u,v=np.meshgrid(across,bands) if axis==0 else np.meshgrid(bands,across)
        u=u.ravel();v=v.ravel();c=landmarks
        points=(1-u[:,None])*(1-v[:,None])*c[0]+u[:,None]*(1-v[:,None])*c[1]+u[:,None]*v[:,None]*c[2]+(1-u[:,None])*v[:,None]*c[3]
        pixels=np.rint(points).astype(int);pixels[:,0]=np.clip(pixels[:,0],0,material.shape[1]-1);pixels[:,1]=np.clip(pixels[:,1],0,material.shape[0]-1)
        return float(material[pixels[:,1],pixels[:,0]].mean())
    return {'material_pixels':count,'envelope_pixels':total,'occupancy':float(count/total),
        'largest_internal_hole_fraction':float(max(holes,default=0)/total),'internal_hole_pixels':holes,
        'contact_coverage':contacts,'fold_corridor_coverage':[corridor(0),corridor(1)]}


def _candidates(binary,roi,shape,config,material_support=None):
    h,w=shape[:2]
    observed=np.asarray(binary if material_support is None else material_support,dtype=np.uint8)
    binary=cv2.morphologyEx(binary.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary);results=[]
    rim=roi-cv2.erode(roi,np.ones((3,3),np.uint8))
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA]<config['minimum_area']*h*w:continue
        mask=(labels==i).astype(np.uint8)
        if np.any(mask&rim):continue
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv2.contourArea);outer_area=float(cv2.contourArea(contour))
        envelope=np.zeros((h,w),np.uint8);cv2.drawContours(envelope,[contour],-1,1,cv2.FILLED)
        material=envelope*observed;area=float(material.sum())
        if not config['minimum_area']<=area/(h*w)<=config['area_max']:continue
        hull=cv2.convexHull(contour);hullmask=np.zeros_like(envelope);cv2.drawContours(hullmask,[hull],-1,1,cv2.FILLED);hullarea=max(float(hullmask.sum()),1)
        perimeter=cv2.arcLength(contour,True);circularity=4*np.pi*outer_area/max(perimeter**2,1)
        if circularity>config['max_circularity']:continue
        rect=cv2.minAreaRect(hull);points=cv2.boxPoints(rect).astype(float)
        order=np.argsort(points[:,1]);upper=points[order[:2]][np.argsort(points[order[:2],0])];lower=points[order[2:]][np.argsort(points[order[2:],0])]
        corners=np.stack([upper[0],upper[1],lower[1],lower[0]])
        rectmask=np.zeros_like(envelope);cv2.fillConvexPoly(rectmask,np.rint(points).astype(np.int32),1)
        solidity=area/hullarea;fill=area/max(float(rectmask.sum()),1)
        if solidity<config['minimum_solidity'] or fill<config['minimum_fill']:continue
        dimensions=np.array([np.linalg.norm(corners[1]-corners[0])/w,np.linalg.norm(corners[3]-corners[0])/h])
        if min(dimensions)<.035 or max(dimensions)/min(dimensions)>5.5:continue
        cp=contour[:,0,:].astype(float)
        landmarks=np.array([cp[np.argmin(np.sum(((cp-c)/[w,h])**2,axis=1))] for c in corners])
        if min(np.linalg.norm(np.roll(landmarks,-1,axis=0)-landmarks,axis=1))<5:continue
        # Morphological closing is useful for topology, but cannot invent a
        # contact on a bridged gap: select an actually observed boundary pixel.
        material_contours,_=cv2.findContours(material,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not material_contours:continue
        boundary=np.concatenate([c[:,0,:] for c in material_contours]).astype(float)
        landmarks=np.array([boundary[np.argmin(np.sum(((boundary-point)/[w,h])**2,axis=1))] for point in landmarks])
        coverage=material_coverage(material,envelope,landmarks)
        if coverage['occupancy']<config.get('minimum_material_occupancy',.72):continue
        if coverage['largest_internal_hole_fraction']>config.get('maximum_internal_hole_fraction',.12):continue
        if min(coverage['contact_coverage'])<config.get('minimum_contact_coverage',.55):continue
        if min(coverage['fold_corridor_coverage'])<config.get('minimum_fold_coverage',.72):continue
        axis=corners[1]-corners[0];axis/=max(np.linalg.norm(axis),1e-9)
        geometry=np.r_[np.mean(corners,axis=0)/[w,h],dimensions,(corners/[w,h]).ravel(),area/(h*w),axis]
        results.append({'geometry':geometry,'quality':float(solidity*fill),'purity':1.,'solidity':solidity,
            'pixels':int(area),'landmarks':landmarks/[w,h],'contour':cp/[w,h],
            'mask':material,'material_coverage':coverage,'circularity':float(circularity),'rank':float(area*solidity**4*fill**2),
            'admission':'Actual material occupancy plus contact/fold footprints; hollow envelope is unknown, never filled material; no hue/template admission test'})
    return results


def extract(image,config):
    if config.get('method')!='surface_contrast':return legacy_extract(image,config)
    if image is None:return None
    image=np.asarray(image,np.uint8);h,w=image.shape[:2]
    lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB).astype(float)
    residual=lab-design(h,w)@np.asarray(config['coefficient']);scale=np.asarray(config['scale'])
    roi=np.zeros((h,w),np.uint8);x0,y0,x1,y1=config['roi'];roi[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]=1
    background=(np.linalg.norm(residual/scale,axis=2)<1.5)&(roi>0)
    bias=np.median(residual[background],axis=0) if background.sum()>100 else np.zeros(3)
    foreground=(np.linalg.norm((residual-bias)/scale,axis=2)>config['threshold'])&(roi>0)
    candidates=_candidates(foreground,roi,image.shape,config,foreground)
    # Current-image chroma clusters separate touching, differently colored robot
    # occluders. All hues share the identical geometry and contrast criteria.
    chroma=lab[...,1:]
    if foreground.any():
        seeds,counts=np.unique(np.round(chroma[foreground][::3]/6)*6,axis=0,return_counts=True)
        seeds=seeds[np.argsort(-counts,kind='stable')[:20]]
    else:seeds=[]
    for seed in seeds:
        segment=foreground&(np.linalg.norm(chroma-seed,axis=2)<7.)
        candidates.extend(_candidates(segment,roi,image.shape,config,foreground))
    if not candidates:return None
    for candidate in candidates:
        candidate['appearance_lab']=np.median(lab[candidate['mask']>0],axis=0)
    result=max(candidates,key=lambda d:d['rank'])
    result=dict(result,alternatives=candidates)
    result['foreground_fraction']=float(foreground.mean());result['table_bias_lab']=bias.tolist()
    return result


class FeatureMemory:
    def __init__(self, config):
        self.config = config
        self.geometry = None
        self.initial = None
        self.age = 0
        self.confidence = 0.
        self.pending = None
        self.source = "unobserved"
        self.contradictions = 0
        self.fresh = False
        self.detection = None
        self.initial_detection = None

    def update(self, detection):
        self.age += 1
        self.fresh = False
        if detection is not None and self.initial_detection is not None and 'appearance_lab' in self.initial_detection:
            # Object identity is bootstrapped from the current trial, not the
            # support hue. Avoid swapping a cloth for its tabletop shadow.
            reference=np.asarray(self.initial_detection['appearance_lab'])[1:]
            compatible=[d for d in detection.get('alternatives',[detection]) if np.linalg.norm(np.asarray(d['appearance_lab'])[1:]-reference)<=9.]
            detection=max(compatible,key=lambda d:d['rank']) if compatible else None
        if detection is None or detection["quality"] < self.config["quality_min"]:
            self.source = "historical_occluded" if self.geometry is not None else "unobserved"
            return False
        candidate = np.asarray(detection["geometry"], dtype=float)
        if candidate[12] < self.config["area_min"]:
            self.source = "historical_small_fragment" if self.geometry is not None else "unobserved"
            return False
        if self.geometry is not None:
            shift = float(np.linalg.norm(candidate[:2] - self.geometry[:2]))
            if shift > self.config["max_center_update"]:
                if self.pending is None or np.linalg.norm(candidate[:2] - self.pending[:2]) > self.config["confirmation_distance"]:
                    self.pending = candidate.copy()
                    self.source = "contradiction_pending"
                    self.contradictions += 1
                    return False
                self.source = "corroborated_new_geometry"
            else:
                self.source = "current_detection"
        else:
            self.source = "current_detection"
        self.geometry = candidate.copy()
        self.detection = detection
        if self.initial is None:
            self.initial = candidate.copy()
            self.initial_detection = detection
        self.pending = None
        self.age = 0
        self.confidence = float(detection["quality"])
        self.fresh = True
        return True

    def vector(self, measured):
        xyz = np.asarray(measured)[[0, 1, 2, 8, 9, 10]]
        return np.r_[self.geometry, self.initial, xyz]

    def debug(self):
        return {"source": self.source, "age_decisions": int(self.age), "confidence": self.confidence, "fresh": self.fresh, "contradictions": self.contradictions, "geometry": None if self.geometry is None else self.geometry.tolist()}
