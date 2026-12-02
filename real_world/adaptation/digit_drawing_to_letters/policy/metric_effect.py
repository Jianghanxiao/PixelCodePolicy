"""Current ink effect in the same board-plane metres as the issued target."""
import numpy as np,cv2
from scipy.spatial import cKDTree
from temporal import ink,thin
from calibration_ink import calibration_ink
from metric_motion import project
ROI=(107,176,172,250)
def assess(head,initial,metric_paths,cal):
 if metric_paths is None:return 'unknown',{'reason':'no_committed_target','source':'current_head'}
 raw=calibration_ink(head,ROI);old=cv2.dilate(calibration_ink(initial,ROI),np.ones((3,3),np.uint8));count,labels,stats,_=cv2.connectedComponentsWithStats(raw,8);clean=np.zeros_like(raw);clipped=[]
 for j in range(1,count):
  yy,xx=np.where(labels==j)
  if len(xx)<3 or np.mean(old[yy,xx]>0)>.5:continue
  if np.any(xx==0) or np.any(yy==0) or np.any(xx==raw.shape[1]-1) or np.any(yy==raw.shape[0]-1):clipped.append(int(len(xx)));continue
  clean[yy,xx]=1
 yy,xx=np.where(thin(clean));ev={'source':'current_head','target_geometry':'committed source metric trace at chosen translation','visible_new_ink_pixels':len(xx),'boundary_components':clipped,'scope':'Image/metric evidence only; command completion, pressure and physical success are separate'}
 if not len(xx):return 'unknown',dict(ev,reason='no_unclipped_visible_new_ink')
 measured=project(np.c_[xx+ROI[2],yy+ROI[0]],cal['pixel_to_metric']);target=np.concatenate(metric_paths);a=cKDTree(measured).query(target)[0];b=cKDTree(target).query(measured)[0];distance=float((a.mean()+b.mean())/2);pe=np.ptp(target,axis=0);me=np.ptp(measured,axis=0);bound=float(cal['fit_p95_bound_m']);ev.update(symmetric_metric_chamfer_m=distance,target_extent_xy_m=pe.tolist(),visible_extent_xy_m=me.tolist(),axis_extent_error_m=(me-pe).tolist(),source_fitted_correspondence_p95_bound_m=bound)
 # Calibration residual is evidence uncertainty, not a physical-success quota.
 # Both spatial correspondence and the two metric axes are checked directly.
 contradicted=distance>bound or np.any(abs(me-pe)>2*bound)
 return ('unknown' if clipped else 'contradicted' if contradicted else 'supported'),ev
