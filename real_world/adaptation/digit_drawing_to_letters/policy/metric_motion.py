"""Translate the true-size common-plane trace into supported drawing space."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog

def project(x,H):
 p=np.c_[x,np.ones(len(x))]@H.T;return p[:,:2]/p[:,2,None]
def place(paths,cal):
 source=[project(np.asarray(p['xy'],float)+[174,76],cal['pixel_to_metric']) for p in paths];allxy=np.concatenate(source);center=(allxy.min(0)+allxy.max(0))/2;relative=allxy-center
 equations=np.concatenate([ConvexHull(cal['paper_polygon']).equations,ConvexHull(cal['motion_hull']).equations]);A=equations[:,:2];rhs=-equations[:,2]-np.max(relative@A.T,axis=0)
 # Maximise the minimum margin inside the demonstrated convex contact domain.
 # There is no scale parameter in this feasibility/translation problem.
 solution=linprog([0.,0.,-1.],A_ub=np.c_[A,np.ones(len(A))],b_ub=rhs,bounds=[(None,None),(None,None),(None,None)],method='highs')
 supported=bool(solution.success and solution.x[2]>=-1e-9)
 translation=(solution.x[:2] if supported else cal['target_center'])-center
 output=[p+translation for p in source]
 def length(points):return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
 plane=cal.get('contact_plane',np.zeros(3));spatial=lambda points:np.c_[points,points@plane[:2]+plane[2]]
 extent=np.ptp(allxy,axis=0);out=np.concatenate(output);oe=np.ptp(out,axis=0)
 evidence={'supported_placement':supported,'placement':'translation only; no scale, rotation, bbox size or clipping','human_plane_extent_xy_m':extent.tolist(),'issued_target_extent_xy_m':oe.tolist(),'human_plane_path_length_m':sum(length(p) for p in source),'target_path_length_m':sum(length(p) for p in output),'human_plane_3d_path_length_m':sum(length(spatial(p)) for p in source),'target_plane_3d_path_length_m':sum(length(spatial(p)) for p in output),'translation_xy_m':translation.tolist(),'human_aspect_x_over_y':float(extent[0]/extent[1]) if extent[1] else None,'target_aspect_x_over_y':float(oe[0]/oe[1]) if oe[1] else None,'minimum_supported_domain_margin_m':float(solution.x[2]) if solution.success else None,'reach_scope':'Inside observed paper and convex interpolation hull of source measured corrected contact positions; not a hardware reachability test'}
 return output,evidence
