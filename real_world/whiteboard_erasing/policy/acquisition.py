"""Free-body acquisition geometry, fitted separately from held-tool projections.

Only the supplied source demonstrations enter fitting. Episode exclusion applies
both to model comparison and to outer validation. Translation preserves each
retrieved grasp's complete orientation, gripper timing and relative approach.
"""
import numpy as np


def _fit(points, poses, arms, kind):
    models=[]
    for arm in (0,1):
        mask=arms==arm if kind=='per_arm_affine' else np.ones(len(arms),bool)
        x=points[mask];y=poses[mask]
        columns=x if kind=='per_arm_affine' else np.c_[x,arms[mask]]
        mean=columns.mean(0);scale=np.maximum(columns.std(0),1e-8)
        design=np.c_[np.ones(len(x)),(columns-mean)/scale]
        beta=np.linalg.lstsq(design,y,rcond=None)[0]
        jacobian=(beta[1:3]/scale[:2,None]).T
        models.append({'jacobian_xy_m_per_px':jacobian.tolist(),
            'intercept_xy_m':(beta[0]-mean@ (beta[1:]/scale[:,None])).tolist(),
            'arm_offset_xy_m':(beta[3]/scale[2]).tolist() if kind!='per_arm_affine' else [0.,0.],
            'standardized_condition_number':float(np.linalg.cond(design)),
            'pixel_inverse_condition_number':float(np.linalg.cond(jacobian)),
            'source_points':x.tolist()})
    return models


def _predict(models,point,arm):
    m=models[arm]
    return np.asarray(m['intercept_xy_m'])+np.asarray(m['jacobian_xy_m_per_px'])@point+arm*np.asarray(m['arm_offset_xy_m'])


def fit_acquisition_model(extracted,records,config):
    samples=[]
    for episode,record in zip(extracted,records):
        for stage in record['stages']:
            reference=stage['acquisition_reference']
            if reference['status']!='supported_full_body_goal':continue
            arm=stage['arm'];lo=stage['closed_start'];hi=stage['acquire_stop']
            t=lo+int(np.argmin(episode['actions'][lo:hi,8*arm+2]))
            sample={'episode_id':record['id'],'stage':stage['index'],'arm':arm,
                'body_xy':reference['goal_xy'],'grasp_row':t,
                'grasp_action':episode['actions'][t,8*arm:8*arm+8].tolist(),
                'grasp_measured':episode['states'][t,8*arm:8*arm+8].tolist(),
                'source_body_size':reference['goal_body']['size']}
            samples.append(sample);stage['acquisition_grasp_sample']=sample
    p=np.array([s['body_xy'] for s in samples]);y=np.array([s['grasp_action'][:2] for s in samples]);arms=np.array([s['arm'] for s in samples]);ids=np.array([s['episode_id'] for s in samples])
    comparison=[]
    for kind in ('per_arm_affine','shared_affine'):
        errors=[];rows=[]
        for identity in sorted(set(ids)):
            train=ids!=identity;models=_fit(p[train],y[train],arms[train],kind)
            for i in np.flatnonzero(~train):
                error=float(np.linalg.norm(_predict(models,p[i],int(arms[i]))-y[i]));errors.append(error)
                rows.append({'episode_id':str(identity),'stage':samples[i]['stage'],'error_m':error})
        comparison.append({'method':kind,'mean_error_m':float(np.mean(errors)),
            'median_error_m':float(np.median(errors)),'p90_error_m':float(np.quantile(errors,.9)),
            'max_error_m':float(max(errors)),'source_excluded_rows':rows})
    winner=min(comparison,key=lambda row:(row['mean_error_m'],row['method']))['method']
    models=_fit(p,y,arms,winner)
    for arm,model in enumerate(models):
        indices=np.flatnonzero(arms==arm);points=p[indices]
        distance=[]
        for i in indices:
            candidate=(arms==arm)&(ids!=ids[i]);distance.append(float(np.min(np.linalg.norm(p[candidate]-p[i],axis=1))))
        model['source_points']=points.tolist()
        model['leave_episode_out_nearest_max_px']=max(distance)
        model['leave_episode_out_nearest_median_px']=float(np.median(distance))
        model['pixel_min']=points.min(0).tolist();model['pixel_max']=points.max(0).tolist()
        model['observed_grasp_action_xyz_min']=np.array([samples[i]['grasp_action'][:3] for i in indices]).min(0).tolist()
        model['observed_grasp_action_xyz_max']=np.array([samples[i]['grasp_action'][:3] for i in indices]).max(0).tolist()
        residuals=np.array([y[i]-_predict(models,p[i],arm) for i in indices])
        model['observed_grasp_offset_xy_m']=residuals.tolist()
        model['observed_grasp_offset_min_xy_m']=residuals.min(0).tolist()
        model['observed_grasp_offset_max_xy_m']=residuals.max(0).tolist()
    config['acquisition_geometry']={'body_center_resolution_px':0.5,'method':winner,'models':models,'samples':samples,'model_comparison':comparison,
        'selection':'Lowest leave-entire-episode-out mean planar grasp-position error among affine models. Outer validation refits this selection on its training episodes only.',
        'scope':'The full-body centroid to free-body grasp XY relation is independent of the held-proxy board projection. Z, quaternion, gripper and source timing remain unchanged. Empirical position error is grasp-style variation plus measurement error, not a physical success probability.'}
    config['acquisition_metric_rule']='Translate the demonstrated acquisition XY by the separately fitted full-body displacement. Preserve source Z/SO3/grip/time; preserve its translated approach through closure and lift; join continuously to the existing source-relative ink contact plan.'


def acquisition_displacement(config,arm,current_xy,source_xy):
    if current_xy is None or 'acquisition_geometry' not in config:return np.zeros(2)
    return np.asarray(config['acquisition_geometry']['models'][arm]['jacobian_xy_m_per_px'])@(np.asarray(current_xy)-np.asarray(source_xy))


def acquisition_support(config,arm,body):
    if body is None:return {'supported':False,'reason':'missing_current_full_body'}
    model=config.get('acquisition_geometry',{}).get('models',[{},{}])[arm]
    if not model:return {'supported':False,'reason':'no_source_geometry'}
    point=np.asarray(body['xy']);points=np.asarray(model['source_points']);distance=float(np.min(np.linalg.norm(points-point,axis=1)))
    bound=float(model['leave_episode_out_nearest_max_px'])
    outside=np.maximum(np.asarray(model['pixel_min'])-point,0)+np.maximum(point-np.asarray(model['pixel_max']),0)
    resolution=float(config.get('acquisition_geometry',{}).get('body_center_resolution_px',.5))
    interval_distance=float(np.min(np.linalg.norm(np.maximum(np.abs(points-point)-2*resolution,0),axis=1)))
    supported=bool(interval_distance<=bound+1e-9 and np.linalg.norm(np.maximum(outside-resolution,0))<=bound+1e-9)
    return {'supported':supported,'reason':'source_neighborhood' if supported else 'outside_source_neighborhood',
        'nearest_source_body_px':distance,'nearest_source_body_interval_distance_px':interval_distance,'body_center_resolution_px':resolution,'source_excluded_neighborhood_bound_px':bound,'outside_pixel_box_px':outside.tolist()}


def fitted_grasp_reference(config,arm,body_xy):
    """Empirical mean grasp reference; it is not a measured object centre."""
    return _predict(config['acquisition_geometry']['models'],np.asarray(body_xy),arm)
