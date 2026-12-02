"""Source-image-validated rigid object geometry for complete adapted trajectories."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from policy import Features, rotation_matrix, pickup_prediction


def project(model,points):
    points=np.atleast_2d(points)
    values=np.column_stack([(points-model['origin'])/model['scale'],np.ones(len(points))])@model['matrix'].T
    return values[:,:2]/values[:,2:3]*model['pixel_scale']+model['pixel_origin']


def backproject_plane(model,pixel):
    uv=(np.asarray(pixel)-model['pixel_origin'])/model['pixel_scale']
    z=(model['plane_z']-model['origin'][2])/model['scale']
    equations=np.asarray([model['matrix'][0]-uv[0]*model['matrix'][2],model['matrix'][1]-uv[1]*model['matrix'][2]])
    xy=np.linalg.solve(equations[:,:2],-equations[:,2]*z-equations[:,3])
    return np.r_[xy*model['scale']+model['origin'][:2],model['plane_z']]


def fit_visible_tip_camera(training,parameters,configuration,annotations,annotation_map):
    extractor=Features(configuration,parameters)
    poses=[];rotations=[];pixels=[];modes=[];plane=[];landmarks=[]
    for reference,record in enumerate(training):
        arm=record['arm'];label=annotation_map.get(record['id']);initial_tip=extractor.extract(record['head'][0])['peg']['tip_xy']
        apex_tip=None if label is None or not annotations else annotations.get('apex_object_tip_xy',[None]*len(annotation_map))[label]
        contact_row=int(np.argmin(record['states'][:int(record['boundaries'][1])+1,arm+2]))
        for row,pixel,is_plane in [(contact_row,initial_tip,True),(int(record['boundaries'][2]),apex_tip,False)]:
            if pixel is None:
                continue
            poses.append(record['states'][row,arm:arm+3]);rotations.append(rotation_matrix(record['states'][row,arm+3:arm+7]))
            pixels.append(pixel);modes.append(0 if arm==0 else 1);plane.append(is_plane)
            landmarks.append({'id':record['id'],'row':int(row),'source_pixel_tip':pixel,'measured_pose':record['states'][row].tolist(),'table_plane':is_plane})
    poses=np.asarray(poses);rotations=np.asarray(rotations);pixels=np.asarray(pixels);modes=np.asarray(modes);plane=np.asarray(plane)
    origin=np.asarray([-.1,0.,.2]);scale=.2;pixel_origin=np.asarray([160.,120.]);pixel_scale=np.asarray([160.,120.])
    seed=parameters['grasp_tool_offsets'];points=poses-np.einsum('nij,nj->ni',rotations,seed[modes])
    design=np.column_stack([(points-origin)/scale,np.ones(len(points))])
    initial=np.linalg.lstsq(design,(pixels-pixel_origin)/pixel_scale,rcond=None)[0].T
    start=np.r_[initial.ravel(),np.zeros(3),seed.ravel(),np.mean(points[plane,2])]
    def residual(values):
        matrix=np.vstack([values[:8].reshape(2,4),np.r_[values[8:11],1.]])
        offsets=values[11:17].reshape(2,3);z=values[17]
        points=poses-np.einsum('nij,nj->ni',rotations,offsets[modes])
        rays=np.column_stack([(points-origin)/scale,np.ones(len(points))])@matrix.T
        prediction=rays[:,:2]/rays[:,2:3]
        return np.r_[(prediction-(pixels-pixel_origin)/pixel_scale).ravel(),2.0*(points[plane,2]-z),.001*(offsets-seed).ravel()]
    result=least_squares(residual,start,x_scale='jac',loss='soft_l1',f_scale=.02,max_nfev=500)
    if not result.success:
        raise ValueError("Source camera optimization did not converge")
    values=result.x
    model={'matrix':np.vstack([values[:8].reshape(2,4),np.r_[values[8:11],1.]]),'origin':origin,'scale':np.asarray(scale),
           'pixel_origin':pixel_origin,'pixel_scale':pixel_scale,'plane_z':np.asarray(values[17]),'mean_tip_offsets':values[11:17].reshape(2,3)}
    return model,{'landmarks':landmarks,'native_optimizer_success':bool(result.success),'cost':float(result.cost),
                  'optimality':float(result.optimality),'jacobian_condition':float(np.linalg.cond(result.jac)),
                  'scene_plane_z':float(model['plane_z']),'scope':'One source-derived perspective camera and two rigid local tip offsets, fitted to measured EE poses and actual initial/apex pixel tips. Source initial free tips share the observed tabletop plane. Held-out landmarks never enter this fit.'}


def body_points(actions,arm,offset):
    rotations=np.asarray([rotation_matrix(q) for q in actions[:,arm+3:arm+7]])
    return actions[:,arm:arm+3]-np.einsum('nij,j->ni',rotations,offset)


def source_attachment(parameters,reference,record,camera,extractor):
    arm=record['arm'];mode=0 if arm==0 else 1;feature=parameters['initial_features'][reference]
    initial_tip=extractor.extract(record['head'][0])['peg']['tip_xy']
    object_origin=backproject_plane(camera,initial_tip)
    contact_action=int(np.argmin(record['actions'][:int(record['boundaries'][1])+1,arm+2]))
    contact_state=int(np.argmin(record['states'][:int(record['boundaries'][1])+1,arm+2]))
    target_offset=rotation_matrix(record['actions'][contact_action,arm+3:arm+7]).T@(record['actions'][contact_action,arm:arm+3]-object_origin)
    state_offset=rotation_matrix(record['states'][contact_state,arm+3:arm+7]).T@(record['states'][contact_state,arm:arm+3]-object_origin)
    return object_origin,target_offset,state_offset


def fit_source_geometry(training,parameters,configuration,annotations,annotation_map):
    extractor=Features(configuration,parameters)
    camera={key[len("camera_"):]:value for key,value in parameters.items() if key.startswith("camera_")}
    if camera:
        camera_report={'scope':'Perspective camera fitted within this training partition to observed source tips and measured EE poses.',
                       'scene_plane_z':float(camera['plane_z'])}
    else:
        camera,camera_report=fit_visible_tip_camera(training,parameters,configuration,annotations,annotation_map)
    attachments=[];cloud={0:[],8:[]};source_rows=[]
    for reference,record in enumerate(training):
        origin,target_offset,state_offset=source_attachment(parameters,reference,record,camera,extractor)
        attachments.append((origin,target_offset,state_offset))
        arm=record['arm'];first=extractor.extract(record['head'][0]);label=annotation_map.get(record['id'])
        initial_tip=np.asarray(first['peg']['tip_xy'])
        tip=None if label is None or not annotations else annotations.get('apex_object_tip_xy',[None]*len(annotation_map))[label]
        apex=int(record['boundaries'][2]);release=record['release']
        values=record['actions'];socket=body_points(values[release:release+1],arm,target_offset)[0]
        critical=body_points(values[apex:release+1],arm,target_offset)-socket
        cloud[arm].extend(critical.tolist())
        source_rows.append({'id':record['id'],'arm':arm,'object_origin':origin.tolist(),'target_local_attachment':target_offset.tolist(),
                            'measured_local_attachment':state_offset.tolist(),'socket_reference_at_first_opening':socket.tolist(),
                            'visible_apex_label':tip})
    models={arm:{kind:camera for kind in ('target','measured')} for arm in (0,8)}
    conditions=camera_report
    return {'models':models,'attachments':attachments,'cloud':{arm:cKDTree(np.asarray(values)) for arm,values in cloud.items()},
            'source_rows':source_rows,'conditions':conditions}


def evaluate_adapted_geometry(record,training,parameters,configuration,geometry,reference,plans,initial_feature,annotation_index,annotations):
    arm=record['arm'];source=training[reference];origin,offset,state_offset=geometry['attachments'][reference]
    model=geometry['models'][arm]['target'];g=int(parameters['contact_action_rows'][reference]);source_start=0 if reference==0 else int(parameters['episode_ends'][reference-1])
    source_grasp=parameters['actions'][source_start+g]
    chosen_grasp_rotation=rotation_matrix(parameters['acquisition_quaternions'][reference])
    new_relative=np.asarray(initial_feature['peg']['xy'])-initial_feature['fixture']['xy']
    source_relative=parameters['initial_features'][reference]
    canonical=parameters['fixture_canonical_xy']
    source_tip=parameters['initial_tip_features'][reference]
    current_tip=np.asarray(initial_feature['peg']['tip_xy'])-initial_feature['fixture']['xy']
    displacement=backproject_plane(model,current_tip+canonical)-backproject_plane(model,source_tip+canonical)
    actual_closure=plans[0][g]
    closure_point=body_points(actual_closure[None],arm,offset)[0]
    closure_projected=project(model,closure_point)[0]
    initial_tip=np.asarray(initial_feature['peg']['tip_xy'])
    closure_error=float(np.linalg.norm(closure_projected-initial_tip))
    grasp_offset_residual=actual_closure[arm:arm+3]-source_grasp[arm:arm+3]-displacement
    acquisition=int(parameters['acquisition_rows'][reference]);acquisition_end=int(parameters['boundaries'][reference,1])
    contact_window_delta=plans[0][acquisition:acquisition_end+1,arm:arm+3]-source['actions'][acquisition:acquisition_end+1,arm:arm+3]-displacement
    socket=body_points(source['actions'][source['release']:source['release']+1],arm,offset)[0]
    critical=plans[2];critical_body=body_points(critical,arm,offset);critical_relative=critical_body-socket
    distance,_=geometry['cloud'][arm].query(critical_relative)
    rotations=np.asarray([rotation_matrix(q) for q in critical[:,arm+3:arm+7]])
    axes=np.einsum('nij,j->ni',rotations,chosen_grasp_rotation.T@np.asarray([0.,0.,1.]))
    tilt=np.degrees(np.arccos(np.clip(axes[:,2],-1,1)))
    openings=np.flatnonzero(critical[:,arm+7]>configuration['release_threshold']);opening=int(openings[0]);source_open=source['release'];source_action=source['actions'][source_open]
    opening_body=critical_body[opening]
    source_apex=int(source['boundaries'][2]);expected_open=source_open-source_apex
    projected=project(model,critical_body)
    cross=[]
    for stage in (1,2,3):
        entry=int(record['boundaries'][stage]);measured=body_points(record['states'][entry:entry+1],arm,offset)[0]
        first=body_points(plans[stage][:1],arm,offset)[0];previous=body_points(plans[stage-1][-1:],arm,offset)[0]
        cross.append({'stage':stage,'command_object_boundary_gap_m':float(np.linalg.norm(first-previous)),
                      'separate_command_to_current_measured_object_lead_m':float(np.linalg.norm(first-measured)),
                      'attachment_local_offset_unchanged':True})
    # Held-out marker geometry uses observed future poses only as scoring truth.
    # It is never passed to source/reference selection or to predict().
    heldout_apex=None
    if annotation_index is not None and annotations.get('apex_object_tip_xy',[None]*len(annotations['episode_ids']))[annotation_index] is not None:
        tip=np.asarray(annotations['apex_object_tip_xy'][annotation_index]);mode=0 if arm==0 else 1
        target_origin=backproject_plane(geometry['models'][arm]['measured'],initial_tip)
        apex=int(record['boundaries'][2]);heldout_apex={}
        for kind,values in [('target',record['actions']),('measured',record['states'])]:
            contact=int(np.argmin(values[:int(record['boundaries'][1])+1,arm+2]))
            rg=rotation_matrix(values[contact,arm+3:arm+7]);attachment=rg.T@(values[contact,arm:arm+3]-target_origin)
            point=body_points(values[apex:apex+1],arm,attachment)[0];prediction=project(geometry['models'][arm][kind],point)[0]
            heldout_apex[kind]={'predicted_tip_px':prediction.tolist(),'observed_tip_px':tip.tolist(),'error_px':float(np.linalg.norm(prediction-tip))}
    row={'id':record['id'],'reference_id':source['id'],'arm':arm,'actual_selected_grasp_quaternion':source_grasp[arm+3:arm+7].tolist(),
         'actual_closure_projected_tip_px':closure_projected.tolist(),'current_source_object_tip_px':initial_tip.tolist(),'actual_pickup_pixel_error':closure_error,
         'grasp_translation_residual_m':float(np.linalg.norm(grasp_offset_residual)),
         'acquisition_window_source_translation_max_error_m':float(np.max(np.linalg.norm(contact_window_delta,axis=1))),
         'source_acquisition_window':[acquisition,acquisition_end], 'preserved_local_object_attachment':offset.tolist(),
         'heldout_visible_apex_reprojection':heldout_apex,'critical_rows':len(critical),'critical_object_to_socket_nearest_source_distance_m':distance.tolist(),
         'attachment_reference_applicable_mask':(np.arange(len(critical))<=opening).tolist(),
         'post_opening_object_state':'unknown until independently observed over fixture',
         'critical_object_axis_tilt_deg':tilt.tolist(),'critical_projected_tip_px':projected.tolist(),
         'first_opening_row_within_skill':opening,'source_first_opening_row_within_skill':expected_open,
         'first_opening_object_to_source_socket_error_m':float(np.linalg.norm(opening_body-socket)),
         'complete_critical_source_object_geometry_max_error_m':float(np.max(np.linalg.norm(critical_body-body_points(source['actions'][source_apex:source_apex+len(critical)],arm,offset),axis=1))),
         'first_opening_target_error_m':float(np.linalg.norm(critical[opening,arm:arm+3]-source_action[arm:arm+3])),
         'first_opening_lateral_socket_error_px':float(abs(projected[opening,0]-initial_feature['fixture']['xy'][0])),
         'source_supported_first_opening_gripper':float(critical[opening,arm+7]),'cross_skill':cross}
    assert row['grasp_translation_residual_m']<1e-6
    assert row['acquisition_window_source_translation_max_error_m']<1e-6
    assert row['first_opening_object_to_source_socket_error_m']<1e-6
    assert opening==expected_open
    assert row['complete_critical_source_object_geometry_max_error_m']<1e-6
    return row,{'object_to_socket':critical_relative,'object_axis':axes,'projected_tip':projected,'opening_row':opening,
                'attachment_valid_mask':np.arange(len(critical))<=opening}
