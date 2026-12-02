"""Geometry and complete motion equations retained from the original policy."""
import numpy as np

def backproject_plane(model,pixel):
    uv=(np.asarray(pixel)-model['pixel_origin'])/model['pixel_scale']
    z=(model['plane_z']-model['origin'][2])/model['scale']
    equations=np.asarray([model['matrix'][0]-uv[0]*model['matrix'][2],model['matrix'][1]-uv[1]*model['matrix'][2]])
    xy=np.linalg.solve(equations[:,:2],-equations[:,2]*z-equations[:,3])
    return np.r_[xy*model['scale']+model['origin'][:2],model['plane_z']]


def normalize_actions(actions):
    actions = np.asarray(actions, dtype=np.float64).copy()
    for offset in (0, 8):
        quaternion = actions[..., offset + 3:offset + 7]
        norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Unsupported zero orientation quaternion")
        actions[..., offset + 3:offset + 7] = quaternion / norm
        actions[..., offset + 7] = np.clip(actions[..., offset + 7], 0.0, 1.0)
    if not np.isfinite(actions).all():
        raise ValueError("Nonfinite action")
    return actions.astype(np.float32)


def rotation_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion)/np.linalg.norm(quaternion)
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def pickup_prediction(parameters, arm, relative_peg, quaternion=None):
    index = 0 if arm == 0 else 1
    coordinate = (np.asarray(relative_peg)-parameters["calibration_mean"][index])/parameters["calibration_scale"][index]
    position = np.r_[coordinate, 1.0] @ parameters["calibration_coefficients"][index]
    if quaternion is not None:
        position += (rotation_matrix(quaternion)-parameters["calibration_rotation_mean"][index]) @ parameters["grasp_tool_offsets"][index]
    return position


def choose_reference(parameters, relative_peg, arm=None, method="nearest"):
    if arm is None:
        side = int(relative_peg[0] >= float(parameters["arm_boundary"]))
        arm = int(parameters["arm_side_labels"][side])
    eligible = np.flatnonzero(parameters["arms"] == arm)
    distances = np.linalg.norm((parameters["initial_features"][eligible]-relative_peg)/parameters["reference_scale"], axis=1)
    return int(eligible[np.argmin(distances)]), int(arm), float(np.min(distances))


def pose_errors(recorded, current, arm):
    position = np.linalg.norm(recorded[:,arm:arm+3]-current[arm:arm+3],axis=1)
    source_q = recorded[:,arm+3:arm+7]
    current_q = current[arm+3:arm+7]
    cosine = np.abs(source_q@current_q)/(np.linalg.norm(source_q,axis=1)*np.linalg.norm(current_q))
    orientation = 2*np.arccos(np.clip(cosine,0,1))
    return position, orientation


def make_plan(parameters, configuration, reference, stage, state, relative_peg, start_override=None, tip_relative=None, entry_command=None):
    ends = parameters["episode_ends"]
    episode_start = 0 if reference == 0 else int(ends[reference-1])
    boundaries = parameters["boundaries"][reference]
    start = int(boundaries[stage]) if start_override is None else int(start_override)
    stop = int(boundaries[stage+1])
    source = parameters["actions"][episode_start+start:episode_start+stop+1].copy().astype(float)
    source_state = parameters["states"][episode_start+start]
    arm = int(parameters["arms"][reference])
    fraction = np.linspace(0.0, 1.0, len(source))
    entry_anchor = np.asarray(state) if entry_command is None else np.asarray(entry_command)
    entry_offset = entry_anchor[arm:arm+3]-source[0,arm:arm+3]
    entry_weight = 1-fraction
    if stage == 0:
        grasp_row = int(parameters["acquisition_rows"][reference])
        progress = np.clip((np.arange(start,stop+1)-start)/max(grasp_row-start,1),0.0,1.0)
        entry_weight = 1-progress
        # Translate the demonstrated grasp as a whole, preserving its demonstrated object-to-gripper offset.
        camera = {key[len("camera_"):]:value for key,value in parameters.items() if key.startswith("camera_")}
        source_tip = parameters["initial_tip_features"][reference]
        if tip_relative is None:
            tip_relative = np.asarray(relative_peg)+source_tip-parameters["initial_features"][reference]
        canonical = parameters["fixture_canonical_xy"]
        offset = backproject_plane(camera,np.asarray(tip_relative)+canonical)-backproject_plane(camera,source_tip+canonical)
        source[:,arm:arm+3] += progress[:,None]*offset
    if stage == 2:
        # The committed carry ends at this exact precision-entry target.
        # Use its accepted-command anchor and preserve the source contact geometry.
        entry_offset = np.zeros(3) if entry_command is None else np.asarray(entry_command)[arm:arm+3]-source[0,arm:arm+3]
        release_row = int(parameters["release_rows"][reference])
        entry_weight = np.clip(1-(np.arange(start,stop+1)-start)/max(release_row-start,1),0.0,1.0)
    source[:, arm:arm+3] += entry_weight[:,None]*entry_offset
    inactive = 8-arm
    # The unused arm keeps its measured pose and demonstrated open-gripper setting.
    source[:, inactive:inactive+7] = np.asarray(state)[inactive:inactive+7]
    return normalize_actions(source)

