"""Source-grounded regional perception, committed skills and effect consumers."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from perception import SceneMemory, initial_scene

XYZ = np.array([0, 1, 2, 8, 9, 10])
SKILLS = [
    "grasp_tool",
    "lift_and_transfer",
    "release_donor",
    "transport_to_cup",
    "align_and_insert",
    "release_recipient",
    "withdraw",
]
FeatureMemory = SceneMemory


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_actions(actions):
    result = np.asarray(actions, dtype=float).copy()
    for start in [3, 11]:
        norms = np.linalg.norm(result[..., start : start + 4], axis=-1, keepdims=True)
        result[..., start : start + 4] /= np.maximum(norms, 1e-12)
    result[..., [7, 15]] = np.clip(result[..., [7, 15]], 0, 1)
    return result.astype(np.float32)


def resample(sequence, length):
    sequence = np.asarray(sequence)
    if len(sequence) == 0:
        raise ValueError("Empty motion segment")
    old = np.linspace(0, 1, len(sequence))
    new = np.linspace(0, 1, int(length))
    return np.stack(
        [np.interp(new, old, sequence[:, column]) for column in range(sequence.shape[1])], axis=1
    )


def extract_features(rgb, method="regional"):
    scene = initial_scene(rgb)
    tool = scene["tool"]
    cup = scene["cup"]
    return {
        "vector": np.r_[
            np.full(2, np.nan) if tool is None else tool["xy"],
            np.full(2, np.nan) if cup is None else cup["xy"],
        ],
        "tool_shape": None if tool is None else tool["bbox"].tolist(),
        "cup_shape": None if cup is None else cup["bbox"].tolist(),
        "source_candidates": scene["source_candidates"],
        "semantic_scope": "cold source-scene candidates; current identity uses SceneMemory",
    }


def local_weights(features, query, ridge):
    standard_deviation = np.std(features, axis=0)
    scale = np.where(standard_deviation > np.finfo(float).eps, standard_deviation, 1.0)
    design = np.c_[np.ones(len(features)), (features - query) / scale]
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 1e-5
    system = design.T @ design + penalty
    weights = np.linalg.solve(system, design.T)[0]
    outside = np.where((query < features.min(0)) | (query > features.max(0)))[0]
    return weights, {
        "conditioning": float(np.linalg.cond(system)),
        "outside_source_feature_dimensions": outside.tolist(),
        "weights": weights.tolist(),
        "normalized_nearest_distance": float(
            np.min(np.linalg.norm((features - query) / scale, axis=1))
        ),
    }


def nearest_reference(parameters, mode, descriptor, indices=None):
    allowed = np.where(parameters["modes"] == mode)[0]
    if indices is not None:
        allowed = np.intersect1d(allowed, indices)
    features = parameters["visual_entries"][allowed, 0]
    scale = np.maximum(features.std(0), 4.0)
    distance = np.linalg.norm((features - descriptor) / scale, axis=1)
    return int(allowed[np.argmin(distance)])


def make_continuous(plan, last_issued, correction_until=None):
    plan = normalize_actions(plan)
    if last_issued is None:
        return plan
    anchor = normalize_actions(last_issued)
    phase = np.linspace(0, 1, len(plan))
    if correction_until is not None:
        phase = np.minimum(np.arange(len(plan)) / max(int(correction_until), 1), 1.0)
    plan[:, XYZ] += (1 - phase)[:, None] * (anchor[XYZ] - plan[0, XYZ])
    for offset in [3, 11]:
        rotation = Rotation.from_quat(plan[:, offset : offset + 4][:, [1, 2, 3, 0]])
        first = rotation[0]
        actual = Rotation.from_quat(anchor[offset : offset + 4][[1, 2, 3, 0]])
        correction = actual * first.inv()
        interpolation = Slerp([0.0, 1.0], Rotation.concatenate([correction, Rotation.identity()]))(
            phase
        )
        plan[:, offset : offset + 4] = (interpolation * rotation).as_quat()[:, [3, 0, 1, 2]]
    plan[0, XYZ] = anchor[XYZ]
    plan[0, 3:7] = anchor[3:7]
    plan[0, 11:15] = anchor[11:15]
    return normalize_actions(plan)


def plan_skill(
    parameters,
    selection,
    mode,
    skill,
    descriptor,
    measured,
    indices=None,
    reference=None,
    last_issued=None,
    precision=None,
):
    allowed = np.where(parameters["modes"] == mode)[0]
    if indices is not None:
        allowed = np.intersect1d(allowed, indices)
    if reference is None:
        reference = nearest_reference(parameters, mode, descriptor, indices)
    if skill == 6:
        # Released withdrawal has no retained object offset. Its applicability
        # comes from current measured entry geometry, including partial retreat.
        entries = parameters["measured_entries"][allowed, 6][:, XYZ]
        distances = np.linalg.norm(
            (entries - np.asarray(measured)[XYZ]) / parameters["pose_scale"], axis=1
        )
        reference = int(allowed[np.argmin(distances)])
    initial = parameters["visual_entries"][allowed, 0]
    query = np.asarray(descriptor)
    donor = mode
    recipient = 1 - mode
    shifts = []
    map_conditions = []
    for anchor, feature_columns in [(0, slice(0, 2)), (1, slice(2, 4))]:
        x = initial[:, feature_columns]
        center = x.mean(0)
        scale = np.maximum(x.std(0), 1.0)
        design = np.c_[np.ones(len(x)), (x - center) / scale]
        target = parameters["task_anchor_xyz"][allowed, anchor, :2]
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        query_design = np.r_[1.0, (query[feature_columns] - center) / scale]
        mapped_anchor = query_design @ coefficients
        reference_anchor = parameters["task_anchor_xyz"][reference, anchor, :2]
        shifts.append(np.r_[mapped_anchor - reference_anchor, 0.0])
        map_conditions.append(float(np.linalg.cond(design)))
    duration = max(1, int(parameters["durations"][reference, skill]))
    episode_start = 0 if reference == 0 else int(parameters["raw_episode_ends"][reference - 1])
    source_start, source_stop = parameters["source_bounds"][reference, skill : skill + 2]
    plan = parameters["raw_actions"][
        episode_start + source_start : episode_start + source_stop
    ].copy()
    reference_first = plan[0].copy()
    phase = np.linspace(0, 1, duration)
    if skill == 0:
        grip = plan[:, 7 + 8 * donor]
        quiet = grip[: min(selection["execute_action_steps"], len(grip))]
        noise = float(np.max(np.abs(np.diff(quiet)))) if len(quiet) > 1 else 0.0
        changes = np.where(np.diff(grip) < -noise - 1e-7)[0] + 1
        aligned_before = int(changes[0]) if len(changes) else len(plan) - 1
        blend = np.minimum(np.arange(duration) / max(aligned_before, 1), 1)
        plan[:, 8 * donor : 8 * donor + 3] += blend[:, None] * shifts[0]
    if skill == 1:
        recipient_grip = plan[:, 7 + 8 * recipient]
        quiet = recipient_grip[: min(8, len(recipient_grip))]
        noise = float(np.max(np.abs(np.diff(quiet)))) if len(quiet) > 1 else 0.0
        changes = np.where(np.diff(recipient_grip) < -noise - 1e-7)[0] + 1
        aligned_before = int(changes[0]) if len(changes) else len(plan) - 1
        fade = 1 - np.minimum(np.arange(duration) / max(aligned_before, 1), 1)
        plan[:, 8 * donor : 8 * donor + 3] += fade[:, None] * shifts[0]

    if skill == 3:
        plan[:, 8 * recipient : 8 * recipient + 3] += phase[:, None] * shifts[1]
    if skill in [2, 5]:
        if last_issued is None:
            recorded = parameters["measured_entries"][reference, skill]
            relative_anchor = normalize_actions(measured)
            relative_anchor[XYZ] += reference_first[XYZ] - recorded[XYZ]
            for offset in [3, 11]:
                actual = Rotation.from_quat(np.asarray(measured)[offset : offset + 4][[1, 2, 3, 0]])
                observed = Rotation.from_quat(recorded[offset : offset + 4][[1, 2, 3, 0]])
                original = Rotation.from_quat(reference_first[offset : offset + 4][[1, 2, 3, 0]])
                relative_anchor[offset : offset + 4] = (
                    actual * observed.inv() * original
                ).as_quat()[[3, 0, 1, 2]]
        else:
            relative_anchor = np.asarray(last_issued)
        for arm in [0, 1]:
            offset = 8 * arm
            plan[:, offset : offset + 3] += (
                relative_anchor[offset : offset + 3] - plan[0, offset : offset + 3]
            )
            entry = Rotation.from_quat(relative_anchor[offset + 3 : offset + 7][[1, 2, 3, 0]])
            original = Rotation.from_quat(plan[:, offset + 3 : offset + 7][:, [1, 2, 3, 0]])
            plan[:, offset + 3 : offset + 7] = (entry * original[0].inv() * original).as_quat()[
                :, [3, 0, 1, 2]
            ]
    scale = np.maximum(initial.std(0), 4.0)
    distance = np.linalg.norm((initial - query) / scale, axis=1)
    support = {
        "source_indices": allowed.tolist(),
        "reference_episode": reference,
        "planned_actions": duration,
        "controller": "single_source_task_frame_warp",
        "task_anchor_translation_metres": [value.tolist() for value in shifts],
        "map_conditioning": map_conditions,
        "normalized_nearest_distance": float(distance.min()),
        "outside_source_feature_dimensions": np.where(
            (query < initial.min(0)) | (query > initial.max(0))
        )[0].tolist(),
    }
    if skill == 1:
        support["transfer_alignment_before_recipient_closure_action"] = aligned_before
    if skill == 4:
        cases = np.where(parameters["precision_modes"] == mode)[0]
        if indices is not None:
            cases = cases[np.isin(parameters["precision_episodes"][cases], indices)]
        recipient = 1 - mode
        if precision is not None:
            orientation = (
                Rotation.from_quat(
                    np.asarray(measured)[8 * recipient + 3 : 8 * recipient + 7][[1, 2, 3, 0]]
                )
                .as_matrix()[:, :2]
                .ravel()
            )
            query = np.r_[precision, np.asarray(measured)[8 * recipient + 2], orientation]
            training = parameters["precision_features"][cases]
            visual = True
        else:
            orientation = (
                Rotation.from_quat(
                    np.asarray(measured)[8 * recipient + 3 : 8 * recipient + 7][[1, 2, 3, 0]]
                )
                .as_matrix()[:, :2]
                .ravel()
            )
            query = np.r_[
                np.asarray(descriptor)[2:],
                np.asarray(measured)[8 * recipient : 8 * recipient + 3],
                orientation,
            ]
            training = parameters["precision_fallback_features"][cases]
            visual = False
        case_deviation = training.std(0)
        case_scale = np.where(case_deviation > np.finfo(float).eps, case_deviation, 1.0)
        margins = (
            parameters["precision_input_margin"]
            if visual
            else parameters["precision_fallback_margin"]
        )
        feature_extrapolation = bool(
            np.any(query < training.min(0) - margins) or np.any(query > training.max(0) + margins)
        )
        nearest_case = int(np.argmin(np.linalg.norm((training - query) / case_scale, axis=1)))
        duration = max(
            selection["execute_action_steps"],
            int(parameters["precision_durations"][cases[nearest_case]]),
        )
        plan = resample(plan, duration)
        pw, ps = local_weights(training, query, selection["precision_ridge"])
        relative = np.tensordot(pw, parameters["precision_relative_xyz"][cases], axes=(0, 0))
        rotations = np.tensordot(pw, parameters["precision_relative_rotation"][cases], axes=(0, 0))
        source_relative = parameters["precision_relative_xyz"][cases]
        source_rotations = parameters["precision_relative_rotation"][cases]
        xyz_margin = float(parameters["precision_input_margin"][2])
        relative_overrun = float(
            np.maximum(
                np.maximum(
                    source_relative.min((0, 1)) - relative, relative - source_relative.max((0, 1))
                ),
                0,
            ).max()
        )
        angle_limit = float(
            np.linalg.norm(source_rotations, axis=2).max()
            + np.linalg.norm(source_rotations[:, 0], axis=1).max()
        )
        maximum_angle = float(np.linalg.norm(rotations, axis=1).max())
        support.update(
            precision_query=query.tolist(),
            precision_feature_extrapolation=feature_extrapolation,
            precision_relative_xyz_overrun_metres=relative_overrun,
            source_tracking_xyz_margin_metres=xyz_margin,
            precision_relative_angle_radians=maximum_angle,
            source_relative_angle_support_radians=angle_limit,
        )
        if relative_overrun > xyz_margin or maximum_angle > angle_limit + np.finfo(np.float32).eps:
            hold = np.repeat(normalize_actions(measured)[None], duration, axis=0)
            support.update(
                unsupported_entry=True,
                unsupported_reason="precision_remaining_motion_outside_demonstrated_support",
                precision_visual_input=visual,
                precision_support=ps,
            )
            return hold, support
        relative = resample(relative, duration)
        rotations = resample(rotations, duration)
        plan[:, 8 * recipient : 8 * recipient + 3] = (
            relative + np.asarray(measured)[8 * recipient : 8 * recipient + 3]
        )
        entry_rotation = Rotation.from_quat(
            np.asarray(measured)[8 * recipient + 3 : 8 * recipient + 7][[1, 2, 3, 0]]
        )
        plan[:, 8 * recipient + 3 : 8 * recipient + 7] = (
            entry_rotation * Rotation.from_rotvec(rotations)
        ).as_quat()[:, [3, 0, 1, 2]]
        support.update(
            controller="causal_tool_cup_relative_remaining_motion"
            if visual
            else "source_supported_state_conditioned_remaining_motion",
            precision_visual_input=visual,
            precision_support=ps,
            precision_source_cases=cases.tolist(),
        )
        hold_slice = parameters["raw_actions"][
            episode_start
            + parameters["source_bounds"][reference, 3] : episode_start
            + parameters["source_bounds"][reference, 5],
            7 + 8 * recipient,
        ]
        plan[:, 7 + 8 * recipient] = float(np.quantile(hold_slice, 0.1))
    if last_issued is None:
        invocation = normalize_actions(measured)
        recorded = parameters["measured_entries"][reference, skill]
        source_first = reference_first
        invocation[XYZ] += source_first[XYZ] - recorded[XYZ]
        for offset in [3, 11]:
            actual = Rotation.from_quat(np.asarray(measured)[offset : offset + 4][[1, 2, 3, 0]])
            recorded_rotation = Rotation.from_quat(recorded[offset : offset + 4][[1, 2, 3, 0]])
            target = Rotation.from_quat(source_first[offset : offset + 4][[1, 2, 3, 0]])
            invocation[offset : offset + 4] = (actual * recorded_rotation.inv() * target).as_quat()[
                [3, 0, 1, 2]
            ]
        plan = make_continuous(plan, invocation, aligned_before if skill in [0, 1] else None)
    else:
        plan = make_continuous(plan, last_issued, aligned_before if skill in [0, 1] else None)
    source = parameters["trajectories"][allowed, skill][:, :, XYZ]
    overrun = np.maximum(
        np.maximum(source.min((0, 1)) - plan[:, XYZ], plan[:, XYZ] - source.max((0, 1))), 0
    )
    support["maximum_source_xyz_bbox_overrun_metres"] = float(overrun.max())
    return plan, support


class Policy:
    def __init__(self, bundle_dir):
        self.root = Path(bundle_dir)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        for name, expected in self.manifest["artifacts"].items():
            if file_hash(self.root / name) != expected:
                raise ValueError("Fitted identity mismatch " + name)
        self.selection = json.loads((self.root / "selection.json").read_text())
        self.structure = json.loads((self.root / "task_structure.json").read_text())
        self.parameters = dict(np.load(self.root / "parameters.npz", allow_pickle=False))
        self.memory = SceneMemory(self.structure["calibration"])
        self.reset()

    def reset(self):
        self.memory.reset()
        self.mode = None
        self.reference = None
        self.skill = 0
        self.plan = None
        self.progress = 0
        self.issued = []
        self.measured = None
        self.terminal = False
        self.sequence_end = False
        self.terminal_reason = None
        self.support = {}
        self.effect = "unknown"
        self.transition_reason = "awaiting_supported_scene"
        self.boundary_pending_since = None
        self.completed_progress = 0
        self.alignment_issued = 0
        self.effect_evidence = {}
        self.next_skill = None
        self.next_transition_reason = None
        self.reinvoke_from_current = False

    def _pose_class(self, measured):
        columns = XYZ
        grip_data = np.r_[
            self.parameters["free_poses"][:, [7, 15]], self.parameters["contact_poses"][:, [7, 15]]
        ]
        grip_deviation = grip_data.std(0)
        grip_scale = np.where(grip_deviation > np.finfo(float).eps, grip_deviation, 1.0)
        scale = self.parameters["pose_scale"]
        query = np.asarray(measured)[columns] / scale
        free = self.parameters["free_poses"][:, columns] / scale
        contact = self.parameters["contact_poses"][:, columns] / scale
        free_distance = float(np.min(np.linalg.norm(free - query, axis=1)))
        contact_distance = float(np.min(np.linalg.norm(contact - query, axis=1)))
        grip_query = np.asarray(measured)[[7, 15]] / grip_scale
        free_grip_distance = float(
            np.min(
                np.linalg.norm(
                    self.parameters["free_poses"][1::2, [7, 15]] / grip_scale - grip_query, axis=1
                )
            )
        )
        contact_grip_distance = float(
            np.min(
                np.linalg.norm(
                    self.parameters["contact_poses"][:, [7, 15]] / grip_scale - grip_query, axis=1
                )
            )
        )
        released_configuration = free_grip_distance <= contact_grip_distance
        return (
            "withdrawn" if free_distance <= contact_distance else "interaction",
            {
                "free_distance": free_distance,
                "interaction_distance": contact_distance,
                "source_released_grip_configuration": bool(released_configuration),
                "released_grip_distance": free_grip_distance,
                "retained_grip_distance": contact_grip_distance,
            },
        )

    def _effect(self):
        current = self.memory.current or {}
        source = current.get("source_status", "unknown")
        goal = current.get("goal_status", "unknown")
        if source == "present":
            self.effect = "visible_tool_at_source"
        elif goal == "associated" and current.get("cup_current_valid"):
            self.effect = "visible_tool_at_cup_mouth"
        elif goal == "approaching" and current.get("tool_current_valid"):
            self.effect = "visible_tool_approaching_cup"
        elif source == "absent":
            self.effect = "source_cleared_tool_pose_unknown"
        else:
            self.effect = "unknown"
        self.effect_evidence = {
            "source": source,
            "goal": goal,
            "cup_current_valid": current.get("cup_current_valid", False),
            "tool_current_valid": current.get("tool_current_valid", False),
        }

    def _stop(self, reason, sequence_end=False):
        self.terminal = True
        self.sequence_end = bool(sequence_end)
        self.terminal_reason = reason
        self.transition_reason = reason

    def _grip_class(self, arm):
        role = 0 if arm == self.mode else 1
        low, closed_upper, open_lower, high = self.parameters["reference_grip_support"][
            self.reference, role
        ]
        value = float(self.measured[7 + 8 * arm])
        if value <= closed_upper and value < open_lower:
            return "closed"
        if value >= open_lower and value > closed_upper:
            return "open"
        return "unknown"

    def _observe_interactions(self):
        if self.mode is None:
            return
        donor = self._grip_class(self.mode)
        recipient = self._grip_class(1 - self.mode)
        self.effect_evidence["measured_grip_configuration"] = {
            "donor": donor,
            "recipient": recipient,
            "source_reference": self.reference,
            "support": self.parameters["reference_grip_support"][self.reference].tolist(),
            "support_provenance": "Source commanded and measured held/released configurations. Overlap is unknown.",
        }
        both_open = donor == "open" and recipient == "open"
        if self.skill >= 1 and self.effect == "visible_tool_at_cup_mouth" and both_open:
            if self.skill != 6:
                self.completed_progress += self.progress
                self.skill = 6
                self.plan = None
                self.progress = 0
                self.reinvoke_from_current = True
                self.transition_reason = "observed_released_placement_selects_withdrawal"
            return
        if self.skill >= 2 and self.effect_evidence["source"] == "present":
            self._stop("current_source_identity_contradicts_completed_grasp_or_handoff")
            return
        if self.skill in [1, 2, 3, 4] and both_open:
            self._stop("measured_retention_contradicted_before_placement")
            return
        if self.skill in [2, 3, 4] and recipient == "open":
            self._stop("recipient_retention_configuration_contradicted")
        if self.skill == 6 and self.effect == "visible_tool_approaching_cup":
            self._stop("withdrawal_effect_contradicted_by_visible_tool_geometry")

    def _wait_for_attainment(self, reason):
        if self.boundary_pending_since is None:
            self.boundary_pending_since = len(self.issued)
        waited = len(self.issued) - self.boundary_pending_since
        budget = int(self.structure["execution_support"]["measured_gripper_response_actions"])
        if waited > budget:
            self._stop("unsupported_measured_attainment_" + reason)
        else:
            self.transition_reason = "continue_unfinished_" + reason
        return False

    def _boundary_ready(self):
        donor = self.mode
        recipient = 1 - donor
        source = self.effect_evidence["source"]
        goal = self.effect_evidence["goal"]
        self.next_skill = self.skill + 1
        self.next_transition_reason = "supported_boundary_" + SKILLS[self.skill] + "_" + self.effect
        if self.skill >= 1 and source == "present":
            self._stop("grasp_or_transfer_effect_contradicted_by_source_identity", self.skill == 6)
            return False
        donor_grip = self._grip_class(donor)
        recipient_grip = self._grip_class(recipient)
        if self.skill == 1 and donor_grip == "open" and recipient_grip == "closed":
            self.next_skill = 3
            self.reinvoke_from_current = True
            self.next_transition_reason = "observed_handoff_release_selects_transport"
            return True
        if (
            self.skill in [3, 4, 5]
            and goal == "associated"
            and donor_grip == "open"
            and recipient_grip == "open"
        ):
            self.next_skill = 6
            self.reinvoke_from_current = True
            self.next_transition_reason = "observed_released_placement_selects_withdrawal"
            return True
        if self.skill in [3, 4] and recipient_grip == "open":
            self._stop("recipient_retention_contradicted_before_release")
            return False
        if self.skill == 5 and goal == "approaching":
            if recipient_grip == "closed" and self.memory.precision_descriptor() is not None:
                if (
                    self.alignment_issued
                    < self.structure["execution_support"]["alignment_actions_max"]
                ):
                    self.next_skill = 4
                    self.reinvoke_from_current = True
                    self.next_transition_reason = (
                        "supported_alignment_reinvocation_before_unattained_release"
                    )
                    return True
            self._stop("release_effect_contradicted_by_visible_tool_geometry")
            return False
        expected = {
            0: (donor, "closed"),
            1: (recipient, "closed"),
            2: (donor, "open"),
            4: (recipient, "closed"),
            5: (recipient, "open"),
        }
        if self.skill in expected:
            arm, state = expected[self.skill]
            actual = self._grip_class(arm)
            opposite = "open" if state == "closed" else "closed"
            if actual == opposite:
                return self._wait_for_attainment(f"{SKILLS[self.skill]}_{state}")
        if self.skill in [3, 4]:
            recipient_xyz = self.measured[8 * recipient : 8 * recipient + 3]
            endpoint = self.plan[-1, 8 * recipient : 8 * recipient + 3]
            envelope = self.structure["execution_support"]["tracking_xyz_error_metres"]["max"]
            if np.linalg.norm(recipient_xyz - endpoint) > envelope:
                return self._wait_for_attainment("transport_or_contact_position")
        if (
            self.skill == 4
            and goal == "approaching"
            and self.memory.precision_descriptor() is not None
        ):
            budget = int(self.structure["execution_support"]["alignment_actions_max"])
            if self.alignment_issued < budget:
                self.completed_progress += self.progress
                self.transition_reason = "continue_unfinished_alignment_from_current_geometry"
                self.plan, self.support = plan_skill(
                    self.parameters,
                    self.selection,
                    self.mode,
                    4,
                    self.memory.descriptor(self.measured),
                    self.measured,
                    reference=self.reference,
                    last_issued=self.issued[-1],
                    precision=self.memory.precision_descriptor(),
                )
                self.progress = 0
                if self.support.get("unsupported_entry"):
                    self._stop(self.support["unsupported_reason"])
                return False
            self._stop("unsupported_alignment_lack_of_demonstrated_progress")
            return False
        self.boundary_pending_since = None
        return True

    def predict(self, observation, horizon=16):
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("Positive horizon required")
        measured = np.asarray(observation.get("robot_state"), dtype=float)
        if measured.shape != (16,) or not np.isfinite(measured).all():
            raise ValueError("Current measured RAW16 required")
        self.measured = measured.copy()
        rgb = observation.get("rgb")
        if rgb is None:
            raise ValueError("Current head RGB required")
        self.memory.update(
            rgb,
            measured,
            recipient=None if self.mode is None else 1 - self.mode,
            stage=self.skill,
            packet_id=(observation.get("timestamp"), observation.get("action_index")),
        )
        self._effect()
        pose, pose_evidence = self._pose_class(measured)
        self.effect_evidence["measured_pose_class"] = pose
        self.effect_evidence["pose_support"] = pose_evidence
        recipient_retained = self.mode is not None and self._grip_class(1 - self.mode) == "closed"
        if (
            self.effect == "visible_tool_at_cup_mouth"
            and pose == "withdrawn"
            and pose_evidence["source_released_grip_configuration"]
            and not recipient_retained
        ):
            self._stop("supported_completed_scene_reentry", True)
        if self.terminal:
            return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
        if self.mode is None:
            descriptor = self.memory.descriptor(measured)
            if descriptor is None:
                if (
                    self.memory.valid[1]
                    and self.effect == "visible_tool_at_cup_mouth"
                    and not pose_evidence["source_released_grip_configuration"]
                ):
                    self._stop("unsupported_held_tool_mid_skill_bootstrap")
                elif self.memory.valid[1] and pose == "withdrawn":
                    self._stop("cold_scene_has_no_supported_source_identity")
                elif self.memory.valid[1] and self.effect == "visible_tool_at_cup_mouth":
                    self._stop("unsupported_held_tool_mid_skill_bootstrap")
                self.transition_reason = (
                    "awaiting_reliable_source_identity"
                    if not self.terminal
                    else self.terminal_reason
                )
                return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
            if pose != "withdrawn":
                self._stop("unsupported_mid_skill_bootstrap")
                return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
            self.mode = int(descriptor[0] < descriptor[2])
            self.reference = nearest_reference(self.parameters, self.mode, descriptor)
            self.transition_reason = "source_identity_and_measured_free_pose_select_donor"
        self._observe_interactions()
        if self.terminal:
            return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
        if self.plan is not None and self.progress >= len(self.plan):
            if self._boundary_ready():
                self.completed_progress += len(self.plan)
                self.skill = self.next_skill
                self.plan = None
                self.progress = 0
                self.transition_reason = self.next_transition_reason
            if self.terminal:
                return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
        if self.skill >= len(SKILLS):
            self._stop("demonstrated_sequence_end", True)
            return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
        if self.skill == 6 and pose == "withdrawn" and self._grip_class(1 - self.mode) == "open":
            self._stop("measured_withdrawal_attained_task_effect_unknown", True)
            return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
        if self.plan is None:
            last = None if not self.issued or self.reinvoke_from_current else self.issued[-1]
            self.plan, self.support = plan_skill(
                self.parameters,
                self.selection,
                self.mode,
                self.skill,
                self.memory.descriptor(measured),
                measured,
                reference=self.reference,
                last_issued=last,
                precision=self.memory.precision_descriptor(),
            )
            if self.support.get("unsupported_entry"):
                self._stop(self.support["unsupported_reason"])
                return np.repeat(normalize_actions(measured)[None], horizon, axis=0)
            self.support["new_invocation_from_observed_progress"] = bool(self.reinvoke_from_current)
            self.reinvoke_from_current = False
        positions = np.minimum(
            np.arange(self.progress, self.progress + horizon), len(self.plan) - 1
        )
        return self.plan[positions].copy()

    def on_action_issued(self, action):
        if self.terminal:
            return
        action = np.asarray(action, dtype=float)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Issued RAW16 target required")
        self.issued.append(action.copy())
        if self.plan is not None and self.progress < len(self.plan):
            self.progress += 1
        if self.skill == 4:
            self.alignment_issued += 1

    def get_debug_state(self):
        attainment = None
        if self.issued and self.measured is not None:
            attainment = float(np.linalg.norm(self.issued[-1][XYZ] - self.measured[XYZ]))
        return {
            "terminal": bool(self.terminal),
            "sequence_end": bool(self.sequence_end),
            "terminal_reason": self.terminal_reason,
            "task_effect": self.effect,
            "task_success": "unknown",
            "effect_evidence": self.effect_evidence,
            "active_skill": SKILLS[self.skill]
            if self.mode is not None and self.skill < len(SKILLS)
            else None,
            "skill_index": self.skill,
            "plan_progress": self.progress,
            "completed_progress": self.completed_progress,
            "plan_length": 0 if self.plan is None else len(self.plan),
            "donor_arm": self.mode,
            "reference_episode": self.reference,
            "issued_count": len(self.issued),
            "last_issued_measured_xyz_distance": attainment,
            "measured_xyz": None if self.measured is None else self.measured[XYZ].tolist(),
            "feature_state": self.memory.debug(),
            "plan_support": self.support,
            "transition_reason": self.transition_reason,
        }


def load_policy(bundle_dir):
    return Policy(bundle_dir)
