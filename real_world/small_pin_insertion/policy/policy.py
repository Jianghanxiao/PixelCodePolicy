"""Classical head-image geometry and committed, demonstration-supported skills."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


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


def get_field(observation, name, default=None):
    if isinstance(observation, dict):
        return observation.get(name, default)
    return getattr(observation, name, default)


def gray_patch(image, rectangle):
    x0, y0, x1, y1 = map(int, rectangle)
    return cv2.cvtColor(np.asarray(image)[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)


def normalized_patch(values):
    values = values.astype(np.float32)
    return (values - values.mean()) / max(float(values.std()), 1.0)


class Features:
    def __init__(self, configuration, parameters):
        self.configuration = configuration
        self.parameters = parameters

    def extract(self, image, method=None):
        image = np.asarray(image, dtype=np.uint8)
        if image.shape != (240, 320, 3):
            raise ValueError("Expected recorded 240x320 RGB head view")
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        x0, y0, x1, y1 = self.configuration["fixture_search_roi"]
        match = cv2.matchTemplate(gray[y0:y1, x0:x1], self.parameters["fixture_template"], cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(match)
        origin = np.asarray([location[0] + x0, location[1] + y0], dtype=float)
        fixture = origin + self.configuration["fixture_hole_offset"]
        fixture_valid = bool(score >= float(self.parameters["fixture_score_min"]))
        chosen = method or self.configuration["feature_method"]
        if chosen == "global_gray":
            mask = (gray < 140) & (hsv[..., 1] < self.configuration["saturation_max"])
        else:
            background = cv2.GaussianBlur(gray, (0, 0), self.configuration["contrast_sigma"])
            contrast = gray.astype(float) - background.astype(float)
            mask = (contrast < -self.configuration["contrast_cutoff"]) & (hsv[..., 1] < self.configuration["saturation_max"])
        roi = self.configuration["tabletop_roi"]
        region = np.zeros_like(mask)
        region[roi[1]:roi[3], roi[0]:roi[2]] = True
        mask &= region
        fx, fy = np.rint(fixture).astype(int)
        bx0, by0, bx1, by1 = self.configuration["fixture_exclusion_box_offsets"]
        mask[max(0, fy+by0):min(240, fy+by1), max(0, fx+bx0):min(320, fx+bx1)] = False
        count, labels, statistics, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        bounds = self.configuration["peg_shape_bounds"]
        candidates = []
        for label in range(1, count):
            x, y, width, height, area = statistics[label]
            if not (bounds["area"][0] <= area <= bounds["area"][1]
                    and bounds["width"][0] <= width <= bounds["width"][1]
                    and bounds["height"][0] <= height <= bounds["height"][1]):
                continue
            pixels = np.column_stack(np.where(labels == label)[::-1]).astype(float)
            centre = centroids[label]
            covariance = np.cov((pixels-centre).T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            axis = eigenvectors[:, -1]
            if axis[1] < 0:
                axis = -axis
            angle = float(np.arctan2(axis[0], axis[1]))
            neighborhood = hsv[max(0, y-5):min(240, y+height+5), max(0, x-5):min(320, x+width+5)]
            orange_fraction = float(np.mean((neighborhood[..., 1] > 115) & (neighborhood[..., 0] < 45)))
            # Orange fingers occlude the small grey object during contact.
            cx, cy = np.rint(centre).astype(int)
            appearance = normalized_patch(gray_patch(image, [cx-8, cy-13, cx+9, cy+14]))
            appearance_distance = float(np.mean((appearance-self.parameters["peg_template"])**2))
            clean = bool(orange_fraction <= float(self.parameters["orange_fraction_max"])
                         and appearance_distance <= float(self.parameters["peg_distance_max"]))
            candidates.append({"xy": centre.tolist(), "area": int(area), "width": int(width),
                               "height": int(height), "angle": angle, "clean": clean,
                               "appearance_distance": appearance_distance,
                               "tip_xy":[float(pixels[pixels[:,1]>=pixels[:,1].max()-1,0].mean()),float(pixels[:,1].max())],
                               "orange_fraction": orange_fraction})
        clean = [candidate for candidate in candidates if candidate["clean"]]
        peg = clean[0] if len(clean) == 1 else None
        effect = "unknown"
        distances = None
        if fixture_valid:
            rectangle = [fx-8, fy-12, fx+9, fy+10]
            patch = gray_patch(image, rectangle)
            saturation = hsv[fy-12:fy+10, fx-8:fx+9, 1]
            finger = (saturation > 110) & (hsv[fy-12:fy+10, fx-8:fx+9, 0] < 45)
            if patch.shape == (22, 17) and np.mean(finger) <= float(self.parameters["effect_orange_max"]):
                vector = normalized_patch(patch)
                empty_distance = float(np.mean((vector-self.parameters["empty_template"])**2))
                occupied_distance = float(np.mean((vector-self.parameters["occupied_template"])**2))
                distances = [empty_distance, occupied_distance]
                limit = float(self.parameters["effect_distance_max"])
                margin = float(self.parameters["effect_margin_min"])
                if min(distances) <= limit and abs(empty_distance-occupied_distance) >= margin:
                    effect = "object_over_fixture" if occupied_distance < empty_distance else "empty_fixture"
        return {"fixture": {"xy": fixture.tolist(), "score": float(score), "valid": fixture_valid},
                "peg": peg, "candidate_count": len(clean), "raw_candidate_count": len(candidates),
                "effect": effect, "effect_distances": distances}


class FeatureMemory:
    def __init__(self, extractor):
        self.extractor = extractor
        self.reset()

    def reset(self):
        self.entries = {"fixture": None, "peg": None}
        self.pending_fixture = None
        self.observations = 0
        self.latest = None
        self.grasp_reference = None
        self.reliable_pair = None

    def update(self, image, interaction=False):
        self.observations += 1
        raw = self.extractor.extract(image)
        self.latest = raw
        for entry in self.entries.values():
            if entry is not None:
                entry["age"] += 1
                entry["fresh"] = False
        fixture = raw["fixture"]
        if fixture["valid"]:
            old = self.entries["fixture"]
            jump = 0.0 if old is None else np.linalg.norm(np.asarray(fixture["xy"])-old["xy"])
            supported_jump = float(self.extractor.parameters["fixture_update_radius"])
            if old is not None and jump > supported_jump:
                if self.pending_fixture is not None and np.linalg.norm(np.asarray(fixture["xy"])-self.pending_fixture) <= supported_jump:
                    self.entries["fixture"] = dict(fixture, age=0, fresh=True, source="current_head_confirmed_contradiction")
                    self.pending_fixture = None
                else:
                    old["valid"] = False
                    old["reason"] = "strong_contradiction_awaiting_confirmation"
                    self.pending_fixture = np.asarray(fixture["xy"])
            else:
                self.entries["fixture"] = dict(fixture, age=0, fresh=True, source="current_head")
                self.pending_fixture = None
        if interaction:
            previous = self.entries["peg"]
            if previous is not None:
                self.grasp_reference = dict(previous)
                previous["valid"] = False
                previous["reason"] = "tabletop_geometry_invalid_after_grasp"
        elif raw["peg"] is not None:
            peg = raw["peg"]
            self.entries["peg"] = dict(peg, age=0, fresh=True, valid=True, source="current_head")
        if self.reliable_pair is not None:
            self.reliable_pair["age"] += 1
        if not interaction and raw["peg"] is not None and raw["fixture"]["valid"] and self.entries["fixture"]["valid"]:
            self.reliable_pair = {"relative_xy":(np.asarray(raw["peg"]["xy"])-raw["fixture"]["xy"]).tolist(),
                                  "peg_xy":raw["peg"]["xy"], "fixture_xy":raw["fixture"]["xy"],
                                  "relative_tip_xy":(np.asarray(raw["peg"]["tip_xy"])-raw["fixture"]["xy"]).tolist(),
                                  "age":0, "source":"same_current_head_packet", "observation":self.observations}
        return raw

    def current_free_pair(self):
        fixture=self.entries["fixture"]
        if self.latest is None or self.latest["peg"] is None or self.pending_fixture is not None:
            return None
        if fixture is None or not fixture["valid"] or not fixture["fresh"] or not self.latest["fixture"]["valid"]:
            return None
        raw=self.latest
        return {"relative_xy":(np.asarray(raw["peg"]["xy"])-raw["fixture"]["xy"]).tolist(),
                "relative_tip_xy":(np.asarray(raw["peg"]["tip_xy"])-raw["fixture"]["xy"]).tolist(),
                "peg_xy":raw["peg"]["xy"],"fixture_xy":raw["fixture"]["xy"],"age":0,
                "source":"same_current_head_packet","observation":self.observations}

    def activate_free_reference(self,pair):
        self.entries["peg"]=dict(self.latest["peg"],age=0,fresh=True,valid=True,source="current_head_supported_reinvocation")
        self.reliable_pair=pair
        self.grasp_reference=None

    def pickup_vector(self):
        """Only a confirmed, same-packet free-object/fixture pair can start motion."""
        if self.latest is None or self.latest["peg"] is None or self.pending_fixture is not None:
            return None
        fixture = self.entries["fixture"]
        peg = self.entries["peg"]
        if fixture is None or peg is None or not fixture["valid"] or not peg["valid"]:
            return None
        if not fixture["fresh"] or not peg["fresh"]:
            return None
        return np.asarray(self.reliable_pair["relative_xy"],dtype=float)

    def pickup_tip_vector(self):
        if self.pickup_vector() is None:
            return None
        return np.asarray(self.reliable_pair["relative_tip_xy"],dtype=float)

    def feature_vector(self):
        # A historical pair remains historical as a unit through occlusion and contradiction.
        if self.reliable_pair is None:
            return None
        return np.asarray(self.reliable_pair["relative_xy"],dtype=float)

    def debug(self):
        return {"observations": self.observations, "entries": self.entries,
                "grasp_reference": self.grasp_reference, "reliable_pair":self.reliable_pair,
                "pickup_geometry_applicable":self.pickup_vector() is not None, "latest": self.latest}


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


def execution_row_bound(parameters, prefix):
    # Unique source-phase progress and the active attempt's finite completion can
    # each consume one maximum source phase. Waiting/repetition has its own budget.
    phase_lengths = np.diff(parameters["boundaries"], axis=1)+1
    source_progress = int(np.max(phase_lengths, axis=0).sum())
    return int(parameters["execution_budget_rows"])+2*source_progress+2*phase_lengths.shape[1]*prefix


def pose_errors(recorded, current, arm):
    position = np.linalg.norm(recorded[:,arm:arm+3]-current[arm:arm+3],axis=1)
    source_q = recorded[:,arm+3:arm+7]
    current_q = current[arm+3:arm+7]
    cosine = np.abs(source_q@current_q)/(np.linalg.norm(source_q,axis=1)*np.linalg.norm(current_q))
    orientation = 2*np.arccos(np.clip(cosine,0,1))
    return position, orientation


def source_orientation_radius(parameters, arm):
    state = parameters["states"][:,arm+3:arm+7]
    target = parameters["actions"][:,arm+3:arm+7]
    agreement = np.abs(np.sum(state*target,axis=1))/(np.linalg.norm(state,axis=1)*np.linalg.norm(target,axis=1))
    return max(float(np.quantile(2*np.arccos(np.clip(agreement,0,1)),.95)),1e-6)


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
        from interaction_evidence import backproject_plane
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


class Policy:
    def __init__(self, bundle_dir, parameters=None, configuration=None):
        self.bundle_dir = Path(bundle_dir)
        self.configuration = configuration or json.loads((self.bundle_dir/"selection.json").read_text())
        if parameters is None:
            manifest = json.loads((self.bundle_dir/"manifest.json").read_text())
            for filename, expected in manifest["artifacts"].items():
                if sha256(self.bundle_dir/filename) != expected:
                    raise ValueError(f"Artifact identity mismatch for {filename}")
            with np.load(self.bundle_dir/"parameters.npz", allow_pickle=False) as archive:
                parameters = {key: archive[key] for key in archive.files}
        self.parameters = parameters
        self.extractor = Features(self.configuration, parameters)
        self.memory = FeatureMemory(self.extractor)
        self.reset()

    def reset(self):
        self.memory.reset()
        self.packet = None
        self.stage = 0
        self.reference = None
        self.arm = None
        self.plan = None
        self.cursor = 0
        self.issued = []
        self.last_action = None
        self.robot_state = None
        self.terminal = False
        self.sequence_end = False
        self.terminal_reason = None
        self.transitions = []
        self.effect = {"relation": "unknown", "insertion_depth": "unknown"}
        self.reference_distance = None
        self.pending_predictions = None
        self.measured_attainment = "unknown"
        self.reinvocations = 0
        self.waiting_reason = None
        self.hold_measured = False
        self.boundary_effects = []
        self.last_boundary_record = None
        self.phase_progress = [0, 0, 0, 0]
        self.committed_progress_issued = 0
        self.nonprogress_issued = 0
        self.retention_invalidated_reason = None
        self.goal_clear_support = None

    def _observe(self, observation):
        image = get_field(observation, "rgb")
        state = get_field(observation, "robot_state")
        if image is None or state is None:
            raise ValueError("Current RGB and measured robot_state are required")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("Current measured state must be finite EE16")
        metadata = (get_field(observation, "timestamp"), get_field(observation, "action_index"))
        digest = hashlib.blake2b(digest_size=16)
        digest.update(np.ascontiguousarray(image).tobytes())
        digest.update(state.tobytes())
        digest.update(repr(metadata).encode())
        packet = digest.hexdigest()
        self.robot_state = state.copy()
        if packet != self.packet:
            interaction = bool(self.arm is not None and self.stage > 0)
            self.memory.update(image, interaction=interaction)
            self.packet = packet
            relation = self.memory.latest["effect"]
            self.effect = {"relation": relation, "insertion_depth": "unknown",
                           "provenance": "current_head_visible_relation", "physical_success": "unassessed"}
        if self.last_action is not None and self.arm is not None:
            difference = float(np.linalg.norm(state[self.arm:self.arm+3]-self.last_action[self.arm:self.arm+3]))
            self.measured_attainment = {"position_error_m": difference,
                                        "within_recorded_tracking_envelope": bool(difference <= float(self.parameters["tracking_radius"]))}

    def _record_boundary(self,decision,status):
        key=(self.packet,self.stage,self.cursor,len(self.issued),decision,status)
        if key!=self.last_boundary_record:
            self.boundary_effects.append({"skill":int(self.stage),"decision":decision,"effect_status":status,
                "observed_fixture_relation":self.effect["relation"],"measured_gripper":float(self.robot_state[self.arm+7]),
                "issued_count":len(self.issued),"observation":self.memory.observations})
            self.last_boundary_record=key

    def _try_current_pickup(self, complete_unfinished_acquisition=False):
        pair=self.memory.current_free_pair()
        if pair is None:
            self.waiting_reason="unfinished_grasp_waiting_for_consistent_current_geometry"
            self.hold_measured=False
            return "unknown_geometry"
        relative=np.asarray(pair["relative_xy"])
        reference,arm,distance_to_reference=choose_reference(self.parameters,relative)
        closed_entry = self.robot_state[arm+7]<=self.configuration["release_threshold"]
        unfinished_entry = bool(complete_unfinished_acquisition and closed_entry)
        if closed_entry and not unfinished_entry:
            return "unsupported_open_gripper_entry"
        ends=self.parameters["episode_ends"]
        origin=0 if reference==0 else int(ends[reference-1])
        stop=max(1,int(self.parameters["acquisition_rows"][reference]))
        recorded=self.parameters["states"][origin:origin+stop]
        position_error,orientation_error=pose_errors(recorded,self.robot_state,arm)
        orientation_radius=source_orientation_radius(self.parameters,arm)
        position_radius=float(self.parameters["reinvoke_radius"])
        eligible=(position_error<=position_radius)&(orientation_error<=orientation_radius)
        if unfinished_entry:
            # The source opens before this unfinished approach, then performs its
            # complete acquisition. Closed feedback alone establishes no grasp.
            eligible &= self.parameters["actions"][origin:origin+stop,arm+7]>self.configuration["release_threshold"]
        if not np.any(eligible):
            self.waiting_reason="fresh_mode_pose_outside_demonstrated_entry_support"
            self.hold_measured=True
            return "unsupported_pose"
        if self.nonprogress_issued >= int(self.parameters["execution_budget_rows"]):
            self.terminal = True
            self.terminal_reason = "recorded_nonprogress_budget_exhausted_before_another_invocation"
            return "budget_exhausted"
        score=(position_error/position_radius)**2+(orientation_error/orientation_radius)**2
        closest=int(np.argmin(np.where(eligible,score,np.inf)))
        previous=self.stage
        self.memory.activate_free_reference(pair)
        self.reference,self.arm,self.reference_distance=reference,arm,distance_to_reference
        self.stage=0
        self.plan=make_plan(self.parameters,self.configuration,reference,0,self.robot_state,relative,
                            start_override=closest,tip_relative=np.asarray(pair["relative_tip_xy"]))
        self.cursor=0
        self.waiting_reason=None
        self.hold_measured=False
        self.retention_invalidated_reason=None
        self.reinvocations+=1
        decision="complete_supported_unfinished_acquisition" if unfinished_entry else "supported_open_gripper_reinvocation"
        self.transitions.append({"from":previous,"to":0,"decision":decision,
            "source_row":closest,"active_arm":arm,"reference":reference,"effect":"free_object_visible",
            "updated_features":relative.tolist(),"entry_position_error_m":float(position_error[closest]),
            "entry_orientation_error_rad":float(orientation_error[closest]),"orientation_support_radius_rad":orientation_radius})
        return "started"

    def _visible_goal_with_clear_arm(self):
        fixture = self.memory.entries["fixture"]
        if (self.effect["relation"]!="object_over_fixture" or self.memory.latest["peg"] is not None
                or self.robot_state[self.arm+7]<=self.configuration["release_threshold"]
                or self.memory.pending_fixture is not None or fixture is None
                or not fixture["valid"] or not fixture["fresh"]):
            return False
        positive = self.parameters["visible_goal_clear_states"]
        contact = self.parameters["contact_pose_states"]
        positive = positive[positive[:,0]==self.arm,1:]
        contact = contact[contact[:,0]==self.arm,1:]
        positive_position,positive_orientation=pose_errors(positive,self.robot_state,self.arm)
        contact_position,contact_orientation=pose_errors(contact,self.robot_state,self.arm)
        position_radius=float(self.parameters["reinvoke_radius"])
        orientation_radius=source_orientation_radius(self.parameters,self.arm)
        positive_score=(positive_position/position_radius)**2+(positive_orientation/orientation_radius)**2
        contact_score=(contact_position/position_radius)**2+(contact_orientation/orientation_radius)**2
        eligible=(positive_position<=position_radius)&(positive_orientation<=orientation_radius)
        closest=int(np.argmin(np.where(eligible,positive_score,np.inf)))
        supported=bool(np.any(eligible) and positive_score[closest]<contact_score.min())
        self.goal_clear_support={"supported":supported,"positive_position_error_m":float(positive_position[closest]),
            "positive_orientation_error_rad":float(positive_orientation[closest]),
            "positive_score":float(positive_score[closest]),"contact_score":float(contact_score.min()),
            "provenance":"current_visible_goal_and_source_postrelease_clear_pose_support"}
        return supported

    def _visible_placement_contradiction(self,reason):
        if self.memory.latest["peg"] is not None:
            result=self._try_current_pickup()
            if self.terminal:
                return
            if result in ("started","unknown_geometry"):
                self._record_boundary("reacquire_visible_free_object",result)
                return
        self.effect["placement"]="contradicted_by_visible_empty_fixture"
        self.terminal=True
        self.terminal_reason=reason
        self._record_boundary("end_without_supported_placement_recovery","contradicted")

    def _advance(self):
        previous = self.stage
        raw = self.memory.latest
        relative = self.memory.feature_vector()
        if self.stage == 0 and (self.robot_state[self.arm+7]>self.configuration["release_threshold"] or raw["peg"] is not None):
            result=self._try_current_pickup(complete_unfinished_acquisition=True)
            if result not in ("started","unknown_geometry"):
                self.waiting_reason="unfinished_acquisition_requires_supported_precontact_pose"
                self.hold_measured=True
            if raw["peg"] is not None:
                self.effect["pickup"]="current_free_object_prevents_acquisition_completion"
            self._record_boundary("pickup_reinvocation_or_unfinished_acquisition",result)
            return
        if self.stage == 1 and self.memory.current_free_pair() is not None:
            self.retention_invalidated_reason = "confirmed_current_free_object_after_carry"
            result=self._try_current_pickup()
            if self.terminal:
                return
            if result in ("started","unknown_geometry"):
                self._record_boundary("reacquire_after_visible_carry_contradiction",result)
                return
            self.effect["pickup"] = "contradicted_by_visible_free_object_after_carry"
            self.terminal = True
            self.terminal_reason = "source_object_remains_free_after_carry_without_supported_recovery"
            self.transitions.append({"from": 1, "to": "unsupported_recovery", "decision": "end_on_reliable_task_contradiction",
                                     "effect": self.effect["pickup"]})
            return
        if self.stage == 1:
            gripper = float(self.robot_state[self.arm+7])
            if gripper > self.configuration["release_threshold"]:
                self.retention_invalidated_reason = "measured_opening_after_source_carry"
            if self.retention_invalidated_reason is not None:
                if self._visible_goal_with_clear_arm():
                    self.effect["retention"]="object_currently_observed_over_fixture"
                    self.effect["arm_clear"]="source_supported_measured_pose"
                    self.terminal=True
                    self.terminal_reason="visible_goal_with_source_supported_arm_clear"
                    self._record_boundary("end_on_observed_goal_and_clear_arm","current_source_supported_effect")
                    return
                self.effect["retention"] = "unknown_after_measured_opening_without_supported_reacquisition"
                self.waiting_reason = "precision_requires_supported_object_retention"
                self.hold_measured = True
                self._record_boundary("await_supported_retention_or_current_pickup", "unknown_attachment")
                return
            if gripper > self.configuration["closed_threshold"]:
                self.effect["retention"] = "unknown_while_carry_closure_unfinished"
                self.waiting_reason = "unfinished_carry_measured_gripper_not_yet_closed"
                self.hold_measured = False
                self._record_boundary("continue_committed_carry_tail", "unknown_closure_attainment")
                return
            self.effect["retention"] = "source_supported_closed_carry_with_hidden_attachment_unknown"
        if self.stage == 2:
            if (self.robot_state[self.arm+7]<self.configuration["closed_threshold"]
                    and self.plan[-1,self.arm+7]>self.configuration["release_threshold"]):
                self.waiting_reason="unfinished_release_measured_gripper_still_closed"
                self.hold_measured=False
                self._record_boundary("continue_committed_release_tail","unknown_release_attainment")
                return
            if self.effect["relation"]=="empty_fixture":
                self._visible_placement_contradiction("visible_empty_fixture_after_release_without_supported_recovery")
                return
            self._record_boundary("withdraw_after_release",self.effect["relation"])
        if self.stage == 3 and (self.robot_state[self.arm+7]<self.configuration["closed_threshold"]
                and self.plan[-1,self.arm+7]>self.configuration["release_threshold"]):
            self.waiting_reason="unfinished_final_release_measured_gripper_still_closed"
            self.hold_measured=False
            self._record_boundary("continue_committed_final_release_tail","unknown_release_attainment")
            return
        if self.stage == 3 and self.effect["relation"]=="empty_fixture":
            self._visible_placement_contradiction("visible_empty_fixture_after_withdrawal_without_supported_recovery")
            return
        if self.stage in (0,1):
            self._record_boundary("continue_nominal_committed_skill","source_supported_inference_with_hidden_attachment_unknown")
        self.waiting_reason = None
        self.hold_measured=False
        self.stage += 1
        if self.stage == 4:
            self.sequence_end = True
            self.terminal = True
            self.terminal_reason = "demonstrated_sequence_end"
            self.plan = None
            return
        self.transitions.append({"from": previous, "to": self.stage,
                                 "decision": "continue_nominal_committed_sequence",
                                 "effect": self.effect["relation"],
                                 "certainty": "demonstration_supported_inference" if self.effect["relation"] != "unknown" else "unknown"})
        self.plan = make_plan(self.parameters, self.configuration, self.reference, self.stage,
                              self.robot_state, relative,entry_command=self.last_action)
        self.cursor = 0

    def predict(self, observation, horizon=16):
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("horizon must be positive")
        self._observe(observation)
        if self.terminal:
            return normalize_actions(np.repeat(self.robot_state[None], horizon, axis=0))
        relative = self.memory.feature_vector()
        if self.reference is None:
            if self.effect["relation"]=="object_over_fixture" and self.memory.latest["peg"] is None:
                self.terminal=True
                self.terminal_reason="visible_goal_before_acquisition"
                return normalize_actions(np.repeat(self.robot_state[None],horizon,axis=0))
            relative = self.memory.pickup_vector()
            if relative is None:
                if self.nonprogress_issued >= int(self.parameters["execution_budget_rows"]):
                    self.terminal = True
                    self.terminal_reason = "recorded_nonprogress_budget_exhausted_without_applicable_geometry"
                return normalize_actions(np.repeat(self.robot_state[None], horizon, axis=0))
            self.reference, self.arm, self.reference_distance = choose_reference(self.parameters, relative)
            self.plan = make_plan(self.parameters, self.configuration, self.reference, 0, self.robot_state, relative,tip_relative=self.memory.pickup_tip_vector())
        if self.cursor >= len(self.plan):
            self._advance()
        if self.terminal:
            return normalize_actions(np.repeat(self.robot_state[None], horizon, axis=0))
        unfinished_plan = self.cursor < len(self.plan) and not self.hold_measured
        if self.nonprogress_issued >= int(self.parameters["execution_budget_rows"]) and not unfinished_plan:
            self.terminal = True
            self.terminal_reason = "recorded_nonprogress_budget_exhausted_while_awaiting_supported_progress"
            return normalize_actions(np.repeat(self.robot_state[None], horizon, axis=0))
        if self.hold_measured:
            return normalize_actions(np.repeat(self.robot_state[None],horizon,axis=0))
        indices = np.minimum(np.arange(self.cursor, self.cursor+horizon), len(self.plan)-1)
        result = self.plan[indices].copy()
        self.pending_predictions = result.copy()
        return result

    def on_action_issued(self, action):
        if self.terminal:
            raise RuntimeError("Terminal diagnostics require the bridge to stop before sending")
        target = np.asarray(action, dtype=np.float32)
        if target.shape != (16,) or not np.isfinite(target).all():
            raise ValueError("Accepted target must be finite RAW16")
        self.issued.append(target.copy())
        self.last_action = target.copy()
        planned_step = bool(self.plan is not None and self.cursor < len(self.plan) and not self.hold_measured
                            and np.allclose(target, self.plan[self.cursor], rtol=0.0, atol=8*np.finfo(np.float32).eps))
        if planned_step and self.cursor >= self.phase_progress[self.stage]:
            self.phase_progress[self.stage] = self.cursor+1
            self.committed_progress_issued += 1
        else:
            self.nonprogress_issued += 1
        if self.plan is not None:
            self.cursor = min(self.cursor+1, len(self.plan))

    def get_debug_state(self):
        names = ["approach_and_grasp", "lift_and_transfer", "engage_and_release", "reclose_seat_release_and_withdraw"]
        return {"terminal": bool(self.terminal), "sequence_end": bool(self.sequence_end),
                "terminal_reason": self.terminal_reason, "task_effect": self.effect,
                "active_skill": names[self.stage] if self.stage < 4 else "sequence_end",
                "stage_index": int(self.stage), "plan_cursor": int(self.cursor),
                "plan_rows": 0 if self.plan is None else int(len(self.plan)),
                "reference_episode_index": self.reference, "reference_distance": self.reference_distance,
                "active_arm_offset": self.arm, "issued_count": len(self.issued),
                "committed_progress_issued": self.committed_progress_issued,
                "nonprogress_issued": self.nonprogress_issued, "phase_progress": self.phase_progress,
                "nonprogress_budget_rows": int(self.parameters["execution_budget_rows"]),
                "retention_invalidated_reason": self.retention_invalidated_reason,
                "goal_clear_support": self.goal_clear_support,
                "measured_attainment": self.measured_attainment, "waiting_reason":self.waiting_reason,
                "transitions": self.transitions[-8:], "boundary_effects":self.boundary_effects[-8:], "reinvocations": self.reinvocations,
                "feature_state": self.memory.debug(),
                "execution_prefix": self.configuration["execute_action_steps"], "prediction_horizon": 16}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
