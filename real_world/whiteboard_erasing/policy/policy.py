"""Classical scene registration and committed demonstration skill execution."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from semantic import ToolMatcher,held_geometry_compatible
from motion import parameterize, actual_pixel_path, fit_relative_release
from acquisition import acquisition_displacement, acquisition_support


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_actions(actions):
    actions = np.asarray(actions, dtype=np.float64).copy()
    for offset in (0, 8):
        quaternions = actions[:, offset + 3:offset + 7]
        norm = np.linalg.norm(quaternions, axis=1, keepdims=True)
        actions[:, offset + 3:offset + 7] = quaternions / np.maximum(norm, 1e-12)
        actions[:, offset + 7] = np.clip(actions[:, offset + 7], 0, 1)
    return actions


def free_body_compatible(tool,config):
    if tool is None:return False
    model=config.get('free_body_geometry')
    if model is None:return True
    # Classification uses the complete-body shape, independently of the
    # metric controller's source-position support. A one-pixel area/depth
    # extremum is not evidence that a visibly complete rectangle disappeared.
    design=np.array([1.,tool['xy'][1]])
    values=np.array([tool['size'][0],tool['size'][1],np.log(tool['area'])])
    expected=design@np.asarray(model['coefficients'])
    resolution=np.array([model.get('bbox_width_height_resolution_px',1.),model.get('bbox_width_height_resolution_px',1.),0.])
    return bool(np.all(np.abs(values-expected)<=np.asarray(model['residual_bounds'])+resolution+1e-10))


def body_box_overlap(first,second):
    first_xy=np.asarray(first['xy']);second_xy=np.asarray(second['xy'])
    first_size=np.asarray(first['size']);second_size=np.asarray(second['size'])
    overlap=np.maximum(np.minimum(first_xy+first_size/2,second_xy+second_size/2)
                       -np.maximum(first_xy-first_size/2,second_xy-second_size/2),0)
    intersection=float(np.prod(overlap))
    return intersection/float(np.prod(first_size)+np.prod(second_size)-intersection)


def extract_features(rgb, config, alternative=False):
    image = cv2.resize(np.asarray(rgb, dtype=np.uint8), (320, 240))
    values = image.astype(np.float64)
    excess = values[:, :, 1] - (values[:, :, 0] + values[:, :, 2]) / 2
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    if alternative:
        mask = ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85)
                & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 35)).astype(np.uint8)
    else:
        mask = ((excess > config['green_excess'])
                & (values[:, :, 1] > values[:, :, 0])
                & (values[:, :, 1] > values[:, :, 2])).astype(np.uint8)
    board = np.zeros((240, 320), dtype=np.uint8)
    x0, y0, x1, y1 = config['board_roi']
    board[y0:y1, x0:x1] = 1
    ink = cv2.morphologyEx(mask * board, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ink)
    marks = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if (config['mark_area_min'] <= area <= config['mark_area_max']
                and 3 <= width and 3 <= height):
            pixels = excess[labels == index]
            extent = area / max(width * height, 1)
            cx,cy = np.rint(centers[index]).astype(int)
            neighborhood = hsv[max(0,cy-12):min(240,cy+13),max(0,cx-12):min(320,cx+13)]
            board_visibility = float(np.mean((neighborhood[:,:,1]<70)&(neighborhood[:,:,2]>65)))
            if extent > config['mark_extent_max'] or board_visibility < config['mark_background_min']:
                continue
            shape_confidence = min(width, height) / max(width, height)
            shape_patch=(labels[max(0,cy-9):cy+10,max(0,cx-9):cx+10]==index).astype(np.uint8)
            descriptor=np.packbits(shape_patch.ravel()).tobytes().hex()
            marks.append({'xy': centers[index].tolist(), 'area': int(area), 'shape_descriptor':descriptor,
                          'size': [int(width), int(height)], 'board_visibility': board_visibility,
                          'confidence': float(min(1, np.median(pixels) / 20) * shape_confidence)})
    # The eraser is a filled green rectangle, several times the ink component area.
    tool_mask = ((hsv[:, :, 0] >= 44) & (hsv[:, :, 0] <= 60)
                 & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 45)).astype(np.uint8)
    tool_mask = cv2.morphologyEx(tool_mask, cv2.MORPH_OPEN, np.ones((3, 7), np.uint8))
    tool_mask[:55] = 0
    tool_mask[185:] = 0
    tool_mask[:, :50] = 0
    tool_mask[:, 270:] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(tool_mask)
    tools = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        fill = area / max(width * height, 1)
        if config['tool_area_min'] <= area <= 900 and 12 <= width <= 55 and 6 <= height <= 35 and fill >= .45:
            tools.append({'xy': centers[index].tolist(), 'area': int(area),
                          'size': [int(width), int(height)], 'bbox_xywh':[int(x),int(y),int(width),int(height)], 'fill': float(fill),
                          'confidence': float(min(1, area / 180) * fill)})
    tools.sort(key=lambda tool: tool['area'], reverse=True)
    staged=[]
    for tool in tools:
        if tool['size'][0]>=1.5*tool['size'][1] and tool['fill']>=.65:
            body=dict(tool)
            x,y,width,height=tool['bbox_xywh']
            body['appearance_centroid_xy']=body['xy']
            body['xy']=[float(x+(width-1)/2),float(y+(height-1)/2)]
            if free_body_compatible(body,config):staged.append(body)
    return {'marks': sorted(marks, key=lambda mark: mark['xy'][0]),
            'tool': tools[0] if tools else None, 'staged_tool':staged[0] if staged else None, 'image': image,
            'excess': excess, 'hsv': hsv}


class FeatureState:
    def __init__(self, config, matcher=None):
        self.config = config
        self.matcher=matcher
        self.semantic={}
        self.held_arms=[]
        self.targets = []
        self.tool = None
        self.staged_tool=None
        self.observation_count = 0
        self.signature = None
        self.last_features = None
        self.last_robot_state = None
        self.contradictions = 0
        self.tentative = []
        self.manipulation_started = False
        self.unmatched_hypotheses = []

    def update(self, rgb, robot_state, issued, metadata=None, rgb_views=None, semantic_evidence=None, view_descriptors=None):
        view_bytes=b''.join(np.asarray(value).tobytes() for key,value in sorted((rgb_views or {}).items()) if key!='head')
        signature = hashlib.sha256(np.asarray(rgb).tobytes() + np.asarray(robot_state).tobytes()
                                   + repr(metadata).encode()+view_bytes).hexdigest()
        if signature == self.signature:
            return False
        self.signature = signature
        self.observation_count += 1
        current = extract_features(rgb, self.config)
        if self.matcher is not None and rgb_views:
            self.semantic=semantic_evidence if semantic_evidence is not None else self.matcher.observe_views(rgb_views,view_descriptors)
        self.held_arms=[]
        for arm,camera in enumerate(self.config.get('arm_wrist_cameras',[])):
            evidence=self.semantic.get(camera,{})
            if evidence.get('verified') and robot_state[8*arm+7]<self.config.get('global_measured_grip_threshold',self.config['global_grip_threshold'])[arm]:
                relation=self.config.get('held_wrist_support',[{},{}])[arm]
                if not relation or held_geometry_compatible(evidence,relation):
                    self.held_arms.append(arm)
        if current['tool'] is not None and self.config.get('tool_geometry'):
            possibilities=[]
            for arm,geometry in enumerate(self.config['tool_geometry']):
                if robot_state[8*arm+7] < self.config.get('global_measured_grip_threshold',self.config['global_grip_threshold'])[arm]:
                    expected=(np.asarray(geometry['pixel_from_xyz']) @ robot_state[8*arm:8*arm+3]
                              + np.asarray(geometry['intercept']))
                    error=float(np.linalg.norm(np.asarray(current['tool']['xy'])-expected))
                    possibilities.append(error/geometry['geometry_residual_bound_px'])
            if possibilities and min(possibilities)>1:
                current['tool']=None
                self.contradictions+=1
        self.last_features = current
        self.last_robot_state = np.asarray(robot_state).copy()
        thresholds=self.config.get('global_measured_grip_threshold',self.config.get('global_grip_threshold',[.65,.65]))
        if issued>0 and any(robot_state[8*arm+7]<thresholds[arm] for arm in (0,1)):
            self.manipulation_started=True
        for target in self.targets:
            target['age_observations'] += 1
            target['fresh'] = False
        detections = [mark for mark in current['marks']
                      if current['tool'] is None or np.any(np.abs(
                          np.asarray(mark['xy'])-current['tool']['xy']) > np.asarray(current['tool']['size'])/2)]
        used = set()
        if self.targets and detections:
            cost = np.linalg.norm(np.asarray([target['xy'] for target in self.targets])[:, None]
                                  - np.asarray([mark['xy'] for mark in detections])[None], axis=2)
            rows, columns = linear_sum_assignment(cost)
            for row, column in zip(rows, columns):
                if cost[row, column] <= self.config['association_px']:
                    target = self.targets[row]
                    detection = detections[column]
                    descriptor=np.unpackbits(np.frombuffer(bytes.fromhex(detection['shape_descriptor']),dtype=np.uint8))
                    template=np.unpackbits(np.frombuffer(bytes.fromhex(target['shape_template']),dtype=np.uint8))
                    similarity=float(np.sum(descriptor*template)/max(np.sqrt(np.sum(descriptor)*np.sum(template)),1))
                    if detection['confidence'] >= self.config['confidence_min'] and similarity >= self.config['shape_similarity_min']:
                        target['shape_similarity']=similarity
                        if target['effect'] == 'erased':
                            self.contradictions += 1
                        target.update(xy=detection['xy'], confidence=detection['confidence'],observed_ink_area=detection['area'],
                                      age_observations=0, fresh=True, valid=True,
                                      effect='visible_ink', clear_observations=0,
                                      source='current_head', last_seen_issued=int(issued))
                        used.add(int(column))
        for index, detection in enumerate(detections):
            if index in used or detection['confidence'] < self.config['confidence_min']:
                continue
            if current['tool'] is not None and np.linalg.norm(
                    np.asarray(current['tool']['xy']) - detection['xy']) < max(current['tool']['size']):
                continue
            if self.targets and min(np.linalg.norm(np.asarray(target['xy']) - detection['xy'])
                                    for target in self.targets) <= self.config['association_px']:
                continue
            if self.manipulation_started and self.targets:
                self.unmatched_hypotheses.append({'xy':detection['xy'],'observation':self.observation_count,
                                                  'status':'unsupported_new_ink_after_manipulation'})
                self.unmatched_hypotheses=self.unmatched_hypotheses[-8:]
                continue
            if self.observation_count > 1:
                previous = next((candidate for candidate in self.tentative
                                 if np.linalg.norm(np.asarray(candidate['xy'])-detection['xy'])<3),None)
                if previous is None:
                    self.tentative.append({'xy':detection['xy'],'count':1})
                    continue
                previous['count'] += 1
                previous['xy'] = detection['xy']
                if previous['count'] < 2:
                    continue
            self.targets.append(dict(xy=detection['xy'], confidence=detection['confidence'],
                                     age_observations=0, fresh=True, valid=True,
                                     effect='visible_ink', clear_observations=0,
                                     source='current_head', last_seen_issued=int(issued), swept=False, measured_sweep_support=False,
                                     shape_template=detection['shape_descriptor'],shape_similarity=1.0,observed_ink_area=detection['area']))
        for target in self.targets:
            if current['tool'] is not None and self.config.get('tool_geometry'):
                for arm in (0,1):
                    if (arm in self.held_arms and robot_state[8*arm+7]<thresholds[arm]
                            and robot_state[8*arm+2]<=self.config['global_contact_z'][arm]
                            and np.linalg.norm(np.asarray(current['tool']['xy'])-target['xy'])
                            <=self.config['tool_half_diagonal_px']):
                        target['measured_sweep_support']=True
            if target['fresh']:
                continue
            x, y = np.rint(target['xy']).astype(int)
            patch_hsv = current['hsv'][max(0, y-7):y+8, max(0, x-7):x+8]
            patch_excess = current['excess'][max(0, y-7):y+8, max(0, x-7):x+8]
            # Visible board pixels provide removal evidence only after a supported sweep.
            visible = np.mean((patch_hsv[:, :, 1] < 70) & (patch_hsv[:, :, 2] > 65)) > .92
            ink = np.count_nonzero((patch_excess > self.config['green_excess'])
                                   & (patch_hsv[:, :, 0] >= 35) & (patch_hsv[:, :, 0] <= 85)
                                   & (patch_hsv[:, :, 1] >= 25))
            if visible and ink < self.config['mark_area_min'] and target['swept'] and target.get('measured_sweep_support',False):
                target['clear_observations'] += 1
                if target['clear_observations'] >= 2:
                    target['effect'] = 'erased'
                    target['source'] = 'visible_board_after_issued_sweep'
            else:
                target['clear_observations'] = 0
                if target['effect'] != 'erased':
                    target['effect'] = 'unknown_occluded'
        if current['tool'] is not None:
            self.tool = dict(current['tool'], age_observations=0, source='current_head')
        elif self.tool is not None:
            self.tool['age_observations'] += 1
            self.tool['source'] = 'historical_head'
        if current['staged_tool'] is not None:
            self.staged_tool=dict(current['staged_tool'],age_observations=0,source='current_head_free_rectangle')
        elif self.staged_tool is not None:
            self.staged_tool['age_observations']+=1
            self.staged_tool['source']='historical_head_free_rectangle'
        return True

    def debug(self):
        return json.loads(json.dumps({'observation_count': self.observation_count, 'targets': self.targets,
                'tool': self.tool, 'staged_tool':self.staged_tool, 'contradictions': self.contradictions,
                'manipulation_started': self.manipulation_started,
                'unmatched_hypotheses': self.unmatched_hypotheses,
                'semantic_wrist_evidence':self.semantic,'visually_supported_held_arms':self.held_arms}))


def match_scene(source, targets):
    source = np.asarray(source, dtype=float).reshape(-1, 2)
    targets = np.asarray(targets, dtype=float).reshape(-1, 2)
    if len(source) == 0 or len(targets) == 0:
        return 1e6, np.empty((0, 2)), np.empty((0, 2))
    cost = np.linalg.norm(source[:, None] - targets[None], axis=2)
    rows, columns = linear_sum_assignment(cost)
    score = float(np.mean(cost[rows, columns]) + 45 * abs(len(source) - len(targets)))
    return score, source[rows], targets[columns]


def select_source(records, targets, robot_state, excluded=(), body=None, config=None):
    scores = []
    for index, record in enumerate(records):
        if index in excluded:
            continue
        score, _, _ = match_scene(record['marks'], targets)
        state_error = np.linalg.norm(np.asarray(record['initial_state'])[[0, 1, 2, 8, 9, 10]]
                                     - np.asarray(robot_state)[[0, 1, 2, 8, 9, 10]])
        scores.append((score + 10 * float(state_error), index))
    if not scores:
        raise ValueError('No supported source demonstration')
    nominal=min(scores)
    if body is None:return nominal
    nominal_record=records[nominal[1]]
    mode=nominal_record['moving_arms']
    supported=[]
    for score,index in scores:
        record=records[index]
        if record['moving_arms']!=mode or len(record['marks'])!=len(targets):continue
        reference=record['stages'][0]['acquisition_reference']
        if reference['status']!='supported_full_body_goal':continue
        overlap=body_box_overlap(body,reference['goal_body'])
        support=acquisition_support(config,record['stages'][0]['arm'],body)
        if support['supported']:
            displacement=acquisition_displacement(config,record['stages'][0]['arm'],body['xy'],reference['goal_xy'])
            supported.append((score,float(np.linalg.norm(displacement)),index))
    if not supported:return nominal
    score,_,index=min(supported)
    return score,index


def make_plan(source_actions, source_pixels, record, targets, calibration, state, start, stop,
              config, blend_entry=False, tool_xy=None):
    # Every generated contact row retains the demonstrated Z, orientation and grip.
    actions,_=parameterize(source_actions,record,targets,tool_xy,calibration,config)
    score,_,_=match_scene(record['marks'],targets)
    return normalize_actions(actions[start:stop]),float(score)


class Policy:
    def __init__(self, bundle_dir):
        self.bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((self.bundle_dir/'manifest.json').read_text())
        for name, expected in self.manifest['artifacts'].items():
            if sha256(self.bundle_dir/name) != expected:
                raise ValueError('Artifact identity mismatch: ' + name)
        self.structure = json.loads((self.bundle_dir/'structure.json').read_text())
        self.config = self.structure['config']
        self.records = self.structure['episodes']
        self.calibration = self.structure['calibration']
        self.relative_release=self.config.get('relative_release') or fit_relative_release(self.records)
        self.data = np.load(self.bundle_dir/'parameters.npz', allow_pickle=False)
        self.matcher=ToolMatcher(np.load(self.bundle_dir/'semantic_template.npz')['rgb'])
        self.reset()

    def reset(self):
        self.features = FeatureState(self.config,self.matcher)
        self.source_index = None
        self.segment_index = 0
        self.segment_progress = 0
        self.plan = None
        self.issued_history = []
        self.terminal = False
        self.sequence_end = False
        self.task_effect = 'unknown'
        self.last_state = None
        self.last_prediction = None
        self.decisions = []
        self.retry_mode = False
        self.episode_plan=None
        self.planned_stage=None
        self.retry_reference_area=None
        self.retry_reference_areas={}
        self.retry_progress='unobserved'
        self.reentry_budget_excluded=[]
        self.retry_no_progress=False
        self.termination_reason=None
        self.retry_start=None
        self.retry_end=None
        self.plan_source_start=None
        self.plan_source_stop=None
        self.plan_targets=[]
        self.retry_targets=[]
        self.plan_score = None
        self.measured_attainment_m = None
        self.waiting_for_release=False
        self.held_history=[]
        self.release_requests=[]
        self.acquisition_pending_stage=None
        self.held_grip_references={}
        self.plan_invocation=0
        self.current_release_requested=False

    def _target_positions(self):
        return [target['xy'] for target in self.features.targets if target['valid']]

    def _record(self):
        return self.records[self.source_index]

    def _segment(self):
        return self._record()['segments'][self.segment_index]

    def _new_plan(self):
        record=self._record();segment=self._segment();stage_index=segment['stage']
        tool=self.features.staged_tool
        tool_xy=tool['xy'] if tool is not None and tool['age_observations']==0 else None
        overlap=None
        self.plan_targets=self.retry_targets if self.retry_mode else [list(point) for point in self._target_positions()]
        if self.episode_plan is None or self.planned_stage!=stage_index:
            reference=record['stages'][stage_index]['acquisition_reference']
            overlap=body_box_overlap(tool,reference['goal_body']) if tool_xy is not None and reference['status']=='supported_full_body_goal' else None
            revised,_=parameterize(self.data[f'actions_{self.source_index}'],record,
                                    self._target_positions(),tool_xy if acquisition_support(self.config,record['stages'][stage_index]['arm'],tool if tool_xy is not None else None)['supported'] else None,self.calibration,self.config,
                                    stage_index=stage_index)
            if self.episode_plan is None:self.episode_plan=revised
            else:
                stage=record['stages'][stage_index]
                self.episode_plan[stage['entry']:stage['end']]=revised[stage['entry']:stage['end']]
            self.planned_stage=stage_index
        stage=record['stages'][stage_index]
        self.plan_invocation+=1
        self.current_release_requested=False
        supported=acquisition_support(self.config,stage['arm'],tool if tool_xy is not None else None)['supported']
        self.acquisition_pending_stage=stage_index if not supported and segment['kind']=='acquire' and not self.retry_mode else None
        start=self.retry_start if self.retry_mode else stage['entry']
        stop=self.retry_end if self.retry_mode else stage['end']
        self.plan_source_start=start;self.plan_source_stop=stop
        self.plan=normalize_actions(self.episode_plan[start:stop])
        self.plan_score=match_scene(record['marks'],self._target_positions())[0]
        self.segment_progress=0
        self.decisions.append({'issued':len(self.issued_history),'skill':segment['kind'],
            'source_id':record['id'],'source_start':start,'source_stop':stop,
            'entry_observation':self.features.observation_count,'choice':'committed_grasp_stage',
            'stage':stage_index,'plan_invocation':self.plan_invocation,'registration_score_px':self.plan_score,'entry_target_positions':self.plan_targets,
            'entry_tool_position':tool_xy,
            'source_acquisition_body_goal':stage['acquisition_reference'],
            'entry_acquisition_body_support':('current_full_body_metric_adaptation' if acquisition_support(self.config,stage['arm'],tool if tool_xy is not None else None)['supported'] else ('unknown_current_body_metric_correspondence_canonical_source_continuation' if tool_xy is not None else 'unknown_current_body_geometry_canonical_source_continuation')),
            'acquisition_geometry_support':acquisition_support(self.config,stage['arm'],tool if tool_xy is not None else None),
            'acquisition_effective_start_row':stage['entry'],
            'acquisition_reveal_updates':[],
            'acquisition_committed_tool_position':tool_xy if supported else None,
            'acquisition_delta_xy_m':acquisition_displacement(self.config,stage['arm'],tool_xy if acquisition_support(self.config,stage['arm'],tool if tool_xy is not None else None)['supported'] else None,stage['source_tool_xy']).tolist(),
            'body_source_overlap':overlap,'empirical_source_registration_support':self.config['acquisition_body_minimum_source_overlap'],
            'acquisition_metric_rule':self.config['acquisition_metric_rule'],
            'source_entry_feature_max_row':segment['causal_max_source_row'],
            'source_entry_feature_targets':len(segment['entry_feature_state']['targets'])})

    def _consider_acquisition_reveal(self):
        """One source-supported preclose update, preserving every accepted row.

        The previous arm may hide the released body at a stage boundary. Execute
        its demonstrated open approach while waiting for actual head evidence;
        use the first supported body before closure to commit the remaining
        pickup geometry. This is neither a stage restart nor repeated tracking.
        """
        if self.acquisition_pending_stage is None or self.plan is None:return
        stage=self._record()['stages'][self.acquisition_pending_stage]
        row=self.plan_source_start+self.segment_progress
        if row>=stage['closed_start']:
            self.acquisition_pending_stage=None
            return
        tool=self.features.staged_tool
        if tool is None or tool['age_observations']!=0:return
        support=acquisition_support(self.config,stage['arm'],tool)
        if not support['supported']:return
        revised,_=parameterize(self.data[f'actions_{self.source_index}'],self._record(),
            self.plan_targets,tool['xy'],self.calibration,self.config,
            stage_index=stage['index'],acquisition_start=row)
        revised=normalize_actions(revised)
        prefix=self.plan[:self.segment_progress].copy()
        previous_plan_sha256=hashlib.sha256(self.plan.tobytes()).hexdigest()
        self.episode_plan[row:stage['end']]=revised[row:stage['end']]
        self.plan[self.segment_progress:]=revised[row:self.plan_source_stop]
        assert np.array_equal(prefix,self.plan[:self.segment_progress])
        decision=self.decisions[-1]
        decision['acquisition_reveal_updates'].append({
            'observation':self.features.observation_count,'issued':len(self.issued_history),
            'source_row':row,'accepted_prefix_rows_preserved':self.segment_progress,
            'previous_plan_sha256':previous_plan_sha256,
            'corrected_plan_sha256':hashlib.sha256(self.plan.tobytes()).hexdigest(),
            'accepted_prefix_sha256':hashlib.sha256(prefix.tobytes()).hexdigest(),
            'frozen_ink_targets':json.loads(json.dumps(self.plan_targets)),
            'previous_body':decision.get('acquisition_committed_tool_position'),
            'current_body':json.loads(json.dumps(tool)),'measured_state':self.last_state.tolist(),
            'reason':'Previously occluded full body is now observed before the source closure.',
            'future_update_rule':'Acquisition is committed after this source-supported reveal.'})
        decision['initial_acquisition_body_support']=decision['entry_acquisition_body_support']
        decision['entry_acquisition_body_support']='current_full_body_preclose_reveal_metric_adaptation'
        decision['acquisition_committed_tool_position']=tool['xy']
        decision['acquisition_effective_start_row']=row
        decision['acquisition_geometry_support']=support
        decision['acquisition_delta_xy_m']=acquisition_displacement(self.config,stage['arm'],tool['xy'],stage['source_tool_xy']).tolist()
        self.acquisition_pending_stage=None

    def _track_held_grip_reference(self):
        if self.source_index is None or self.planned_stage is None or not self.issued_history:return
        stage=self._record()['stages'][self.planned_stage];arm=stage['arm']
        if self._active_kind() not in ('transport','wipe'):return
        if self.current_release_requested:return
        if self.issued_history[-1][8*arm+7]>=self._record()['grip_threshold'][arm]:return
        camera=self.config['arm_wrist_cameras'][arm]
        if not held_geometry_compatible(self.features.semantic.get(camera,{}),self.config['held_wrist_support'][arm]):return
        key=self.plan_invocation;value=float(self.last_state[8*arm+7])
        previous=self.held_grip_references.get(key)
        if previous is None:
            self.held_grip_references[key]={'source_index':self.source_index,'stage':stage['index'],'plan_invocation':self.plan_invocation,'minimum':value,'maximum':value,'observations':1,
                'first_observation':self.features.observation_count,'last_observation':self.features.observation_count,
                'last_issued':len(self.issued_history),'source':'current wrist held geometry, accepted closed target and measured grip'}
        else:
            previous.update(minimum=min(previous['minimum'],value),maximum=max(previous['maximum'],value),
                observations=previous['observations']+1,last_observation=self.features.observation_count,last_issued=len(self.issued_history))

    def _opening_evidence(self):
        stage=self._record()['stages'][self.planned_stage];arm=stage['arm']
        reference=self.held_grip_references.get(self.plan_invocation)
        model=self.relative_release[arm];requested=self.current_release_requested
        threshold=stage['measured_grip_threshold'];mode='source_absolute_fallback_missing_held_reference'
        if reference is not None and model['separated']:
            threshold=reference['minimum']+model['opening_growth_threshold'];mode='current_invocation_relative_opening'
        opened=bool(float(self.last_state[8*arm+7])>=threshold)
        return {'opened':opened,'requested':requested,'effective_threshold':threshold,'mode':mode,
            'relative_support':'supported' if reference is not None and model['separated'] else 'unknown_missing_or_unseparated_reference',
            'held_reference':dict(reference) if reference is not None else None,'source_calibration':dict(model)}

    def _effect(self):
        targets = self.features.targets
        if targets and all(target['effect'] == 'erased' for target in targets):
            return 'observed_ink_removed'
        if any(target['fresh'] and target['effect'] == 'visible_ink' for target in targets):
            return 'residual_visible_ink'
        return 'unknown'

    def _compatible_retry(self):
        self.reentry_budget_excluded=[]
        residual=[target for target in self.features.targets if target['fresh'] and target['effect']=='visible_ink']
        if not residual or not self.features.held_arms or self.features.tool is None:return None
        if self.features.tool['age_observations']!=0:return None
        candidates=[]
        for source_index,record in enumerate(self.records):
            for segment_index,segment in enumerate(record['segments']):
                arm=segment['arm']
                if not segment.get('retry_eligible') or arm not in self.features.held_arms:continue
                _,matched_source,_=match_scene(record['marks'],[target['xy'] for target in residual])
                supported_indices={int(np.argmin(np.linalg.norm(np.asarray(record['marks'])-point,axis=1))) for point in matched_source}
                if not any(target in supported_indices for target in segment['target_indices']):continue
                complete,_=parameterize(self.data[f'actions_{source_index}'],record,
                    [target['xy'] for target in residual],None,self.calibration,self.config)
                start=segment['retry_start'];offset=8*arm
                stage=record['stages'][segment['stage']]
                delta=complete[start,offset:offset+3]-self.data[f'actions_{source_index}'][start,offset:offset+3]
                expected=np.asarray(segment['retry_entry_measured_state'])[offset:offset+3]+delta
                position=float(np.linalg.norm(self.last_state[offset:offset+3]-expected))
                q=self.last_state[offset+3:offset+7];reference=np.asarray(segment['retry_entry_measured_state'])[offset+3:offset+7]
                angle=float(np.degrees(2*np.arccos(np.clip(abs(np.dot(q,reference)),0,1))))
                expected_pixel=self.data[f'pixels_{source_index}'][start,arm]+np.asarray(self.calibration[arm]['pixel_from_xyz'])@delta
                object_error=float(np.linalg.norm(np.asarray(self.features.tool['xy'])-expected_pixel))
                camera=self.config['arm_wrist_cameras'][arm]
                current_quad=np.asarray(self.features.semantic[camera]['quad'])
                source_quad=np.asarray(segment['retry_entry_feature_state']['semantic_wrist_evidence'][camera]['quad'])
                wrist_error=float(np.mean(np.linalg.norm(current_quad-source_quad,axis=1)))
                support=self.structure['reentry_support'][arm]
                compatible=(position<=support['position_m'] and angle<=support['orientation_deg']
                            and object_error<=support['object_geometry_px'] and wrist_error<=support['wrist_relative_quad_px']
                            and self.last_state[offset+7]<stage['measured_grip_threshold'])
                if compatible:
                    rows=stage['end']-start
                    required=rows+self.config['execute_action_steps']-1
                    evidence={'position_m':position,'orientation_deg':angle,'object_geometry_px':object_error,
                              'wrist_relative_quad_px':wrist_error,'source_suffix_rows':rows,
                              'execution_rows_with_maximum_prefix_padding':required}
                    if len(self.issued_history)+required<=self.structure['execution_budget_rows']:
                        candidates.append((position+angle*.001+object_error*.001,source_index,segment_index,complete,evidence))
                    else:
                        self.reentry_budget_excluded.append({'source_id':record['id'],'start':start,'stop':stage['end'],**evidence})
        return min(candidates,key=lambda item:item[0]) if candidates else None

    def _advance(self):
        if self.retry_mode:
            comparable={}
            for index,area in self.retry_reference_areas.items():
                target=self.features.targets[index]
                if target['effect']=='erased':comparable[index]=0
                elif target['fresh'] and target['effect']=='visible_ink':comparable[index]=target['observed_ink_area']
            decreased=any(area<self.retry_reference_areas[index] for index,area in comparable.items())
            self.retry_no_progress=bool(comparable and len(comparable)==len(self.retry_reference_areas) and not decreased)
            self.retry_progress='observed_decrease' if decreased else ('visible_no_decrease' if self.retry_no_progress else 'unknown')
            if self.retry_no_progress:
                self.sequence_end=True;self.terminal=True;self.termination_reason='no_observed_progress_after_supported_stroke';return
            if not decreased:
                self.sequence_end=True;self.terminal=True;self.termination_reason='supported_stroke_complete_progress_unknown';return
        else:
            segments=self._record()['segments']
            stage_index=self._segment()['stage']
            if stage_index+1<len(self._record()['stages']):
                arm=self._record()['stages'][stage_index]['arm']
                opening=self._opening_evidence()
                if not opening['requested'] or not opening['opened']:
                    self.waiting_for_release=True
                    return
                self.waiting_for_release=False
                self.segment_index=next(index for index,item in enumerate(segments) if item['stage']==stage_index+1)
                self._new_plan();return
        self.sequence_end=True;self.task_effect=self._effect()
        candidate=self._compatible_retry() if len(self.issued_history)<self.structure['execution_budget_rows'] else None
        if candidate is not None:
            _,self.source_index,self.segment_index,self.episode_plan,evidence=candidate
            self.retry_mode=True;self.sequence_end=False;self.planned_stage=self._segment()['stage']
            self.retry_start=self._segment()['retry_start'];self.retry_end=self._record()['stages'][self.planned_stage]['end']
            self.retry_targets=[list(target['xy']) for target in self.features.targets if target['fresh'] and target['effect']=='visible_ink']
            self.retry_reference_area=sum(target.get('observed_ink_area',0) for target in self.features.targets if target['fresh'])
            self.retry_reference_areas={index:target['observed_ink_area'] for index,target in enumerate(self.features.targets)
                                        if target['fresh'] and target['effect']=='visible_ink'}
            self._new_plan();self.decisions[-1].update(choice='visually_supported_board_stroke_reinvocation',entry_compatibility=evidence)
            return
        self.terminal=True
        self.termination_reason=('insufficient_budget_for_supported_reentry' if self.reentry_budget_excluded else
            ('observed_ink_removed' if self.task_effect=='observed_ink_removed' else 'source_sequence_complete_no_supported_reentry'))

    def predict(self, observation, horizon=16):
        if horizon != 16:
            raise ValueError('The declared public horizon is 16')
        state = np.asarray(observation.get('robot_state'), dtype=float)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError('A current measured RAW16 state is required')
        rgb = observation.get('rgb')
        if rgb is None:
            raise ValueError('Current head RGB is required')
        self.last_state = state.copy()
        views=observation.get('rgb_views',{})
        if any(camera not in views for camera in ('wrist_1','wrist_2')):
            raise ValueError('Current wrist_1 and wrist_2 RGB are required for observed held-tool identity')
        updated=self.features.update(rgb, state, len(self.issued_history),
                             (observation.get('timestamp'), observation.get('action_index')),views)
        if updated:self._track_held_grip_reference()
        for arm in self.features.held_arms:
            if arm not in self.held_history:self.held_history.append(arm)
        self.task_effect = self._effect()
        if self.terminal:
            return np.repeat(normalize_actions(state[None]), horizon, axis=0)
        if self.structure['execution_budget_rows']-len(self.issued_history)<self.config['execute_action_steps']:
            self.terminal=True;self.sequence_end=True
            self.termination_reason='demonstrated_execution_budget_exhausted' if len(self.issued_history)>=self.structure['execution_budget_rows'] else 'remaining_budget_cannot_fit_supported_execution_prefix'
            return np.repeat(normalize_actions(state[None]),horizon,axis=0)
        if self.source_index is None:
            if not self._target_positions():
                if len(self.issued_history) >= self.structure['execution_budget_rows']:
                    self.terminal = True
                    self.sequence_end = True
                self.last_prediction = np.repeat(normalize_actions(state[None]), horizon, axis=0)
                return self.last_prediction.copy()
            self.plan_score, self.source_index = select_source(self.records,self._target_positions(),state,body=self.features.staged_tool if self.features.staged_tool is not None and self.features.staged_tool['age_observations']==0 else None,config=self.config)
            self._new_plan()
        if self.plan is not None and self.segment_progress >= len(self.plan):
            self._advance()
        self._consider_acquisition_reveal()
        if self.terminal:
            return np.repeat(normalize_actions(state[None]), horizon, axis=0)
        if self.waiting_for_release:
            self.last_prediction=np.repeat(self.plan[-1:],horizon,axis=0)
            return self.last_prediction.copy()
        if self.issued_history:
            self.measured_attainment_m = float(np.linalg.norm(
                state[[0, 1, 2, 8, 9, 10]] - self.issued_history[-1][[0, 1, 2, 8, 9, 10]]))
        indices = np.minimum(np.arange(self.segment_progress, self.segment_progress + horizon), len(self.plan)-1)
        self.last_prediction = self.plan[indices].copy()
        return self.last_prediction.copy()

    def on_action_issued(self, action):
        action = np.asarray(action, dtype=float)
        if self.terminal:
            raise RuntimeError('The bridge must stop before issuing a terminal chunk')
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError('Accepted action must be finite RAW16')
        # The generic contract has one callback per accepted target, without receipt IDs.
        # Equal consecutive targets are genuine accepted commands and each advances.
        self.issued_history.append(action.copy())
        if self.waiting_for_release:return
        if self.plan is not None:
            segment = self._segment()
            start=self.plan_source_start
            stop=self.plan_source_stop
            source_row = min(start + self.segment_progress,stop-1)
            segment=next(item for item in self._record()['segments'] if item['start']<=source_row<item['stop'])
            source_action=self.data[f'actions_{self.source_index}'][source_row]
            pixels=actual_pixel_path(source_action[None],action[None],
                                     self.data[f'pixels_{self.source_index}'][source_row:source_row+1],self.calibration)[0]
            record=self._record()
            if segment['kind']=='place_release' and action[8*segment['arm']+7]>=record['grip_threshold'][segment['arm']]:
                key=[self.source_index,segment['stage']]
                if key not in self.release_requests:self.release_requests.append(key)
                self.current_release_requested=True
            if segment['kind']=='wipe':
                arm=segment['arm'];offset=8*arm
                if action[offset+7]<record['grip_threshold'][arm]:
                    for target in self.features.targets:
                        if np.linalg.norm(pixels[arm]-target['xy'])<=self.structure['tool_half_diagonal_px']:
                            target['swept']=True
            self.segment_progress += 1

    def _active_kind(self):
        if self.source_index is None or self.plan_source_start is None:return None
        row=min(self.plan_source_start+self.segment_progress,self.plan_source_stop-1)
        return next(item['kind'] for item in self._record()['segments'] if item['start']<=row<item['stop'])

    def get_debug_state(self):
        return {'terminal': bool(self.terminal), 'sequence_end': bool(self.sequence_end),
                'task_effect': self.task_effect, 'physical_success': 'unobserved',
                'source_id': self._record()['id'] if self.source_index is not None else None,
                'active_skill': self._active_kind(),
                'segment_index': int(self.segment_index), 'segment_progress': int(self.segment_progress),
                'source_row':int(min(self.plan_source_start+self.segment_progress,self.plan_source_stop-1)) if self.plan_source_start is not None else None,
                'plan_source_start':self.plan_source_start,'plan_source_stop':self.plan_source_stop,'committed_target_positions':self.plan_targets,
                'issued_count': len(self.issued_history),
                'last_issued': self.issued_history[-1].tolist() if self.issued_history else None,
                'measured_attainment_m': self.measured_attainment_m,
                'features': self.features.debug(), 'skill_effects':self._skill_effects(), 'decisions': json.loads(json.dumps(self.decisions[-8:])),
                'acquisition_pending_stage':self.acquisition_pending_stage,'plan_invocation':self.plan_invocation,
                'waiting_for_measured_release':self.waiting_for_release,
                'retry_mode': bool(self.retry_mode),'retry_no_progress':bool(self.retry_no_progress),
                'retry_progress':self.retry_progress,'retry_reference_areas':dict(self.retry_reference_areas),
                'reentry_budget_excluded':self.reentry_budget_excluded,
                'termination_reason':self.termination_reason,'planned_grasp_stage':self.planned_stage, 'sequence_budget_rows': self.structure['execution_budget_rows']}

    def _skill_effects(self):
        if self.source_index is None:return {'status':'unbound'}
        stage=self._record()['stages'][self.planned_stage]
        arm=stage['arm'];camera=self.config['arm_wrist_cameras'][arm]
        evidence=self.features.semantic.get(camera,{})
        opening=self._opening_evidence()
        closed=not opening['opened']
        held='supported' if arm in self.features.held_arms else ('contradictory_local_pose' if evidence.get('verified') and closed else 'unknown')
        requested=opening['requested']
        opened=not closed
        return {'stage':stage['index'],'arm':arm,'current_wrist':camera,
                'current_measured_grip':float(self.last_state[8*arm+7]),
                'measured_grip_threshold':opening['effective_threshold'],
                'relative_opening_evidence':opening,
                'source_command_grip_threshold':self._record()['grip_threshold'][arm],
                'gripper_local_acquisition_and_retention':held,'historically_observed_held_arms':list(self.held_history),
                'release_command_actually_issued':requested,'measured_grip_open':opened,
                'release_opening_effect':'supported' if requested and opened else ('unattained' if requested and closed else 'unknown'),
                'release_opening_scope':'Current opening after an accepted source release target. Historical opening observations remain in the consumer trace. Later empty-hand closure can change the current predicate.',
                'free_rectangle_current':self.features.staged_tool is not None and self.features.staged_tool['age_observations']==0,
                'current_retained_contact_applicable':bool(arm in self.features.held_arms and closed
                    and self.last_state[8*arm+2]<=self.config['global_contact_z'][arm]
                    and self.features.tool is not None and self.features.tool['age_observations']==0),
                'contact_effects':[{'target':index,'issued_sweep':target['swept'],'measured_held_low_contact_support':target['measured_sweep_support'],
                                  'visible_removal':target['effect']=='erased'} for index,target in enumerate(self.features.targets)],
                'ownership_after_handoff':'current_gripper_local_support' if stage['index']>0 and held=='supported' else 'unknown',
                'physical_attachment_contact_force_and_free_release':'unobserved'}


def load_policy(bundle_dir):
    return Policy(bundle_dir)
