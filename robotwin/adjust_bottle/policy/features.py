"""Classical bottle geometry and confidence-aware causal feature memory.

Coordinates are normalized to the demonstrated 320 by 240 image. The ROI and
morphology scale with resolution. This module is shared by fitting and runtime.
"""
import cv2
import numpy as np


def table_detection(rgb):
    if rgb is None:
        return None
    image = cv2.resize(np.asarray(rgb), (320, 240))
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    sat = ((s > 65) & (v > 35) & (v < 252)).astype(np.uint8)
    sat[:84] = 0
    sat[228:] = 0
    sat[:, :48] = 0
    sat[:, 288:] = 0
    sat = cv2.morphologyEx(sat, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(sat)
    if n < 2:
        return None
    seed_id = 1 + int(np.argmax(stats[1:, 4]))
    if stats[seed_id, 4] < 40:
        return None
    seed = centers[seed_id]
    hue = float(np.median(hsv[:, :, 0][labels == seed_id]))
    appearance = int(not 35 < hue < 95)
    mask = (((s > 55) & (v > 28)) | (v < 130)).astype(np.uint8)
    yy, xx = np.mgrid[:240, :320]
    mask[(abs(xx - seed[0]) > 95) | (abs(yy - seed[1]) > 50)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    choices = [j for j in range(1, n) if np.linalg.norm(centers[j] - seed) < 80]
    if not choices:
        return None
    main = max(choices, key=lambda j: stats[j, 4])
    pts = np.column_stack(np.where(labels == main)[::-1]).astype(float)
    if len(pts) < 100:
        return None
    center = pts.mean(0)
    _, axes = np.linalg.eigh(np.cov(pts.T))
    axis = axes[:, -1]
    axis *= 1 if axis[0] >= 0 else -1
    normal = np.array([-axis[1], axis[0]])
    for j in range(1, n):
        delta = centers[j] - center
        if j != main and abs(delta @ axis) < 95 and abs(delta @ normal) < 12 and stats[j, 4] > 12:
            pts = np.vstack([pts, np.column_stack(np.where(labels == j)[::-1])])
    _, axes = np.linalg.eigh(np.cov(pts.T))
    axis = axes[:, -1]
    axis *= 1 if axis[0] >= 0 else -1
    normal = np.array([-axis[1], axis[0]])
    projection, transverse = pts @ axis, pts @ normal
    low, high = np.quantile(projection, [.005, .995])
    center = axis * ((low + high) / 2) + normal * np.median(transverse)
    widths = []
    for fraction in (.12, .88):
        section = transverse[abs(projection - (low + fraction * (high - low))) < .065 * (high - low)]
        widths.append(float(np.ptp(section)) if len(section) > 3 else 0.)
    sign = 1 if widths[1] < widths[0] else -1
    return dict(center=center.tolist(), axis=axis.tolist(), direction=(sign * axis).tolist(),
                neck_sign=sign, length=float(high-low),
                width=float(np.quantile(transverse, .99)-np.quantile(transverse, .01)),
                area=int(len(pts)), widths=widths, appearance=appearance,
                color_center=seed.tolist(), hue=hue)


def geometry_vector(detection):
    return np.array(detection['center'] + [float(np.arctan2(detection['axis'][1], detection['axis'][0])),
                                          detection['appearance']], float)


def color_detection(rgb, appearance, previous=None):
    if rgb is None:
        return None
    hsv = cv2.cvtColor(cv2.resize(np.asarray(rgb), (320, 240)), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    color = ((hue > 35) & (hue < 95)) if appearance == 0 else ((hue < 15) | (hue > 165))
    mask = (color & (sat > 65) & (val > 35)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    choices = [j for j in range(1, n) if stats[j, 4] >= 20]
    if not choices:
        return None
    # A small logo can be colored too. Area plus temporal correspondence selects
    # the bottle component; confidence/support below rejects implausible changes.
    def score(j):
        distance = np.linalg.norm(centers[j]-previous) if previous is not None else 0.
        return float(stats[j, 4]) / (1 + (distance/70.)**2)
    main = max(choices, key=score)
    pts = np.column_stack(np.where(labels == main)[::-1]).astype(float)
    center = pts.mean(0)
    _, axes = np.linalg.eigh(np.cov(pts.T))
    axis = axes[:, -1]
    companions = []
    for j in choices:
        if j != main and np.linalg.norm(centers[j]-center) < 95 and stats[j, 4] < .65*stats[main, 4]:
            companions.append(dict(center=centers[j].tolist(), area=int(stats[j,4])))
    return dict(center=center.tolist(), area=int(len(pts)), axis=axis.tolist(),
                bbox=stats[main,:4].astype(int).tolist(), companions=companions,
                appearance=int(appearance))


class FeatureMemory:
    def __init__(self, calibration):
        self.calibration = calibration
        self.reset()

    def reset(self):
        self.table = None
        self.table_age = None
        self.table_source = 'missing'
        self.table_valid = False
        self.color = None
        self.color_age = None
        self.color_source = 'missing'
        self.step = 0
        self.pending_contradiction = None
        self.last_update = 'missing'
        self.latest_table_detection = None
        self.upright_evidence = None
        self.lift_evidence = None

    def supported_table(self, detection):
        if detection is None:
            return False
        lo, hi = self.calibration['shape_low'], self.calibration['shape_high']
        shape = np.array([detection['length'], detection['width'], detection['area']], float)
        widths = detection['widths']
        return bool(np.all(shape >= lo) and np.all(shape <= hi) and min(widths) > 0
                    and abs(widths[0]-widths[1]) / max(widths) >= self.calibration['neck_margin'])

    def update(self, rgb, interaction=False):
        self.step += 1
        if self.table_age is not None:
            self.table_age += 1
        if self.color_age is not None:
            self.color_age += 1
        detection = table_detection(rgb)
        self.latest_table_detection=detection
        if self.table is not None:
            self.table_source='historical_unconfirmed'
        valid = self.supported_table(detection)
        self.last_update = 'missing_or_ambiguous'
        if valid and self.table is None and not interaction:
            self.table, self.table_age, self.table_source, self.table_valid = detection, 0, 'current_rgb', True
            self.last_update = 'initialized'
        elif valid and self.table is not None and not interaction:
            old, new = geometry_vector(self.table), geometry_vector(detection)
            delta = new-old
            identity = detection['appearance'] == self.table['appearance'] and detection['neck_sign'] == self.table['neck_sign']
            consistent = np.linalg.norm(delta[:2]) <= self.calibration['table_motion_px'] and abs(delta[2]) <= self.calibration['table_motion_angle']
            if identity and consistent:
                self.table, self.table_age, self.table_source, self.table_valid = detection, 0, 'current_rgb', True
                self.pending_contradiction = None
                self.last_update = 'reliable_refresh'
            elif identity:
                # Two independent decision observations must agree before a large
                # relocation is accepted. The old estimate is explicitly stale.
                if self.pending_contradiction is not None and np.linalg.norm(new[:2]-geometry_vector(self.pending_contradiction)[:2]) <= self.calibration['table_motion_px']:
                    self.table, self.table_age, self.table_source, self.table_valid = detection, 0, 'confirmed_relocation', True
                    self.pending_contradiction = None
                    self.last_update = 'confirmed_relocation'
                else:
                    self.pending_contradiction = detection
                    self.table_source = 'historical_pending_contradiction'
                    self.last_update = 'contradiction_pending'
            else:
                if self.pending_contradiction is not None and self.pending_contradiction['appearance']==detection['appearance'] and self.pending_contradiction['neck_sign']==detection['neck_sign']:
                    self.table_valid=False
                    self.table_source='invalidated_identity_contradiction'
                    self.last_update='identity_invalidated'
                else:
                    self.pending_contradiction=detection
                    self.table_source='historical_identity_ambiguous'
        if interaction and self.table is not None:
            self.table_valid = False  # This is a table-location hypothesis, not a grasped-object pose.
            self.table_source = 'historical_preinteraction'
        if self.table is not None:
            appearance = self.table['appearance']
            previous = None if self.color is None else np.asarray(self.color['center'])
            colored = color_detection(rgb, appearance, previous)
            minimum = self.calibration['color_min_area'][appearance]
            if colored is not None and colored['area'] >= minimum:
                displacement = 0 if previous is None else np.linalg.norm(np.asarray(colored['center'])-previous)
                if displacement <= self.calibration['color_motion_px']:
                    self.color, self.color_age, self.color_source = colored, 0, 'current_rgb'
                else:
                    self.color_source = 'historical_jump_rejected'
            else:
                self.color_source = 'historical_occluded' if self.color is not None else 'missing'
        return self

    def debug(self):
        return dict(table=self.table, table_age=self.table_age, table_source=self.table_source,
                    table_valid=self.table_valid, color=self.color, color_age=self.color_age,
                    color_source=self.color_source, update=self.last_update,
                    lift_evidence=self.lift_evidence, upright_evidence=self.upright_evidence)
