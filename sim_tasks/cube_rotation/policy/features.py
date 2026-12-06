"""Interpretable visual features for the in-hand cube-rotation policy (classical CV only).

Head camera (fixed, looking straight down at the palm-up hand):
  * The cube's top face is a flat, uniformly coloured square (side ~60 px once settled, ~67.7 px at reset) carrying a
    pure-black letter.  The rendered hand never reaches pure black, so the largest
    component of max(RGB) <= DARK_T inside the hand ROI is the top-face letter.
  * The face colour is read from a thin ring just outside the letter and classified to the
    nearest canonical face colour (white, blue, red, yellow, cyan, green).
  * For coloured faces the face itself is segmented by colour and fitted with
    cv2.minAreaRect, giving an absolute yaw modulo 90 deg (validated by side length and
    fill ratio).  White faces cannot be separated from the white floor, so for them only
    the letter is used.
  * Incremental yaw between two decisions is measured by rotating the previous letter
    mask about its centroid and maximising IoU with the current letter mask.
Side camera (fixed, oblique): saturated (coloured) cube pixels above the palm give an
independent cube-presence / height cue.

All thresholds below are calibrated in fit.py / README against the demonstrations.
"""
import numpy as np
import cv2

DARK_T = 2
HEAD_ROI = (95, 25, 255, 190)        # x0, y0, x1, y1 (head image, 320x240)
SIDE_ROI = (70, 15, 250, 160)
LETTER_MIN_AREA = 60
PATCH = 64
FACE_SIDE_PX = 60.0          # steady-state top-face side (67.7 px at t=0, before the cube settles)
FACE_SIDE_MIN, FACE_SIDE_MAX = 55.0, 70.0
FACE_SQUARE_TOL = 3.5
FACE_FILL_MIN = 0.85
FACE_COLORS = {
    "white": (255, 255, 255), "blue": (0, 0, 255), "red": (255, 0, 0),
    "yellow": (255, 255, 0), "cyan": (0, 255, 255), "green": (0, 255, 0),
}
FACE_NAMES = list(FACE_COLORS)
_FACE_ARR = np.array([FACE_COLORS[n] for n in FACE_NAMES], np.float32)
_K3 = np.ones((3, 3), np.uint8)
_K7 = np.ones((7, 7), np.uint8)
_K5 = np.ones((5, 5), np.uint8)


def _wrap90(a):
    """Map an angle in degrees to [-45, 45)."""
    return (a + 45.0) % 90.0 - 45.0


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def head_cube_features(rgb):
    """Detect the cube's top face in the head image. Returns a JSON-friendly dict plus the
    letter patch (float32 [PATCH, PATCH]) under key 'patch' (None if not found)."""
    out = {"found": False, "cx": None, "cy": None, "letter_area": 0, "face": None,
           "face_conf": 0.0, "yaw90": None, "yaw90_valid": False, "face_side": None,
           "face_fill": None, "patch": None}
    img = np.asarray(rgb)
    x0, y0, x1, y1 = HEAD_ROI
    roi = img[y0:y1, x0:x1]
    dark = (roi.max(2) <= DARK_T).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n <= 1:
        return out
    areas = st[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(areas))
    area = int(st[i, cv2.CC_STAT_AREA])
    if area < LETTER_MIN_AREA:
        return out
    letter = (lab == i).astype(np.uint8)
    cx, cy = float(cen[i][0]), float(cen[i][1])
    out.update(found=True, cx=cx + x0, cy=cy + y0, letter_area=area)
    # face colour from a ring just outside the letter
    ring = cv2.dilate(letter, _K7) & (1 - cv2.dilate(letter, _K3))
    px = roi[ring > 0].astype(np.float32)
    if len(px) >= 20:
        d = np.abs(px[:, None, :] - _FACE_ARR[None]).max(2)          # [N, 6]
        votes = (d < 40).sum(0)
        k = int(np.argmax(votes))
        out["face"] = FACE_NAMES[k]
        out["face_conf"] = float(votes[k]) / len(px)
        # absolute yaw mod 90 from the coloured face square
        if out["face"] != "white" and out["face_conf"] > 0.5:
            col = _FACE_ARR[k]
            fm = (np.abs(roi.astype(np.float32) - col[None, None]).max(2) < 60).astype(np.uint8)
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(fm, connectivity=4)
            cnt = np.bincount(lab2[ring > 0], minlength=n2)
            cnt[0] = 0
            j = int(np.argmax(cnt))
            if cnt[j] > 0:
                face = ((lab2 == j) | (letter > 0)).astype(np.uint8)
                face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, _K5)
                cnts, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if cnts:
                    c = max(cnts, key=cv2.contourArea)
                    (rx, ry), (rw, rh), ang = cv2.minAreaRect(c)
                    fill = float(cv2.contourArea(c)) / max(rw * rh, 1.0)
                    side = 0.5 * (rw + rh)
                    out["face_side"] = float(side)
                    out["face_fill"] = fill
                    # OpenCV angle is clockwise-positive in image coords; we use
                    # counter-clockwise-positive (image as seen from above)
                    yaw = _wrap90(-float(ang))
                    out["yaw90"] = yaw
                    out["yaw90_valid"] = bool(FACE_SIDE_MIN <= rw <= FACE_SIDE_MAX and FACE_SIDE_MIN <= rh <= FACE_SIDE_MAX
                                              and abs(rw - rh) <= FACE_SQUARE_TOL and fill >= FACE_FILL_MIN)
    # letter patch centred at the letter centroid (for incremental rotation tracking)
    h = PATCH // 2
    M = np.float32([[1, 0, h - cx], [0, 1, h - cy]])
    out["patch"] = cv2.warpAffine(letter.astype(np.float32), M, (PATCH, PATCH), flags=cv2.INTER_LINEAR)
    return out


_ANG_COARSE = np.arange(-45.0, 45.01, 3.0)


def rotation_between(prev_patch, cur_patch, center_deg=0.0, half_range=45.0):
    """Counter-clockwise rotation (deg) mapping prev letter patch onto the current one.
    Returns (angle, best_iou, second_best_iou_outside_neighbourhood)."""
    c = (PATCH / 2.0 - 0.5, PATCH / 2.0 - 0.5)
    cur = cur_patch > 0.5
    def iou_at(a):
        R = cv2.getRotationMatrix2D(c, float(a), 1.0)   # positive = counter-clockwise
        r = cv2.warpAffine(prev_patch, R, (PATCH, PATCH), flags=cv2.INTER_LINEAR) > 0.5
        inter = np.logical_and(r, cur).sum()
        uni = np.logical_or(r, cur).sum()
        return inter / max(uni, 1)
    angs = center_deg + np.arange(-half_range, half_range + 0.01, 3.0)
    ious = np.array([iou_at(a) for a in angs])
    k = int(np.argmax(ious))
    best = angs[k]
    # refine
    fine = best + np.arange(-2.0, 2.01, 1.0)
    fi = np.array([iou_at(a) for a in fine])
    kk = int(np.argmax(fi))
    far = np.abs(angs - best) > 20.0
    second = float(ious[far].max()) if far.any() else 0.0
    return float(fine[kk]), float(fi[kk]), second


def side_cube_features(rgb):
    out = {"side_found": False, "side_count": 0, "side_cx": None, "side_cy": None, "side_top": None}
    img = np.asarray(rgb)
    x0, y0, x1, y1 = SIDE_ROI
    roi = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] > 120) & (hsv[..., 2] > 60)).astype(np.uint8)
    cnt = int(m.sum())
    out["side_count"] = cnt
    if cnt >= 80:
        ys, xs = np.nonzero(m)
        out.update(side_found=True, side_cx=float(xs.mean() + x0), side_cy=float(ys.mean() + y0),
                   side_top=float(np.percentile(ys, 5) + y0))
    return out
