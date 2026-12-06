"""Classical vision for the grey rod (stick with two marker cubes) held by the hand.

Shared by fit.py and policy.py so that fitting and deployment use identical code.

Segmentation: the rod and its marker cubes are rendered in pure grey levels
(HSV saturation ~0, including the black marker squares), while the floor is
saturated blue and the hand is pink/purple.  A saturation threshold therefore
isolates the object.  The side camera has a pure-black sky band (also
saturation 0) which is removed by a minimum-value test.

Rod pixels: the largest grey component plus all grey components reachable from it
through gaps <= 45 px (fingers split the rod into collinear pieces); isolated grey
blobs elsewhere are ignored.

Per view we measure explicit, interpretable 2D geometry of the rod mask, and (fb3) a
20 x 15 low-resolution copy of the rod mask whose per-time principal components
("eigen-masks") describe the rod's image configuration beyond the moments:
  raw = [valid, area, cx, cy, sxx, syy, sxy, extent, theta, width, ncomp]
where (sxx, syy, sxy) are central second moments (pixel^2), extent is the
robust (0.5..99.5 %) length of the mask along its principal axis, theta is the
axial orientation of that axis (radians, modulo pi) and width the mean mask
width over the central half of the axis.
"""
import numpy as np
import cv2

_K3 = np.ones((3, 3), np.uint8)
RAW_NAMES = ["valid", "area", "cx", "cy", "sxx", "syy", "sxy", "extent", "theta", "width", "ncomp"]
NRAW = len(RAW_NAMES)
SAT_MAX = 8
VAL_MIN = 8
MIN_COMPONENT = 15
MAX_GAP_PX = 45.0
MIN_AREA = 40


def object_mask(img):
    """Binary uint8 mask of grey (unsaturated) object pixels."""
    hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] <= SAT_MAX) & (hsv[..., 2] >= VAL_MIN)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K3)


def select_rod_components(m):
    """Label image of the grey mask restricted to the rod: the largest component plus
    every component of >= MIN_COMPONENT pixels reachable from it through gaps of at
    most MAX_GAP_PX (single linkage).  Rod pieces split by occluding fingers are kept;
    isolated grey blobs far from the rod (e.g. specular highlights, clutter) are not.
    Returns (selected uint8 mask, number of selected components)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    cand = [int(k) + 1 for k in np.nonzero(areas >= MIN_COMPONENT)[0]]
    if not cand:
        return None, 0
    seed = max(cand, key=lambda k: areas[k - 1])
    sel = (lab == seed).astype(np.uint8)
    chosen = [seed]
    rest = [k for k in cand if k != seed]
    while rest:
        dist = cv2.distanceTransform(1 - sel, cv2.DIST_L2, 3)
        near = [k for k in rest if float(dist[lab == k].min()) <= MAX_GAP_PX]
        if not near:
            break
        for k in near:
            sel[lab == k] = 1
            chosen.append(k)
            rest.remove(k)
    return sel, len(chosen)


def raw_view_features(img):
    """Explicit 2D geometry of the grey rod in one RGB view (see module doc)."""
    out = np.zeros(NRAW, np.float64)
    m = object_mask(img)
    sel, ncomp = select_rod_components(m)
    if sel is None:
        return out
    ys, xs = np.nonzero(sel)
    area = xs.size
    out[1] = area
    out[10] = ncomp
    if area < MIN_AREA:
        return out
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    cx = x.mean()
    cy = y.mean()
    dx = x - cx
    dy = y - cy
    sxx = float(np.dot(dx, dx) / area)
    syy = float(np.dot(dy, dy) / area)
    sxy = float(np.dot(dx, dy) / area)
    theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    c, s = np.cos(theta), np.sin(theta)
    u = dx * c + dy * s
    lo, hi = np.quantile(u, [0.005, 0.995])
    extent = float(hi - lo)
    mid = np.abs(u - 0.5 * (lo + hi)) < 0.25 * extent
    width = float(mid.sum()) / max(0.5 * extent, 1.0)
    out[:] = [1.0, area, cx, cy, sxx, syy, sxy, extent, theta, width, ncomp]
    return out


MASK_W, MASK_H = 20, 15  # low-resolution rod mask per view (16 x 16 pixel blocks)


def view_features_and_mask(img):
    """Raw geometry (as raw_view_features) and the low-resolution rod mask of one view.

    The mask is the selected rod-component mask (same selection as the geometry)
    area-averaged to MASK_W x MASK_H (each cell = fraction of rod pixels in a 16x16 block),
    returned as float32 in [0, 1]; all zeros if no rod is detected."""
    out = np.zeros(NRAW, np.float64)
    m = object_mask(img)
    sel, ncomp = select_rod_components(m)
    low = np.zeros((MASK_H, MASK_W), np.float32)
    if sel is None:
        return out, low
    low = cv2.resize(sel.astype(np.float32), (MASK_W, MASK_H), interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(sel)
    area = xs.size
    out[1] = area
    out[10] = ncomp
    if area < MIN_AREA:
        return out, low
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    cx = x.mean()
    cy = y.mean()
    dx = x - cx
    dy = y - cy
    sxx = float(np.dot(dx, dx) / area)
    syy = float(np.dot(dy, dy) / area)
    sxy = float(np.dot(dx, dy) / area)
    theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    c, s = np.cos(theta), np.sin(theta)
    u = dx * c + dy * s
    lo, hi = np.quantile(u, [0.005, 0.995])
    extent = float(hi - lo)
    mid = np.abs(u - 0.5 * (lo + hi)) < 0.25 * extent
    width = float(mid.sum()) / max(0.5 * extent, 1.0)
    out[:] = [1.0, area, cx, cy, sxx, syy, sxy, extent, theta, width, ncomp]
    return out, low


def frame_raw_features(views):
    """views: dict name -> RGB image. Returns [2, NRAW] for (head, side)."""
    return np.stack([raw_view_features(views["head"]), raw_view_features(views["side"])])


# ---------------------------------------------------------------------------
# Normalised control features (size-invariant), 7 per view.
CTRL_NAMES_VIEW = ["area_n", "cx", "cy", "sxx_n", "syy_n", "sxy_n", "extent_n"]
NCTRL_VIEW = len(CTRL_NAMES_VIEW)


def control_features(raw, L0):
    """Map raw [2, NRAW] features to the 14-dim size-normalised control vector.

    L0 is the rod's head-view extent measured on the first (common) initial
    configuration, which removes the episode-specific rod length/scale.
    Invalid views return NaN entries (handled by the caller).
    """
    f = np.full(2 * NCTRL_VIEW, np.nan)
    L0 = float(L0)
    for v in range(2):
        r = raw[v]
        if r[0] < 0.5:
            continue
        f[v * NCTRL_VIEW:(v + 1) * NCTRL_VIEW] = [
            r[1] / (L0 * 10.0), r[2], r[3],
            100.0 * r[4] / L0 ** 2, 100.0 * r[5] / L0 ** 2, 100.0 * r[6] / L0 ** 2,
            r[7] / L0]
    return f


def axial_diff(a, b):
    """Difference of two axial angles (mod pi) wrapped to [-pi/2, pi/2)."""
    return (a - b + np.pi / 2) % np.pi - np.pi / 2
