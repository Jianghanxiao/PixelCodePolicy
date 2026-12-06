"""Classical ball detection (HSV colour blobs) and two-view triangulation."""
import numpy as np
import cv2

# Orange-ball colour model (calibrated on demonstration frames, see fit report):
# ball pixels: hue 15-22 (OpenCV 0-180 scale), saturation ~200-230; the brown
# paddle handle is hue 13-14 / saturation 130-160 and is rejected at blob level.
HUE_LO, HUE_HI, SAT_LO, VAL_LO = 9, 35, 60, 40
BLOB_MIN_MEAN_SAT, BLOB_MIN_MEAN_HUE, BLOB_MIN_AREA = 180.0, 14.5, 4


def detect_ball(rgb):
    """Return dict with found flag, soft-centroid (u, v), area, border flag, score fields."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0]; S = hsv[..., 1]; V = hsv[..., 2]
    mask = ((H >= HUE_LO) & (H <= HUE_HI) & (S >= SAT_LO) & (V >= VAL_LO)).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(mask, 8)
    best = None; n_cand = 0
    for i in range(1, n):
        a = st[i, 4]
        if a < BLOB_MIN_AREA:
            continue
        x, y, w, h = st[i, :4]
        sel = lab[y:y + h, x:x + w] == i
        msat = float(S[y:y + h, x:x + w][sel].mean()); mhue = float(H[y:y + h, x:x + w][sel].mean())
        if msat > BLOB_MIN_MEAN_SAT and mhue > BLOB_MIN_MEAN_HUE:
            n_cand += 1
            if best is None or a > best[0]:
                best = (a, i, msat, mhue)
    out = {"found": False, "n_cand": n_cand}
    if best is None:
        return out
    a, i, msat, mhue = best
    x, y, w, h = st[i, :4]
    x0 = max(x - 2, 0); y0 = max(y - 2, 0); x1 = min(x + w + 2, rgb.shape[1]); y1 = min(y + h + 2, rgb.shape[0])
    Sw = S[y0:y1, x0:x1].astype(np.float64); Hw = H[y0:y1, x0:x1]
    wgt = np.clip((Sw - 30.0) / 150.0, 0, 1) * ((Hw >= HUE_LO) & (Hw <= HUE_HI))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sw = wgt.sum()
    cut_lr = bool(x == 0 or x + w >= rgb.shape[1])
    cut_tb = bool(y == 0 or y + h >= rgb.shape[0])
    out.update(found=True, u=float((wgt * xx).sum() / sw), v=float((wgt * yy).sum() / sw), area=float(a),
               border=bool(cut_lr or cut_tb), cut_lr=cut_lr, cut_tb=cut_tb, msat=msat, mhue=mhue,
               bbox=(int(x), int(y), int(w), int(h)))
    return out


class Camera:
    def __init__(self, params, cx=159.5, cy=119.5):
        from scipy.spatial.transform import Rotation as Rot
        p = np.asarray(params, np.float64)
        self.C = p[0:3]; self.R = Rot.from_rotvec(p[3:6]).as_matrix(); self.f = float(p[6])
        self.cx = cx; self.cy = cy
        K = np.array([[self.f, 0, cx], [0, self.f, cy], [0, 0, 1.0]])
        self.P = K @ np.c_[self.R, -self.R @ self.C]

    def project(self, X):
        X = np.atleast_2d(X)
        Xc = (X - self.C) @ self.R.T
        return np.c_[self.cx + self.f * Xc[:, 0] / Xc[:, 2], self.cy + self.f * Xc[:, 1] / Xc[:, 2]]

    def ray(self, u, v):
        d = self.R.T @ np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
        return self.C, d / np.linalg.norm(d)


def triangulate(cams, uvs, use=None):
    """Linear (DLT) triangulation followed by 2 Gauss-Newton steps.

    cams: list of Camera; uvs: list of (u, v); use: list of (use_u, use_v) flags per view
    (a blob cut by the top/bottom image edge keeps a reliable u only). Needs >= 3 coordinates.
    Returns X (3,), per-view residual (px, over the used coordinates)."""
    if use is None:
        use = [(True, True)] * len(cams)
    A = []
    for cam, (u, v), (uu, uv_) in zip(cams, uvs, use):
        if uu:
            A.append(u * cam.P[2] - cam.P[0])
        if uv_:
            A.append(v * cam.P[2] - cam.P[1])
    if len(A) < 3:
        return None, None
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Xh = Vt[-1]; X = Xh[:3] / Xh[3]
    for _ in range(2):
        J = []; r = []
        for cam, (u, v), (uu, uv_) in zip(cams, uvs, use):
            Xc = cam.R @ (X - cam.C)
            pu = cam.cx + cam.f * Xc[0] / Xc[2]; pv = cam.cy + cam.f * Xc[1] / Xc[2]
            dXc = cam.R
            if uu:
                r.append(u - pu); J.append(cam.f * (dXc[0] * Xc[2] - Xc[0] * dXc[2]) / Xc[2] ** 2)
            if uv_:
                r.append(v - pv); J.append(cam.f * (dXc[1] * Xc[2] - Xc[1] * dXc[2]) / Xc[2] ** 2)
        J = np.asarray(J); r = np.asarray(r)
        X = X + np.linalg.lstsq(J, r, rcond=None)[0]
    res = []
    for cam, uv, (uu, uv_) in zip(cams, uvs, use):
        d = cam.project(X)[0] - np.asarray(uv)
        res.append(float(np.sqrt((d[0] ** 2 if uu else 0.0) + (d[1] ** 2 if uv_ else 0.0))))
    return X, np.array(res)


def point_on_ray_at_y(cam, u, v, y):
    """Intersect the viewing ray of (u, v) with the plane Y = y (fallback when only one view)."""
    C, d = cam.ray(u, v)
    if abs(d[1]) < 1e-6:
        return None
    s = (y - C[1]) / d[1]
    return C + s * d
