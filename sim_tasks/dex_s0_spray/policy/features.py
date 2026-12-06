"""Explicit depth features for the spray task (no learning, no neural networks).

Pipeline per depth frame (all geometry in the WRIST frame):
  1. back-project the 224x224 z-depth image with the calibrated pinhole model and the camera->wrist
     extrinsics (camera looks along its -z axis, +y image up, +x image right);
  2. remove the hand's own pixels with a per-pixel hand template (minimum depth of the hand over
     object-free open-hand frames): a pixel is "object" if it is nearer than the template by a margin;
  3. keep the largest connected component that is not a pre-shaping finger/thumb blob hanging from the
     top of the image above the camera plane;
  4. features of the bottle (an upright, axisymmetric spray can):
       top  : centroid of the top 2.2 cm of the object along the expected up direction (the actuator cap)
       u    : bottle axis (= world up) from the smallest-eigenvalue direction of the body-surface normals
  Confidence values are returned with the features; callers treat missing values as "unknown".
"""
import numpy as np
import cv2


class DepthFeatures:
    def __init__(self, calib, hand_template, u_prior):
        self.fx, self.fy, self.cx, self.cy = calib['fx'], calib['fy'], calib['cx'], calib['cy']
        q = calib['camera_quat_wxyz_in_wrist']
        w, x, y, z = q
        self.R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], np.float32)
        self.t = np.asarray(calib['camera_position_in_wrist'], np.float32)
        uu, vv = np.meshgrid(np.arange(224, dtype=np.float32), np.arange(224, dtype=np.float32))
        self.kx = (uu - self.cx) / self.fx
        self.ky = -(vv - self.cy) / self.fy
        self.tmpl = np.asarray(hand_template, np.float32)
        self.u_prior = np.asarray(u_prior, np.float32) / np.linalg.norm(u_prior)

    def point_image(self, d):
        pc = np.stack([self.kx * d, self.ky * d, -d], -1)
        return pc @ self.R.T + self.t

    def segment(self, d, margin=0.012, min_px=150):
        valid = d < 0.295
        obj = (valid & (d < self.tmpl - margin)).astype(np.uint8)
        obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(obj, connectivity=8)
        best, bestn = None, 0
        for c in range(1, n):
            x0, y0, w, h, a = stats[c]
            if a < min_px:
                continue
            m = lab[y0:y0 + h, x0:x0 + w] == c
            zc = float(np.median(d[y0:y0 + h, x0:x0 + w][m]))
            zw = -(cents[c][1] - self.cy) / self.fy * zc + float(self.t[2])
            if zw > -0.07 and y0 < 30:      # finger / thumb blob hanging from the top of the image
                continue
            if a > bestn:
                best, bestn = c, a
        if best is None:
            return None
        return lab == best

    def __call__(self, depth, u_hint=None, top_h=0.022, step=4):
        d = np.asarray(depth, np.float32)
        out = dict(ok=False, n_px=0)
        m = self.segment(d)
        if m is None:
            return out
        P = self.point_image(d)
        pts = P[m]
        u0 = self.u_prior if u_hint is None else np.asarray(u_hint, np.float32)
        h = pts @ u0
        hmax = float(np.percentile(h, 99.5))
        top = pts[h >= hmax - top_h]
        out.update(n_px=int(m.sum()), n_top=int(len(top)), top=top.mean(0).astype(np.float64),
                   centroid=pts.mean(0).astype(np.float64))
        out['ok'] = out['n_px'] >= 300 and out['n_top'] >= 20
        # axis from body-surface normals
        dx = np.zeros_like(P); dy = np.zeros_like(P)
        dx[:, :-step] = P[:, step:] - P[:, :-step]
        dy[:-step, :] = P[step:, :] - P[:-step, :]
        n = np.cross(dx, dy)
        n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
        mm = m.copy(); mm[:, -step:] = False; mm[-step:, :] = False
        mm &= np.roll(m, -step, axis=1) & np.roll(m, -step, axis=0)
        jump = (np.abs(d - np.roll(d, -step, 1)) > 0.008) | (np.abs(d - np.roll(d, -step, 0)) > 0.008)
        mm &= ~jump
        Pn = P[mm]; N = n[mm]
        body = (Pn @ u0) < hmax - 0.035
        Pn = Pn[body]; N = N[body]
        out['n_body'] = int(len(N))
        out['u'] = None
        if len(N) >= 500:
            s = np.sign(np.sum((self.t - Pn) * N, axis=1)); N = N * s[:, None]
            w = np.ones(len(N), np.float32)
            u = u0
            ev = np.ones(3)
            for _ in range(4):
                C = (N * w[:, None]).T @ N
                ev, evec = np.linalg.eigh(C)
                u = evec[:, 0]
                if u @ u0 < 0:
                    u = -u
                w = (np.abs(N @ u) < 0.25).astype(np.float32)
                if w.sum() < 60:
                    break
            ev = ev / max(float(ev.sum()), 1e-9)
            # well-conditioned only if the smallest eigenvalue is clearly separated
            if ev[0] < 0.5 * ev[1] and float(u @ u0) > np.cos(np.radians(45)):
                out['u'] = u.astype(np.float64)
                out['u_sep'] = float(ev[1] / max(ev[0], 1e-9))
        return out
