"""Block pose measurement from the 96x96 head view (analysis by synthesis on luma).

The head camera looks straight down; pixel (col, row) covers workspace
[(col)*s, (col+1)*s) x [(row)*s, (row+1)*s) with s = 512/96 (fitted on the disc: median
error 1.3 units). Frames went through a 4:2:0 video codec, so only luma (full
resolution) is used. Block evidence per pixel is the luma drop relative to the static
background (white floor + green target + wall lines, the per-pixel median of all
episode-initial frames) normalised by the block fill luma, clipped to [0, 1]. A soft
template of the T (true geometry 120x30 bar + 30x90 stem, dilated by the rendered outline
delta, 1-pixel linear edge ramp) is fitted by least squares; pixels near the measured disc
are excluded (the disc is drawn on top of the block). A rotated-template correlation search
provides global hypotheses when the warm start is poor.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares

S_PX = 512.0 / 96.0
_ys, _xs = np.mgrid[0:96, 0:96].astype(np.float64)
PX = (_xs + 0.5) * S_PX
PY = (_ys + 0.5) * S_PX
INNER = np.zeros((96, 96), bool)
INNER[3:-3, 3:-3] = True
CENTROID_LOCAL = np.array([0.0, (3600 * 15 + 2700 * 75) / 6300.0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def luma(rgb):
    f = np.asarray(rgb, dtype=np.float64)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _box_sdf(lx, ly, x0, x1, y0, y1):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    dx = np.abs(lx - cx) - hx
    dy = np.abs(ly - cy) - hy
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)


def t_sdf_local(lx, ly):
    return np.minimum(_box_sdf(lx, ly, -60.0, 60.0, 0.0, 30.0), _box_sdf(lx, ly, -15.0, 15.0, 29.999, 120.0))


def t_cov(pose, px, py, delta, soft):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    dx, dy = px - pose[0], py - pose[1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return np.clip(0.5 - (t_sdf_local(lx, ly) - delta) / soft, 0.0, 1.0)


class TPoseEstimator:
    def __init__(self, background_luma, y_fill, delta, soft, agent_mask_r, rms_ok, ang_step_deg=5.0):
        self.Yu = np.asarray(background_luma, float)
        self.den = np.maximum(self.Yu - float(y_fill), 20.0)
        self.floor_mask = (self.Yu > 250.0) & INNER
        self.floor_ref = float(np.median(self.Yu[self.floor_mask]))
        self.last_gain = 1.0
        self.delta = float(delta)
        self.soft = float(soft)
        self.agent_mask_r = float(agent_mask_r)
        self.rms_ok = float(rms_ok)
        self.angles = np.deg2rad(np.arange(0.0, 360.0, ang_step_deg))
        self.half = 15
        ty, tx = np.mgrid[-self.half:self.half + 1, -self.half:self.half + 1].astype(np.float64)
        self.templates = []
        for th in self.angles:
            origin = -rot(th) @ CENTROID_LOCAL
            self.templates.append(t_cov(np.r_[origin, th], tx * S_PX, ty * S_PX, self.delta,
                                        max(self.soft, S_PX * 0.5)).astype(np.float32))

    def evidence(self, rgb):
        Y = luma(rgb)
        # global brightness guard: the bare floor is 255 in every recorded frame; rescale if a
        # runtime frame is uniformly darker (no-op on the demonstrations)
        f = float(np.median(Y[self.floor_mask]))
        self.last_gain = 1.0
        if 150.0 < f < self.floor_ref - 0.5:
            self.last_gain = self.floor_ref / f
            Y = Y * self.last_gain
        return np.clip((self.Yu - Y) / self.den, 0.0, 1.0)

    @staticmethod
    def window(pose, margin=30.0):
        pts = np.array([[-60, 0], [60, 0], [60, 30], [-60, 30], [-15, 120], [15, 120]], float)
        W = pts @ rot(pose[2]).T + np.asarray(pose[:2])
        lo = np.floor((W.min(0) - margin) / S_PX).astype(int)
        hi = np.ceil((W.max(0) + margin) / S_PX).astype(int)
        win = np.zeros((96, 96), bool)
        win[max(lo[1], 0):min(hi[1], 96), max(lo[0], 0):min(hi[0], 96)] = True
        return win

    def _fit(self, t, valid, p0):
        p = np.asarray(p0, float)
        fun = None
        for _ in range(2):
            sel = self.window(p) & valid
            if sel.sum() < 30:
                return p, np.inf
            px, py, tv = PX[sel], PY[sel], t[sel]
            fun = lambda q: t_cov(q, px, py, self.delta, self.soft) - tv
            r = least_squares(fun, p, x_scale=[5.0, 5.0, 0.05], diff_step=1e-3, max_nfev=60)
            p = r.x
        p[2] = wrap(p[2])
        return p, float(np.sqrt(np.mean(r.fun ** 2)))

    def global_candidates(self, t, valid, k=3):
        img = (t * valid).astype(np.float32)
        pad = self.half
        imgp = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        scores = []
        for i, tpl in enumerate(self.templates):
            res = cv2.matchTemplate(imgp, tpl, cv2.TM_CCORR)
            _, mx, _, loc = cv2.minMaxLoc(res)
            scores.append((mx, i, loc))
        scores.sort(key=lambda z: -z[0])
        out = []
        for mx, i, loc in scores:
            th = self.angles[i]
            c = (np.array(loc, float) + 0.5) * S_PX
            p = np.r_[c - rot(th) @ CENTROID_LOCAL, th]
            if any(np.hypot(*(p[:2] - q[:2])) < 10 and abs(wrap(p[2] - q[2])) < np.deg2rad(20) for q in out):
                continue
            out.append(p)
            if len(out) >= k:
                break
        return out

    def measure(self, rgb, agent_xy, prior=None, force_global=False, jump_pos=12.0, jump_ang_deg=10.0):
        """Return (pose or None, info). info has rms, visible fraction, used_global, n_evidence."""
        t = self.evidence(rgb)
        agd = np.hypot(PX - agent_xy[0], PY - agent_xy[1])
        valid = INNER & (agd > self.agent_mask_r)
        n_ev = int(((t > 0.5) & valid).sum())
        best = None
        used_global = False
        if prior is not None and not force_global:
            best = self._fit(t, valid, prior)
        need_global = best is None or best[1] > self.rms_ok
        if best is not None and prior is not None and not need_global:
            d = np.hypot(*(best[0][:2] - np.asarray(prior)[:2]))
            if d > jump_pos or abs(wrap(best[0][2] - prior[2])) > np.deg2rad(jump_ang_deg):
                need_global = True  # a large jump from the prior must win against global hypotheses
        if need_global or force_global:
            used_global = True
            for p0 in self.global_candidates(t, valid):
                cand = self._fit(t, valid, p0)
                if best is None or cand[1] < best[1] - 1e-4:
                    best = cand
        if best is None or not np.isfinite(best[1]):
            return None, dict(rms=None, visible=0.0, used_global=used_global, n_evidence=n_ev)
        p, rms = best
        full = t_cov(p, PX, PY, self.delta, self.soft)
        vis = float((full * valid).sum() / max(full.sum(), 1e-6))
        # evidence support: fraction of the visible template backed by block evidence
        support = float((np.minimum(t, full) * valid).sum() / max((full * valid).sum(), 1e-6))
        return p, dict(rms=rms, visible=vis, support=support, used_global=used_global, n_evidence=n_ev)

    def accept(self, info, min_visible, min_support):
        return (info.get("rms") is not None and info["rms"] <= self.rms_ok and info.get("visible", 0.0) >= min_visible
                and info.get("support", 0.0) >= min_support)
