"""Fitted dynamics for the planar T-pushing task (NumPy only).

* Disc tracking: the measured disc position follows the commanded target through a
  critically damped PD law (kp, kv) integrated with NSUB semi-implicit Euler substeps per
  control step. Identified from the recorded states/commands (RMSE ~1e-5 units).
* Block response: quasi-static, frictionless point pushing. Whenever the disc (effective
  radius r_eff) penetrates one of the two boxes of the T, the block is displaced along the
  contact normal with the inverse-mass-matrix ratio given by its centre of gravity (cog)
  and radius of gyration k. Fitted on contact steps of the demonstrations.

Pose convention: (x, y, theta) of the T frame origin (centre of the bar's outer edge),
local x along the bar, local y along the stem, image-aligned workspace axes (y down).
All functions are vectorised over a leading batch dimension.
"""
import numpy as np

L_BAR, W_BAR, W_STEM, H_T = 120.0, 30.0, 30.0, 120.0
BOXES = ((0.0, W_BAR / 2, L_BAR / 2, W_BAR / 2),
         (0.0, (W_BAR + H_T) / 2, W_STEM / 2, (H_T - W_BAR) / 2))
POLY = np.array([[-L_BAR / 2, 0.0], [L_BAR / 2, 0.0], [L_BAR / 2, W_BAR], [W_STEM / 2, W_BAR],
                 [W_STEM / 2, H_T], [-W_STEM / 2, H_T], [-W_STEM / 2, W_BAR], [-L_BAR / 2, W_BAR]])
# outward normals of POLY edges i -> i+1
EDGE_NORMALS = np.array([[0, -1], [1, 0], [0, 1], [1, 0], [0, 1], [-1, 0], [0, 1], [-1, 0]], float)
CONVEX = np.array([True, True, True, False, True, True, False, True])  # vertex convexity


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def world_poly(pose):
    return POLY @ rot(pose[2]).T + np.asarray(pose[:2], float)


def to_local(pts, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = np.asarray(pts, float) - np.asarray(pose[:2], float)
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def t_distance_local(lx, ly):
    """Unsigned distance from local points to the T (0 inside)."""
    d = None
    for cx, cy, hx, hy in BOXES:
        dx = np.maximum(np.abs(lx - cx) - hx, 0.0)
        dy = np.maximum(np.abs(ly - cy) - hy, 0.0)
        db = np.hypot(dx, dy)
        d = db if d is None else np.minimum(d, db)
    return d


def t_distance(pts, pose):
    loc = to_local(pts, pose)
    return t_distance_local(loc[..., 0], loc[..., 1])


class PushModel:
    def __init__(self, kp, kv, nsub, cog, k, r_eff, iters=2):
        self.kp, self.kv, self.nsub = float(kp), float(kv), int(nsub)
        self.dt = 0.1 / self.nsub
        self.cogx, self.cogy = float(cog[0]), float(cog[1])
        self.k2 = float(k) ** 2
        self.r = float(r_eff)
        self.iters = int(iters)

    # ---- disc -------------------------------------------------------------------------
    def agent_step(self, x, v, a):
        for _ in range(self.nsub):
            v = v + (self.kp * (a - x) - self.kv * v) * self.dt
            x = x + v * self.dt
        return x, v

    def agent_rollout(self, x, v, actions):
        xs = []
        for a in actions:
            x, v = self.agent_step(x, v, a)
            xs.append(x)
        return np.array(xs), x, v

    # ---- block ------------------------------------------------------------------------
    def _resolve_box(self, pose, ax, ay, box):
        cx, cy, hx, hy = box
        c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
        dx, dy = ax - pose[:, 0], ay - pose[:, 1]
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        qx = np.clip(lx, cx - hx, cx + hx)
        qy = np.clip(ly, cy - hy, cy + hy)
        nx, ny = lx - qx, ly - qy
        dist = np.hypot(nx, ny)
        act = dist < self.r
        if not act.any():
            return pose
        inside = dist < 1e-9
        safe = np.maximum(dist, 1e-9)
        nx, ny = nx / safe, ny / safe
        if inside.any():
            ex = hx - np.abs(lx - cx)
            ey = hy - np.abs(ly - cy)
            use_x = ex < ey
            sx = np.where(lx - cx >= 0, 1.0, -1.0)
            sy = np.where(ly - cy >= 0, 1.0, -1.0)
            nx = np.where(inside, np.where(use_x, sx, 0.0), nx)
            ny = np.where(inside, np.where(use_x, 0.0, sy), ny)
            qx = np.where(inside & use_x, cx + hx * sx, qx)
            qy = np.where(inside & ~use_x, cy + hy * sy, qy)
            dist = np.where(inside, -np.minimum(ex, ey), dist)
        pen = np.where(act, self.r - dist, 0.0)
        px, py = -nx, -ny
        rx, ry = qx - self.cogx, qy - self.cogy
        rxn = rx * py - ry * px
        lam = pen / (1.0 + rxn * rxn / self.k2)
        tx, ty = lam * px, lam * py
        dth = lam * rxn / self.k2
        cgx = pose[:, 0] + c * self.cogx - s * self.cogy + c * tx - s * ty
        cgy = pose[:, 1] + s * self.cogx + c * self.cogy + s * tx + c * ty
        th2 = pose[:, 2] + dth
        c2, s2 = np.cos(th2), np.sin(th2)
        out = np.empty_like(pose)
        out[:, 0] = cgx - (c2 * self.cogx - s2 * self.cogy)
        out[:, 1] = cgy - (s2 * self.cogx + c2 * self.cogy)
        out[:, 2] = th2
        return out

    def resolve(self, pose, ax, ay):
        for _ in range(self.iters):
            for box in BOXES:
                pose = self._resolve_box(pose, ax, ay, box)
        return pose

    def step(self, pose, x, v, a):
        """One control step for a batch: pose (N,3), x/v/a (N,2)."""
        for _ in range(self.nsub):
            v = v + (self.kp * (a - x) - self.kv * v) * self.dt
            x = x + v * self.dt
            pose = self.resolve(pose, x[:, 0], x[:, 1])
        return pose, x, v

    def rollout(self, pose, x, v, actions):
        """Single trajectory rollout. Returns per-step poses (M,3), disc positions (M,2), final v."""
        pose = np.asarray(pose, float)[None].copy()
        x = np.asarray(x, float)[None].copy()
        v = np.asarray(v, float)[None].copy()
        P, X = [], []
        for a in actions:
            pose, x, v = self.step(pose, x, v, np.asarray(a, float)[None])
            P.append(pose[0].copy())
            X.append(x[0].copy())
        return np.array(P), np.array(X), v[0]

    def kinematic_push(self, pose, starts, dirs, ds, nsteps):
        """Move discs kinematically along straight lines and record the block pose.

        pose: (3,) start pose shared by all candidates; starts/dirs: (N,2).
        Returns poses (nsteps+1, N, 3) where index j is after travelling j*ds.
        """
        N = len(starts)
        P = np.repeat(np.asarray(pose, float)[None], N, 0)
        out = [P.copy()]
        for j in range(1, nsteps + 1):
            a = starts + dirs * (j * ds)
            P = self.resolve(P, a[:, 0], a[:, 1])
            out.append(P.copy())
        return np.array(out)
