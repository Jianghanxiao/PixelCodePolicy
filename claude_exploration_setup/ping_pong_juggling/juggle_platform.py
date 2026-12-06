"""Ping-pong juggling platform (classic MuJoCo, CPU).

A Franka Panda holds a table-tennis paddle; a ping-pong ball is dropped above it. Commands are paddle
pose targets (the centre of the paddle face, xyz in metres, and a unit quaternion wxyz) at 50 Hz. The
arm follows them through inverse kinematics at the 1 kHz physics rate, interpolating between successive
targets and respecting joint velocity limits (the arm is driven kinematically: it is about 7000 times
heavier than the ball). The measured robot state is the paddle pose from forward kinematics.

Ball physics: ballistic flight with quadratic air drag, and an impulse model for ball-paddle impacts
(coefficient of restitution e along the face normal, tangential velocity kept), both computed here; the
ball has no MuJoCo contacts. Each episode draws its own ball start (position, velocity, drop height) and
its own ball physics (e in 0.80-0.90, drag 0.8-1.25 x nominal). An episode fails when the ball falls more than 15 cm below
the paddle face or leaves the paddle's reach; success = still juggling after 20 s. Simulator state is
exposed for logging and scoring only.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import juggle_model as jm  # noqa: E402

CTRL_DT = 0.02
NOMINAL_POS = np.array([0.55, 0.0, 0.50])
NOMINAL_QUAT = np.array([1.0, 0.0, 0.0, 0.0])  # paddle face normal = world +z
JOINT_VMAX = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5])  # rad/s (Panda: 2.17-2.61)
EPISODE_S = 20.0


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q / np.linalg.norm(q)


def slerp(q0, q1, a):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


class JugglePlatform:
    def __init__(self, seed=0, push=None):
        """push: optional stress test, dict(v=(vmin, vmax) m/s, every=(tmin, tmax) s). While the ball rises
        at least 8 cm above the paddle, it gets a random horizontal velocity kick of that size, about once
        per `every` seconds. Uses its own random stream, so the episode's physics and start are unchanged."""
        self.rng = np.random.default_rng(seed)
        self.push_cfg = push
        self.push_rng = np.random.default_rng([seed, 7])
        self.model = jm.build()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in jm.ARM_JOINTS])
        self.arm_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in jm.ARM_JOINTS])
        self.lo, self.hi = m.jnt_range[[m.joint(n).id for n in jm.ARM_JOINTS]].T
        bj = m.joint("ball_joint").id
        self.bq, self.bv = m.jnt_qposadr[bj], m.jnt_dofadr[bj]
        self.site = m.site("paddle_center").id
        self.ball_geom = m.geom("ball").id
        self.ball_body = m.body("ball").id
        self.n_sub = int(round(CTRL_DT / m.opt.timestep))
        self.q_nominal = self._nominal_ik()
        self._renderers = {}

    # -- kinematics -------------------------------------------------------------------
    def paddle_pose(self):
        d = self.data
        return d.site_xpos[self.site].copy(), mat_to_quat(d.site_xmat[self.site])

    def _ik_step(self, q, pos, quat, damping=1e-3, null_gain=0.05):
        m, d = self.model, self.data
        d.qpos[self.arm_q] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.site_xpos[self.site]
        R = d.site_xmat[self.site].reshape(3, 3)
        e_pos = pos - p
        qc = mat_to_quat(R)
        qerr = np.empty(4)
        mujoco.mju_mulQuat(qerr, np.asarray(quat, float), np.array([qc[0], -qc[1], -qc[2], -qc[3]]))
        e_rot = np.empty(3)
        mujoco.mju_quat2Vel(e_rot, qerr, 1.0)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.site)
        J = np.vstack([jp[:, self.arm_v], jr[:, self.arm_v]])
        e = np.concatenate([e_pos, e_rot])
        JJt = J @ J.T + damping * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
        dq += N @ (null_gain * (getattr(self, "q_nominal", q) - q))
        return dq, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))

    def _nominal_ik(self):
        """Paddle face up at NOMINAL_POS: best of several IK starts (elbow up, wrist bent back)."""
        rng = np.random.default_rng(0)
        best, best_err = None, np.inf
        starts = [np.array([0.0, 0.2, 0.0, -1.8, 0.0, 3.4, 0.785]), np.array([0.0, -0.3, 0.0, -2.3, 0.0, 3.6, 0.785])]
        starts += [rng.uniform(self.lo, self.hi) for _ in range(40)]
        for q0 in starts:
            q = self.solve_ik(NOMINAL_POS, NOMINAL_QUAT, q0, iters=200, null=False)
            _, ep, er = self._ik_step(q, NOMINAL_POS, NOMINAL_QUAT)
            # prefer accurate solutions away from joint limits
            margin = np.min(np.minimum(q - self.lo, self.hi - q))
            err = ep + 0.1 * er - 0.01 * margin
            if err < best_err:
                best, best_err = q, err
        return best

    def solve_ik(self, pos, quat, q0, iters=50, null=True):
        q = np.array(q0, float)
        for _ in range(iters):
            dq, ep, er = self._ik_step(q, pos, quat, null_gain=0.05 if null else 0.0)
            q = np.clip(q + dq, self.lo, self.hi)
            if ep < 1e-5 and er < 1e-5:
                break
        return q

    # -- episode ------------------------------------------------------------------------
    def reset(self, randomize=True):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.arm_q] = self.q_nominal
        d.ctrl[:] = self.q_nominal
        r = self.rng
        if randomize:
            e_scale = r.uniform(0.85, 1.15)   # ball/paddle bounciness
            drag = r.uniform(0.8, 1.25)        # air drag
            drop = r.uniform(0.30, 0.50)       # drop height above the paddle face
            off = r.uniform(-0.04, 0.04, 2)
            v0 = np.concatenate([r.uniform(-0.15, 0.15, 2), [0.0]])
        else:
            e_scale, drag, drop, off, v0 = 1.0, 1.0, 0.4, np.zeros(2), np.zeros(3)
        self.e = float(0.85 * e_scale) if not randomize else float(r.uniform(0.80, 0.90))
        self.drag_k = 0.5 * 1.2 * 0.47 * np.pi * jm.BALL_R ** 2 * float(drag)  # F = -k |v| v
        self.physics = dict(restitution=self.e, drag_scale=float(drag), drop=float(drop))
        mujoco.mj_forward(m, d)
        pc = d.site_xpos[self.site].copy()
        d.qpos[self.bq:self.bq + 3] = pc + np.array([off[0], off[1], drop + jm.BALL_R])
        d.qpos[self.bq + 3:self.bq + 7] = [1, 0, 0, 0]
        d.qvel[self.bv:self.bv + 3] = v0
        mujoco.mj_forward(m, d)
        self.q_cmd = self.q_nominal.copy()
        self.target = (pc.copy(), NOMINAL_QUAT.copy())
        self.t = 0
        self.failed = False
        self.fail_step = -1
        self.hits = 0
        self._contact_prev = False
        self.pushes = []
        if self.push_cfg:
            self.next_push = float(self.push_rng.uniform(*self.push_cfg["every"]))
        return self.state()

    def _maybe_push(self):
        d = self.data
        if self.t * CTRL_DT < self.next_push:
            return
        b, v = self.ball_pos(), self.ball_vel()
        if v[2] <= 0 or b[2] - d.site_xpos[self.site][2] < 0.08:
            return  # wait for the next rise
        ang = self.push_rng.uniform(0, 2 * np.pi)
        dv = float(self.push_rng.uniform(*self.push_cfg["v"])) * np.array([np.cos(ang), np.sin(ang)])
        d.qvel[self.bv:self.bv + 2] += dv
        self.pushes.append([int(self.t), round(float(dv[0]), 4), round(float(dv[1]), 4)])
        self.next_push = self.t * CTRL_DT + float(self.push_rng.uniform(*self.push_cfg["every"]))

    def state(self):
        p, q = self.paddle_pose()
        return np.concatenate([p, q]).astype(np.float32)

    def step(self, target_pose):
        """One 50 Hz control step toward target_pose = [x, y, z, qw, qx, qy, qz]."""
        target_pose = np.asarray(target_pose, float)
        p1, q1 = target_pose[:3], target_pose[3:7] / np.linalg.norm(target_pose[3:7])
        p0, q0 = self.target
        m, d = self.model, self.data
        if self.push_cfg:
            self._maybe_push()
        for k in range(self.n_sub):
            a = (k + 1) / self.n_sub
            pos = p0 + a * (p1 - p0)
            quat = slerp(q0, q1, a)
            q_prev = d.qpos[self.arm_q].copy()
            dq, _, _ = self._ik_step(q_prev, pos, quat)
            dq = np.clip(dq, -JOINT_VMAX * m.opt.timestep, JOINT_VMAX * m.opt.timestep)
            q_new = np.clip(q_prev + dq, self.lo, self.hi)
            d.qpos[self.arm_q] = q_new
            d.qvel[self.arm_v] = (q_new - q_prev) / m.opt.timestep
            d.ctrl[:] = q_new
            v = d.qvel[self.bv:self.bv + 3]
            d.xfrc_applied[self.ball_body, :3] = -self.drag_k * np.linalg.norm(v) * v
            mujoco.mj_step(m, d)
            d.qpos[self.arm_q] = q_new  # kinematic arm: undo any drift of the integrated arm
            d.qvel[self.arm_v] = (q_new - q_prev) / m.opt.timestep
            mujoco.mj_forward(m, d)
            self._impact()
        self.target = (p1, q1)
        self.t += 1
        self._check_fail()
        return self.state()

    def _impact(self):
        """Ball-paddle impact: impulse along the face normal with restitution e."""
        d = self.data
        c = d.site_xpos[self.site]
        R = d.site_xmat[self.site].reshape(3, 3)
        n = R[:, 2]
        b = d.qpos[self.bq:self.bq + 3]
        rel = b - c
        h = float(np.dot(rel, n))
        radial = np.linalg.norm(rel - h * n)
        if radial > jm.PADDLE_R or h > jm.BALL_R or h < -0.03:
            return
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, self.site, vel6, 0)
        w, vc = vel6[:3], vel6[3:]
        vp = vc + np.cross(w, b - c)       # paddle velocity at the contact point
        vb = d.qvel[self.bv:self.bv + 3]
        vn = float(np.dot(vb - vp, n))
        if vn >= 0:                         # separating
            return
        d.qvel[self.bv:self.bv + 3] = vb - (1.0 + self.e) * vn * n
        d.qpos[self.bq:self.bq + 3] = b + (jm.BALL_R - h) * n   # no interpenetration
        self.hits += 1

    def _check_fail(self):
        if self.failed:
            return
        b = self.ball_pos()
        p, _ = self.paddle_pose()
        if b[2] < p[2] - 0.15 or np.linalg.norm(b[:2] - NOMINAL_POS[:2]) > 0.35 or b[2] < 0.05:
            self.failed = True
            self.fail_step = self.t

    # -- simulator state (logging, scoring, teacher) ------------------------------------------
    def ball_pos(self):
        return self.data.qpos[self.bq:self.bq + 3].copy()

    def ball_vel(self):
        return self.data.qvel[self.bv:self.bv + 3].copy()

    def render(self, camera, size=(320, 240)):
        key = size
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=size[1], width=size[0])
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}
