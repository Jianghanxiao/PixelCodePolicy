"""In-hand rotation platform: a LEAP hand, palm up, with an object on it (classic MuJoCo, CPU).

Same model, control and reset as MuJoCo Playground's LeapCubeRotateZAxis: 16 position-
controlled joints commanded at 20 Hz (5 physics steps of 10 ms per command); at reset the hand
starts near its home pose and the object is dropped onto the palm in a random orientation. An
episode fails when the object falls off the hand. Two fixed cameras render RGB: "head" looks
straight down at the palm and "side" looks at the hand from the side.

The platform also exposes simulator state (object pose, z-rotation) for logging and scoring
only; policies never see it.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco_playground._src.manipulation.leap_hand import base as leap_base  # noqa: E402
from mujoco_playground._src.manipulation.leap_hand import leap_hand_constants as consts  # noqa: E402

CTRL_DT, SIM_DT = 0.05, 0.01
N_SUB = int(round(CTRL_DT / SIM_DT))
HEAD_CAMERA = '<camera name="head" pos="0.095 0.0 0.40" xyaxes="0 -1 0 1 0 0" fovy="42"/>'
VIDEO_CAMERA = '<camera name="video" pos="0.36 -0.30 0.26" xyaxes="0.64 0.77 0 -0.36 0.30 0.88" fovy="40"/>'

# Objects: the cube of the Playground task, and a pen-like capsule for the stretch demo.
OBJECTS = {
    "cube": None,
    "pen": ('<geom name="cube" type="capsule" size=".009 .07" mass=".03" rgba="0.95 0.55 0.1 1" '
            'euler="0 1.5708 0"/>'),
    "pencil": ('<geom name="cube" type="box" size="0.06 0.008 0.008" mass=".03" rgba="0.98 0.78 0.12 1"/>'),
}


def quat_yaw_z(q):
    """Rotation about world z of the body's x axis projected on the floor plane."""
    w, x, y, z = q
    xx = 1 - 2 * (y * y + z * z)
    yx = 2 * (x * y + w * z)
    return float(np.arctan2(yx, xx))


def quat_to_mat(q):
    q = np.asarray(q, np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def rotation_about_z(q0, q1):
    """Rotation (rad) about the world vertical between two orientations: the vertical component of
    the rotation vector of R1 R0^T. Summed over small steps this integrates the angular velocity about
    z, whatever face is up (a heading angle of one body axis is undefined when that axis is vertical)."""
    R = quat_to_mat(q1) @ np.swapaxes(quat_to_mat(q0), -1, -2)
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(tr)
    s = np.sin(ang)
    vz = R[..., 1, 0] - R[..., 0, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(s > 1e-8, ang * vz / (2 * s), 0.5 * vz)
    return out


def build_model(obj="cube"):
    xml = consts.CUBE_XML.read_text()
    xml = xml.replace("<worldbody>", "<worldbody>\n    " + HEAD_CAMERA + "\n    " + VIDEO_CAMERA, 1)
    assets = dict(leap_base.get_assets())
    if OBJECTS.get(obj):
        cube_xml = assets["reorientation_cube.xml"].decode()
        start = cube_xml.index('<geom name="cube"')
        stop = cube_xml.index("/>", start) + 2
        cube_xml = cube_xml[:start] + OBJECTS[obj] + cube_xml[stop:]
        # The textured cube mesh belongs to the cube only.
        mstart = cube_xml.index('<geom type="mesh" mesh="cube_mesh"')
        cube_xml = cube_xml[:mstart] + cube_xml[cube_xml.index("/>", mstart) + 2:]
        assets["reorientation_cube.xml"] = cube_xml.encode()
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    model.opt.timestep = SIM_DT
    model.opt.ccd_iterations = 10
    model.vis.global_.offwidth = 1920
    model.vis.global_.offheight = 1080
    return model


class LeapRotatePlatform:
    def __init__(self, seed=0, obj="cube", image_size=(320, 240)):
        self.obj = obj
        self.model = build_model(obj)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.hand_qids = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in consts.JOINT_NAMES])
        self.hand_dqids = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in consts.JOINT_NAMES])
        cube_j = self.model.joint("cube_freejoint").id
        self.cube_qadr = self.model.jnt_qposadr[cube_j]
        self.cube_body = self.model.body("cube").id
        key = self.model.keyframe("home")
        self.home_qpos = key.qpos.copy()
        self.default_pose = self.home_qpos[self.hand_qids].copy()
        self.lowers, self.uppers = self.model.actuator_ctrlrange.T.copy()
        self.mocap_hide = np.array([-100.0, -100.0, -100.0])
        self.image_size = image_size
        self._renderers = {}
        self.steps = 0
        self.yaw_unwrapped = 0.0
        self._last_yaw = 0.0

    # -- episode -------------------------------------------------------------------------
    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        q_hand = np.clip(self.default_pose + 0.1 * self.rng.standard_normal(16), self.lowers, self.uppers)
        start_pos = np.array([0.1, 0.0, 0.05]) + self.rng.uniform(-0.01, 0.01, 3)
        u, v, w = self.rng.uniform(0, 1, 3)
        start_quat = np.array([np.sqrt(1 - u) * np.sin(2 * np.pi * v), np.sqrt(1 - u) * np.cos(2 * np.pi * v),
                               np.sqrt(u) * np.sin(2 * np.pi * w), np.sqrt(u) * np.cos(2 * np.pi * w)])
        if self.obj == "pen":
            # A pen is laid across the palm (random heading) instead of dropped in a random orientation.
            yaw = self.rng.uniform(-np.pi, np.pi)
            start_quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        d.qpos[self.hand_qids] = q_hand
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = start_pos
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = start_quat
        d.qvel[:] = 0.0
        d.ctrl[:] = q_hand
        if m.nmocap:
            d.mocap_pos[:] = self.mocap_hide
        mujoco.mj_forward(m, d)
        self.steps = 0
        self._last_quat = self.object_quat()
        self.yaw_unwrapped = 0.0
        return self.joint_angles()

    def step(self, targets):
        targets = np.clip(np.asarray(targets, np.float64), self.lowers, self.uppers)
        self.data.ctrl[:] = targets
        for _ in range(N_SUB):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        quat = self.object_quat()
        self.yaw_unwrapped += float(rotation_about_z(self._last_quat, quat))
        self._last_quat = quat
        return self.joint_angles()

    # -- measurements available to policies -------------------------------------------
    def joint_angles(self):
        return self.data.qpos[self.hand_qids].astype(np.float32).copy()

    def render(self, camera="head", size=None):
        size = tuple(size or self.image_size)
        key = (camera, size)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=size[1], width=size[0])
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    # -- simulator state, for logging and scoring only --------------------------------
    def object_pos(self):
        return self.data.xpos[self.cube_body].copy()

    def object_quat(self):
        return self.data.xquat[self.cube_body].copy()

    def dropped(self):
        return bool(self.object_pos()[2] < -0.05)

    def privileged_obs(self, last_act):
        """The RL expert's critic inputs; only the expert uses them (never the code policy)."""
        raise NotImplementedError
