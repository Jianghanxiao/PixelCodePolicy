"""In-hand rotation platform on MuJoCo Playground's own physics (MJX/Warp on the GPU), batched.

The physics, control and reset are those of Playground's LeapCubeRotateZAxis, where the RL
expert was trained: a LEAP hand, palm up, 16 position-controlled joints commanded at 20 Hz.
A command is a vector of 16 absolute joint targets. Images are rendered on the CPU from the
current state (classic MuJoCo renderer, same model) with the cameras of leap_platform.py:
"head" looks straight down at the palm, "side"/"video" are for videos.

init="flat" places the cube on the palm with a random face up and a random heading instead of
dropping it in a uniformly random 3D orientation (Playground's reset).

Simulator state (object pose, accumulated z-rotation, drop) is for logging and scoring only.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco_playground import registry  # noqa: E402

import leap_platform as lp  # noqa: E402

FACE_UP = [  # quaternions (wxyz) that put each cube face up
    (1, 0, 0, 0), (0, 1, 0, 0), (np.sqrt(.5), np.sqrt(.5), 0, 0), (np.sqrt(.5), -np.sqrt(.5), 0, 0),
    (np.sqrt(.5), 0, np.sqrt(.5), 0), (np.sqrt(.5), 0, -np.sqrt(.5), 0)]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class LeapRotateMJX:
    def __init__(self, n, init="flat", env_name="LeapCubeRotateZAxis", obj="cube", image_size=(320, 240)):
        self.n = n
        self.init = init
        self.env = registry.load(env_name)
        self.scale = float(self.env._config.action_scale)
        self.default_pose = np.asarray(self.env._default_pose, np.float64)
        self.hand_qids = np.asarray(self.env._hand_qids)
        self.cube_qids = np.asarray(self.env._cube_qids)
        self._reset = jax.jit(jax.vmap(self.env.reset))
        self._step = jax.jit(jax.vmap(self.env.step))
        # Rendering model: the same scene plus the platform cameras.
        self.render_model = lp.build_model(obj)
        self.render_data = mujoco.MjData(self.render_model)
        self.image_size = image_size
        self._renderers = {}
        self.state = None

    def reset(self, seeds):
        seeds = list(seeds)
        assert len(seeds) == self.n
        keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])
        st = self._reset(keys)
        if self.init == "flat":
            qpos = np.array(st.data.qpos)
            for i, s in enumerate(seeds):
                rng = np.random.default_rng(int(s) + 7919)
                yaw = rng.uniform(-np.pi, np.pi)
                q = qmul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), np.array(FACE_UP[rng.integers(6)], float))
                qpos[i, self.cube_qids[3:7]] = q / np.linalg.norm(q)
                qpos[i, self.cube_qids[2]] = 0.035 + 0.01  # just above the palm
            st = st.replace(data=st.data.replace(qpos=jnp.asarray(qpos)))
        self.state = st
        self.done = np.zeros(self.n, bool)
        self._last_quat = self.object_pose()[1]
        self.rotation = np.zeros(self.n)
        self.steps = 0
        return self.joint_angles()

    def step(self, targets):
        """targets: [n, 16] absolute joint targets."""
        targets = np.asarray(targets, np.float64)
        action = (targets - self.default_pose) / self.scale
        self.state = self._step(self.state, jnp.asarray(action, jnp.float32))
        self.steps += 1
        quats = self.object_pose()[1]
        d = lp.rotation_about_z(self._last_quat, quats)
        self.rotation += np.where(self.done, 0.0, d)
        self._last_quat = quats
        self.done |= np.asarray(self.state.done).astype(bool)
        return self.joint_angles()

    def joint_angles(self):
        return np.asarray(self.state.data.qpos)[:, self.hand_qids].astype(np.float32)

    def object_pose(self):
        q = np.asarray(self.state.data.qpos)[:, self.cube_qids]
        return q[:, :3], q[:, 3:7]

    def _yaws(self):
        return np.array([lp.quat_yaw_z(q) for q in self.object_pose()[1]])

    def render(self, i, camera="head", size=None):
        size = tuple(size or self.image_size)
        d = self.render_data
        d.qpos[:] = np.asarray(self.state.data.qpos[i])
        d.qvel[:] = np.asarray(self.state.data.qvel[i])
        if self.render_model.nmocap:
            d.mocap_pos[:] = -100.0
        mujoco.mj_forward(self.render_model, d)
        key = (camera, size)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.render_model, height=size[1], width=size[0])
        r = self._renderers[key]
        r.update_scene(d, camera=camera)
        return r.render().copy()

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}
