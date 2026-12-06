"""DexSuite platform for the Dex-S0 simulation study (arXiv 2611.38281, Section IV-A and Appendix C).

The four tasks of the paper, on the robots the paper names: a floating 6-DoF wrist at 20 Hz with
the Allegro hand (duck, pan) or the Sharpa hand (spray, toaster). The wrist is commanded with an
absolute pose and the fingers with absolute joint-position targets; this class converts both to
the DexSuite action vector (``osc_pose_abs_quat`` offsets from the episode's start pose, and the
normalized ``joint_position`` range).

Everything an S0 low-level controller may see is returned by ``s0_observation``: the wrist-camera
depth cropped and clipped as in the paper (224 x 224, 0.30 m) and the measured finger angles.
The world-frame wrist pose and the task state in ``privileged`` are for the scripted oracle, the
perturbation model and evaluation only.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

TASKS = {
    "duck": dict(env="pick_place_duck", hand="allegro"),
    "pan": dict(env="pick_place_pan", hand="allegro"),
    "spray": dict(env="spray_graffiti", hand="sharpa_fardexbot"),
    "toaster": dict(env="put_bread_toaster", hand="sharpa_fardexbot"),
}
CONTROL_HZ = 20
DEPTH_CLIP = 0.30  # metres, Dex-S0 Appendix A


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_inv(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]]) / float(np.dot(q, q))


class Platform:
    def __init__(self, task: str, extra_cameras: tuple[str, ...] = (), cameras=("front", "wrist"),
                 camera_options=None):
        """``camera_options``: a dexsuite CamerasOptions object (used instead of ``cameras``), e.g. for video."""
        import dexsuite as ds

        self.task = task
        spec = TASKS[task]
        if camera_options is not None:  # modalities are set on the options object
            cam_kw = dict(cameras=camera_options)
        else:
            cam_kw = dict(cameras=None if cameras is None else tuple(cameras) + tuple(extra_cameras),
                          modalities=("rgb", "depth"))
        self.env = ds.make(spec["env"], manipulator="floating", gripper=spec["hand"],
                           arm_control="osc_pose_abs_quat", gripper_control="joint_position",
                           control_hz=CONTROL_HZ, **cam_kw)
        self.base = self.env.unwrapped
        self.robot = self.base.robot
        self.render_next = True
        self.force_render = False  # video recording: render every step
        self._install_render_gate()
        self.n_fingers = int(self.robot.gripper.dof)
        self.obs = None
        self.done = self.success = self.failure = False
        self.steps = 0

    # ------------------------------------------------------------------ episode control
    def reset(self, seed: int):
        obs, _info = self.env.reset(seed=int(seed))
        self._absorb(obs)
        ctrl = self.robot.arm_ctrl
        ctrl._ensure_origin_state()
        self.origin_pos = _np(ctrl._origin_pos)[0].astype(np.float64)
        self.origin_quat = _np(ctrl._origin_quat)[0].astype(np.float64)
        hand = self.robot.hand_ctrl
        self.finger_lo = _np(hand._lo_1d).astype(np.float64)
        self.finger_hi = _np(hand._hi_1d).astype(np.float64)
        self.done = self.success = self.failure = False
        self.steps = 0
        return self.obs

    def step(self, wrist_pos, wrist_quat, finger_q):
        """One 20 Hz control step to an absolute wrist pose (world, wxyz) and absolute finger targets."""
        wrist_quat = np.asarray(wrist_quat, np.float64)
        wrist_quat = wrist_quat / np.linalg.norm(wrist_quat)
        dp = np.asarray(wrist_pos, np.float64) - self.origin_pos
        dq = quat_mul(wrist_quat, quat_inv(self.origin_quat))
        return self.step_offsets(dp, dq, finger_q)

    def offsets_to_pose(self, dp, dq):
        """Inverse of the controller mapping: an osc_pose_abs_quat offset -> absolute wrist pose."""
        q = quat_mul(np.asarray(dq, np.float64) / np.linalg.norm(dq), self.origin_quat)
        return self.origin_pos + np.asarray(dp, np.float64), q / np.linalg.norm(q)

    def step_offsets(self, dp, dq, finger_q):
        """One control step with the raw controller command (offset from the episode-start wrist pose)."""
        dq = np.asarray(dq, np.float64)
        q = np.clip(np.asarray(finger_q, np.float64), self.finger_lo, self.finger_hi)
        grip = 2.0 * (q - self.finger_lo) / np.maximum(self.finger_hi - self.finger_lo, 1e-9) - 1.0
        action = np.concatenate([dp, dq, grip]).astype(np.float32)
        obs, _r, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.success = bool(_np(info["success"]).reshape(-1)[0])
        self.failure = bool(_np(info["failure"]).reshape(-1)[0])
        self.done = bool(_np(terminated).reshape(-1)[0]) or bool(_np(truncated).reshape(-1)[0])
        if not self.done:  # after a terminal step DexSuite has already reset the scene
            self._absorb(obs)
        return self.obs

    def _install_render_gate(self):
        """Render the cameras only when an observation will be read (S0 calls happen every 10 steps)."""
        cs = getattr(self.base, "camera_sys", None)
        if cs is None or getattr(cs, "num_cameras", 0) == 0:
            return
        original = cs.render_all
        cache = {}

        def gated():
            if self.render_next or self.force_render or "last" not in cache:
                cache["last"] = original()
            return cache["last"]

        cs.render_all = gated

    # ------------------------------------------------------------------ observations
    def refresh(self):
        """Re-read the observation without stepping (after the state was set directly)."""
        self._absorb(self.base._make_obs())
        return self.obs

    def _absorb(self, obs):
        self.obs = obs
        man = obs["state"]["manipulator"]
        grip = obs["state"]["gripper"]
        self.wrist_pos = _np(man["eef_pos"]).reshape(-1)[:3].astype(np.float64)
        self.wrist_quat = _np(man["eef_quat"]).reshape(-1)[:4].astype(np.float64)
        self.tcp_pos = _np(grip["tcp_pos"]).reshape(-1)[:3].astype(np.float64)
        self.tcp_quat = _np(grip["tcp_quat"]).reshape(-1)[:4].astype(np.float64)
        self.finger_q = _np(grip["qpos"]).reshape(-1).astype(np.float64)
        self.privileged = {k: _np(v).reshape(-1).astype(np.float64) for k, v in obs["state"]["other"].items()
                           if k not in ("action", "last_action")}

    def camera(self, name: str, modality: str = "rgb") -> np.ndarray:
        if "cameras" not in self.obs:
            raise RuntimeError("this Platform was built without cameras")
        return _np(self.obs["cameras"][name][modality]).squeeze()

    def s0_observation(self) -> dict:
        """What Dex-S0 receives: wrist depth (224 x 224, clipped at 0.30 m) and finger angles."""
        depth = self.camera("wrist", "depth").astype(np.float32)
        depth = np.where(np.isfinite(depth), depth, DEPTH_CLIP)
        return {"depth": np.minimum(depth, DEPTH_CLIP), "finger_q": self.finger_q.astype(np.float32).copy()}

    def close(self):
        self.env.close()
