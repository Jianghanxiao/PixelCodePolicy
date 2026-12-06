"""Pen-spinning platform on wuji-mjlab's WujiHand2_PenSpin task (MuJoCo Warp on the GPU), batched.

Each episode plays one fixed reference clip from its first frame (held 1 s, as in the task's play
mode). Every world gets its own physics at start-up from the task's training-time domain
randomization (pen length 205-265 mm and diameter 14-16 mm, pen mass and centre of mass, friction,
contact parameters, PD gains, link inertia); the encoder-bias term, the action masking and the
disturbance curriculum are left out. Failure is the task's own training-time terminations: the pen
more than 5 cm from where the reference has it, or its shaft more than 60 degrees off.

Two command interfaces:
  expert  - the released policy's residual-on-reference action (needs the reference, inside the env);
  absolute - 20 absolute finger-joint position targets (what a code policy sends); the reference is
             not used for control.
Images are rendered on the CPU (classic MuJoCo) from the world's positions, with that world's pen
geometry copied into the render model.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import wuji_mjlab.tasks  # noqa: E402,F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from wuji_mjlab.tasks.pen_spin import mdp  # noqa: E402
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs  # noqa: E402

# A checkout of wuji-mjlab (https://github.com/wuji-technology/wuji-mjlab, Apache-2.0), installed in this
# Python environment; its pen-spinning clips are read from the checkout.
REPO = Path(os.environ.get("WUJI_MJLAB_REPO", Path(__file__).resolve().parent / "wuji-mjlab"))
TASK_DIR = REPO / "src" / "wuji_mjlab" / "tasks" / "pen_spin"
CLIPS = TASK_DIR / "data" / "rawdata" / "clips"
PEN_GEOMS = ("cube", "A_bottom", "A_top")
CTRL_DT = 0.02


def single_clip_recipe(group: str, clip: str) -> Path:
    """A clip group holding just one released clip, and a recipe that selects it."""
    gid = f"pcp_{group[:2]}_{clip}"
    src = CLIPS / group / f"{clip}.npz"
    dst_dir = CLIPS / gid
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst_dir / src.name)
    digest = hashlib.sha256((dst_dir / src.name).read_bytes()).hexdigest()
    index = {"schema": "wuji_pen_spin_clips:1", "group_id": gid, "group_name": f"{group} {clip}", "frame_dt": CTRL_DT,
             "clip_count": 1, "clips": [{"clip_id": clip, "file": src.name, "sha256": digest}]}
    (dst_dir / "index.json").write_text(json.dumps(index, indent=2))
    recipe = TASK_DIR / "data" / "recipe" / f"{gid}.json"
    recipe.write_text(json.dumps({"schema": "wuji_pen_spin_recipe:1", "groups": [gid]}, indent=2))
    return recipe


def make_env(recipe: Path, num_envs: int, seed: int, absolute_actions: bool = False, device: str = "cuda:0"):
    cfg, _ = prepare_task_cfgs("WujiHand2_PenSpin", [f"env.commands.motion.recipe_path={recipe}"], play=False)
    cfg.scene.num_envs = int(num_envs)
    cfg.seed = int(seed)
    m = cfg.commands["motion"]
    m.trajectory_sampling_mode = "uniform"
    m.first_frame_hold_prob = 1.0
    m.first_frame_hold_s = (1.0, 1.0)
    m.debug_vis = False
    cfg.events.pop("encoder_bias", None)
    cfg.curriculum = {}
    act = cfg.actions["joint_pos"]
    if hasattr(act, "mask_prob"):
        act.mask_prob = 0.0
        act.mask_curriculum_term = None
    # The expert sees the pen pose exactly (as in play mode), without observation noise.
    pol = cfg.observations["policy"]
    pol.terms["joint_pos"].noise = None
    pol.terms["joint_vel"].noise = None
    op = pol.terms["object_pose"]
    op.func = mdp.object_axis_points_wrist_local_bounded
    op.params = {k: op.params[k] for k in ("command_name", "robot_cfg", "object_cfg")}
    for group in cfg.observations.values():
        group.enable_corruption = False
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    term = env.action_manager.get_term("joint_pos")
    if absolute_actions:
        def process_absolute(actions, term=term):
            term._raw_actions[:] = actions
            term._targets[:] = actions
            term._targets_valid[:] = True
        term.process_actions = process_absolute
    return env


class PenPlatform:
    def __init__(self, recipe, num_envs, seed, absolute_actions=False, image_size=(320, 240)):
        self.env = make_env(recipe, num_envs, seed, absolute_actions=absolute_actions)
        self.n = num_envs
        self.term = self.env.action_manager.get_term("joint_pos")
        self.robot = self.env.scene["robot"]
        self.pen = self.env.scene["object"]
        self.joint_ids = self.term._target_ids
        self.image_size = image_size
        self.mj_model = self.env.sim.mj_model
        self.mj_data = mujoco.MjData(self.mj_model)
        self._renderers = {}
        gids = [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in self._pen_geom_names()]
        self.pen_gids = np.array([g for g in gids if g >= 0])
        self.done = np.zeros(num_envs, bool)
        self.failed = np.zeros(num_envs, bool)
        self.end_step = np.full(num_envs, -1)
        self.reason = [None] * num_envs
        self.steps = 0
        self.obs = None

    def _pen_geom_names(self):
        names = []
        for g in range(self.mj_model.ngeom):
            nm = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.split("/")[-1] in PEN_GEOMS:
                names.append(nm)
        return names

    # -- episode ------------------------------------------------------------------------
    def reset(self):
        self.obs, _ = self.env.reset()
        self.done[:] = False
        self.failed[:] = False
        self.end_step[:] = -1
        self.reason = [None] * self.n
        self.steps = 0
        return self.joint_pos()

    def expert_obs(self):
        return self.obs["policy"].detach().cpu().numpy().astype(np.float32)

    def step(self, actions):
        """actions: [n, 20] (expert residuals or absolute targets, depending on the interface)."""
        a = torch.as_tensor(np.asarray(actions, np.float32), device=self.env.device)
        self.obs, _, term, trunc, _ = self.env.step(a)
        self.steps += 1
        term = term.detach().cpu().numpy().astype(bool)
        trunc = trunc.detach().cpu().numpy().astype(bool)
        ended = (term | trunc) & ~self.done
        if ended.any():
            tm = self.env.termination_manager
            for i in np.flatnonzero(ended):
                fired = [n for n in tm.active_terms if bool(tm.get_term(n)[i])]
                self.reason[i] = fired
                self.failed[i] = any(n in ("object_position_error", "object_orientation_error", "unstable") for n in fired)
                self.end_step[i] = self.steps
        self.done |= ended
        return self.joint_pos()

    # -- measurements available to policies --------------------------------------------
    def joint_pos(self):
        return self.robot.data.joint_pos[:, self.joint_ids].detach().cpu().numpy().astype(np.float32)

    def targets(self):
        """The finger-joint position targets actually sent to the actuators this step."""
        return self.term._targets.detach().cpu().numpy().astype(np.float32)

    def qpos(self):
        return self.env.sim.data.qpos.detach().cpu().numpy().astype(np.float32)

    def pen_geometry(self):
        m = self.env.sim.model
        size = m.geom_size.detach().cpu().numpy()
        pos = m.geom_pos.detach().cpu().numpy()
        if size.ndim == 2:  # not batched
            size = np.repeat(size[None], self.n, 0)
            pos = np.repeat(pos[None], self.n, 0)
        return size[:, self.pen_gids].copy(), pos[:, self.pen_gids].copy()

    # -- rendering (CPU) -----------------------------------------------------------------
    def render_world(self, qpos, pen_size, pen_pos, camera, size=None):
        size = tuple(size or self.image_size)
        self.mj_model.geom_size[self.pen_gids] = pen_size
        self.mj_model.geom_pos[self.pen_gids] = pen_pos
        self.mj_data.qpos[:] = qpos
        mujoco.mj_forward(self.mj_model, self.mj_data)
        key = size
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.mj_model, height=size[1], width=size[0])
        r = self._renderers[key]
        r.update_scene(self.mj_data, camera=camera)
        return r.render().copy()


def free_camera(lookat, azimuth, elevation, distance):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    return cam
