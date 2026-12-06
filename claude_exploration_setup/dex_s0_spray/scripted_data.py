"""Access to DexSuite's scripted-expert datasets for the Sharpa tasks (spray, toaster).

Each recorded episode is a clean rollout of DexSuite's scripted task controller (the kind of
oracle rollout Dex-S0 trains on). ``Episode`` holds its scene seed, the recorded robot start
state, the commanded actions and the per-frame controller phase (0 free, 1 approach, 2 in-hand)
and stage. ``restore_start`` puts a freshly reset Platform into the recorded start state, so the
recorded commands can be replayed in the recorded scene.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import os

# Folder holding the DexSuite LeRobot datasets (one sub-folder per dataset), e.g. ./data/spray_graffiti_floating_sharpa_scripted
DATA = Path(os.environ.get("DEXSUITE_DATA", Path(__file__).resolve().parent / "data"))
DATASETS = {
    "spray": "spray_graffiti_floating_sharpa_scripted",
}


@dataclass
class Episode:
    index: int
    scene_seed: int
    actions: np.ndarray        # [T, 7 + n_fingers] clean controller commands (the dataset's label)
    executed: np.ndarray       # [T, 7 + n_fingers] commands actually sent (clean + DART perturbation)
    arm_qpos0: np.ndarray      # floating wrist joints at frame 0
    finger_q0: np.ndarray      # finger joints at frame 0
    wrist_pos: np.ndarray      # [T, 3] measured
    wrist_quat: np.ndarray     # [T, 4] measured
    finger_q: np.ndarray       # [T, n_fingers] measured
    phase: np.ndarray          # [T] 0 free, 1 approach, 2 in-hand
    stage: np.ndarray          # [T]
    success: np.ndarray        # [T]
    other: dict                # privileged per-frame task state, name -> [T, ...]
    meta: dict                 # controller_episodes/episode_xxxxxx.json


def _flat(v) -> np.ndarray:
    """Parquet cells are scalars, arrays, or object arrays of arrays (nested shapes such as [1, 3])."""
    v = np.asarray(v)
    if v.dtype == object:
        return np.concatenate([_flat(x) for x in v.reshape(-1)]) if v.size else np.zeros(0)
    return v.astype(np.float64).reshape(-1)


def _stack(column) -> np.ndarray:
    return np.stack([_flat(v) for v in column])


def _executed(rows) -> np.ndarray:
    """The env stores the command it applied in the next observation (obs.state.other.action at t+1)."""
    label = _stack(rows["action"])
    applied = _stack(rows["obs.state.other.action"])
    executed = label.copy()
    executed[:-1] = applied[1:]
    return executed


def load_episodes(task: str, indices=None) -> list[Episode]:
    import pandas as pd

    rid = DATASETS[task]
    base = DATA / rid
    frame = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(base / "data" / "*" / "*.parquet")))])
    episodes = []
    for index, rows in frame.groupby("episode_index", sort=True):
        if indices is not None and int(index) not in indices:
            continue
        rows = rows.sort_values("frame_index")
        meta = json.loads((base / "meta" / "controller_episodes" / f"episode_{int(index):06d}.json").read_text())
        other = {c.split(".")[-1]: _stack(rows[c]) for c in rows.columns
                 if c.startswith("obs.state.other.") and not c.endswith(("action", "last_action"))}
        episodes.append(Episode(
            index=int(index), scene_seed=int(meta["scene_seed"]), actions=_stack(rows["action"]),
            executed=_executed(rows),
            arm_qpos0=_stack(rows["obs.state.manipulator.qpos"])[0],
            finger_q0=_stack(rows["obs.state.gripper.qpos"])[0],
            wrist_pos=_stack(rows["obs.state.manipulator.eef_pos"]),
            wrist_quat=_stack(rows["obs.state.manipulator.eef_quat"]),
            finger_q=_stack(rows["obs.state.gripper.qpos"]),
            phase=_stack(rows["obs.state.other.controller_phase"]).reshape(-1).astype(int),
            stage=_stack(rows["obs.state.other.controller_stage"]).reshape(-1).astype(int),
            success=_stack(rows["success"]).reshape(-1).astype(bool),
            other=other, meta=meta))
    return episodes


def restore_start(platform, episode: Episode):
    """Reset to the episode's scene and put the robot in the recorded start state."""
    import torch

    platform.reset(seed=episode.scene_seed)
    robot = platform.robot
    dev = robot.arm_ent.get_qpos().device
    robot.arm_ent.set_qpos(torch.as_tensor(episode.arm_qpos0, dtype=torch.float32, device=dev).reshape(1, -1)
                           if platform.base.n_envs > 1 else torch.as_tensor(episode.arm_qpos0, dtype=torch.float32, device=dev),
                           zero_velocity=True)
    robot.hand_ent.set_qpos(torch.as_tensor(episode.finger_q0, dtype=torch.float32, device=dev), zero_velocity=True)
    # the controller's absolute-offset origin is the episode-start wrist pose
    ctrl = robot.arm_ctrl
    ctrl._origin_pos = None
    ctrl._origin_quat = None
    ctrl._ensure_origin_state()
    platform.origin_pos = ctrl._origin_pos.detach().cpu().numpy()[0].astype(np.float64)
    platform.origin_quat = ctrl._origin_quat.detach().cpu().numpy()[0].astype(np.float64)
    platform.refresh()
    return platform.obs
