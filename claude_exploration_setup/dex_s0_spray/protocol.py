"""Dex-S0 Section IV-A protocol: corrupt the oracle's wrist trajectory during approach to contact.

Oracle. A recorded clean rollout of DexSuite's scripted task controller, replayed in its own scene
(the executed commands reproduce the recorded rollout to a few millimetres; see replay_check.py).
Episodes 0-99 are the training set, 100-199 the evaluation scenes (seeds unseen in training).

Corruption (Appendix D). Applied only on the oracle's approach frames (controller phase 1), with a
0.5 s ramp-in at the start of each approach segment and a 0.25 s ramp-out after it:
  bias    fixed offset of the given length in a uniformly random 3-D direction, per episode
  drift   Ornstein-Uhlenbeck position noise, 2 s time constant, given per-axis stationary std
  tilt    wrist rotation by the given angle about a random horizontal axis through the wrist
  jitter  per-step white noise on normalized actions: increments of std level x (1.5 cm, 4.5 deg)
          per axis (the Appendix B per-step limits) accumulated between oracle replans, which
          happen every 5 control steps and restart the accumulation
Interpretation choices that the paper does not pin down are the ramps, the horizontal tilt axis
and the jitter accumulation.

Low level. ``direct`` executes the corrupted oracle wrist commands and the oracle finger
commands. An S0 controller is called every 10 steps with the skill, the next 40 corrupted
oracle wrist poses expressed relative to the current measured wrist pose, the wrist depth and the
finger angles, and returns 40 relative wrist poses plus absolute finger targets, of which the
first 10 are executed (Appendix A).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

import os
PROTOCOL = os.environ.get("S0_PROTOCOL", "v2")
# v1: the oracle replays its recorded commands open loop.
# v2: during in-hand frames (phase 2) the oracle also uses the true pose of the held object: every
#     REPLAN steps it shifts its remaining commands by a rigid correction that moves the held object
#     toward the recorded object pose of that frame (gain 0.5 per replan), as an oracle that replans
#     from the true state would. The correction fades out after the in-hand segment.
INHAND_OBJECT = {"spray": "can", "toaster": "toast"}
CHUNK = 40      # predicted commands (2 s at 20 Hz)
EXECUTE = 10    # executed per call (0.5 s)
REPLAN = 5      # oracle replanning period, steps
HOLD = {"spray": 40, "toaster": 100}  # steps the last command is held after the oracle trajectory ends
# (toaster: the recorded rollouts reach success on their last frame, so a controller that is a little
#  slower than the oracle gets 5 s to finish the lever press; spray rollouts reach success ~4 s early)
TRAIN = range(0, 100)
EVAL = range(100, 200)

SETTINGS = ([("none", 0.0)]
            + [("bias", m) for m in (0.02, 0.03, 0.05, 0.10)]
            + [("drift", s) for s in (0.02, 0.03, 0.05)]
            + [("tilt", d) for d in (5.0, 10.0, 20.0, 30.0, 45.0)]
            + [("jitter", j) for j in (0.2, 0.4, 0.6, 0.8)])

# Dex-S0 skill vocabulary per task (Appendix A, Table IV) from the controller's stage and phase.
SKILL_NAMES = ["reach", "grasp", "carry", "press", "release", "insert"]


def skill_of(task: str, stage_name: str, phase: int) -> str:
    s = stage_name.lower()
    if task == "spray":
        if s.startswith("continuous reach and grasp"):
            return "grasp" if phase == 1 else "reach"
        if s.startswith(("align index", "paint")):
            return "press"
        return "carry"  # transfer, nozzle alignment, release of the button
    if task == "toaster":
        if s.startswith("reach the bread"):
            return "grasp" if phase == 1 else "reach"
        if s.startswith("pinch"):
            return "grasp"
        if s.startswith(("lift", "carry")):
            return "carry"
        if s.startswith("lower"):
            return "insert"
        if s.startswith("release"):
            return "release"
        if s.startswith("move over the lever"):
            return "reach"
        if s.startswith("press"):
            return "press"
    raise ValueError(f"no skill for {task} stage {stage_name!r}")


def stage_names(task: str) -> dict:
    from scripted_data import DATA, DATASETS
    controller = json.loads((DATA / DATASETS[task] / "meta" / "controller.json").read_text())
    return {int(v): k for k, v in controller["stages"].items()}


def approach_weight(phase: np.ndarray, ramp_in: int = 10, ramp_out: int = 5) -> np.ndarray:
    """Weight of the corruption per step: rises by 1/ramp_in per approach frame, falls by 1/ramp_out otherwise."""
    w = np.zeros(len(phase))
    level = 0.0
    for t, ph in enumerate(phase):
        level = min(1.0, level + 1.0 / ramp_in) if ph == 1 else max(0.0, level - 1.0 / ramp_out)
        w[t] = level
    return w


@dataclass
class Corruption:
    kind: str
    level: float
    seed: int

    def offsets(self, phase: np.ndarray, dt: float = 0.05):
        """Per-step position offset [T,3] (m) and rotation vector [T,3] (rad) before weighting."""
        rng = np.random.default_rng(self.seed)
        T = len(phase)
        dpos = np.zeros((T, 3))
        drot = np.zeros((T, 3))
        if self.kind == "bias":
            d = rng.normal(size=3)
            dpos[:] = self.level * d / np.linalg.norm(d)
        elif self.kind == "drift":
            a = np.exp(-dt / 2.0)
            x = rng.normal(scale=self.level, size=3)  # stationary start
            for t in range(T):
                dpos[t] = x
                x = a * x + self.level * np.sqrt(1 - a * a) * rng.normal(size=3)
        elif self.kind == "tilt":
            phi = rng.uniform(0, 2 * np.pi)
            axis = np.array([np.cos(phi), np.sin(phi), 0.0])
            drot[:] = np.radians(self.level) * axis
        elif self.kind == "jitter":
            p = np.zeros(3)
            r = np.zeros(3)
            for t in range(T):
                if t % REPLAN == 0:
                    p[:] = 0.0
                    r[:] = 0.0
                p = p + rng.normal(scale=self.level * 0.015, size=3)
                r = r + rng.normal(scale=self.level * np.radians(4.5), size=3)
                dpos[t], drot[t] = p, r
        elif self.kind != "none":
            raise ValueError(self.kind)
        return dpos, drot

    def apply(self, pos: np.ndarray, quat_wxyz: np.ndarray, phase: np.ndarray):
        """Corrupt an oracle wrist trajectory [T,3], [T,4] (world, wxyz) on its approach frames."""
        if self.kind == "none":
            return pos.copy(), quat_wxyz.copy()
        w = approach_weight(phase)[:, None]
        dpos, drot = self.offsets(phase)
        out_pos = pos + w * dpos
        rot = R.from_rotvec(w * drot) * R.from_quat(quat_wxyz[:, [1, 2, 3, 0]])  # rotate about the wrist point
        out_quat = rot.as_quat()[:, [3, 0, 1, 2]]
        return out_pos, out_quat


def relative_poses(cur_pos, cur_quat, pos, quat):
    """World poses -> poses in the frame of the current wrist: [N, 3] translation, [N, 3] rotation vector."""
    r_cur = R.from_quat(np.asarray(cur_quat)[[1, 2, 3, 0]])
    rel_t = r_cur.inv().apply(np.asarray(pos) - np.asarray(cur_pos))
    rel_r = (r_cur.inv() * R.from_quat(np.asarray(quat)[:, [1, 2, 3, 0]])).as_rotvec()
    return rel_t, rel_r


def absolute_poses(cur_pos, cur_quat, rel_t, rel_r):
    r_cur = R.from_quat(np.asarray(cur_quat)[[1, 2, 3, 0]])
    pos = np.asarray(cur_pos) + r_cur.apply(rel_t)
    quat = (r_cur * R.from_rotvec(rel_r)).as_quat()[:, [3, 0, 1, 2]]
    return pos, quat


def oracle_trajectory(platform, episode):
    """Absolute wrist poses and finger targets of the recorded oracle (call after restore_start)."""
    pos, quat = zip(*(platform.offsets_to_pose(a[:3], a[3:7]) for a in episode.executed))
    return np.asarray(pos), np.asarray(quat), episode.executed[:, 7:].copy()


DIAG = {  # task state tracked for failure analysis only (never given to a controller)
    "spray": dict(max=("press_frac", "stencil_coverage", "paint_outside_frac"), lift="can_pos"),
    "toaster": dict(max=("toast_in_slot", "lever_frac"), lift="toast_pos"),
}


def _diag_update(task, platform, diag, z0):
    spec = DIAG.get(task)
    if spec is None:
        return
    o = platform.privileged
    for k in spec["max"]:
        if k in o:
            diag[f"max_{k}"] = max(diag.get(f"max_{k}", 0.0), float(o[k][0]))
    if spec["lift"] in o:
        diag["max_lift_m"] = max(diag.get("max_lift_m", 0.0), float(o[spec["lift"]][2] - z0))


class InHandCorrection:
    """Rigid offset applied to the oracle's wrist commands so the held object follows its recorded pose."""

    def __init__(self, platform, episode, gain=0.5, max_shift=0.10, max_angle=np.radians(45)):
        name = INHAND_OBJECT.get(platform.task)
        self.ok = PROTOCOL == "v2" and name is not None and f"{name}_pos" in episode.other
        self.name, self.ep, self.gain, self.max_shift, self.max_angle = name, episode, gain, max_shift, max_angle
        self.R = R.identity()
        self.t = np.zeros(3)
        if self.ok:
            self.z0 = float(platform.privileged[f"{name}_pos"][2])

    def update(self, platform, i):
        if not self.ok:
            return
        o = platform.privileged
        cur_p, cur_q = o[f"{self.name}_pos"], o[f"{self.name}_quat"]
        rec_p, rec_q = self.ep.other[f"{self.name}_pos"][i], self.ep.other[f"{self.name}_quat"][i]
        held = cur_p[2] > self.z0 + 0.01 and rec_p[2] > self.z0 + 0.01
        if self.ep.phase[i] == 2 and held:
            r_err = R.from_quat(rec_q[[1, 2, 3, 0]]) * R.from_quat(cur_q[[1, 2, 3, 0]]).inv()
            if np.linalg.norm(rec_p - cur_p) < self.max_shift and r_err.magnitude() < self.max_angle:
                step_r = R.from_rotvec(self.gain * r_err.as_rotvec())
                # the step rotates about the object's current position and moves it a fraction toward the record
                step_t = cur_p + self.gain * (rec_p - cur_p) - step_r.apply(cur_p)
                self.R, self.t = step_r * self.R, step_r.apply(self.t) + step_t
                return
        # outside held in-hand frames: fade the correction out
        self.R = R.from_rotvec(0.8 * self.R.as_rotvec())
        self.t = 0.8 * self.t

    def apply(self, pos, quat):
        if not self.ok:
            return pos, quat
        p = self.R.apply(pos) + self.t
        q = (self.R * R.from_quat(np.asarray(quat)[..., [1, 2, 3, 0]])).as_quat()[..., [3, 0, 1, 2]]
        return p, q


def run_episode(platform, episode, corruption: Corruption, controller=None, skills=None, recorder=None):
    """One evaluation episode. ``controller`` is None for direct execution, else an S0 controller."""
    from scripted_data import restore_start

    platform.render_next = True
    restore_start(platform, episode)
    pos, quat, fingers = oracle_trajectory(platform, episode)
    cpos0, cquat0 = corruption.apply(pos, quat, episode.phase)
    cpos, cquat = cpos0.copy(), cquat0.copy()
    inhand = InHandCorrection(platform, episode)
    T = len(pos)
    diag = {}
    lift_key = DIAG.get(platform.task, {}).get("lift")
    z0 = float(platform.privileged[lift_key][2]) if lift_key in platform.privileged else 0.0
    if controller is not None:
        controller.reset()
    chunk_pos = chunk_quat = chunk_fing = None
    k = EXECUTE
    for t in range(T + HOLD.get(platform.task, 40)):
        i = min(t, T - 1)
        if inhand.ok and t % REPLAN == 0:  # the oracle replans from the true state
            inhand.update(platform, i)
            cpos[i:], cquat[i:] = inhand.apply(cpos0[i:], cquat0[i:])
        if controller is None:
            target = (cpos[i], cquat[i], fingers[i])
        else:
            if k >= EXECUTE:
                idx = np.minimum(np.arange(i, i + CHUNK), T - 1)
                up_t, up_r = relative_poses(platform.wrist_pos, platform.wrist_quat, cpos[idx], cquat[idx])
                obs = platform.s0_observation()
                out = controller.predict(dict(skill=skills[i], upstream_translation=up_t, upstream_rotvec=up_r,
                                              depth=obs["depth"], finger_q=obs["finger_q"]))
                chunk_pos, chunk_quat = absolute_poses(platform.wrist_pos, platform.wrist_quat,
                                                       out["translation"], out["rotvec"])
                chunk_fing = np.asarray(out["finger_q"], np.float64)
                k = 0
            target = (chunk_pos[k], chunk_quat[k], chunk_fing[k])
            k += 1
        if recorder is not None:  # visualization only: the upstream, the clean oracle and the S0 chunk
            fut = np.minimum(np.arange(i, i + CHUNK), T - 1)
            recorder(t, platform, target, dict(
                phase=int(episode.phase[i]), upstream=(cpos[i], cquat[i]), oracle=(pos[i], quat[i]),
                upstream_future=(cpos[fut], cquat[fut]), oracle_future=(pos[fut], quat[fut]),
                chunk=None if controller is None else (chunk_pos, chunk_quat), chunk_k=k - 1))
        platform.render_next = controller is not None and k >= EXECUTE  # the next iteration calls the controller
        platform.step(*target)
        if not platform.done:
            _diag_update(platform.task, platform, diag, z0)
        if platform.success or platform.done:
            break
    return dict(success=bool(platform.success), failure=bool(platform.failure), steps=int(platform.steps),
                oracle_steps=T, diag={k: round(v, 4) for k, v in diag.items()})
