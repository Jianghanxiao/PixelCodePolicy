"""Evaluate the released Pixel Code Policy on pen spinning (Wuji Hand 2, wuji-mjlab, MuJoCo Warp).

    WUJI_MJLAB_REPO=/path/to/wuji-mjlab python eval_pen.py --seed 6000 --worlds 200 --out results/pen

Worlds get new physics from the seed (pen length 205-265 mm and diameter 14-16 mm, mass and centre of
mass, friction, contact softness, PD gains). Seed 6000 with 200 worlds is the final test set.
A code policy sees the head and side images (rendered exactly as in the demonstrations) and the 20
measured finger angles; every 4 steps (50 Hz) it returns 16 absolute joint targets, of which the first 4
are issued. Success: the clip's 1019 steps end without a failure termination (pen more than 5 cm from the
reference position or its shaft more than 60 degrees off). Also logged: how far the pen turned in total
(sum of its per-step rotation angles). Positions of every step are saved for videos.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import pen_platform as pp  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--bundle", default=str(ROOT / "sim_tasks" / "pen_spinning" / "policy"))
ap.add_argument("--group", default="03_continuous_multi_axis")
ap.add_argument("--clip", default="clip_001")
ap.add_argument("--seed", type=int, default=6000)
ap.add_argument("--worlds", type=int, default=200)
ap.add_argument("--task-config", default=str(HERE / "task_config.json"))
ap.add_argument("--cameras", default=str(HERE / "cameras.json"), help="the policy's two cameras")
ap.add_argument("--out", required=True)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
recipe = pp.single_clip_recipe(args.group, args.clip)
N = args.worlds
plat = pp.PenPlatform(recipe, N, seed=args.seed, absolute_actions=True)
cam_file = json.loads(Path(args.cameras).read_text())
lookat = np.array(cam_file["lookat"])
cam_spec = cam_file["cameras"]
cams = {c: pp.free_camera(lookat, *v) for c, v in cam_spec.items()}
pen_size, pen_pos = plat.pen_geometry()
q = plat.reset()
T = 1019
Qlog = np.zeros((N, T + 1, plat.mj_model.nq), np.float32)
Qlog[:, 0] = plat.qpos()
lat, errors, debug = [], [None] * N, [[] for _ in range(N)]
t0 = time.time()

import pcp_runtime as rt
cfg = rt.TaskConfig(args.task_config)
policies = []
for i in range(N):
    pol, manifest = rt.load_bundle(args.bundle)
    pol.reset()
    policies.append(pol)
declared = manifest.get("observation_cameras") or ["head"]
last = q.astype(np.float64).copy()
chunks_log = np.full((N, T // cfg.execute + 1, cfg.horizon, 20), np.nan, np.float32)
issued = 0
while issued < T and not plat.done.all():
    chunk = np.repeat(last[:, None], cfg.execute, axis=1)
    Qnow = plat.qpos()
    for i in range(N):
        if plat.done[i] or errors[i]:
            continue
        try:
            views = {c: plat.render_world(Qnow[i], pen_size[i], pen_pos[i], cams[c]) for c in declared}
            o = rt.make_observation(cfg, manifest, views, q[i], first=issued == 0, action_index=issued,
                                    timestamp=issued / cfg.rate_hz)
            s = time.perf_counter()
            ch = rt.check_actions(cfg, policies[i].predict(o, horizon=cfg.horizon))
            lat.append(time.perf_counter() - s)
            chunk[i] = ch[: cfg.execute]
            chunks_log[i, issued // cfg.execute] = ch
            dbg = rt.debug_state(policies[i])
            if isinstance(dbg, dict):
                debug[i].append({"step": issued, **{k: v for k, v in dbg.items() if isinstance(v, (int, float, str, bool))}})
        except Exception as error:  # report, do not hide
            errors[i] = f"{type(error).__name__}: {error}"[:600]
    for k in range(cfg.execute):
        if issued >= T:
            break
        for i in range(N):
            if not plat.done[i] and not errors[i]:
                policies[i].on_action_issued(np.array(chunk[i, k], copy=True))
        q = plat.step(np.clip(chunk[:, k], cfg.low, cfg.high))
        last = chunk[:, k].copy()
        Qlog[:, issued + 1] = plat.qpos()
        issued += 1
label = "pen_spinning" if Path(args.bundle).resolve().name == "policy" else Path(args.bundle).name

# Pen rotation (sum of per-step rotation angles) up to each world's end.
import mujoco  # noqa: E402
free = [j for j in range(plat.mj_model.njnt) if plat.mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
assert len(free) == 1, "expected one free joint (the pen)"
qa = int(plat.mj_model.jnt_qposadr[free[0]])
pen_q = Qlog[:, :, qa + 3:qa + 7]
ends = np.where(plat.end_step > 0, plat.end_step, T)
spin = np.zeros(N)
for i in range(N):
    qq = pen_q[i, : ends[i] + 1].astype(np.float64)
    qq /= np.linalg.norm(qq, axis=1, keepdims=True)
    d = np.abs(np.sum(qq[1:] * qq[:-1], axis=1)).clip(0, 1)
    spin[i] = np.degrees(2 * np.arccos(d)).sum()
success = (~plat.failed) & (plat.end_step >= T - 1) & np.array([e is None for e in errors])
episodes = [{"world": i, "success": bool(success[i]), "failed": bool(plat.failed[i]), "end_step": int(plat.end_step[i]),
             "reason": plat.reason[i], "pen_turned_deg": round(float(spin[i]), 1),
             "pen_shaft_length_m": round(float(2 * pen_size[i, 0, 1]), 4),
             "error": errors[i]} for i in range(N)]
summary = {"policy": label, "clip": f"{args.group}/{args.clip}", "seed": args.seed, "worlds": N,
           "success_rate": round(float(success.mean()), 4), "failed_rate": round(float(plat.failed.mean()), 4),
           "pen_turned_deg_mean": round(float(spin.mean()), 1),
           "pen_turned_deg_success_mean": round(float(spin[success].mean()), 1) if success.any() else None,
           "end_step_median": int(np.median(plat.end_step)), "errors": int(sum(e is not None for e in errors)),
           "predict_ms_median": round(1000 * float(np.median(lat)), 2) if lat else None, "wall_s": round(time.time() - t0, 1)}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
(out / "episodes.json").write_text(json.dumps(episodes, indent=1))
(out / "debug.json").write_text(json.dumps(debug))
extra = {"chunks": chunks_log}
np.savez_compressed(out / "trajectories.npz", qpos=Qlog, end_step=plat.end_step, failed=plat.failed, success=success,
                    pen_size=pen_size, pen_pos=pen_pos, lookat=lookat, cameras=json.dumps(cam_spec), **extra)
print(json.dumps(summary))
