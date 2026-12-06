"""Evaluate the released Pixel Code Policy on in-hand cube rotation (LEAP hand, MuJoCo Playground).

    XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python eval_leap.py --seeds 70000:70200 --out results/cube

Episodes run in parallel on the platform physics. A code policy sees the "head" and "side"
images (320x240) and the 16 measured joint angles; every 4 steps (20 Hz) it returns 16 targets
of which the first 4 are issued.
Scored per episode: rotation of the object about the vertical (degrees, unwrapped) over 20 s,
and whether it fell off the hand. Success = stayed on the hand and turned >= 720 degrees, the
criterion used to keep demonstrations. Joint and object positions of every step are saved
(trajectories.npz) for videos.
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

from leap_mjx import LeapRotateMJX  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--bundle", default=str(ROOT / "sim_tasks" / "cube_rotation" / "policy"))
ap.add_argument("--obj", default="cube")
ap.add_argument("--env", default="LeapCubeRotateZAxis")
ap.add_argument("--init", default="flat")
ap.add_argument("--task-config", default=str(HERE / "task_config.json"))
ap.add_argument("--seeds", default="70000:70200")
ap.add_argument("--out", required=True)
args = ap.parse_args()
a, b = (int(v) for v in args.seeds.split(":"))
seeds = list(range(a, b))
n = len(seeds)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
plat = LeapRotateMJX(n, init=args.init, env_name=args.env, obj=args.obj)
q = plat.reset(seeds)
T = 400
traj_qpos = np.zeros((n, T + 1, np.asarray(plat.state.data.qpos).shape[1]), np.float32)
traj_qpos[:, 0] = np.asarray(plat.state.data.qpos)
rot = np.zeros((n, T), np.float32)
debug = [[] for _ in range(n)]
errors = [None] * n
lat = []
t0 = time.time()

import pcp_runtime as rt
cfg = rt.TaskConfig(args.task_config)
policies = []
for i in range(n):
    policy, manifest = rt.load_bundle(args.bundle)
    policy.reset()
    policies.append(policy)
last = q.astype(np.float64).copy()  # hold the measured pose until a first command exists
issued = 0
chunks_log = np.full((n, T // cfg.execute + 1, cfg.horizon, 16), np.nan, np.float32)
terminal = np.zeros(n, bool)
while issued < T:
    chunks = np.repeat(last[:, None], cfg.execute, axis=1)
    for i in range(n):
        if terminal[i] or errors[i]:
            continue
        try:
            views = {cam: plat.render(i, cam) for cam in manifest.get("observation_cameras") or ["head"]}
            o = rt.make_observation(cfg, manifest, views, q[i], first=issued == 0, action_index=issued,
                                    timestamp=issued / cfg.rate_hz)
            s = time.perf_counter()
            chunk = rt.check_actions(cfg, policies[i].predict(o, horizon=cfg.horizon))
            lat.append(time.perf_counter() - s)
            dbg = rt.debug_state(policies[i])
            if isinstance(dbg, dict):
                debug[i].append({"step": issued, **{k: v for k, v in dbg.items() if isinstance(v, (int, float, str, bool))}})
                terminal[i] = bool(dbg.get("terminal"))
            if not terminal[i]:
                chunks[i] = chunk[: cfg.execute]
                chunks_log[i, issued // cfg.execute] = chunk
        except Exception as error:  # report, do not hide
            errors[i] = f"{type(error).__name__}: {error}"[:600]
    for k in range(cfg.execute):
        if issued >= T:
            break
        for i in range(n):
            if not terminal[i] and not errors[i]:
                policies[i].on_action_issued(np.array(chunks[i, k], copy=True))
        q = plat.step(chunks[:, k])
        last = chunks[:, k].copy()
        traj_qpos[:, issued + 1] = np.asarray(plat.state.data.qpos)
        rot[:, issued] = np.degrees(plat.rotation)
        issued += 1
label = "cube_rotation" if Path(args.bundle).resolve().name == "policy" else Path(args.bundle).name

total = np.degrees(plat.rotation)
dropped = plat.done.copy()
success = (~dropped) & (total >= 720)
episodes = [{"seed": s, "rotation_deg": round(float(total[i]), 1), "dropped": bool(dropped[i]),
             "success": bool(success[i]), "error": errors[i]} for i, s in enumerate(seeds)]
summary = {"policy": label, "obj": args.obj, "init": args.init, "episodes": n,
           "success_rate": round(float(success.mean()), 4), "dropped_rate": round(float(dropped.mean()), 4),
           "rotation_deg_mean": round(float(total.mean()), 1),
           "rotation_rate_deg_s_mean": round(float(total.mean() / (T * 0.05)), 2),
           "rotation_deg_median": round(float(np.median(total)), 1),
           "errors": int(sum(e is not None for e in errors)),
           "predict_ms_median": round(1000 * float(np.median(lat)), 2) if lat else None,
           "seeds": args.seeds, "wall_s": round(time.time() - t0, 1)}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
(out / "episodes.json").write_text(json.dumps(episodes, indent=1))
(out / "debug.json").write_text(json.dumps(debug))
extra = {"chunks": chunks_log, "execute": cfg.execute}
np.savez_compressed(out / "trajectories.npz", seeds=np.array(seeds), qpos=traj_qpos, rotation_deg=rot, dropped=dropped, **extra)
plat.close()
print(json.dumps(summary))
