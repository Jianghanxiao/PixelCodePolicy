"""Evaluate the released Pixel Code Policy on ping-pong juggling.

    MUJOCO_GL=egl python eval_juggle.py --seeds 20000:20100 --workers 16 --out results/nominal
    MUJOCO_GL=egl python eval_juggle.py --push 0.20,0.35,1,2 --seeds 20000:20100 --out results/kicks

Each seed draws a new ball start and new ball physics (restitution 0.80-0.90, drag 0.8-1.25x). A code
policy sees the head and side images (320x240) and the measured paddle pose; every 2 steps (50 Hz) it
returns 16 paddle pose targets, of which the first 2 are issued. Success: the ball is still being juggled
after 20 s (it never fell 15 cm below the paddle face or left its reach). Logged: hits, time kept up,
and per step the arm and ball positions (for videos) and the policy's chunks.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def worker(job):
    seeds, bundle, out, keep_traj, push = job
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "common"))
    import juggle_platform as jp
    recs = []
    import pcp_runtime as rt
    cfg = rt.TaskConfig(HERE / "task_config.json")
    policy, manifest = rt.load_bundle(bundle)
    cams = manifest.get("observation_cameras") or ["head"]
    T = int(round(jp.EPISODE_S / jp.CTRL_DT))
    for seed in seeds:
        p = jp.JugglePlatform(seed=seed, push=push)
        s = p.reset()
        qlog = np.zeros((T + 1, p.model.nq), np.float32)
        qlog[0] = p.data.qpos
        chunks = []
        err, lat = None, []
        t0 = time.time()
        try:
            policy.reset()
            issued = 0
            while issued < T and not p.failed:
                views = {c: p.render(c) for c in cams}
                o = rt.make_observation(cfg, manifest, views, s, first=issued == 0, action_index=issued,
                                        timestamp=issued * jp.CTRL_DT)
                a0 = time.perf_counter()
                ch = rt.check_actions(cfg, policy.predict(o, horizon=cfg.horizon))
                lat.append(time.perf_counter() - a0)
                chunks.append(ch.astype(np.float32))
                for row in ch[: cfg.execute]:
                    policy.on_action_issued(np.array(row, copy=True))
                    s = p.step(row)
                    qlog[issued + 1] = p.data.qpos
                    issued += 1
                    if p.failed or issued >= T:
                        break
        except Exception as e:  # report, do not hide
            err = f"{type(e).__name__}: {e}"[:500]
            traceback.print_exc()
        kept_up = (p.fail_step if p.failed else T) * jp.CTRL_DT
        rec = {"seed": int(seed), "success": bool(not p.failed and err is None), "hits": int(p.hits),
               "kept_up_s": round(float(kept_up), 2), "physics": p.physics, "error": err,
               "predict_ms_median": round(1000 * float(np.median(lat)), 2) if lat else None,
               "wall_s": round(time.time() - t0, 1)}
        if push:
            rec["pushes"] = p.pushes
        recs.append(rec)
        if keep_traj:
            np.savez_compressed(Path(out) / f"traj_{seed}.npz", qpos=qlog, chunks=np.array(chunks) if chunks else np.zeros(0),
                                fail_step=p.fail_step)
        p.close()
        print(f"seed {seed}: success={rec['success']} hits={rec['hits']} kept_up={rec['kept_up_s']}s"
              f"{' ERROR ' + err if err else ''}", flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(ROOT / "sim_tasks" / "ping_pong_juggling" / "policy"))
    ap.add_argument("--seeds", default="20000:20100")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--traj", action="store_true", help="save per-step positions for videos")
    ap.add_argument("--push", default="", help="stress test 'vmin,vmax,tmin,tmax': random horizontal kicks to the rising ball")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a, b = (int(v) for v in args.seeds.split(":"))
    seeds = list(range(a, b))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = [seeds[i::args.workers] for i in range(args.workers) if seeds[i::args.workers]]
    bundle = str(Path(args.bundle).resolve())
    push = None
    if args.push:
        v0, v1, t0_, t1_ = (float(x) for x in args.push.split(","))
        push = {"v": (v0, v1), "every": (t0_, t1_)}
    t0 = time.time()
    with mp.get_context("spawn").Pool(len(groups)) as pool:
        recs = [r for rs in pool.map(worker, [(g, bundle, str(out), args.traj, push) for g in groups]) for r in rs]
    recs.sort(key=lambda r: r["seed"])
    n = len(recs)
    summ = {"policy": Path(bundle).name if Path(bundle).name != "policy" else Path(bundle).parent.name, "episodes": n,
            "success_rate": round(sum(r["success"] for r in recs) / n, 4),
            "hits_mean": round(float(np.mean([r["hits"] for r in recs])), 1),
            "kept_up_s_mean": round(float(np.mean([r["kept_up_s"] for r in recs])), 2),
            "errors": sum(r["error"] is not None for r in recs),
            "predict_ms_median": (round(float(np.median([r["predict_ms_median"] for r in recs if r["predict_ms_median"]])), 2)
                                  if any(r["predict_ms_median"] for r in recs) else None),
            "seeds": args.seeds, "push": push, "wall_s": round(time.time() - t0, 1)}
    if push:
        summ["pushes_mean"] = round(float(np.mean([len(r["pushes"]) for r in recs])), 1)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    (out / "episodes.json").write_text(json.dumps(recs, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
