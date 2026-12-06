"""Evaluate the released Pixel Code Policy on Push-T (gym-pusht, the Diffusion Policy protocol).

    python eval_pusht.py --seeds 100000:100050 --workers 10 --out results/pusht [--video 0,1,2]

gym_pusht PushT-v0: 96x96 top-down image and the measured agent position, 10 Hz, at most 300 steps;
success when the coverage of the target exceeds 0.95; reward = min(coverage / 0.95, 1); the score is
the mean over episodes of the maximum reward.

At every decision the policy returns `horizon` actions; the first `execute` are issued, then it is
asked again with a fresh observation. The policy never sees simulator state. Simulator state is only
logged here (for videos and failure analysis), outside the policy.
"""
from __future__ import annotations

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
sys.path.insert(0, str(HERE.parent / "common"))  # pcp_runtime, pixel_policy

TASKS = {
    "pusht": dict(config=HERE / "task_config.json"),
}


def make_env(task):
    import gymnasium as gym
    if task == "pusht":
        import gym_pusht  # noqa: F401
        return gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array",
                        observation_width=96, observation_height=96, max_episode_steps=100000)
    raise ValueError(task)


def split_obs(task, obs):
    return {"head": obs["pixels"]}, np.asarray(obs["agent_pos"], np.float32)


def video_frame(task, env):
    """A presentation view for videos (not the policy's camera)."""
    return env.render()


def privileged(task, env, info):
    """Simulator state for the log only; never given to the policy."""
    return {"block": [round(float(v), 3) for v in info["block_pose"]],
            "agent": [round(float(v), 3) for v in info["pos_agent"]],
            "coverage": round(float(info.get("coverage", 0.0)), 4)}


def run_worker(job):
    task, bundle, seeds, out, video_seeds = job
    import imageio
    import pcp_runtime as rt

    cfg = rt.TaskConfig(TASKS[task]["config"])
    env = make_env(task)
    policy, manifest = rt.load_bundle(bundle)
    records = []
    for seed in seeds:
        started = time.time()
        obs, info = env.reset(seed=int(seed))
        policy.reset()
        writer = writer_obs = None
        if seed in video_seeds:
            fps = int(cfg.rate_hz)
            writer = imageio.get_writer(Path(out) / f"seed_{seed}.mp4", fps=fps, macro_block_size=1, quality=9)
            writer_obs = imageio.get_writer(Path(out) / f"seed_{seed}_obs.mp4", fps=fps, macro_block_size=1, quality=9)
        rec = {"seed": int(seed), "success": False, "max_reward": 0.0, "steps": 0, "error": None, "trace": []}
        issued, last, terminal, latencies, done = 0, None, False, [], False
        try:
            while issued < cfg.budget and not done:
                if not terminal:
                    views, state = split_obs(task, obs)
                    o = rt.make_observation(cfg, manifest, views, state, first=issued == 0, action_index=issued,
                                            timestamp=issued / cfg.rate_hz)
                    t = time.perf_counter()
                    chunk = rt.check_actions(cfg, policy.predict(o, horizon=cfg.horizon))
                    latencies.append(time.perf_counter() - t)
                    dbg = rt.debug_state(policy)
                    terminal = bool(isinstance(dbg, dict) and dbg.get("terminal"))
                    rec["trace"].append({"step": issued, "debug": dbg if isinstance(dbg, dict) else None,
                                         "chunk": np.round(chunk, 4).tolist()})
                    rows = [last] * cfg.execute if (terminal and last is not None) else list(chunk[: cfg.execute])
                else:
                    rows = [last] * cfg.execute
                for row in rows:
                    if issued >= cfg.budget:
                        break
                    if not terminal:
                        policy.on_action_issued(np.array(row, copy=True))
                    obs, reward, term, trunc, info = env.step(np.asarray(row, np.float64))
                    last = row
                    issued += 1
                    rec["max_reward"] = max(rec["max_reward"], float(reward))
                    if writer is not None:
                        writer.append_data(video_frame(task, env))
                        writer_obs.append_data(split_obs(task, obs)[0]["head"])
                    if info.get("is_success"):
                        rec["success"] = True
                    if issued % cfg.execute == 0 or term:
                        rec["trace"].append({"step": issued, "sim": privileged(task, env, info)})
                    if term:
                        done = True
                        break
        except Exception as error:  # report, do not hide
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            traceback.print_exc()
        if writer is not None:
            writer.close()
            writer_obs.close()
        rec["steps"] = issued
        rec["wall_s"] = round(time.time() - started, 2)
        rec["predict_ms_median"] = round(1000 * float(np.median(latencies)), 2) if latencies else None
        records.append(rec)
        with open(Path(out) / f"episodes_{seeds[0]}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"seed {seed}: success={rec['success']} max_reward={rec['max_reward']:.3f} steps={issued}"
              f" ({rec['wall_s']} s){' ERROR ' + rec['error'] if rec['error'] else ''}", flush=True)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(ROOT / "sim_tasks" / "push_t" / "policy"))
    ap.add_argument("--seeds", default="100000:100050", help="start:stop")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--video", default="", help="comma-separated seed offsets (0 = first seed) to record")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a, b = (int(v) for v in args.seeds.split(":"))
    seeds = list(range(a, b))
    video = {seeds[int(v)] for v in args.video.split(",") if v != ""}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("episodes_*.jsonl"):
        old.unlink()
    groups = [seeds[i::args.workers] for i in range(args.workers) if seeds[i::args.workers]]
    jobs = [("pusht", str(Path(args.bundle).resolve()), g, str(out), video) for g in groups]
    t0 = time.time()
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        results = [r for rs in pool.map(run_worker, jobs) for r in rs]
    results.sort(key=lambda r: r["seed"])
    n = len(results)
    succ = sum(r["success"] for r in results)
    summary = {"task": "pusht", "bundle": args.bundle, "episodes": n,
               "success": succ, "success_rate": round(succ / n, 4),
               "mean_max_reward": round(float(np.mean([r["max_reward"] for r in results])), 4),
               "errors": sum(r["error"] is not None for r in results),
               "seeds": args.seeds, "wall_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
