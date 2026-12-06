"""Run the Dex-S0 corruption sweep for one task and one low-level controller.

    python sweep.py --task spray --method direct --episodes 100,101 --settings bias:0.05 --workers 2
    python sweep.py --task spray --method pcp --bundle ../../sim_tasks/dex_s0_spray/policy --episodes 100,101 \
        --settings bias:0.05,tilt:30

Each (setting, episode) pair uses the same corruption seed for every method, so methods are
compared on identical scenes and identical corruption draws. Results go to
results/s0_v2/<task>/<method>[_<tag>].jsonl next to this script (one line per episode; reruns skip
finished pairs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE  # results/ is written next to these scripts


def corruption_seed(task, kind, level, episode):
    return int(hashlib.sha256(f"{task}|{kind}|{level}|{episode}".encode()).hexdigest()[:8], 16)


def parse_range(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def worker(args):
    task, method, bundle, jobs, out_path, worker_id = args
    sys.path.insert(0, str(HERE))
    from dex_platform import Platform
    from protocol import Corruption, run_episode, skill_of, stage_names
    from scripted_data import load_episodes

    episodes = {ep.index: ep for ep in load_episodes(task, indices={e for _, _, e in jobs})}
    platform = Platform(task, cameras=None if method == "direct" else ("wrist",))
    controller = None
    if method != "direct":
        from s0_controllers import load_controller
        controller = load_controller(method, bundle, task)
    names = stage_names(task)
    for kind, level, index in jobs:
        ep = episodes[index]
        skills = [skill_of(task, names[s], p) for s, p in zip(ep.stage, ep.phase)]
        started = time.time()
        try:
            result = run_episode(platform, ep, Corruption(kind, level, corruption_seed(task, kind, level, index)),
                                 controller=controller, skills=skills)
            error = None
        except Exception as exc:  # an exception is a failed episode, and it is reported
            result, error = dict(success=False), f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
        line = dict(task=task, method=method, kind=kind, level=level, episode=index,
                    seconds=round(time.time() - started, 1), error=error, **result)
        with open(out_path, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"[w{worker_id}] {kind} {level} ep{index}: {'SUCCESS' if line['success'] else 'fail'}"
              + (f" ERROR {error.splitlines()[0]}" if error else ""), flush=True)
    platform.close()


def main():
    sys.path.insert(0, str(HERE))
    from protocol import SETTINGS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--bundle", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--episodes", default="100-149")
    parser.add_argument("--settings", default="all", help="all, or comma list like bias:0.05,tilt:30")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    settings = SETTINGS if args.settings == "all" else [
        (s.split(":")[0], float(s.split(":")[1])) for s in args.settings.split(",")]
    from protocol import PROTOCOL
    out_dir = ROOT / "results" / ("s0" if PROTOCOL == "v1" else f"s0_{PROTOCOL}") / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.method}{'_' + args.tag if args.tag else ''}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], float(r["level"]), int(r["episode"])))
    jobs = [(k, float(l), e) for (k, l) in settings for e in parse_range(args.episodes) if (k, float(l), e) not in done]
    print(f"{len(jobs)} episodes to run -> {out_path}", flush=True)
    if not jobs:
        return
    chunks = [jobs[i:: args.workers] for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(worker, [(args.task, args.method, args.bundle, c, str(out_path), i)
                          for i, c in enumerate(chunks) if c])


if __name__ == "__main__":
    main()
