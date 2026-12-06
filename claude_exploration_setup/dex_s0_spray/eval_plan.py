"""Run the released Pixel Code Policy (or the plan executed as is) on the Dex-S0 spray scenes.

    python eval_plan.py run --task spray --method pcp --bundle ../../sim_tasks/dex_s0_spray/policy --workers 2
    python eval_plan.py run --task spray --method direct --workers 2      (the plan executed as is)
    python eval_plan.py summary --task spray

The ten evaluation scenes are in eval_episodes.json (copied to results/s0_v2/spray/ on first use).

select: runs the clean oracle (direct, no corruption) on the pool and keeps the first n episodes
whose clean replay reaches success, so the clean oracle is 100 % on the evaluation set as in
Dex-S0 IV-A. The choice is written to results/s0_v2/<task>/eval_episodes.json and reused by every
method. run: all 17 settings of Dex-S0 Table X on those episodes.
"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE  # results/ is written next to these scripts
PY = sys.executable


def result_dir(task):
    sys.path.insert(0, str(HERE))
    from protocol import PROTOCOL
    return ROOT / "results" / ("s0" if PROTOCOL == "v1" else f"s0_{PROTOCOL}") / task


def results(task, method):
    path = result_dir(task) / f"{method}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "run", "summary"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default="direct")
    ap.add_argument("--bundle", default="", help="policy folder (method pcp); default: the released policy")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pool", default="100-139")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    sel_path = result_dir(a.task) / "eval_episodes.json"
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "summary":
        for f in sorted(result_dir(a.task).glob("*.jsonl")):
            chosen = set(json.loads(sel_path.read_text())["episodes"])
            recs = [r for r in (json.loads(l) for l in f.read_text().splitlines()) if r["episode"] in chosen]
            pert = [r["success"] for r in recs if r["kind"] != "none"]
            clean = [r["success"] for r in recs if r["kind"] == "none"]
            if pert:
                print(f"{f.stem}: perturbed plan {sum(pert)}/{len(pert)} = {sum(pert) / len(pert):.1%}"
                      f"; clean plan {sum(clean)}/{len(clean)}")
        return
    if a.cmd == "run" and not sel_path.exists():
        sel_path.write_text((HERE / "eval_episodes.json").read_text())
    if a.method.startswith("pcp") and not a.bundle:
        a.bundle = str(HERE.parents[1] / "sim_tasks" / "dex_s0_spray" / "policy")
    if a.cmd == "select":
        subprocess.run([PY, str(HERE / "sweep.py"), "--task", a.task, "--method", "direct", "--episodes", a.pool,
                        "--settings", "none:0", "--workers", str(a.workers)], check=True)
        clean = sorted(r["episode"] for r in results(a.task, "direct") if r["kind"] == "none" and r["success"])
        failed = sorted(r["episode"] for r in results(a.task, "direct") if r["kind"] == "none" and not r["success"])
        chosen = clean[: a.n]
        sel_path.write_text(json.dumps(dict(episodes=chosen, clean_replay_failed=failed, pool=a.pool), indent=1))
        print(f"{a.task}: chose {chosen}; clean replay failed on {failed}")
        return
    chosen = json.loads(sel_path.read_text())["episodes"]
    cmd = [PY, str(HERE / "sweep.py"), "--task", a.task, "--method", a.method, "--episodes",
           ",".join(map(str, chosen)), "--workers", str(a.workers)]
    if a.bundle:
        cmd += ["--bundle", a.bundle]
    if a.tag:
        cmd += ["--tag", a.tag]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
