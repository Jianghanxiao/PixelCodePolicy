"""Check every released policy: artifact hashes, loading, and a few synthetic decisions.

Each policy runs in its own Python process. Synthetic inputs (gray images and a
state taken from the policy's own parameters) test the interface only; they do
not show whether a policy completes its task.

    python scripts/check_policies.py                 # everything
    python scripts/check_policies.py real_world      # one folder
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundles(folders):
    for folder in folders:
        for manifest in sorted((ROOT / folder).rglob("manifest.json")):
            if (manifest.parent / "policy.py").is_file():
                yield manifest.parent


def check(bundle):
    command = [sys.executable, "-B", str(ROOT / "scripts" / "run_policy.py"), str(bundle), "--json"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        line = (result.stdout.strip().splitlines() or ["{}"])[-1]
        summary = json.loads(line)
    except Exception as error:
        summary = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    summary["bundle"] = str(bundle.relative_to(ROOT))
    return summary


def main():
    folders = sys.argv[1:] or ["real_world", "robotwin"]
    found = list(bundles(folders))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, found))
    for summary in results:
        if summary.get("ok"):
            status, detail = "ok    ", "answered synthetic decisions"
        elif summary.get("loaded"):
            status, detail = "loaded", "synthetic decision raised " + summary.get("error", "")
        else:
            status, detail = "FAIL  ", summary.get("error", "")
        print(f"[{status}] {summary['bundle']}: {detail}")
    answered = sum(1 for s in results if s.get("ok"))
    loaded = sum(1 for s in results if s.get("loaded"))
    print(f"\n{loaded}/{len(results)} policies loaded with matching artifact hashes; "
          f"{answered} also answered synthetic decisions.")
    print("Synthetic inputs are gray images, so a policy that requires its objects to be visible may stop "
          "with an error at the first decision. That is expected and says nothing about task success.")
    return 0 if loaded == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
