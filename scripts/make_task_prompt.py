"""Fill in the task-agnostic prompt for one coding-agent run.

    python scripts/make_task_prompt.py \
        --demonstrations /data/my_task.zarr \
        --output runs/my_task/candidate_1 > runs/my_task/prompt_1.md

The prompt is used as written. Only its two placeholders (the demonstration
path and the output directory) are filled in, and the technical interface is
appended, so the agent receives one self-contained message. Use the same
prompt for every task and every candidate; do not add a task description.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDERS = ("`<path-to-demonstrations>`", "`<output-directory>`")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demonstrations", required=True, help="path to the demonstration recording (Zarr)")
    parser.add_argument("--output", required=True, help="new, empty directory for this candidate policy")
    args = parser.parse_args()

    prompt = (ROOT / "prompt" / "pixel_code_policy_prompt.md").read_text()
    for placeholder in PLACEHOLDERS:
        if placeholder not in prompt:
            sys.exit(f"Placeholder {placeholder} not found in the prompt")
    prompt = prompt.replace(PLACEHOLDERS[0], f"`{args.demonstrations}`")
    prompt = prompt.replace(PLACEHOLDERS[1], f"`{args.output}`")
    interface = (ROOT / "prompt" / "technical_interface.md").read_text()
    sys.stdout.write(prompt.rstrip() + "\n\n---\n\n" + interface.rstrip() + "\n")


if __name__ == "__main__":
    main()
