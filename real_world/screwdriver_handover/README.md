# Screwdriver Handover

<p align="center"><img src="../../assets/tasks/screwdriver_handover.gif" alt="Screwdriver Handover, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Transfer a screwdriver between arms, then place it in a cup.<br>
**Capability evaluated.** Mid-air handover and arm selection under changing object placement.<br>
**What the program does.** One arm picks up the screwdriver and hands it over in mid-air; the other arm inserts it into the cup and releases it.

| | |
| --- | --- |
| Capabilities | dual-arm |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 8 actions are executed before the next decision |
| Runtime code | 1119 lines (`policy.py` and 1 local module; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`perception.py`](policy/perception.py) | Code module used by `policy.py` |
| [`task_structure.json`](policy/task_structure.json) | Task structure inferred from the demonstrations |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`selection.json`](policy/selection.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/screwdriver_handover/policy --execute 8   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 8 actions of every chunk before the next decision.
