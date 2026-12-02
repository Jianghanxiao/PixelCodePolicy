# Battery Insertion

<p align="center"><img src="../../assets/tasks/battery_insertion.gif" alt="Battery Insertion, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 12× speed.</sub></p>

**Task.** Insert a battery into the empty slot of a holder.<br>
**Capability evaluated.** Detecting the unoccupied slot and adjusting to its changing location.<br>
**What the program does.** The empty slot changes every trial. Per-cell brightness tells the policy which cell is free.

| | |
| --- | --- |
| Capabilities | precision |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; all 16 actions are executed before the next decision |
| Runtime code | 372 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`learned_structure.json`](policy/learned_structure.json) | Task structure inferred from the demonstrations |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/battery_insertion/policy --execute 16   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute all 16 actions of every chunk before the next decision.
