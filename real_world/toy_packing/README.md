# Toy Packing

<p align="center"><img src="../../assets/tasks/toy_packing.gif" alt="Toy Packing, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Place a soft toy in a hinged box and close the lid.<br>
**Capability evaluated.** Soft-object placement and coordinated manipulation of the box lid.<br>
**What the program does.** Six fitted motions in sequence: pick up the soft toy, drop it into the open box, then fold the lid over, press it closed and withdraw both arms.

| | |
| --- | --- |
| Capabilities | deformable objects, dual-arm |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 4 actions are executed before the next decision |
| Runtime code | 502 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`task_structure.json`](policy/task_structure.json) | Task structure inferred from the demonstrations |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/toy_packing/policy --execute 4   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 4 actions of every chunk before the next decision.
