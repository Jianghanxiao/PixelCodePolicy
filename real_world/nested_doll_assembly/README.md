# Nested-doll Assembly

<p align="center"><img src="../../assets/tasks/nested_doll_assembly.gif" alt="Nested-doll Assembly, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 12× speed.</sub></p>

**Task.** Fit successive doll shells over smaller pieces.<br>
**Capability evaluated.** Repeated assembly and alignment with changing object positions, remembering pieces once they are covered.<br>
**What the program does.** The dolls are told apart by silhouette size, scaled with image depth, and a covered doll’s position is remembered.

| | |
| --- | --- |
| Capabilities | precision, dual-arm, memory |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; all 16 actions are executed before the next decision |
| Runtime code | 412 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/nested_doll_assembly/policy --execute 16   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute all 16 actions of every chunk before the next decision.
