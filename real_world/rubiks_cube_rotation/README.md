# Rubik’s Cube Rotation

<p align="center"><img src="../../assets/tasks/rubiks_cube_rotation.gif" alt="Rubik’s Cube Rotation, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 8× speed.</sub></p>

**Task.** Hold a small cube with two grippers and turn one layer.<br>
**Capability evaluated.** Fine bimanual alignment and relative rotation of the grippers.<br>
**What the program does.** One arm holds the cube while the other turns a face. Face colours are read from the wrist camera.

| | |
| --- | --- |
| Capabilities | precision, dual-arm |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head`, `wrist_1` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 4 actions are executed before the next decision |
| Runtime code | 389 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`bank.npz`](policy/bank.npz) | Fitted parameters or configuration loaded by the policy |
| [`model.json`](policy/model.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/rubiks_cube_rotation/policy --execute 4   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 4 actions of every chunk before the next decision.
