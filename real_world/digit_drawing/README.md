# Digit Drawing

<p align="center"><img src="../../assets/tasks/digit_drawing.gif" alt="Digit Drawing, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Respond to a digit written by a person.<br>
**Capability evaluated.** Matching handwritten digit shapes, remembering the digit while the board is occluded, and selecting a visually conditioned response.<br>
**What the program does.** It waits until a person has written a digit on the upper part of the board and handed over the marker, then draws the same shape on the lower part and lifts the marker.

| | |
| --- | --- |
| Capabilities | memory, human-in-the-loop, tool use |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head`, `wrist_2` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 4 actions are executed before the next decision |
| Runtime code | 176 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/digit_drawing/policy --execute 4   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 4 actions of every chunk before the next decision.
