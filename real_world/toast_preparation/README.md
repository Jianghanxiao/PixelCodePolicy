# Toast Preparation

<p align="center"><img src="../../assets/tasks/toast_preparation.gif" alt="Toast Preparation, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 20× speed.</sub></p>

**Task.** Put bread into a toaster, press the lever, and move it to a plate.<br>
**Capability evaluated.** Handling soft bread, sequential appliance operation, and coordination between arms.<br>
**What the program does.** Six fitted motions in sequence: the right arm picks up the slice, puts it into the toaster and presses the lever; the left arm takes the toast out and places it on the plate. Warm-coloured regions locate the bread and the dark opening locates the toaster slot.

| | |
| --- | --- |
| Capabilities | deformable objects, dual-arm, long-horizon |
| Robot | Dual-arm YAM |
| Cameras used by the policy | `head`, `left_wrist`, `right_wrist` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.2 Sol |
| Program | Chosen by validation trials |
| Execution | 16-action chunks at 15 Hz; all 16 actions are executed before the next decision |
| Runtime code | 344 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`fit_config.json`](policy/fit_config.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/toast_preparation/policy --execute 16   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute all 16 actions of every chunk before the next decision.
