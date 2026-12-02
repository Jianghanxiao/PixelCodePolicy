# Repeated Toy Placement

<p align="center"><img src="../../assets/tasks/repeated_toy_placement.gif" alt="Repeated Toy Placement, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Return a soft toy to a container each time a person removes it.<br>
**Capability evaluated.** Sustaining human–robot interaction, recognizing changed scenes, and retrying failed grasps.<br>
**What the program does.** A person keeps moving the toy. The policy waits while it is held and starts over once it rests on the table.

| | |
| --- | --- |
| Capabilities | deformable objects, long-horizon, memory, human-in-the-loop |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head`, `wrist_1`, `wrist_2` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; one action is executed before the next decision |
| Runtime code | 621 lines (`policy.py` and 2 local modules; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`fitting_support.py`](policy/fitting_support.py) | Code module used by `policy.py` |
| [`scene_features.py`](policy/scene_features.py) | Code module used by `policy.py` |
| [`model.npz`](policy/model.npz) | Fitted parameters or configuration loaded by the policy |
| [`parameters.json`](policy/parameters.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/repeated_toy_placement/policy --execute 1   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute one action of every chunk before the next decision.
