# Whiteboard Erasing

<p align="center"><img src="../../assets/tasks/whiteboard_erasing.gif" alt="Whiteboard Erasing, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 12× speed.</sub></p>

**Task.** Erase marks using a board eraser, with handover as needed.<br>
**Capability evaluated.** Tool use and choosing actions from varying mark positions and counts.<br>
**What the program does.** The marks change between trials. The policy finds them and moves the demonstrated wiping path onto them.

| | |
| --- | --- |
| Capabilities | dual-arm, tool use |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head`, `wrist_1`, `wrist_2` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 4 actions are executed before the next decision |
| Runtime code | 1106 lines (`policy.py` and 3 local modules; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`acquisition.py`](policy/acquisition.py) | Code module used by `policy.py` |
| [`motion.py`](policy/motion.py) | Code module used by `policy.py` |
| [`semantic.py`](policy/semantic.py) | Code module used by `policy.py` |
| [`structure.json`](policy/structure.json) | Task structure inferred from the demonstrations |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`semantic_template.npz`](policy/semantic_template.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/whiteboard_erasing/policy --execute 4   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 4 actions of every chunk before the next decision.
