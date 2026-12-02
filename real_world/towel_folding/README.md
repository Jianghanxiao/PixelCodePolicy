# Towel Folding

<p align="center"><img src="../../assets/tasks/towel_folding.gif" alt="Towel Folding, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 24× speed.</sub></p>

**Task.** Fold a towel twice using both arms.<br>
**Capability evaluated.** Bimanual folding across varied positions, orientations, and cloth shapes.<br>
**What the program does.** The towel lies differently each time. A linear fit maps its outline to the whole folding motion.

| | |
| --- | --- |
| Capabilities | deformable objects, dual-arm |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; all 16 actions are executed before the next decision |
| Runtime code | 276 lines (`policy.py` and 1 local module; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`vision.py`](policy/vision.py) | Code module used by `policy.py` |
| [`parameters.json`](policy/parameters.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/towel_folding/policy --execute 16   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute all 16 actions of every chunk before the next decision.
