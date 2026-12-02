# Garment Folding

<p align="center"><img src="../../assets/tasks/garment_folding.gif" alt="Garment Folding, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 16× speed.</sub></p>

**Task.** Fold the sleeves and body of a long-sleeved garment.<br>
**Capability evaluated.** Coordinated folding across garments with different colors and patterns.<br>
**What the program does.** The policy compares the scene with all demonstrations and follows the most similar one.

| | |
| --- | --- |
| Capabilities | deformable objects, dual-arm |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 8 actions are executed before the next decision |
| Runtime code | 301 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`model.json`](policy/model.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/garment_folding/policy --execute 8   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 8 actions of every chunk before the next decision.
