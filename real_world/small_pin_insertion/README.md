# Small-pin Insertion

<p align="center"><img src="../../assets/tasks/small_pin_insertion.gif" alt="Small-pin Insertion, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Insert a narrow metal pin into a small opening.<br>
**Capability evaluated.** Precise alignment, contact-rich insertion, and arm choice as the pin moves.<br>
**What the program does.** The hole is found by template matching, the pin’s axis by PCA.

| | |
| --- | --- |
| Capabilities | precision |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 4 actions are executed before the next decision |
| Runtime code | 764 lines (`policy.py` and 1 local module; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`interaction_evidence.py`](policy/interaction_evidence.py) | Code module used by `policy.py` |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`selection.json`](policy/selection.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/small_pin_insertion/policy --execute 4   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 4 actions of every chunk before the next decision.
