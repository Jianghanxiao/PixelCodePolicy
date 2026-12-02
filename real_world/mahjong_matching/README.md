# Mahjong Matching

<p align="center"><img src="../../assets/tasks/mahjong_matching.gif" alt="Mahjong Matching, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Find the loose tile that matches a set of three tiles and stack it on the set.<br>
**Capability evaluated.** Comparing tile faces among tiles of the same shape and placing a small tile precisely on top of the set.<br>
**What the program does.** Each loose tile is scored by how well it matches the set.

| | |
| --- | --- |
| Capabilities | precision |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; the first 8 actions are executed before the next decision |
| Runtime code | 496 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`calibration.json`](policy/calibration.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/mahjong_matching/policy --execute 8   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute the first 8 actions of every chunk before the next decision.
