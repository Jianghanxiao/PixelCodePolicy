# Reveal Ball

<p align="center"><img src="../../assets/tasks/reveal_ball.gif" alt="Reveal Ball, autonomous rollout" width="72%"></p>
<p align="center"><sub>Autonomous rollout of this policy on the real robot, 10× speed.</sub></p>

**Task.** Select the cup hiding a ball after a person shuffles three cups.<br>
**Capability evaluated.** Tracking an occluded target using information from earlier observations.<br>
**What the program does.** A person hides a ball under a cup and swaps the cups. Optical flow keeps track of the cup that holds the ball.

| | |
| --- | --- |
| Capabilities | memory, human-in-the-loop |
| Robot | Dual-arm ALOHA |
| Cameras used by the policy | `head` |
| Demonstrations | 50, recorded at 15 Hz |
| Coding agent | GPT-6.1 Sol (Ultra mode) |
| Program | Chosen from three candidates by validation trials |
| Execution | 16-action chunks at 15 Hz; one action is executed before the next decision |
| Runtime code | 486 lines (`policy.py`; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/reveal_ball/policy --execute 1   # load, check hashes, synthetic decisions
```

On the robot, call the policy as shown in [Run a released policy](../../README.md#run-a-released-policy) and execute one action of every chunk before the next decision.
