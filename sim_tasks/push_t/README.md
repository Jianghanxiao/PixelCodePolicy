# Push-T

<p align="center"><img src="../../assets/news/pcp_pusht.gif" alt="A pusher disc moves a grey T block onto a green T target" width="60%"></p>
<p align="center"><sub>This policy in simulation.</sub></p>

**Task.** Push a T-shaped block onto a T-shaped target with a round pusher (more than 95% of the target covered).<br>
**What the program does.** It measures the block's pose from the 96×96 image by matching a rendered T, plans pushes
with a fitted model of how the block moves, and re-plans from every new image.

| | |
| --- | --- |
| Simulator | [gym-pusht](https://github.com/huggingface/gym-pusht) `PushT-v0`, the Diffusion Policy protocol |
| Policy input | one 96×96 RGB image and the measured pusher position |
| Policy output | pusher targets `[x, y]` (XY2) |
| Execution | 16-step action chunks at 10 Hz; the first 8 are executed before the next decision; at most 300 steps |
| Result | 99.0% of 500 test episodes (495/500), mean maximum reward 0.992. Diffusion Policy with the same demonstrations and image: 65.4% (LeRobot's reported result) |
| Runtime code | 1122 lines (blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: skills, decisions, action chunks |
| [`te_vision.py`](policy/te_vision.py) | Block pose from the 96×96 image (analysis by synthesis) |
| [`te_planner.py`](policy/te_planner.py) | Push planner |
| [`te_model.py`](policy/te_model.py) | Fitted model of the block's motion under a push |
| [`params.json`](policy/params.json), [`background.npz`](policy/background.npz), [`task_graph.json`](policy/task_graph.json) | Fitted parameters, the empty background image, the task structure |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

See [`claude_exploration_setup/push_t`](../../claude_exploration_setup/README.md#push-t).
