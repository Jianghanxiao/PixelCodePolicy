# In-hand cube rotation

<p align="center"><img src="../../assets/news/pcp_leap_rotate.gif" alt="A four-finger robot hand, palm up, keeps turning a lettered cube" width="72%"></p>
<p align="center"><sub>This policy in simulation.</sub></p>

**Task.** Keep turning a cube about the vertical in a palm-up four-finger hand: at least two full turns in 20 s
without dropping it, from any starting face.<br>
**What the program does.** It tracks the cube in the two camera images and, at every decision, continues the finger
gait from the stored motion segment that best matches the current joint angles and cube state, with a retry when
the fingers stall.

| | |
| --- | --- |
| Simulator | [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) `LeapCubeRotateZAxis` (LEAP hand) |
| Variation per episode | random face up and random heading at the start |
| Policy input | `head` (top-down) and `side` RGB images (320×240) and the 16 measured joint angles |
| Policy output | 16 absolute joint targets (HAND16) |
| Execution | 16-step action chunks at 20 Hz; the first 4 are executed before the next decision |
| Result | 89.5% of 200 test episodes, 1,115° turned on average in 20 s. The RL expert: 97.5%. The simulation runs on the GPU and is not bit-reproducible; reruns of the same 200 episodes gave 88.5–90.5% |
| Runtime code | 654 lines (blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: gait, corrections and recovery |
| [`features.py`](policy/features.py) | Visual features of the cube from both images (classical CV only) |
| [`cube_tracker.py`](policy/cube_tracker.py) | Causal cube tracker with confidence |
| [`params.npz`](policy/params.npz), [`policy_params.json`](policy/policy_params.json) | Fitted parameters: stored motion segments, gait templates, a servo model, thresholds |
| [`task_structure.json`](policy/task_structure.json) | Skills (acquire, rotate) and how they switch |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

See [`claude_exploration_setup/cube_rotation`](../../claude_exploration_setup/README.md#in-hand-cube-rotation).
