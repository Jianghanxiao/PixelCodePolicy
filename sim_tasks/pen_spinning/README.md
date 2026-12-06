# Pen spinning

<p align="center"><img src="../../assets/news/pcp_juggle_pen.gif" alt="Right: a robot hand spins a pen" width="88%"></p>
<p align="center"><sub>Right half: this policy in simulation, 1× speed.</sub></p>

**Task.** Spin a pen in a 20-joint robot hand through a 19-second multi-axis spinning routine without losing it.<br>
**What the program does.** It follows the routine's reference finger motion and corrects it every 0.08 s from the
pen's pose in the two camera images (small masks of the rod in each view, plus explicit rod features), so it adapts
to pens of different length, mass and friction.

| | |
| --- | --- |
| Simulator | [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (Wuji Hand 2, MuJoCo Warp), clip `03_continuous_multi_axis/clip_001` |
| Variation per episode | pen length 205–265 mm and diameter 14–16 mm, mass and centre of mass, friction, contact softness, PD gains |
| Policy input | `head` and `side` RGB images (320×240) and the 20 measured finger joint angles |
| Policy output | 20 absolute finger joint targets (HAND20) |
| Execution | 16-step action chunks at 50 Hz; the first 4 are executed before the next decision |
| Result | 85.0% of 200 test episodes (the whole routine without the task's failure terminations: pen more than 5 cm from, or its shaft more than 60° off, its reference). The released wuji-mjlab RL policy: 97.0% on the same episodes. The simulation runs on the GPU and is not bit-reproducible; a rerun of the same 200 episodes gave 86.5% |
| Runtime code | 556 lines (blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: reference following, visual corrections, command smoothing |
| [`rodvision.py`](policy/rodvision.py) | Classical vision for the rod and its two marker cubes |
| [`params.npz`](policy/params.npz) | Fitted parameters: reference commands, correction gains, rod-mask components |
| [`skills.json`](policy/skills.json) | Skills of the routine and how they switch |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

See [`claude_exploration_setup/pen_spinning`](../../claude_exploration_setup/README.md#pen-spinning).
