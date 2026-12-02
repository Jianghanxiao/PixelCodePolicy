# Small-pin Insertion under a moving light

<p align="center"><img src="../../../assets/adapt_insert.gif" alt="Small-pin Insertion under a moving light" width="80%"></p>

**Change.** Adversarial lighting<br>
**What the agent was given.** The finished [Small-pin Insertion](../../small_pin_insertion) program and one new demonstration in a dark room with a moving light source.<br>
**What the agent changed.** The agent revised the visual feature extraction to account for changing brightness and shadows, while largely keeping the existing motion generation and task logic.

| | |
| --- | --- |
| Original program | [`real_world/small_pin_insertion/policy`](../../small_pin_insertion/policy) |
| Cameras used by the policy | `head` |
| Execution | 16-action chunks at 15 Hz; one action is executed before the next decision |
| Runtime code | 304 lines (`policy.py` and 2 local modules; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`geometry.py`](policy/geometry.py) | Code module used by `policy.py` |
| [`perception.py`](policy/perception.py) | Code module used by `policy.py` |
| [`task_structure.json`](policy/task_structure.json) | Task structure inferred from the demonstrations |
| [`appearance.npz`](policy/appearance.npz) | Fitted parameters or configuration loaded by the policy |
| [`motion.npz`](policy/motion.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/adaptation/small_pin_insertion_moving_light/policy --execute 1
```
