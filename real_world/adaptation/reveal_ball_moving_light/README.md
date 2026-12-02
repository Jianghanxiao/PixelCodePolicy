# Reveal Ball under a moving light

<p align="center"><img src="../../../assets/adapt_reveal.gif" alt="Reveal Ball under a moving light" width="80%"></p>

**Change.** Adversarial lighting<br>
**What the agent was given.** The finished [Reveal Ball](../../reveal_ball) program and one new demonstration in a dark room with a moving light source.<br>
**What the agent changed.** The agent revised the visual feature extraction to account for changing brightness and shadows, while largely keeping the existing motion generation and task logic.

| | |
| --- | --- |
| Original program | [`real_world/reveal_ball/policy`](../../reveal_ball/policy) |
| Cameras used by the policy | `head` |
| Execution | 16-action chunks at 15 Hz; one action is executed before the next decision |
| Runtime code | 675 lines (`policy.py` and 1 local module; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`prior_policy.py`](policy/prior_policy.py) | Code module used by `policy.py` |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/adaptation/reveal_ball_moving_light/policy --execute 1
```
