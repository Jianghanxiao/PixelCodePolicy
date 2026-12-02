# Towel Folding with new towel colours

<p align="center"><img src="../../../assets/adapt_towel.gif" alt="Towel Folding with new towel colours" width="80%"></p>

**Change.** Object appearance<br>
**What the agent was given.** The finished [Towel Folding](../../towel_folding) program and one demonstration with a light-blue towel (the original 50 used a dark-blue towel).<br>
**What the agent changed.** The agent replaced the colour-based feature extraction with a background-based one and adapted the existing folding motions to the extracted cloth geometry. The program folds the light-blue towel and a green towel it never saw.

| | |
| --- | --- |
| Original program | [`real_world/towel_folding/policy`](../../towel_folding/policy) |
| Cameras used by the policy | `head` |
| Execution | 16-action chunks at 15 Hz; one action is executed before the next decision |
| Runtime code | 537 lines (`policy.py` and 1 local module; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`vision.py`](policy/vision.py) | Code module used by `policy.py` |
| [`adaptation.npz`](policy/adaptation.npz) | Fitted parameters or configuration loaded by the policy |
| [`parameters.json`](policy/parameters.json) | Fitted parameters or configuration loaded by the policy |
| [`prior.npz`](policy/prior.npz) | Fitted parameters or configuration loaded by the policy |
| [`prior_config.json`](policy/prior_config.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/adaptation/towel_folding_new_appearance/policy --execute 1
```
