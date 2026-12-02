# Digit Drawing extended to letters

<p align="center"><img src="../../../assets/adapt_letters.gif" alt="Digit Drawing extended to letters" width="80%"></p>

**Change.** New task instruction<br>
**What the agent was given.** The finished [Digit Drawing](../../digit_drawing) program and a text instruction only, with no new demonstration.<br>
**What the agent changed.** The agent changed the perception code to rebuild handwritten strokes by tracking the marker tip, and used the original digit demonstrations to learn when the marker touches the board. The program reproduces all 11 letters of “Pixel Policy”.

| | |
| --- | --- |
| Original program | [`real_world/digit_drawing/policy`](../../digit_drawing/policy) |
| Cameras used by the policy | `head`, `wrist_2` |
| Execution | 16-action chunks at 15 Hz; one action is executed before the next decision |
| Runtime code | 831 lines (`policy.py` and 9 local modules; blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the coding agent.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`calibration_ink.py`](policy/calibration_ink.py) | Code module used by `policy.py` |
| [`continuous.py`](policy/continuous.py) | Code module used by `policy.py` |
| [`ink_route.py`](policy/ink_route.py) | Code module used by `policy.py` |
| [`metric_effect.py`](policy/metric_effect.py) | Code module used by `policy.py` |
| [`metric_motion.py`](policy/metric_motion.py) | Code module used by `policy.py` |
| [`stroke_decode.py`](policy/stroke_decode.py) | Code module used by `policy.py` |
| [`stroke_geometry.py`](policy/stroke_geometry.py) | Code module used by `policy.py` |
| [`stroke_groups.py`](policy/stroke_groups.py) | Code module used by `policy.py` |
| [`temporal.py`](policy/temporal.py) | Code module used by `policy.py` |
| [`contact_model.npz`](policy/contact_model.npz) | Fitted parameters or configuration loaded by the policy |
| [`geometry.npz`](policy/geometry.npz) | Fitted parameters or configuration loaded by the policy |
| [`metric_plane.npz`](policy/metric_plane.npz) | Fitted parameters or configuration loaded by the policy |
| [`prior_parameters.npz`](policy/prior_parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

```bash
python scripts/run_policy.py real_world/adaptation/digit_drawing_to_letters/policy --execute 1
```
