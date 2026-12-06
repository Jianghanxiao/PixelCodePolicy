# Dex-S0 spray painting

<p align="center"><img src="../../assets/news/pcp_dexs0_spray.gif" alt="A simulated dexterous hand with a high-level plan that is 5 cm off: executed as is it knocks the spray can over; with Pixel Code Policy it grasps the can and paints the circle" width="88%"></p>
<p align="center"><sub>Left: the high-level plan executed as is. Right: this policy. Simulation.</sub></p>

**Task.** Pick up a spray can, aim it at a sheet of paper and paint inside a red circle, while the high-level plan
that guides the wrist is wrong: offset, drifting, tilted or noisy.<br>
**What the program does.** It is the low-level controller of the [Dex-S0](https://arxiv.org/abs/2611.38281)
framework: from the wrist depth image and the finger angles it corrects the upstream wrist plan near the can and
outputs all 22 finger joint angles itself.

| | |
| --- | --- |
| Simulator | [DexSuite](https://github.com/anashoussaini/Dexsuite) spray graffiti, Sharpa hand on a floating wrist |
| Policy input | wrist depth image (224×224, from the camera on the back of the hand), the 22 measured finger angles, and the upstream planner's skill label and coarse wrist trajectory for the next 2 s |
| Policy output | 40 wrist poses (relative to the current wrist) and 40 × 22 absolute finger joint targets |
| Execution | called every 10 control steps (0.5 s) at 20 Hz; the first 10 of the 40 commands are executed |
| Result | 90% over 16 perturbations of the plan × 10 unseen scenes, against 27% when the plan is executed as is (same scenes, same perturbations). Without perturbation: 90% (plan as is: 100%) |
| Runtime code | 583 lines (blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The controller: wrist corrections, grasp, aim and press |
| [`features.py`](policy/features.py) | Explicit features from the wrist depth image |
| [`params.npz`](policy/params.npz), [`config.json`](policy/config.json), [`calibration.json`](policy/calibration.json) | Fitted parameters, settings and the wrist camera calibration |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

## Run

See [`claude_exploration_setup/dex_s0_spray`](../../claude_exploration_setup/README.md#dex-s0-spray-painting).
