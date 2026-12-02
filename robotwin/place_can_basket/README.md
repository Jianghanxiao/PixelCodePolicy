# Place Can Basket (`place_can_basket`)

RoboTwin 2.0, Clean-to-Clean setting. This is the tested program: of three programs written independently from the
same 50 demonstrations and the same prompt, it was chosen with validation rollouts and then tested without any code
change. [`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the
coding agent.

**Runtime code:** 340 lines (`policy.py`; blank lines not counted). What each part of a policy is:
[What a generated policy contains](../../README.md#what-a-generated-policy-contains).

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`feature_calibration.json`](policy/feature_calibration.json) | Fitted parameters or configuration loaded by the policy |
| [`model_config.json`](policy/model_config.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`task_structure.json`](policy/task_structure.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

```bash
python scripts/run_policy.py robotwin/place_can_basket/policy   # load, check hashes, synthetic decisions
```
