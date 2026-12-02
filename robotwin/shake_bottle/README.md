# Shake Bottle (`shake_bottle`)

RoboTwin 2.0, Clean-to-Clean setting. This is the tested program: of three programs written independently from the
same 50 demonstrations and the same prompt, it was chosen with validation rollouts and then tested without any code
change. [`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the
coding agent.

**Runtime code:** 265 lines (`policy.py` and 2 local modules; blank lines not counted). What each part of a policy is:
[What a generated policy contains](../../README.md#what-a-generated-policy-contains).

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`features.py`](policy/features.py) | Code module used by `policy.py` |
| [`model.py`](policy/model.py) | Code module used by `policy.py` |
| [`background.npy`](policy/background.npy) | Fitted parameters or configuration loaded by the policy |
| [`configuration.json`](policy/configuration.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

```bash
python scripts/run_policy.py robotwin/shake_bottle/policy   # load, check hashes, synthetic decisions
```
