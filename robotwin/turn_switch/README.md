# Turn Switch (`turn_switch`)

RoboTwin 2.0, Clean-to-Clean setting. This is the tested program: of three programs written independently from the
same 50 demonstrations and the same prompt, it was chosen with validation rollouts and then tested without any code
change. [`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the
coding agent.

**Runtime code:** 884 lines (`policy.py` and 5 local modules; blank lines not counted). What each part of a policy is:
[What a generated policy contains](../../README.md#what-a-generated-policy-contains).

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`cold_guard.py`](policy/cold_guard.py) | Code module used by `policy.py` |
| [`features.py`](policy/features.py) | Code module used by `policy.py` |
| [`fit.py`](policy/fit.py) | Code module used by `policy.py` |
| [`geometry.py`](policy/geometry.py) | Code module used by `policy.py` |
| [`self_checks.py`](policy/self_checks.py) | Code module used by `policy.py` |
| [`config.json`](policy/config.json) | Fitted parameters or configuration loaded by the policy |
| [`learned_task.json`](policy/learned_task.json) | Fitted parameters or configuration loaded by the policy |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

```bash
python scripts/run_policy.py robotwin/turn_switch/policy   # load, check hashes, synthetic decisions
```
