# Put Bottles Dustbin (`put_bottles_dustbin`)

RoboTwin 2.0, Clean-to-Clean setting. This is the tested program: of three programs written independently from the
same 50 demonstrations and the same prompt, it was chosen with validation rollouts and then tested without any code
change. [`policy/`](policy) holds the files the policy runs with: its code and fitted parameters, written by the
coding agent.

**Runtime code:** 464 lines (`policy.py` and 3 local modules; blank lines not counted). What each part of a policy is:
[What a generated policy contains](../../README.md#what-a-generated-policy-contains).

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: perception, motion generation and task logic |
| [`motion.py`](policy/motion.py) | Code module used by `policy.py` |
| [`perception.py`](policy/perception.py) | Code module used by `policy.py` |
| [`visual.py`](policy/visual.py) | Code module used by `policy.py` |
| [`parameters.npz`](policy/parameters.npz) | Fitted parameters or configuration loaded by the policy |
| [`structure.json`](policy/structure.json) | Fitted parameters or configuration loaded by the policy |
| [`manifest.json`](policy/manifest.json) | Interface declaration and SHA-256 hashes of the fitted files, checked when the policy loads |

```bash
python scripts/run_policy.py robotwin/put_bottles_dustbin/policy   # load, check hashes, synthetic decisions
```
