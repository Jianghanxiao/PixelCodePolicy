"""Load an S0 controller for the evaluation adapter.

method "pcp*": a Pixel Code Policy directory (policy.py + manifest.json + fitted files); the declared
artifacts are checked against their SHA-256 hashes before loading.
Every controller exposes reset() and predict(obs) -> dict(translation [40,3], rotvec [40,3],
finger_q [40, n_fingers]).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_policy(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name, digest in (manifest.get("artifacts") or {}).items():
        if _sha256(bundle / name) != str(digest).lower():
            raise ValueError(f"artifact {name} does not match its declared hash")
    file_name, fn = manifest.get("entrypoint", "policy.py:load_policy").split(":")
    if str(bundle) not in sys.path:
        sys.path.insert(0, str(bundle))
    spec = importlib.util.spec_from_file_location("s0_policy_" + hashlib.sha256(str(bundle).encode()).hexdigest()[:10],
                                                  bundle / file_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    policy = getattr(module, fn)(bundle)
    for method in ("reset", "predict"):
        if not callable(getattr(policy, method, None)):
            raise TypeError(f"policy lacks {method}()")
    return policy, manifest


class _Checked:
    def __init__(self, inner, n_fingers):
        self.inner, self.n_fingers = inner, n_fingers

    def reset(self):
        self.inner.reset()

    def predict(self, obs):
        out = self.inner.predict(obs)
        t = np.asarray(out["translation"], np.float64).reshape(40, 3)
        r = np.asarray(out["rotvec"], np.float64).reshape(40, 3)
        f = np.asarray(out["finger_q"], np.float64).reshape(40, self.n_fingers)
        if not (np.isfinite(t).all() and np.isfinite(r).all() and np.isfinite(f).all()):
            raise ValueError("controller returned non-finite values")
        return dict(translation=t, rotvec=r, finger_q=f)


class FollowUpstream:
    """Debugging controller: follows the upstream wrist trajectory and holds the fingers still."""

    def reset(self):
        pass

    def predict(self, obs):
        return dict(translation=obs["upstream_translation"], rotvec=obs["upstream_rotvec"],
                    finger_q=np.repeat(np.asarray(obs["finger_q"], np.float64)[None], 40, axis=0))


def load_controller(method: str, bundle: str, task: str, n_fingers: int = 22):
    if method == "follow":
        return _Checked(FollowUpstream(), n_fingers)
    if method.startswith("pcp"):
        policy, _manifest = load_policy(bundle)
        return _Checked(policy, n_fingers)
    raise ValueError(f"unknown method {method}")
