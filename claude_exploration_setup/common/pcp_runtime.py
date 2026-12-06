"""Runtime for Pixel Code Policy programs, generic over the robot layout.

Adapted from ``scripts/pcp_runtime.py`` of the released Pixel Code Policy repository.
The robot layout (state and action dimensions, rate, chunking, camera sizes and
action bounds) comes from the task's ``task_config.json`` instead of being fixed.

A policy is a directory written by the coding agent. It contains ``policy.py`` with
``load_policy(bundle_dir)``, a ``manifest.json`` and the fitted parameter files that
the manifest declares with SHA-256 hashes. This module loads such a directory, builds
the observation packet the policy expects and checks the action chunk it returns.
Load one policy per Python process.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from pixel_policy.observation import Observation  # noqa: E402


class TaskConfig:
    """Robot layout and cadence of one task (task_config.json)."""

    def __init__(self, path):
        cfg = json.loads(Path(path).read_text())
        self.raw = cfg
        self.task = cfg["task"]
        self.state_dim = int(cfg["state_dim"])
        self.action_dim = int(cfg["action_dim"])
        self.rate_hz = float(cfg["rate_hz"])
        self.horizon = int(cfg["horizon"])
        self.execute = int(cfg["execute"])
        self.cameras = list(cfg["cameras"])
        self.image_size = {name: tuple(size) for name, size in cfg["image_size"].items()}  # (width, height)
        self.low = np.asarray(cfg["action_low"], np.float64)
        self.high = np.asarray(cfg["action_high"], np.float64)
        self.margin = float(cfg.get("action_margin", 0.0))
        self.budget = int(cfg["budget"])


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(bundle_dir):
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    for name, digest in (manifest.get("artifacts") or {}).items():
        path = bundle_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Declared artifact is missing: {path}")
        if sha256(path) != str(digest).lower():
            raise ValueError(f"Declared artifact was modified: {path}")
    return manifest


def load_bundle(bundle_dir):
    """Load a policy directory. Returns ``(policy, manifest)``."""
    bundle_dir = Path(bundle_dir).expanduser().resolve()
    manifest = verify_artifacts(bundle_dir)
    file_name, function_name = manifest.get("entrypoint", "policy.py:load_policy").split(":")
    module_name = "pcp_bundle_" + hashlib.sha256(str(bundle_dir).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(
        module_name, bundle_dir / file_name, submodule_search_locations=[str(bundle_dir)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {bundle_dir / file_name}")
    if str(bundle_dir) not in sys.path:
        sys.path.insert(0, str(bundle_dir))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    policy = getattr(module, function_name)(bundle_dir)
    for method in ("reset", "predict", "on_action_issued"):
        if not callable(getattr(policy, method, None)):
            raise TypeError(f"Policy lacks the required method {method}()")
    return policy, manifest


def prepare_image(image, size):
    """uint8 HWC RGB at ``size`` = (width, height) (PIL bilinear resize when needed)."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Images must be uint8 HWC RGB arrays")
    if image.shape[:2] != (size[1], size[0]):
        image = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))
    return np.ascontiguousarray(image)


def make_observation(cfg, manifest, views, robot_state, first=False, action_index=None, timestamp=None):
    """Build the observation for one policy decision. ``views`` maps camera names to RGB images."""
    state = np.asarray(robot_state, dtype=np.float32).copy()
    if state.shape != (cfg.state_dim,) or not np.isfinite(state).all():
        raise ValueError(f"Expected one finite state of dimension {cfg.state_dim}")
    declared = manifest.get("observation_cameras") or [cfg.cameras[0]]
    missing = [name for name in declared if name not in views]
    if missing:
        raise ValueError(f"Missing camera views {missing}; this policy declares {declared}")
    rgb_views = {name: prepare_image(views[name], cfg.image_size[name]) for name in declared}
    head = cfg.cameras[0]
    rgb = rgb_views[head] if head in rgb_views else prepare_image(views[head], cfg.image_size[head])
    mode = manifest.get("robot_state_mode", "current")
    return Observation(
        rgb=rgb,
        initial_state=state.copy() if first and manifest.get("initial_state", False) else None,
        robot_state=state.copy() if mode == "current" else None,
        rgb_views=rgb_views, robot_state_mode=mode,
        action_index=action_index, timestamp=timestamp)


def check_actions(cfg, actions):
    """Validate one chunk: shape (horizon, action_dim), finite, within the bounds plus the margin."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.shape != (cfg.horizon, cfg.action_dim) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite actions of shape ({cfg.horizon}, {cfg.action_dim}), got {actions.shape}")
    if np.any(actions < cfg.low - cfg.margin) or np.any(actions > cfg.high + cfg.margin):
        bad = np.where((actions < cfg.low - cfg.margin) | (actions > cfg.high + cfg.margin))
        raise ValueError(f"Action values outside the allowed range at (row, column) {list(zip(*bad))[:4]}")
    return actions


def debug_state(policy):
    method = getattr(policy, "get_debug_state", None)
    return method() if callable(method) else {}
