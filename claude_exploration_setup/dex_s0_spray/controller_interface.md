# S0 controller interface

An S0 controller sits between an upstream planner and the robot. The robot is a floating
6-DoF wrist carrying a 22-joint five-finger hand, controlled at 20 Hz. The upstream planner
supplies, at every call, a skill label and a coarse wrist trajectory for the next 2 s. The
controller turns them into precise wrist and finger commands.

## Call cadence

The adapter calls `predict` every 10 control steps (0.5 s). Each call returns 40 commands
(2 s at 20 Hz); the adapter executes the first 10 of them, one per control step, then calls
again with a fresh observation. `reset` is called before each episode.

## Observation passed to `predict`

A dict with:

- `skill`: str, one of `reach`, `grasp`, `carry`, `press`, `release`, `insert`. It is the
  upstream planner's label for what the hand should do now.
- `upstream_translation`: float array [40, 3], metres; `upstream_rotvec`: float array
  [40, 3], radians (rotation vector). The upstream planner's wrist poses for the next 40
  control steps, each expressed in the frame of the current measured wrist pose.
- `depth`: float32 array [224, 224], metres, from the camera mounted on the back of the hand;
  values are clipped at 0.30 m (0.30 means nothing nearer than 0.30 m along that ray). The
  camera calibration is given in the dataset's `<task>_calibration.json`.
- `finger_q`: float32 array [22], the measured finger joint angles, radians.

The controller does not receive its global pose, object poses or any task state. It may keep
its own history between calls within an episode.

## Output of `predict`

A dict with:

- `translation`: [40, 3] wrist positions, metres, and `rotvec`: [40, 3] wrist orientations,
  rotation vectors; both expressed in the frame of the wrist pose measured at this call (the
  same frame as the upstream trajectory). The adapter tracks them with a Cartesian controller.
- `finger_q`: [40, 22] absolute finger joint-position targets, radians.

All values must be finite. Finger targets beyond the joint limits saturate at the limits.

## Upstream accuracy

The upstream trajectory is a coarse plan. In free motion and while an object is held it is
reliable and should be followed. Near contact it can be off by several centimetres in position
and tens of degrees in orientation, and it can be noisy. The upstream never provides finger
commands; the controller produces all finger targets.

## Policy directory

A policy directory contains `policy.py` with `load_policy(bundle_dir)` returning an object with
`reset()` and `predict(observation)`, a `manifest.json` that declares every fitted parameter
file the policy loads with its SHA-256 hash (`"artifacts": {file: sha256}`) plus `"entrypoint":
"policy.py:load_policy"`, `"task"` and `"version"`, and the fitted parameter files. Parameters
are loaded with paths relative to the policy directory. At run time the policy may import only
the Python standard library, NumPy, SciPy and OpenCV (cv2), plus its own helper modules inside
the policy directory. A call must take well under 100 ms on a CPU core.

## Offline validator

    python <interface-dir>/validate_s0.py <policy-dir> --data <task>.zarr --episodes 90,91,92

It replays recorded frames through the policy at the adapter's cadence with the recorded clean
upstream, checks loading, hashes, output shapes, finiteness and latency, and reports how far the
executed part of each predicted chunk is from the recorded commands. It does not simulate
physics and does not establish task success.
