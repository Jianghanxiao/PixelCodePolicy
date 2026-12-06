# Ping-pong juggling

<p align="center"><img src="../../assets/news/pcp_juggle_pen.gif" alt="Left: a robot arm keeps a ping-pong ball bouncing on a paddle while arrows mark random kicks to the ball" width="88%"></p>
<p align="center"><sub>Left half: this policy in simulation, 1× speed, with random kicks to the ball (arrows).</sub></p>

**Task.** Keep a ping-pong ball bouncing on a paddle held by a robot arm for 20 s and bring it back to the paddle
centre.<br>
**What the program does.** It finds the orange ball in both camera images, triangulates it, fits each flight with
gravity and air drag, detects bounces, and times each upward stroke of the paddle to the ball's arrival. The paddle
tilt at contact sends the ball back toward the centre. It checks that every hit produced a bounce and re-plans when
the ball does something unexpected, such as after a kick.

| | |
| --- | --- |
| Simulator | MuJoCo; our own scene: Franka Panda (MuJoCo Menagerie) with a 15 cm paddle, ping-pong ball with impulse contact and quadratic air drag |
| Variation per episode | drop height 0.30–0.50 m, start offset up to 4 cm, start speed up to 0.15 m/s, restitution 0.80–0.90, air drag 0.8–1.25× |
| Policy input | `head` and `side` RGB images (320×240) and the measured paddle pose |
| Policy output | paddle poses `[x, y, z, qw, qx, qy, qz]` (PADDLE7) |
| Execution | 16-step action chunks at 50 Hz; the first 2 are executed before the next decision |
| Result | 100% of 100 test episodes (20 s without dropping the ball). With random kicks of 0.20–0.35 m/s to the rising ball every 1–2 s (about 12 per episode): 100%. With kicks every 0.5–1 s: 71% |
| Runtime code | 872 lines (blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | Entry point: decision cadence, action chunks, safety clamps |
| [`jug_vision.py`](policy/jug_vision.py) | Ball detection by colour in both images and two-view triangulation |
| [`jug_tracker.py`](policy/jug_tracker.py) | Causal ball tracker: flight segments and bounce events |
| [`jug_flightmodel.py`](policy/jug_flightmodel.py) | Closed-form ball flight with gravity and quadratic drag |
| [`jug_controller.py`](policy/jug_controller.py) | The juggling rhythm: wait, swing, follow-through, return, with steering tilt |
| [`jug_core.py`](policy/jug_core.py) | Ties vision, tracking and control together |
| [`params.json`](policy/params.json) | Fitted parameters: camera calibration, controller constants |
| [`manifest.json`](policy/manifest.json) | Interface declaration and the SHA-256 hash of `params.json`, checked when the policy loads |

## Run

See [`claude_exploration_setup/ping_pong_juggling`](../../claude_exploration_setup/README.md#ping-pong-juggling).
