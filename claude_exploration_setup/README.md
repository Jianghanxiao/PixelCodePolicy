# Claude exploration setup

**This folder is the simulation setup in which Claude explored Pixel Code Policy on the tasks in
[`sim_tasks/`](../sim_tasks).** It holds the environment wrappers and evaluation scripts we used, so that you can run
the released policies yourself and reproduce the reported numbers. The policies in `sim_tasks/<task>/policy` are the
final ones; nothing here is needed to read or reuse them, apart from the observation format in `common/`.

```text
common/               runtime for these simulated tasks: load a policy folder, build observations, check actions
ping_pong_juggling/   our MuJoCo juggling scene, its evaluation (with optional random kicks)
pen_spinning/         wrapper around wuji-mjlab's pen-spinning task, the policy's two cameras, evaluation
cube_rotation/        wrapper around MuJoCo Playground's LEAP cube rotation, evaluation
push_t/               evaluation on gym-pusht with the Diffusion Policy protocol
dex_s0_spray/         Dex-S0 protocol on DexSuite (plan perturbations, scenes), evaluation, controller interface
```

The simulators come from their own projects and are installed separately; each needs its own Python environment.
The versions below are the ones we used. Every policy only needs NumPy and OpenCV (and SciPy for three of them).
`common/pcp_runtime.py` differs from [`scripts/pcp_runtime.py`](../scripts/pcp_runtime.py) (real robot, RAW16 state):
its observations carry the task's own state layout (paddle pose, joint angles, pusher position) and camera views.

Every evaluation feeds the policy only rendered camera images and the robot's own measured state. Simulator state
(object poses, contacts, task progress) is used only for scoring and logging.

Run the commands from the repository root unless noted. On a machine without a display, set `MUJOCO_GL=egl`.

## Ping-pong juggling

Our own scene: Franka Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) with a
paddle, a ping-pong ball with impulse contact (random restitution 0.80–0.90) and quadratic air drag (0.8–1.25×). The
arm is kinematic: the paddle-pose targets go through damped least-squares IK with joint speed limits. Runs on the CPU.

```bash
pip install mujoco==4.1.0 numpy opencv-python-headless playground==0.2.0   # playground provides Menagerie
# or point MENAGERIE_PATH at a mujoco_menagerie checkout instead of installing playground

MUJOCO_GL=egl python claude_exploration_setup/ping_pong_juggling/eval_juggle.py \
    --seeds 20000:20100 --workers 16 --out results/juggling
# random horizontal kicks to the rising ball: vmin,vmax (m/s),tmin,tmax (s between kicks)
MUJOCO_GL=egl python claude_exploration_setup/ping_pong_juggling/eval_juggle.py \
    --push 0.20,0.35,1,2 --seeds 20000:20100 --workers 16 --out results/juggling_kicks
```

Expected (100 episodes, 20 s each): no kicks 100%; kicks of 0.20–0.35 m/s every 2–4 s 100%, every 1–2 s 100%, every
0.5–1 s about 71%; kicks of 0.35–0.50 m/s every 2–4 s about 5% (the ball leaves the paddle range the policy uses).
The CPU simulation is deterministic: reruns give the same episodes.

## Pen spinning

[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) (Apache-2.0), Wuji Hand 2 on MuJoCo Warp, clip
`03_continuous_multi_axis/clip_001`. Needs an NVIDIA GPU.

```bash
git clone https://github.com/wuji-technology/wuji-mjlab && cd wuji-mjlab && git checkout b2b98d7   # v2026.10.22
pip install -e .                 # see its README: mjlab 1.6, mujoco 3.11, mujoco-warp 3.11, torch with CUDA
pip install opencv-python-headless scipy
cd ..

WUJI_MJLAB_REPO=$PWD/wuji-mjlab MUJOCO_GL=egl python claude_exploration_setup/pen_spinning/eval_pen.py \
    --seed 6000 --worlds 200 --out results/pen
```

Each world draws new physics from the seed: pen length 205–265 mm and diameter 14–16 mm, mass and centre of mass,
friction, contact softness, PD gains. Seed 6000 with 200 worlds is the test set of the reported 85.0%. Success: the
whole clip without the task's failure terminations (pen more than 5 cm from, or its shaft more than 60° off, its
reference). The policy's two cameras are in `pen_spinning/cameras.json`. The GPU simulation is not bit-reproducible:
a rerun gave 86.5%. The script writes a one-clip recipe into the wuji-mjlab checkout's pen-spinning data folder.

## In-hand cube rotation

[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (Apache-2.0) `LeapCubeRotateZAxis`, LEAP
hand, on MJX. The cube starts on the palm with a random face up and a random heading. Needs an NVIDIA GPU (JAX).

```bash
pip install playground==0.2.0 mujoco==4.1.0 "jax[cuda12]" opencv-python-headless scipy

XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python claude_exploration_setup/cube_rotation/eval_leap.py \
    --seeds 70000:70200 --out results/cube
```

Success: at least 720° about the vertical in 20 s without dropping the cube (rotation summed from the cube's
per-step rotation about the vertical, valid for any face up). Seeds 70000–70199 are the test set of the reported
89.5%. The GPU simulation is not bit-reproducible: reruns of the same 200 episodes gave 88.5% and 90.5%.

## Push-T

[gym-pusht](https://github.com/huggingface/gym-pusht) `PushT-v0` with the Diffusion Policy protocol: 96×96 image and
the pusher position, 10 Hz, at most 300 steps, success when more than 95% of the target is covered.

```bash
pip install gym-pusht==0.1.5 gymnasium==0.29.1 opencv-python-headless scipy   # Python 3.10

python claude_exploration_setup/push_t/eval_pusht.py --seeds 1000:1500 --workers 10 --out results/pusht
```

Expected: 99.0% (495/500), mean maximum reward 0.992. Seeds 100000–100049 (the Diffusion Policy evaluation seeds):
50/50. Deterministic.

## Dex-S0 spray painting

[DexSuite](https://github.com/anashoussaini/Dexsuite) (MIT) spray graffiti with the Sharpa hand on a floating wrist,
and the [Dex-S0](https://arxiv.org/abs/2611.38281) Section IV-A protocol. A recorded clean rollout of DexSuite's
scripted controller is the high-level plan; its wrist trajectory is perturbed during the approach to the can; the
low-level controller (here the released policy) gets the perturbed plan for the next 2 s, the wrist depth image and
the finger angles every 0.5 s. Its interface is in `dex_s0_spray/controller_interface.md`.

```bash
git clone https://github.com/anashoussaini/Dexsuite && cd Dexsuite && git checkout b18fdf2 && pip install -e . && cd ..
pip install opencv-python-headless scipy huggingface_hub
huggingface-cli download dexsuite/spray_graffiti_floating_sharpa_scripted --repo-type dataset \
    --local-dir claude_exploration_setup/dex_s0_spray/data/spray_graffiti_floating_sharpa_scripted

cd claude_exploration_setup/dex_s0_spray
MUJOCO_GL=egl python eval_plan.py run --task spray --method pcp --workers 2      # the released policy
MUJOCO_GL=egl python eval_plan.py run --task spray --method direct --workers 2   # the plan executed as is
python eval_plan.py summary --task spray
```

The ten evaluation scenes (unseen seeds) are listed in `eval_episodes.json`; each is run with the clean plan and 16
perturbations: bias 2, 3, 5 and 10 cm, drift 2, 3 and 5 cm, tilt 5, 10, 20, 30 and 45°, jitter 0.2, 0.4, 0.6 and 0.8.
Expected: the released policy 144/160 = 90.0% with a perturbed plan, the plan executed as is 43/160 = 26.9%. Results
go to `results/s0_v2/spray/`; reruns skip finished pairs. Set `DEXSUITE_DATA` if the dataset is elsewhere.
