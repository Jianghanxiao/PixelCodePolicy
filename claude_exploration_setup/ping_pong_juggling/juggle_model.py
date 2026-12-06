"""Ping-pong juggling scene: a Franka Panda (MuJoCo Menagerie, no hand) with a table-tennis paddle on its
flange, a ping-pong ball (40 mm, 2.7 g, air drag), a floor, and three cameras ("head" and "side" for
policies, "video" for presentation)."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import mujoco
import numpy as np


def _menagerie():
    """MuJoCo Menagerie checkout: $MENAGERIE_PATH, or the copy MuJoCo Playground downloads."""
    if os.environ.get("MENAGERIE_PATH"):
        return Path(os.environ["MENAGERIE_PATH"])
    from mujoco_playground._src import mjx_env
    return Path(mjx_env.MENAGERIE_PATH)


PANDA = _menagerie() / "franka_emika_panda" / "panda_nohand.xml"
BALL_R, BALL_M = 0.02, 0.0027
PADDLE_R, PADDLE_HALF_T = 0.075, 0.006
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]


def lookat_xyaxes(pos, target):
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return list(np.concatenate([x, y]))


def build(ball_solref=(-6000.0, -1.2), timestep=0.001):
    spec = mujoco.MjSpec.from_file(str(PANDA))
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    wb = spec.worldbody
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.97, 0.97, 0.96], rgb2=[0.80, 0.82, 0.85], width=256, height=256)
    wb.add_light(pos=[0.6, -0.4, 2.4], dir=[0.0, 0.2, -1.0], diffuse=[0.45, 0.45, 0.45], castshadow=True,
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_light(pos=[1.6, 1.0, 1.8], dir=[-0.6, -0.4, -0.6], diffuse=[0.35, 0.35, 0.35], castshadow=False,
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.visual.headlight.ambient = [0.28, 0.28, 0.28]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]
    floor_tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                                 rgb1=[0.92, 0.92, 0.90], rgb2=[0.86, 0.86, 0.84], width=512, height=512)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.05)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="grid", contype=1, conaffinity=1)
    att = spec.body("attachment")
    paddle = att.add_body(name="paddle", pos=[0, 0, 0.0])
    paddle.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.014, 0.014, 0.03], pos=[0, 0, 0.03],
                    rgba=[0.55, 0.36, 0.2, 1], contype=0, conaffinity=0, mass=0.05)
    paddle.add_geom(name="blade", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PADDLE_R, PADDLE_HALF_T, 0],
                    pos=[0, 0, 0.06 + PADDLE_HALF_T], rgba=[0.78, 0.12, 0.12, 1], mass=0.08,
                    contype=2, conaffinity=2, friction=[0.6, 0.005, 0.0001], solref=list(ball_solref), solimp=[0.95, 0.99, 0.001, 0.5, 2])
    paddle.add_site(name="paddle_center", pos=[0, 0, 0.06 + 2 * PADDLE_HALF_T], size=[0.005, 0, 0])
    ball = wb.add_body(name="ball", pos=[0.5, 0, 0.9])
    ball.add_freejoint(name="ball_joint")
    # Ball-paddle impacts and air drag are computed by the platform (impulse model, quadratic drag):
    # MuJoCo's soft contacts give erratic restitution for a 2.7 g ball, so the ball has no MuJoCo contacts.
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_M, rgba=[1.0, 0.55, 0.1, 1],
                  contype=0, conaffinity=0)
    # Policy cameras (fixed) and a presentation camera.
    for name, pos, target, fovy in (("head", (1.30, 0.0, 0.86), (0.55, 0.0, 0.64), 44),
                                    ("side", (0.55, -0.82, 0.76), (0.55, 0.0, 0.64), 48),
                                    ("video", (1.45, -1.05, 1.10), (0.35, 0.0, 0.55), 40)):
        wb.add_camera(name=name, pos=list(pos), xyaxes=lookat_xyaxes(pos, target), fovy=fovy)
    return spec.compile()


if __name__ == "__main__":
    m = build()
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "ngeom", m.ngeom)
