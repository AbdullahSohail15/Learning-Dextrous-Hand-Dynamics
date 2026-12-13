"""3D view (MuJoCo) of the cube state estimated from touch, live next to the tactile policy, in simulation or replayed.

  # on the robot (the policy server publishes every step; cube_estimator.pt next to the checkpoint)
  uv run --with pyzmq python deploy/tactile/viz_cube_estimate_3d.py --live tcp://127.0.0.1:5556
  # in simulation, with the true cube (grey) for comparison
  uv run python deploy/tactile/viz_cube_estimate_3d.py --sim <run>/model_3999.pt
  # a recorded run (policy_server.py --record)
  uv run python deploy/tactile/viz_cube_estimate_3d.py --replay outputs/real/tac3d_run1.npz
  # a video instead of a window: --save out.mp4 --seconds 30

The MuJoCo model of the Tac3D right hand is posed from the measured joint angles. Drawn on it: the estimated 6 cm
cube (orange, more opaque the more certain its yaw; yaw modulo 90 deg, the estimate has no tilt axis so it is drawn
upright), the force each gel pad puts on the cube (red arrows, 2 cm per N; the pads turn from blue to red with force), the true cube's edges (white, simulation only), HOME (green dot) and its 2 cm working circle. Mouse: rotate / pan / zoom
as in the MuJoCo viewer. The 2D version with time plots: viz_cube_estimate.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from viz_cube_estimate import CUBE, FINGERS, HOME, PAD_APEX, PALM_ENV, TAC, LiveSource, ReplaySource, SimSource  # noqa: E402

ARROW_M_PER_N = 0.02
HIDE = np.array([0.0, 0.0, -10.0])


def yaw_quat(yaw: float) -> np.ndarray:
  return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class Scene:
  """The hand model plus mocap cubes and HOME markers, posed from one frame of data."""

  def __init__(self):
    import mujoco

    from in_hand_rotation_mjlab.robots.leap_hand.leap_right_constants import LEAP_COLLISION, get_spec
    from in_hand_rotation_mjlab.robots.leap_hand.tac3d_fingertip import Tac3dFingertipEditor

    self.mj = mujoco
    spec = get_spec()
    LEAP_COLLISION.edit_spec(spec)
    Tac3dFingertipEditor().edit_spec(spec)
    # where the env frame (HOME, the estimate) sits in this standalone model: the palm body is at PALM_ENV in the env
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_kinematics(m0, d0)
    self.offset = PALM_ENV - d0.xpos[m0.body("palm").id]
    home = HOME - self.offset
    wb = spec.worldbody
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.65, 0.75], rgb2=[0.12, 0.14, 0.18], width=256, height=256)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.32, 0.36, 0.42], rgb2=[0.27, 0.30, 0.36], width=300, height=300)
    mat = spec.add_material(name="grid", texrepeat=[8, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.4, 0.4, 0.01], material="grid",
                pos=[home[0], home[1], home[2] - 0.16], contype=0, conaffinity=0)
    wb.add_light(pos=[home[0], home[1], home[2] + 0.6], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
    wb.add_light(pos=[home[0] + 0.4, home[1] - 0.4, home[2] + 0.4], dir=[-1, 1, -1], diffuse=[0.3, 0.3, 0.3])
    for name, rgba, size in (("est_cube", [1.0, 0.5, 0.05, 0.5], CUBE / 2), ("true_cube", [1, 1, 1, 0.0], CUBE / 2)):
      b = wb.add_body(name=name, mocap=True, pos=HIDE.tolist())
      b.add_geom(name=name + "_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[size] * 3, rgba=rgba, contype=0,
                 conaffinity=0)
    wb.add_site(name="home", pos=home.tolist(), size=[0.003, 0, 0], rgba=[0.1, 0.8, 0.2, 1])
    wb.add_site(name="home_circle", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[home[0], home[1], home[2] - CUBE / 2],
                size=[0.02, 0.0003, 0], rgba=[0.1, 0.8, 0.2, 0.35])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960  # --save frames
    self.m = spec.compile()
    self.d = mujoco.MjData(self.m)
    self.home = home
    self.mid = {n: self.m.body(n).mocapid[0] for n in ("est_cube", "true_cube")}
    self.pad_geom = {f: self.m.geom(f + "_tac_pad").id for f in TAC}
    self.tac_body = {f: self.m.body(f + "_tac").id for f in TAC}
    self.pad_rgba0 = {f: self.m.geom_rgba[g].copy() for f, g in self.pad_geom.items()}
    self.arrows: list[tuple[np.ndarray, np.ndarray, float]] = []
    self.true_pose = None
    self.labels: list[tuple[np.ndarray, str]] = []
    self.text = ""

  def pose(self, f: dict) -> None:
    mj, m, d = self.mj, self.m, self.d
    for n, v in zip(f["names"], f["q"]):
      d.qpos[m.jnt_qposadr[m.joint(str(n).split("/")[-1]).id]] = v
    e = f.get("est")
    conf = 0.0
    if e is not None:
      conf = float(np.ravel(e["yaw_conf"])[0])
      d.mocap_pos[self.mid["est_cube"]] = self.home + np.ravel(e["pos"])[:3]
      d.mocap_quat[self.mid["est_cube"]] = yaw_quat(float(np.ravel(e["yaw"])[0]))
      m.geom_rgba[m.geom("est_cube_g").id, 3] = 0.15 + 0.45 * conf
    else:
      d.mocap_pos[self.mid["est_cube"]] = HIDE
    tr = f.get("truth")
    self.true_pose = None
    if tr is not None:
      q = np.asarray(tr.get("quat", yaw_quat(tr["yaw"])), dtype=np.float64)
      R = np.zeros(9)
      mj.mju_quat2Mat(R, q)
      self.true_pose = (self.home + np.asarray(tr["pos"]), R.reshape(3, 3))
      d.mocap_pos[self.mid["true_cube"]] = self.home + np.asarray(tr["pos"])
      d.mocap_quat[self.mid["true_cube"]] = tr.get("quat", yaw_quat(tr["yaw"]))
    else:
      d.mocap_pos[self.mid["true_cube"]] = HIDE
    mj.mj_forward(m, d)
    F = f.get("touch")
    self.arrows, self.labels = [], []
    for i, k in enumerate(TAC):
      R = d.xmat[self.tac_body[k]].reshape(3, 3)
      apex = d.xpos[self.tac_body[k]] + R @ PAD_APEX
      fn = 0.0 if F is None else float(np.linalg.norm(F[i]))
      a = min(fn / 6.0, 1.0)
      m.geom_rgba[self.pad_geom[k]] = [0.15 + 0.85 * a, 0.25, 1.0 - 0.8 * a, 1.0] if F is not None else self.pad_rgba0[k]
      if F is not None and fn > 0.05:
        self.arrows.append((apex, apex - R @ F[i] * ARROW_M_PER_N, fn))  # the pad's push on the cube
      self.labels.append((apex + np.array([0, 0, 0.012]), f"{FINGERS[i]} {fn:.1f} N"))
    lines = []
    if F is not None and not (np.linalg.norm(F, axis=1) > 0.05).any():
      lines.append("no pad in contact: the estimate is a guess")
    if e is not None:
      p = np.ravel(e["pos"])
      lines.append(f"estimate: {1000 * np.linalg.norm(p):4.1f} mm from HOME  (x {1000 * p[0]:+5.1f}, y {1000 * p[1]:+5.1f}, "
                   f"z {1000 * p[2]:+5.1f})")
      lines.append(f"yaw {math.degrees(float(np.ravel(e['yaw'])[0])):+5.1f} deg (mod 90, confidence {conf:.2f}),  "
                   f"tilt {math.degrees(float(np.ravel(e['tilt'])[0])):4.1f} deg")
    if tr is not None:
      lines.append(f"true:     {1000 * np.linalg.norm(tr['pos']):4.1f} mm from HOME, yaw "
                   f"{math.degrees((tr['yaw'] + math.pi / 4) % (math.pi / 2) - math.pi / 4):+5.1f} deg (mod 90), "
                   f"tilt {math.degrees(tr['tilt']):4.1f} deg")
    self.text = "\n".join(lines)

  def decorate(self, scn) -> None:
    """Force arrows, the true cube's edges and labels into an mjvScene (the viewer's user_scn or a Renderer's)."""
    mj = self.mj
    if self.true_pose is not None:
      c, R = self.true_pose
      h = CUBE / 2
      corners = [c + R @ np.array([sx, sy, sz]) * h for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
      for i in range(8):
        for j in range(i + 1, 8):
          if bin(i ^ j).count("1") == 1 and scn.ngeom < scn.maxgeom:  # corners differing in one coordinate: an edge
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array([1, 1, 1, 0.9], dtype=np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.0006, corners[i], corners[j])
            scn.ngeom += 1
    for a, b, fn in self.arrows:
      if scn.ngeom >= scn.maxgeom:
        return
      g = scn.geoms[scn.ngeom]
      mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                      np.array([0.9, 0.1 + 0.6 * max(0.0, 1 - fn / 6.0), 0.1, 1.0], dtype=np.float32))
      mj.mjv_connector(g, mj.mjtGeom.mjGEOM_ARROW, 0.003, a, b)
      scn.ngeom += 1
    for p, txt in self.labels:
      if scn.ngeom >= scn.maxgeom:
        return
      g = scn.geoms[scn.ngeom]
      mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_LABEL, np.zeros(3), p, np.eye(3).ravel(), np.ones(4, dtype=np.float32))
      g.label = txt
      scn.ngeom += 1


def set_camera(cam, home: np.ndarray) -> None:
  cam.lookat[:] = home
  cam.distance, cam.azimuth, cam.elevation = 0.38, 200.0, -38.0


def make_source(a):
  if a.live:
    return LiveSource(a.live)
  if a.replay:
    return ReplaySource(a.replay, a.speed)
  return SimSource(a.sim, a.estimator, a.seed, not a.no_kicks, a.displaced, realtime=a.save is None)


def run_window(a, scene: Scene, source) -> None:
  import mujoco
  import mujoco.viewer

  v = mujoco.viewer.launch_passive(scene.m, scene.d, show_left_ui=False, show_right_ui=False)
  with v.lock():
    set_camera(v.cam, scene.home)
    v.opt.sitegroup[:] = 1
  period = 1.0 / a.fps
  last = None
  try:
    while v.is_running():
      t0 = time.time()
      frames = source.poll()
      if frames:
        last = frames[-1]
      if last is not None:
        with v.lock():
          scene.pose(last)
          v.user_scn.ngeom = 0
          scene.decorate(v.user_scn)
          v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, scene.text, ""))
        v.sync()
      if a.replay and source.done():
        a.replay = None
        print("end of recording (close the window to quit)", flush=True)
      time.sleep(max(0.0, period - (time.time() - t0)))
  except KeyboardInterrupt:
    pass
  # closing the GLFW window under WSLg can hang in glfw.terminate (GLXBadDrawable); leave without it
  os._exit(0)


def run_save(a, scene: Scene, source) -> None:
  import mediapy
  import mujoco
  from PIL import Image, ImageDraw

  r = mujoco.Renderer(scene.m, 720, 960)
  cam = mujoco.MjvCamera()
  set_camera(cam, scene.home)
  opt = mujoco.MjvOption()
  opt.sitegroup[:] = 1
  every = max(1, int(round(20.0 / a.fps)))
  frames, k, t_end = [], 0, None
  if a.replay:
    source.speed = 1e9
  while True:
    got = source.poll()
    for f in got:
      k += 1
      t_end = t_end if t_end is not None else f["t"] + a.seconds
      if k % every:
        continue
      scene.pose(f)
      r.update_scene(scene.d, cam, opt)
      scene.decorate(r.scene)
      img = Image.fromarray(r.render())
      ImageDraw.Draw(img).multiline_text((10, 8), scene.text, fill=(255, 255, 255))
      frames.append(np.asarray(img))
      if f["t"] >= t_end:
        break
    if (t_end is not None and frames and got and got[-1]["t"] >= t_end) or (a.replay and source.done()):
      break
    if not got:
      time.sleep(0.01)
  mediapy.write_video(a.save, frames, fps=20.0 / every)
  print(f"wrote {a.save} ({len(frames)} frames)")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  src = ap.add_mutually_exclusive_group(required=True)
  src.add_argument("--live", metavar="ENDPOINT", help="the policy server's --viz-pub, e.g. tcp://127.0.0.1:5556")
  src.add_argument("--sim", metavar="POLICY", help="run this policy checkpoint in simulation")
  src.add_argument("--replay", metavar="NPZ", help="a policy_server.py --record file")
  ap.add_argument("--estimator", default=None, help="--sim: estimator .pt (default: next to the policy)")
  ap.add_argument("--no-kicks", action="store_true", help="--sim: no kicks")
  ap.add_argument("--displaced", type=float, default=0.25, help="--sim: share of episodes starting displaced")
  ap.add_argument("--seed", type=int, default=3)
  ap.add_argument("--speed", type=float, default=1.0, help="--replay: playback speed")
  ap.add_argument("--fps", type=float, default=20.0)
  ap.add_argument("--save", default=None, help="write a video here instead of opening a window")
  ap.add_argument("--seconds", type=float, default=30.0, help="with --save: length")
  a = ap.parse_args()
  os.environ["MUJOCO_GL"] = "egl" if a.save else "glfw"  # a window needs GLFW; a video renders offscreen
  scene = Scene()
  source = make_source(a)
  (run_save if a.save else run_window)(a, scene, source)
  return 0


if __name__ == "__main__":
  sys.exit(main())
