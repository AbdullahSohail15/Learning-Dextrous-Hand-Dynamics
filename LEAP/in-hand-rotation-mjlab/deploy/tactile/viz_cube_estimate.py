"""Show the cube state estimated from touch (+ joints), live next to the tactile policy, in simulation or from a recording.

  # on the robot: the policy server publishes every step (deploy/policy_server.py, estimator next to the checkpoint)
  uv run --with pyzmq python deploy/tactile/viz_cube_estimate.py --live tcp://127.0.0.1:5556
  # in simulation, with the true cube for comparison (training randomization, kicks, displaced starts)
  MUJOCO_GL=egl uv run python deploy/tactile/viz_cube_estimate.py --sim <run>/model_3999.pt
  # a recorded run (policy_server.py --record)
  uv run python deploy/tactile/viz_cube_estimate.py --replay outputs/real/tac3d_run1.npz
  # any of them to a video instead of a window: --save out.mp4 --seconds 30

Window: top view of the hand (finger links from the measured joint angles, the four gel pads coloured by force, the
force on each pad as an arrow), the estimated 6 cm cube (shaded; fainter when the yaw is uncertain), the true cube
(dashed, simulation only) and HOME with its 2 cm working circle; time plots of the cube's distance from HOME, its
accumulated rotation (from the 90-deg-periodic yaw estimate, unwrapped; held while the yaw confidence is < 0.5)
and tilt; a bar per pad force.
The estimator: world_model/cube_estimator.py, trained by scripts/tactile/train_cube_estimator.py.
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
HOME = np.array([-0.0118, 0.0375, 0.262])  # env frame (leap_right_tactile/env_cfgs.py)
CUBE = 0.06
FINGERS = ("index", "middle", "ring", "thumb")
TAC = ("if", "mf", "rf", "th")
CHAINS = {"if": ("if_bs", "if_px", "if_md", "if_ds", "if_tac"),
          "mf": ("mf_bs", "mf_px", "mf_md", "mf_ds", "mf_tac"),
          "rf": ("rf_bs", "rf_px", "rf_md", "rf_ds", "rf_tac"),
          "th": ("th_mp", "th_bs", "th_px", "th_ds", "th_tac")}
PAD_APEX = np.array([0.001, 0.0, 0.011])  # gel apex in the sensor frame [m]
PALM_ENV = np.array([0.0, 0.0, 0.2])  # the palm body's position in the env frame


class HandFK:
  """Forward kinematics of the Tac3D right hand (CPU MuJoCo), in the env frame."""

  def __init__(self):
    import mujoco

    from in_hand_rotation_mjlab.robots.leap_hand.leap_right_constants import LEAP_COLLISION, get_spec
    from in_hand_rotation_mjlab.robots.leap_hand.tac3d_fingertip import Tac3dFingertipEditor

    spec = get_spec()
    LEAP_COLLISION.edit_spec(spec)
    Tac3dFingertipEditor().edit_spec(spec)
    self.mj = mujoco
    self.m = spec.compile()
    self.d = mujoco.MjData(self.m)
    mujoco.mj_kinematics(self.m, self.d)
    self.offset = PALM_ENV - self.d.xpos[self.m.body("palm").id]

  def __call__(self, q: np.ndarray, names: list[str]):
    for n, v in zip(names, q):
      self.d.qpos[self.m.jnt_qposadr[self.m.joint(n.split("/")[-1]).id]] = v
    self.mj.mj_kinematics(self.m, self.d)
    chains = {f: np.array([self.d.xpos[self.m.body(b).id] for b in c]) + self.offset for f, c in CHAINS.items()}
    R = {f: self.d.xmat[self.m.body(f + "_tac").id].reshape(3, 3).copy() for f in TAC}
    apex = {f: self.d.xpos[self.m.body(f + "_tac").id] + R[f] @ PAD_APEX + self.offset for f in TAC}
    return chains, R, apex


# ------------------------------------------------------------------------------------------------ sources
class LiveSource:
  def __init__(self, endpoint: str):
    import zmq

    self.zmq = zmq
    self.sock = zmq.Context.instance().socket(zmq.SUB)
    self.sock.setsockopt(zmq.SUBSCRIBE, b"")
    self.sock.setsockopt(zmq.RCVHWM, 1000)
    self.sock.connect(endpoint)
    print(f"listening for the policy server on {endpoint} (start the policy if nothing shows)", flush=True)

  def poll(self) -> list[dict]:
    out = []
    while True:
      try:
        m = self.sock.recv_json(flags=self.zmq.NOBLOCK)
      except self.zmq.Again:
        return out
      f = {"t": m["t"], "q": np.asarray(m["q"]), "names": m["joint_names"], "episode": m.get("episode", 0),
           "touch": None if m.get("touch") is None else np.asarray(m["touch"]).reshape(4, 3)}
      if "est" in m:
        f["est"] = {k: np.asarray(v) for k, v in m["est"].items()}
      out.append(f)


class ReplaySource:
  def __init__(self, path: str, speed: float = 1.0):
    r = np.load(path, allow_pickle=True)
    self.r, self.n, self.i, self.speed = r, len(r["t"]), 0, speed
    self.names = [str(x) for x in r["joint_names"]]
    self.t0_wall, self.t0 = time.time(), float(r["t"][0])
    if "est_pos" not in r.files:
      print("this recording has no estimates (no estimator was loaded); showing joints and touch only", flush=True)

  def poll(self) -> list[dict]:
    out, now = [], self.t0 + (time.time() - self.t0_wall) * self.speed
    r = self.r
    while self.i < self.n and float(r["t"][self.i]) <= now:
      i = self.i
      f = {"t": float(r["t"][i]), "q": r["q"][i], "names": self.names, "episode": int(r["episode"][i]),
           "touch": r["touch"][i].reshape(4, 3) if "touch" in r.files else None}
      if "est_pos" in r.files:
        f["est"] = {"pos": r["est_pos"][i], "yaw": r["est_yaw"][i], "yaw_conf": r["est_yaw_conf"][i],
                    "tilt": r["est_tilt"][i]}
      out.append(f)
      self.i += 1
    return out

  def done(self) -> bool:
    return self.i >= self.n


class SimSource:
  """The policy + estimator in the training env (one env), with the true cube state."""

  def __init__(self, policy_path: str, estimator_path: str | None, seed: int, kicks: bool, displaced: float,
               realtime: bool):
    import torch

    import in_hand_rotation_mjlab.tasks  # noqa: F401
    from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
    from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import leap_right_tactile_env_cfg
    from in_hand_rotation_mjlab.utils.rl import prepare_agent_cfg
    from in_hand_rotation_mjlab.world_model.cube_estimator import CubeEstimator
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab.utils.lab_api.math import yaw_quat
    from rsl_rl.runners import OnPolicyRunner

    task = "Mjlab-Leap-Right-Tac3D-HandCube-Rotate"
    self.torch, self.T, self.yaw_quat = torch, T, yaw_quat
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = leap_right_tactile_env_cfg(play=False, displaced_prob=displaced, push=kicks)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    cfg.episode_length_s = 60.0
    self.env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    self.wenv = RslRlVecEnvWrapper(self.env, clip_actions=load_rl_cfg(task).clip_actions)
    runner = OnPolicyRunner(self.wenv, prepare_agent_cfg(load_rl_cfg(task)), device=dev)
    runner.load(policy_path, map_location=dev)
    self.policy = runner.get_inference_policy(device=dev)
    est = estimator_path or os.path.join(os.path.dirname(os.path.abspath(policy_path)), "cube_estimator.pt")
    self.est = CubeEstimator.from_checkpoint(est, device=dev) if os.path.exists(est) else None
    if self.est is None:
      print(f"no estimator at {est}: showing the true cube only", flush=True)
    obs = self.wenv.get_observations()
    self.obs = obs[0] if isinstance(obs, tuple) else obs
    self.names = list(self.env.scene["robot"].joint_names)
    self.dt, self.realtime, self.t, self.ep = self.env.step_dt, realtime, 0.0, 0
    self.t_wall = time.time()

  def poll(self) -> list[dict]:
    torch, env = self.torch, self.env
    out = []
    n = 1 if not self.realtime else max(0, int((time.time() - self.t_wall) / self.dt) - int(self.t / self.dt))
    for _ in range(min(n, 4)):
      cube = env.scene["cube"]
      rel = (cube.data.root_link_pos_w - env.scene.env_origins)[0].cpu().numpy() - HOME
      qy = self.yaw_quat(cube.data.root_link_quat_w)[0]
      f = {"t": self.t, "q": env.scene["robot"].data.joint_pos[0].cpu().numpy(), "names": self.names,
           "episode": self.ep, "touch": self.T.update_readings(env).f_true[0].cpu().numpy(),
           "truth": {"pos": rel, "yaw": float(2 * torch.atan2(qy[3], qy[0])), "tilt": float(self.T.cube_tilt(env)[0]),
                     "quat": cube.data.root_link_quat_w[0].cpu().numpy()}}
      if self.est is not None:
        f["est"] = {k: v.reshape(-1).cpu().numpy() for k, v in self.est.estimate(self.obs["actor"]).items()}
      out.append(f)
      with torch.no_grad():
        self.obs, _, done, _ = self.wenv.step(self.policy(self.obs))
      self.ep += int(bool(done[0]))
      self.t += self.dt
    return out


# ------------------------------------------------------------------------------------------------ drawing
def cube_corners(xy: np.ndarray, yaw: float) -> np.ndarray:
  c, s, h = math.cos(yaw), math.sin(yaw), CUBE / 2
  pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h], [-h, -h]])
  return (pts @ np.array([[c, s], [-s, c]])) + xy


class Viewer:
  def __init__(self, window_s: float = 20.0, show: bool = True):
    import matplotlib

    if not show:
      matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    self.plt = plt
    self.fk = HandFK()
    self.win = window_s
    self.fig = plt.figure(figsize=(13, 7.2))
    gs = self.fig.add_gridspec(4, 2, width_ratios=(1.25, 1), hspace=0.55, wspace=0.18)
    self.ax = self.fig.add_subplot(gs[:, 0])
    self.ax_d = self.fig.add_subplot(gs[0, 1])
    self.ax_y = self.fig.add_subplot(gs[1, 1])
    self.ax_t = self.fig.add_subplot(gs[2, 1])
    self.ax_f = self.fig.add_subplot(gs[3, 1])
    self.hist = collections.deque(maxlen=4000)
    self.yaw_acc = {"est": None, "truth": None}
    self.prev = {"est": None, "truth": None}
    self.last = None
    self.ep = None

  def _unwrap(self, key: str, yaw: float, period: float) -> float:
    """Accumulated rotation [deg] from a yaw that is only known modulo ``period``."""
    if self.prev[key] is None:
      self.prev[key], self.yaw_acc[key] = yaw, 0.0
    d = (yaw - self.prev[key] + period / 2) % period - period / 2
    self.prev[key] = yaw
    self.yaw_acc[key] += d
    return math.degrees(self.yaw_acc[key])

  def add(self, f: dict) -> None:
    if self.ep is not None and f.get("episode") != self.ep:  # a new episode: restart the rotation count
      self.prev = {"est": None, "truth": None}
      self.hist.append(None)
    self.ep = f.get("episode")
    row = {"t": f["t"]}
    if "est" in f:
      e = f["est"]
      row["d_est"] = 1000 * float(np.linalg.norm(e["pos"]))
      if float(np.ravel(e["yaw_conf"])[0]) >= 0.5:  # count rotation only while the yaw estimate is confident
        row["y_est"] = self._unwrap("est", float(np.ravel(e["yaw"])[0]), math.pi / 2)
      elif self.prev["est"] is not None:
        row["y_est"] = math.degrees(self.yaw_acc["est"])
      row["t_est"] = math.degrees(float(np.ravel(e["tilt"])[0]))
    if "truth" in f:
      tr = f["truth"]
      row["d_tr"] = 1000 * float(np.linalg.norm(tr["pos"]))
      row["y_tr"] = self._unwrap("truth", tr["yaw"], 2 * math.pi)
      row["t_tr"] = math.degrees(tr["tilt"])
    self.hist.append(row)
    self.last = f

  def draw(self) -> None:
    f = self.last
    if f is None:
      return
    ax = self.ax
    ax.clear()
    chains, R, apex = self.fk(f["q"], f["names"])
    cm = lambda p: (np.asarray(p)[..., :2] - HOME[:2]) * 100  # noqa: E731  env xy -> cm from HOME
    for k, c in chains.items():
      xy = cm(c)
      ax.plot(xy[:, 0], xy[:, 1], "-o", color="0.35", lw=3, ms=4, zorder=4, alpha=0.8)
    base = np.array([cm(chains[k][0]) for k in ("th", "if", "mf", "rf")])  # the knuckles: a palm outline
    ax.plot(base[:, 0], base[:, 1], "-", color="0.6", lw=6, alpha=0.5, zorder=1)
    ax.add_patch(self.plt.Circle((0, 0), 2.0, fill=False, ls=":", color="tab:green", lw=1.5))
    ax.plot(0, 0, "+", color="tab:green", ms=12, mew=2)
    if "truth" in f:
      tr = f["truth"]
      p = cube_corners(tr["pos"][:2], tr["yaw"]) * 100
      ax.plot(p[:, 0], p[:, 1], "--", color="k", lw=1.5, label="true cube", zorder=4)
    if "est" in f:
      e = f["est"]
      conf = float(np.ravel(e["yaw_conf"])[0])
      p = cube_corners(np.ravel(e["pos"])[:2], float(np.ravel(e["yaw"])[0])) * 100
      ax.fill(p[:, 0], p[:, 1], color="tab:orange", alpha=0.15 + 0.45 * conf, zorder=3,
              label=f"estimated cube (yaw confidence {conf:.2f})")
      ax.plot(p[:, 0], p[:, 1], color="tab:orange", lw=1.5, zorder=3)
    F = f.get("touch")
    for i, k in enumerate(TAC):
      xy = cm(apex[k])
      fn = 0.0 if F is None else float(np.linalg.norm(F[i]))
      ax.scatter([xy[0]], [xy[1]], s=160, c=[[min(fn / 6.0, 1.0), 0.2, 1 - min(fn / 6.0, 1.0)]], zorder=5,
                 edgecolors="k")
      if F is not None and fn > 0.05:
        fw = R[k] @ F[i]  # force on the pad, world
        ax.arrow(xy[0], xy[1], fw[0], fw[1], width=0.12, color="tab:red", zorder=6, length_includes_head=True)
      ax.text(xy[0] + 0.6, xy[1] + 0.6, f"{FINGERS[i]}\n{fn:.1f} N", fontsize=8, zorder=7)
    ax.set_xlim(-9, 15)
    ax.set_ylim(-10, 10)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm from HOME]  (towards the fingertips)")
    ax.set_ylabel("y [cm]  (towards the ring finger)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    title = f"t = {f['t'] - (self.hist[0]['t'] if self.hist and self.hist[0] else 0):6.1f} s"
    if F is not None and not (np.linalg.norm(F, axis=1) > 0.05).any():
      title += "   (no pad in contact: the estimate is a guess)"
    elif "est" in f:
      e = f["est"]
      title += (f"   estimate: {1000 * np.linalg.norm(np.ravel(e['pos'])):4.1f} mm from HOME, "
                f"yaw {math.degrees(float(np.ravel(e['yaw'])[0])):+5.1f} deg (mod 90), "
                f"tilt {math.degrees(float(np.ravel(e['tilt'])[0])):4.1f} deg")
    ax.set_title(title + "\ntop view: arrows = force on each pad (1 cm per N)", fontsize=9)

    rows = [r for r in self.hist if r is not None and r["t"] >= f["t"] - self.win]
    t = np.array([r["t"] for r in rows]) - f["t"]
    for a, key, lab in ((self.ax_d, "d", "distance from HOME [mm]"), (self.ax_y, "y", "rotation [deg]"),
                        (self.ax_t, "t", "tilt [deg]")):
      a.clear()
      for suf, sty, name in (("_tr", "k--", "true"), ("_est", "-", "estimated")):
        v = [r.get(key + suf, np.nan) for r in rows]
        if np.isfinite(v).any():
          a.plot(t, v, sty, color=None if suf == "_tr" else "tab:orange", label=name, lw=1.5)
      if key == "d":
        a.axhline(20, color="tab:green", ls=":", lw=1)
      a.set_ylabel(lab, fontsize=8)
      a.set_xlim(-self.win, 0)
      a.grid(alpha=0.3)
      a.tick_params(labelsize=7)
    self.ax_d.legend(fontsize=7, loc="upper left")
    self.ax_f.clear()
    if F is not None:
      n = np.linalg.norm(F, axis=1)
      self.ax_f.bar(FINGERS, n, color="tab:blue", label="|F|")
      self.ax_f.bar(FINGERS, -F[:, 2], color="tab:cyan", width=0.4, label="pressing (-Fz)")
      self.ax_f.axhline(10, color="tab:red", lw=1, ls=":")
      self.ax_f.set_ylim(0, 12)
      self.ax_f.legend(fontsize=7, loc="upper right")
    self.ax_f.set_ylabel("pad force [N]", fontsize=8)
    self.ax_f.tick_params(labelsize=7)

  def frame(self) -> np.ndarray:
    self.fig.canvas.draw()
    return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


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
  ap.add_argument("--fps", type=float, default=10.0)
  ap.add_argument("--save", default=None, help="write a video here instead of opening a window")
  ap.add_argument("--seconds", type=float, default=30.0, help="with --save: length")
  a = ap.parse_args()
  sys.path.insert(0, os.path.join(REPO, "src"))

  save = a.save is not None
  viewer = Viewer(show=not save)
  if a.live:
    source = LiveSource(a.live)
  elif a.replay:
    source = ReplaySource(a.replay, a.speed)
  else:
    source = SimSource(a.sim, a.estimator, a.seed, not a.no_kicks, a.displaced, realtime=not save)

  if save:  # offline: every frame at the control rate, written at real time speed
    import mediapy

    frames, every, k = [], max(1, int(round(20.0 / a.fps))), 0
    if a.replay:
      source.speed = 1e9
    t_end = None
    while True:
      got = source.poll()
      for f in got:
        viewer.add(f)
        k += 1
        if k % every == 0:
          viewer.draw()
          frames.append(viewer.frame())
        t_end = t_end if t_end is not None else f["t"] + a.seconds
      if (t_end is not None and viewer.last["t"] >= t_end) or (a.replay and source.done()) or (a.live and not got and
                                                                                                 len(frames) > 0 and False):
        break
      if a.live and not got:
        time.sleep(0.01)
    mediapy.write_video(a.save, frames, fps=20.0 / every)
    print(f"wrote {a.save} ({len(frames)} frames)")
    return 0

  plt = viewer.plt
  plt.ion()
  plt.show(block=False)
  period = 1.0 / a.fps
  while plt.fignum_exists(viewer.fig.number):
    t0 = time.time()
    for f in source.poll():
      viewer.add(f)
    viewer.draw()
    viewer.fig.canvas.draw_idle()
    viewer.fig.canvas.flush_events()
    if a.replay and source.done():
      print("end of recording", flush=True)
      plt.show(block=True)
      break
    time.sleep(max(0.0, period - (time.time() - t0)))
  return 0


if __name__ == "__main__":
  sys.exit(main())
