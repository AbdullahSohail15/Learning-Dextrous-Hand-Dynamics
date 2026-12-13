"""Evaluate / film the blind Tac3D right-hand yaw policy (``Mjlab-Leap-Right-Tac3D-HandCube-Rotate``).

Evaluation (``--eval``): training randomization on (plant, friction, mass, sensor model), deterministic policy, no
timeouts, three scenarios of ``--envs`` envs x ``--seconds`` s:
  nominal    starts from recorded holds, no disturbances;
  pushes     the cube is kicked at 0.1-0.25 m/s every 4-8 s;
  displaced  every episode starts with the cube 1-3 cm from HOME and the hand open (recovery).
Metrics: counter-clockwise yaw rate (rad/s, reset steps excluded), drops per env-minute (cube fell below the palm or
went > 6 cm from HOME), time share within 2 cm of HOME, mean distance from HOME, pad force p99, housing contact
share; for ``displaced`` the time until the cube is first back within 1 cm of HOME.

Video (``--video``): one env, oblique + top views, a force bar per sensor pad, a few clips (a hold start, a
displaced start, pushes) back to back.

  MUJOCO_GL=egl uv run python scripts/tactile/eval_tactile_yaw.py --policy <model_3999.pt> --eval --video \
      --out outputs/policy_eval/tac3d_ppo
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

import in_hand_rotation_mjlab.tasks  # noqa: F401
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOME, leap_right_tactile_env_cfg
from in_hand_rotation_mjlab.utils.rl import prepare_agent_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.lab_api.math import wrap_to_pi, yaw_quat

TASK = "Mjlab-Leap-Right-Tac3D-HandCube-Rotate"
SCENARIOS = {
  "nominal": dict(displaced_prob=0.0, push=False),
  "pushes": dict(displaced_prob=0.0, push=True),
  "displaced": dict(displaced_prob=1.0, push=False),
}
FINGER_LABELS = ("index", "middle", "ring", "thumb")  # T.TAC_FINGERS order (if, mf, rf, th)


def make_env(scenario: str, n: int, seconds: float, seed: int, dev: str):
  cfg = leap_right_tactile_env_cfg(play=False, **SCENARIOS[scenario])
  cfg.scene.num_envs = n
  cfg.seed = seed
  cfg.episode_length_s = seconds + 5.0
  cfg.curriculum = {}  # the final penalty weights do not matter for acting; keep the eval independent of them
  env = ManagerBasedRlEnv(cfg=cfg, device=dev)
  wenv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
  return env, wenv


def load_policy(path: str, wenv, dev: str):
  from rsl_rl.runners import OnPolicyRunner

  runner = OnPolicyRunner(wenv, prepare_agent_cfg(load_rl_cfg(TASK)), device=dev)
  runner.load(path, map_location=dev)
  return runner.get_inference_policy(device=dev)


def cube_yaw(env):
  q = yaw_quat(env.scene["cube"].data.root_link_quat_w)
  return 2.0 * torch.atan2(q[:, 3], q[:, 0])


def evaluate(policy_path: str, scenario: str, n: int, seconds: float, seed: int, dev: str) -> dict:
  env, wenv = make_env(scenario, n, seconds, seed, dev)
  policy = load_policy(policy_path, wenv, dev)
  obs = wenv.get_observations()
  obs = obs[0] if isinstance(obs, tuple) else obs
  steps, dt = int(round(seconds / env.step_dt)), env.step_dt
  home = torch.tensor(HOME, device=dev)
  prev = cube_yaw(env).clone()
  yaw_sum = 0.0
  drops = torch.zeros(n, device=dev)
  near = dist_sum = shell_sum = 0.0
  pad_samples = []
  back = torch.full((n,), float("nan"), device=dev)  # first time within 1 cm of HOME, first episode only
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  d0 = T.cube_home_distance(env, HOME).clone()
  t0 = time.time()
  with torch.no_grad():
    for t in range(steps):
      obs, _, done, _ = wenv.step(policy(obs))
      done = done.bool()
      yaw = cube_yaw(env)
      dyaw = torch.where(done, torch.zeros_like(yaw), wrap_to_pi(yaw - prev))
      prev = yaw.clone()
      yaw_sum += float(dyaw.mean())
      drops += (env.reset_terminated.bool() & done).float()
      dist = T.cube_home_distance(env, HOME)
      near += float((dist < 0.02).float().mean())
      dist_sum += float(dist.mean())
      st = T.update_readings(env)
      pad_samples.append(st.f_true.norm(dim=-1).flatten()[torch.randperm(n * 4, device=dev)[:256]].cpu())
      shell = env.scene.sensors[T.SHELL_SENSOR].data.force.norm(dim=-1).amax(-1)
      shell_sum += float((shell > 0.3).float().mean())
      alive &= ~done
      hit = alive & torch.isnan(back) & (dist < 0.01)
      back[hit] = (t + 1) * dt
  pads = torch.cat(pad_samples)
  res = dict(
    scenario=scenario, envs=n, seconds=seconds,
    yaw_rate_ccw=yaw_sum / steps / dt,
    drops_per_env_min=float(drops.sum()) / n / (seconds / 60.0),
    share_envs_dropped=float((drops > 0).float().mean()),
    time_within_2cm=near / steps,
    mean_home_distance_m=dist_sum / steps,
    pad_force_p50_N=float(pads[pads > 0.05].median()) if (pads > 0.05).any() else 0.0,
    pad_force_p99_N=float(torch.quantile(pads, 0.99)),
    housing_contact_share=shell_sum / steps,
    eval_seconds=time.time() - t0,
  )
  if scenario == "displaced":
    ok = ~torch.isnan(back)
    res.update(start_distance_mean_m=float(d0.mean()),
               recovered_within_1cm=float(ok.float().mean()),
               recovery_time_median_s=float(back[ok].median()) if ok.any() else None,
               recovered_within_3s=float((ok & (back <= 3.0)).float().mean()))
  env.close()
  return res


# ---------------------------------------------------------------- video
def _overlay(img: np.ndarray, title: str, t: float, yaw_turned: float, dist: float, forces: np.ndarray) -> np.ndarray:
  im = Image.fromarray(img)
  dr = ImageDraw.Draw(im)
  dr.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
  dr.text((8, 6), f"{title}   t = {t:5.1f} s   cube turned {np.degrees(yaw_turned):6.0f} deg   "
                  f"distance from home {1000 * dist:4.1f} mm", fill=(255, 255, 255))
  # pad force bars (bottom left); the sensors' 10 N rating marked
  x0, y0, w, hmax, fmax = 10, im.height - 12, 34, 110, 12.0
  dr.rectangle([x0 - 6, y0 - hmax - 30, x0 + 4 * (w + 10), y0 + 8], fill=(0, 0, 0))
  dr.text((x0, y0 - hmax - 26), "pad force (N)", fill=(255, 255, 255))
  y10 = y0 - hmax * 10 / fmax
  for i, (lab, f) in enumerate(zip(FINGER_LABELS, forces)):
    x = x0 + i * (w + 10)
    h = hmax * min(f, fmax) / fmax
    dr.rectangle([x, y0 - h, x + w, y0], fill=(80, 200, 120) if f < 6 else (230, 160, 40) if f < 10 else (230, 60, 60))
    dr.text((x, y0 - h - 12), f"{f:.1f}", fill=(255, 255, 255))
    dr.text((x, y0 + 0), lab[:5], fill=(200, 200, 200))
  dr.line([x0 - 4, y10, x0 + 4 * (w + 10) - 6, y10], fill=(230, 60, 60), width=1)
  return np.asarray(im)


def film(policy_path: str, out: Path, seed: int, dev: str, size: int = 480):
  import mediapy

  clips = [("start from a grasp", "nominal", 20.0, seed), ("cube displaced, hand open: recover", "displaced", 15.0, seed + 1),
           ("cube kicked every 4-8 s", "pushes", 25.0, seed + 2)]
  frames, fps = [], None
  for title, scenario, seconds, s in clips:
    env, wenv = make_env(scenario, 1, seconds, s, dev)
    policy = load_policy(policy_path, wenv, dev)
    fps = fps or int(round(1.0 / env.step_dt))
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, size, size)
    opt = mujoco.MjvOption()
    cube_body = m.body("cube/cube").id
    cams = []
    for az, el, dist in ((200, -35, 0.36), (90, -89, 0.40)):
      c = mujoco.MjvCamera()
      c.azimuth, c.elevation, c.distance = az, el, dist
      cams.append(c)
    obs = wenv.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    prev = cube_yaw(env).clone()
    turned = 0.0
    steps = int(round(seconds / env.step_dt))
    look = None
    with torch.no_grad():
      for t in range(steps):
        obs, _, done, _ = wenv.step(policy(obs))
        yaw = cube_yaw(env)
        turned = 0.0 if bool(done[0]) else turned + float(wrap_to_pi(yaw - prev)[0])
        prev = yaw.clone()
        d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        if m.nmocap:
          d.mocap_pos[:] = env.sim.data.mocap_pos[0].cpu().numpy()
          d.mocap_quat[:] = env.sim.data.mocap_quat[0].cpu().numpy()
        mujoco.mj_forward(m, d)
        if look is None:  # fixed look-at (HOME), so cube motion relative to the hand is visible
          look = d.xpos[cube_body].copy()
        views = []
        for c in cams:
          c.lookat[:] = look
          ren.update_scene(d, c, opt)
          views.append(ren.render())
        img = np.concatenate(views, 1)
        f = T.update_readings(env).f_true[0].norm(dim=-1).cpu().numpy()
        frames.append(_overlay(img, title, (t + 1) * env.step_dt, turned,
                               float(T.cube_home_distance(env, HOME)[0]), f))
    ren.close()
    env.close()
  out.parent.mkdir(parents=True, exist_ok=True)
  mediapy.write_video(str(out), frames, fps=fps)
  idx = np.linspace(0, len(frames) - 1, 6).astype(int)
  Image.fromarray(np.concatenate([np.concatenate([frames[i] for i in idx[:3]], 1),
                                  np.concatenate([frames[i] for i in idx[3:]], 1)], 0)).save(out.with_suffix(".png"))
  print(f"[video] {out} ({len(frames)} frames at {fps} fps) + {out.with_suffix('.png')}")


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--policy", required=True)
  ap.add_argument("--eval", action="store_true")
  ap.add_argument("--video", action="store_true")
  ap.add_argument("--envs", type=int, default=512)
  ap.add_argument("--seconds", type=float, default=40.0)
  ap.add_argument("--seed", type=int, default=123)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", required=True, help="output prefix: <out>.json, <out>.mp4, <out>.png")
  a = ap.parse_args()
  out = Path(a.out)
  if a.eval:
    res = {s: evaluate(a.policy, s, a.envs, a.seconds, a.seed, a.device) for s in SCENARIOS}
    res["policy"] = a.policy
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    for s in SCENARIOS:
      r = res[s]
      extra = (f", recovered {100 * r['recovered_within_1cm']:.0f}% (median {r['recovery_time_median_s']} s, "
               f"{100 * r['recovered_within_3s']:.0f}% within 3 s)") if s == "displaced" else ""
      print(f"[eval] {s:9s}: yaw {r['yaw_rate_ccw']:.3f} rad/s, drops/env-min {r['drops_per_env_min']:.3f} "
            f"({100 * r['share_envs_dropped']:.1f}% of envs), within 2 cm {100 * r['time_within_2cm']:.0f}%, "
            f"dist {1000 * r['mean_home_distance_m']:.1f} mm, pad p50/p99 {r['pad_force_p50_N']:.1f}/"
            f"{r['pad_force_p99_N']:.1f} N, housing {100 * r['housing_contact_share']:.1f}%{extra}")
  if a.video:
    film(a.policy, out.with_suffix(".mp4"), a.seed, a.device)


if __name__ == "__main__":
  main()
