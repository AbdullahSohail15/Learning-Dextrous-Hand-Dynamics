"""Render env 0 of a live mjlab env (four views) to a PNG: ``render_env(env, path)``."""
from __future__ import annotations

import mujoco
import numpy as np


def render_env(env, path: str, env_id: int = 0, size=(480, 640), distance: float = 0.34) -> None:
  import PIL.Image

  m = env.sim.mj_model
  d = mujoco.MjData(m)
  d.qpos[:] = env.sim.data.qpos[env_id].cpu().numpy()
  d.qvel[:] = 0
  if m.nmocap:  # the fixed-base hand is a mocap body: its per-env pose is not in qpos
    d.mocap_pos[:] = env.sim.data.mocap_pos[env_id].cpu().numpy()
    d.mocap_quat[:] = env.sim.data.mocap_quat[env_id].cpu().numpy()
  mujoco.mj_forward(m, d)
  look = d.xpos[m.body("cube/cube").id].copy() if m.nbody > 1 else np.zeros(3)
  r = mujoco.Renderer(m, *size)
  opt = mujoco.MjvOption()
  imgs = []
  for az, el in ((150, -30), (240, -30), (330, -30), (90, -89)):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = distance, az, el
    r.update_scene(d, cam, opt)
    imgs.append(r.render())
  img = np.concatenate([np.concatenate(imgs[:2], 1), np.concatenate(imgs[2:], 1)], 0)
  PIL.Image.fromarray(img).save(path)
  r.close()
