"""Blind (joints + touch) cube yaw rotation on the right LEAP hand with Tac3D-DL1 fingertips: the MDP terms.

The robot model is ``robots/leap_hand/tac3d_fingertip.py`` (one Tac3D-DL1 module per finger, the gel pad the only
sensing surface); the env config is ``config/leap_right_tactile``. Terms here:

Tactile observation (``tactile_obs``), what Tac3D-Core streams per sensor (``3D_ResultantForce``, measured on the real
sensors on 2026-11-25, deploy/tactile): the net force of the cube on the pad, in the sensor frame (x along the finger,
z out of the pad, so pressing reads Fz < 0), with
  * exact zeros until the contact is detected (``threshold`` 0.05-0.25 N per sensor; the real smallest reading was
    0.05 N and light taps read 0.2-0.8 N),
  * only contacts on the 20 x 20 mm marker area counting (a 3 mm roll-off around it; the housing reads nothing),
  * per-episode per-axis gain (calibration and mounting, +-15 %), an offset while in contact (+-0.05 N),
  * white noise while in contact (sigma 0.01 / 0.01 / 0.03 N, x 0.5-2 per sensor: datasheets 0.002-0.5 N),
  * saturation at 20 N (the sensor's maximum), and rarely a dead sensor (reads 0: a stalled camera stream),
  * 1-2 control steps of latency (the observation term's delay: 30 Hz frames + reconstruction + UDP).
It is scaled by ``scale`` (per N) for the policy.

Rewards are the yaw task's (``hand_cube_env_cfg``), anchored to a fixed HOME position on the palm instead of the
episode start, so the policy is paid for turning the cube only while it is in the hand's manipulable region and for
bringing it back when it drifts or is pushed out (``cube_home_distance``, ``yaw_rate_home_gated``); plus touch-specific
terms: pad force above the sensor's comfort range, cube contact on the unsensed housings, and the number of pads in
contact (a blind policy needs contact to know where the cube is).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_apply, quat_mul, sample_uniform, wrap_to_pi, yaw_quat

from in_hand_rotation_mjlab.robots.leap_hand.tac3d_fingertip import TAC_FINGERS

PAD_SENSOR = "tac_pad_contact"  # each finger's gel pad <-> cube (net force + force-weighted position)
NONPAD_SENSOR = "tac_nonpad_contact"  # every other hand geom (sensor housings, links, palm) <-> cube
SHELL_SENSOR = "tac_shell_contact"  # the sensor housings alone <-> cube

#: the marker area in the sensor frame [m]: x -9..11 mm, y +-10 mm (live sensors), +0.5 mm, then a 3 mm roll-off
AREA_X = (-0.0095, 0.0115)
AREA_Y = 0.0105
AREA_ROLLOFF = 0.003
#: mjlab's net contact force is the force the pad exerts on the cube (pointing out of the pad); -1 turns it into
#: what the real sensor reports, the force on the pad (pressing -> Fz < 0; checked on recorded holds, 2026-11-25).
FORCE_SIGN = -1.0
F_MAX = 20.0  # N, the sensor's maximum resultant
#: contact threshold without randomization (play / deployment): the real sensors' smallest non-zero reading
PLAY_THRESHOLD = 0.05


def tactile_finish(f: torch.Tensor, scale: float, clip: float) -> torch.Tensor:
  """Saturate each resultant at ``F_MAX``, scale and clip: (..., 4, 3) N -> (..., 12). Shared with deploy/policy.py."""
  n = f.norm(dim=-1, keepdim=True)
  f = f * (F_MAX / n.clamp(min=F_MAX))
  return (f * scale).clamp(-clip, clip).reshape(*f.shape[:-2], -1)


def tactile_deterministic(f: torch.Tensor, scale: float, clip: float) -> torch.Tensor:
  """The play-mode observation of forces ``f`` (..., 4, 3) [N, sensor frames]: what deployment feeds the policy."""
  f = torch.where((f.norm(dim=-1) >= PLAY_THRESHOLD)[..., None], f, torch.zeros_like(f))
  return tactile_finish(f, scale, clip)


class TactileState:
  """Per-env sensor randomization and the per-step pad readings (computed once per step, shared by terms)."""

  def __init__(self, env):
    B, dev = env.num_envs, env.device
    self.gain = torch.ones(B, 4, 3, device=dev)
    self.bias = torch.zeros(B, 4, 3, device=dev)
    self.threshold = torch.full((B, 4), 0.1, device=dev)
    self.noise = torch.ones(B, 4, device=dev)
    self.alive = torch.ones(B, 4, device=dev)
    robot = env.scene["robot"]
    names = list(robot.body_names)
    self.body_ids = torch.tensor([names.index(f"{f}_tac") for f in TAC_FINGERS], device=dev)
    self.body_ids_global = robot.indexing.body_ids[self.body_ids].to(dev).long()
    self.step = -1
    self.f_true = torch.zeros(B, 4, 3, device=dev)  # sensor frame, N, gated by the marker area
    self.f_raw = torch.zeros(B, 4, 3, device=dev)  # sensor frame, N, whole pad
    self.pos = torch.zeros(B, 4, 3, device=dev)  # contact position, sensor frame, m
    self.found = torch.zeros(B, 4, dtype=torch.bool, device=dev)


def tac(env) -> TactileState:
  st = getattr(env, "_tac", None)
  if st is None:
    st = env._tac = TactileState(env)
  return st


def _finger_index(sensor) -> torch.Tensor:
  idx = getattr(sensor, "_tac_finger_idx", None)
  if idx is None:
    out = []
    for n in sensor.primary_names:
      leaf = n.split("/")[-1]
      out.append(TAC_FINGERS.index(leaf.split("_")[0]))
    idx = sensor._tac_finger_idx = torch.tensor(out, dtype=torch.long)
  return idx


def _pad_world(env):
  """(B, 4, 3) net force and (B, 4, 3) force-weighted position of each finger's pad contacts with the cube, world."""
  s = env.scene.sensors[PAD_SENSOR]
  F, P = s.data.force, s.data.pos
  idx = _finger_index(s).to(F.device)
  B = F.shape[0]
  Fo = torch.zeros(B, 4, 3, device=F.device).index_add_(1, idx, F)
  w = F.norm(dim=-1, keepdim=True)
  num = torch.zeros(B, 4, 3, device=F.device).index_add_(1, idx, w * P)
  den = torch.zeros(B, 4, 1, device=F.device).index_add_(1, idx, w)
  return Fo, num / den.clamp(min=1e-9)


def update_readings(env) -> TactileState:
  """Pad forces in the sensor frames, refreshed once per control step."""
  st = tac(env)
  step = int(env.common_step_counter)
  if st.step == step:
    return st
  st.step = step
  Fw, Pw = _pad_world(env)
  xmat = env.sim.data.xmat[:, st.body_ids_global].reshape(-1, 4, 3, 3)  # sensor -> world
  xpos = env.sim.data.xpos[:, st.body_ids_global]
  F = FORCE_SIGN * torch.einsum("bkji,bkj->bki", xmat, Fw)
  P = torch.einsum("bkji,bkj->bki", xmat, Pw - xpos)
  out_x = torch.maximum(AREA_X[0] - P[..., 0], P[..., 0] - AREA_X[1]).clamp(min=0)
  out_y = (P[..., 1].abs() - AREA_Y).clamp(min=0)
  gate = (1.0 - torch.maximum(out_x, out_y) / AREA_ROLLOFF).clamp(0.0, 1.0)
  st.f_raw = F
  st.f_true = F * gate[..., None]
  st.pos = P
  st.found = Fw.norm(dim=-1) > 1e-6
  return st


# --------------------------------------------------------------------------------------------------------------------
# observations

def tactile_obs(env, scale: float = 0.2, clip: float = 4.0, noise_sigma: tuple[float, float, float] = (0.01, 0.01, 0.03),
                randomize: bool = True) -> torch.Tensor:
  """(B, 12) what the four Tac3D sensors report (index, middle, ring, thumb x Fx Fy Fz), x ``scale`` per N."""
  st = update_readings(env)
  f = st.f_true
  if randomize:
    on = (f.norm(dim=-1) >= st.threshold)[..., None]
    sig = torch.tensor(noise_sigma, device=f.device) * st.noise[..., None]
    f = f * st.gain + on * (st.bias + sig * torch.randn_like(f))
    f = torch.where(on, f, torch.zeros_like(f)) * st.alive[..., None]
    return tactile_finish(f, scale, clip)
  return tactile_deterministic(f, scale, clip)


def tactile_true(env, scale: float = 0.2) -> torch.Tensor:
  """(B, 12) the noiseless pad forces (critic)."""
  return (update_readings(env).f_true * scale).reshape(env.num_envs, -1)


def tactile_contact_pos(env) -> torch.Tensor:
  """(B, 8) each pad's contact position (x, y in the sensor frame, cm; 0 where untouched) (critic)."""
  st = update_readings(env)
  p = torch.where(st.found[..., None], st.pos[..., :2], torch.zeros_like(st.pos[..., :2]))
  return (p * 100.0).reshape(env.num_envs, -1)


def cube_home_offset(env, home: tuple[float, float, float]) -> torch.Tensor:
  """(B, 3) the cube's position minus HOME, env frame (critic)."""
  cube = env.scene["cube"]
  return cube.data.root_link_pos_w - env.scene.env_origins - torch.tensor(home, device=env.device)


def cube_yaw_sincos4(env) -> torch.Tensor:
  """(B, 2) sin / cos of 4 x the cube's yaw (the cube's 90 deg symmetry) (critic)."""
  q = env.scene["cube"].data.root_link_quat_w
  yaw = 2.0 * torch.atan2(yaw_quat(q)[:, 3], yaw_quat(q)[:, 0])
  return torch.stack([torch.sin(4 * yaw), torch.cos(4 * yaw)], -1)


# --------------------------------------------------------------------------------------------------------------------
# geometry helpers

def cube_home_distance(env, home: tuple[float, float, float]) -> torch.Tensor:
  return cube_home_offset(env, home).norm(dim=-1)


def cube_tilt(env) -> torch.Tensor:
  """Angle between world up and the cube's nearest face normal (0 when it rests flat on any face)."""
  q = env.scene["cube"].data.root_link_quat_w
  B = q.shape[0]
  up = torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(B, 3)
  axes = torch.stack([quat_apply(q, torch.eye(3, device=q.device)[i].expand(B, 3)) for i in range(3)], 1)
  c = (axes @ up[..., None]).squeeze(-1).abs().amax(-1).clamp(max=1.0)
  return torch.acos(c)


# --------------------------------------------------------------------------------------------------------------------
# rewards

class yaw_rate_home_gated:
  """Clipped world-yaw rate of the cube (mean of the last ``history_steps`` differences), x ``outside_factor`` when the
  cube is farther than ``pos_threshold`` from HOME or tilted more than ``tilt_threshold`` off a flat face.
  ``negate``: True pays clockwise (seen from above) rotation."""

  def __init__(self, cfg, env):
    self.H = int(cfg.params.get("history_steps", 4))
    self.prev = torch.zeros(env.num_envs, device=env.device)
    self.hist = torch.zeros(env.num_envs, self.H, device=env.device)
    self.ptr = 0
    self.n = torch.zeros(env.num_envs, device=env.device)

  def _yaw(self, env):
    q = yaw_quat(env.scene["cube"].data.root_link_quat_w)
    return 2.0 * torch.atan2(q[:, 3], q[:, 0])

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.hist[ids] = 0.0
    self.n[ids] = 0.0

  def __call__(self, env, home, history_steps: int = 4, clip: float = 0.25, negate: bool = False,
               pos_threshold: float = 0.02, tilt_threshold: float = 0.35, outside_factor: float = 0.1):
    yaw = self._yaw(env)
    first = env.episode_length_buf <= 1
    self.prev = torch.where(first, yaw, self.prev)
    d = wrap_to_pi(yaw - self.prev)
    self.prev = yaw
    self.hist[:, self.ptr % self.H] = torch.where(first, torch.zeros_like(d), d)
    self.ptr += 1
    self.n = torch.where(first, torch.zeros_like(self.n), (self.n + 1).clamp(max=self.H))
    rate = self.hist.sum(-1) / self.n.clamp(min=1) / env.step_dt
    if negate:
      rate = -rate
    r = rate.clamp(-clip, clip)
    inside = (cube_home_distance(env, home) <= pos_threshold) & (cube_tilt(env) <= tilt_threshold)
    return r * torch.where(inside, torch.ones_like(r), torch.full_like(r, outside_factor))


def home_distance_penalty(env, home, margin: float = 0.0, power: int = 1):
  """(distance from HOME - margin)_+ ^ power."""
  return (cube_home_distance(env, home) - margin).clamp(min=0).pow(power)


def pad_force_excess(env, free: float = 6.0, cap: float = 10.0):
  """Sum over pads of the resultant pad force above ``free`` N (capped): the sensors are rated for 10 N."""
  st = update_readings(env)
  return (st.f_raw.norm(dim=-1) - free).clamp(0.0, cap).sum(-1)


def shell_contact(env, f_min: float = 0.3):
  """[the cube presses an (unsensed) sensor housing harder than ``f_min`` N]."""
  F = env.scene.sensors[SHELL_SENSOR].data.force
  return (F.norm(dim=-1).amax(-1) > f_min).float()


def pads_in_contact(env, f_min: float = 0.2, n_max: int = 3):
  """min(number of pads sensing > ``f_min`` N, n_max) / n_max."""
  st = update_readings(env)
  n = (st.f_true.norm(dim=-1) > f_min).float().sum(-1)
  return n.clamp(max=n_max) / n_max


def pads_in_contact_home_gated(env, home, f_min: float = 0.2, n_max: int = 3, pos_threshold: float = 0.02,
                               outside_factor: float = 0.1):
  """``pads_in_contact``, paid in full only while the cube is within ``pos_threshold`` of HOME (``outside_factor``
  of it beyond): gripping the cube off-centre should not pay as well as gripping it where it can be turned."""
  r = pads_in_contact(env, f_min, n_max)
  inside = cube_home_distance(env, home) <= pos_threshold
  return torch.where(inside, r, r * outside_factor)


def home_approach_speed(env, home, min_distance: float = 0.005, clip: float = 0.1):
  """Horizontal speed [m/s] at which the cube moves towards HOME (negative when moving away), clipped to +-``clip``;
  0 within ``min_distance`` of HOME. Pays for bringing a displaced cube back, not just for being near HOME."""
  off = cube_home_offset(env, home)[:, :2]
  d = off.norm(dim=-1)
  v = env.scene["cube"].data.root_link_vel_w[:, :2]
  speed = (-(v * off).sum(-1) / d.clamp(min=1e-6)).clamp(-clip, clip)
  return torch.where(d > min_distance, speed, torch.zeros_like(speed))


def pad_force_max(env):
  """The largest pad resultant [N] (metric)."""
  return update_readings(env).f_raw.norm(dim=-1).amax(-1)


def cube_below(env, palm_top_z: float, depth: float):
  """[the cube's centre is more than ``depth`` below the palm top (env frame)]."""
  z = env.scene["cube"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return (z < palm_top_z - depth).float()


# --------------------------------------------------------------------------------------------------------------------
# terminations

def cube_far_from_home(env, home, max_distance: float):
  return cube_home_distance(env, home) > max_distance


def cube_dropped(env, palm_top_z: float, depth: float):
  return cube_below(env, palm_top_z, depth).bool()


# --------------------------------------------------------------------------------------------------------------------
# events

def reset_tactile_model(env, env_ids, gain: tuple[float, float] = (0.85, 1.15), bias: float = 0.05,
                        threshold: tuple[float, float] = (0.05, 0.25), noise: tuple[float, float] = (0.5, 2.0),
                        p_dead: float = 0.02):
  st = tac(env)
  ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  n, dev = len(ids), env.device
  st.gain[ids] = sample_uniform(gain[0], gain[1], (n, 4, 3), device=dev)
  st.bias[ids] = sample_uniform(-bias, bias, (n, 4, 3), device=dev)
  st.threshold[ids] = sample_uniform(threshold[0], threshold[1], (n, 4), device=dev)
  st.noise[ids] = sample_uniform(noise[0], noise[1], (n, 4), device=dev)
  st.alive[ids] = (torch.rand(n, 4, device=dev) >= p_dead).float()


def randomize_tac_friction(env, env_ids, pad_range: tuple[float, float], other_range: tuple[float, float]):
  """Sliding friction per surface class: the gel pads get one sample, every other hand geom (sensor housings, links,
  palm) and the cube another (MuJoCo takes the higher-priority geom's friction: pads 2 > housings 1 > links 0)."""
  import mujoco

  ids = getattr(env, "_tac_friction_ids", None)
  if ids is None:
    m = env.sim.mj_model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    hand = [i for i, n in enumerate(names) if n.startswith("robot/")]
    pads = [i for i in hand if n_is_pad(names[i])]
    other = [i for i in hand if i not in pads] + [i for i, n in enumerate(names) if n.startswith("cube/")]
    assert len(pads) == 4, pads
    ids = env._tac_friction_ids = (torch.tensor(pads, device=env.device), torch.tensor(other, device=env.device))
  pads, other = ids
  env_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  n = len(env_ids)
  env.sim.model.geom_friction[env_ids[:, None], other[None, :], 0] = sample_uniform(*other_range, (n, 1), device=env.device)
  env.sim.model.geom_friction[env_ids[:, None], pads[None, :], 0] = sample_uniform(*pad_range, (n, 1), device=env.device)


def n_is_pad(name: str) -> bool:
  return name.split("/")[-1] in {f"{f}_tac_pad" for f in TAC_FINGERS}


_POOLS: dict = {}


def _pool(path: str, device) -> dict:
  key = (path, str(device))
  if key not in _POOLS:
    z = np.load(path)
    _POOLS[key] = {k: torch.as_tensor(z[k], dtype=torch.float32, device=device) for k in z.files
                   if z[k].dtype.kind == "f"}
  return _POOLS[key]


def reset_from_hold_pool(env, env_ids, pool_file: str, yaw_jitter: float = 0.03, pos_jitter: float = 0.001):
  """Restore a recorded hold (``scripts/tactile/make_hold_pool.py``): the hand joints, their servo targets and the
  cube pose, with a small yaw / horizontal jitter (the fingers touch the cube where they were recorded; the pool's
  holds were recorded at random cube yaws). ``env_ids`` None = all."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  pool = _pool(pool_file, env.device)
  n = len(env_ids)
  rows = torch.randint(0, pool["joint_pos"].shape[0], (n,), device=env.device)
  robot, cube = env.scene["robot"], env.scene["cube"]
  q = pool["joint_pos"][rows]
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
  pos = pool["cube_pos"][rows] + env.scene.env_origins[env_ids]
  pos[:, :2] += sample_uniform(-pos_jitter, pos_jitter, (n, 2), device=env.device)
  dyaw = sample_uniform(-yaw_jitter, yaw_jitter, (n,), device=env.device)
  qz = torch.stack([torch.cos(dyaw / 2), torch.zeros_like(dyaw), torch.zeros_like(dyaw), torch.sin(dyaw / 2)], -1)
  quat = quat_mul(qz, pool["cube_quat"][rows])
  cube.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=env_ids)
  cube.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)
  term = env.action_manager.get_term("joint_pos")
  tid = term._target_ids
  bias = robot.data.encoder_bias[env_ids][:, tid] if getattr(robot.data, "encoder_bias", None) is not None else 0.0
  term._target[env_ids] = pool["joint_target"][rows] + bias
  term.stage_restored_reset_target(env_ids)
  phys = pool["joint_target"][rows]
  lead = getattr(term, "_max_lead", None)
  if lead is not None:
    phys = q + torch.clamp(phys - q, -lead, lead)
  robot.set_joint_position_target(phys, joint_ids=tid[None, :] if torch.is_tensor(tid) else tid, env_ids=env_ids[:, None])
  env.sim.forward()


def reset_displaced_cube(env, env_ids, home, prob: float, radius: tuple[float, float], lift: float = 0.004):
  """With probability ``prob``, move the (already reset) cube to HOME + a random horizontal offset of ``radius`` m
  (a random direction), slightly lifted, at a random yaw, with the hand open: the policy must bring the cube back
  before it is paid for turning it."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  sel = env_ids[torch.rand(len(env_ids), device=env.device) < prob]
  if len(sel) == 0:
    return
  n, dev = len(sel), env.device
  cube, robot = env.scene["cube"], env.scene["robot"]
  # the hand opens (its default pose): a recorded hold's fingers would intersect the moved cube
  term = env.action_manager.get_term("joint_pos")
  tid = term._target_ids
  q = robot.data.default_joint_pos[sel][:, tid]
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=tid, env_ids=sel)
  bias = robot.data.encoder_bias[sel][:, tid] if getattr(robot.data, "encoder_bias", None) is not None else 0.0
  term._target[sel] = q + bias
  term.stage_restored_reset_target(sel)
  robot.set_joint_position_target(q, joint_ids=tid[None, :] if torch.is_tensor(tid) else tid, env_ids=sel[:, None])
  ang = sample_uniform(-math.pi, math.pi, (n,), device=dev)
  r = sample_uniform(radius[0], radius[1], (n,), device=dev)
  pos = torch.tensor(home, device=dev).expand(n, 3).clone() + env.scene.env_origins[sel]
  pos[:, 0] += r * torch.cos(ang)
  pos[:, 1] += r * torch.sin(ang)
  pos[:, 2] += lift
  yaw = sample_uniform(-math.pi, math.pi, (n,), device=dev)
  quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
  cube.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=sel)
  cube.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=sel)
  env.sim.forward()


def push_cube(env, env_ids, speed: tuple[float, float], prob: float = 1.0):
  """Kick the cube horizontally (a random direction) at ``speed`` m/s: an external disturbance to recover from."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  sel = env_ids[torch.rand(len(env_ids), device=env.device) < prob]
  if len(sel) == 0:
    return
  n, dev = len(sel), env.device
  cube = env.scene["cube"]
  ang = sample_uniform(-math.pi, math.pi, (n,), device=dev)
  s = sample_uniform(speed[0], speed[1], (n,), device=dev)
  vel = cube.data.root_link_vel_w[sel].clone()
  vel[:, 0] += s * torch.cos(ang)
  vel[:, 1] += s * torch.sin(ang)
  cube.write_root_link_velocity_to_sim(vel, env_ids=sel)


def contact_sensors(fingertip_pads: tuple[str, ...]):
  """The task's three cube contact sensors (pads, everything else, housings)."""
  from mjlab.sensor import ContactMatch, ContactSensorCfg

  return (
    ContactSensorCfg(name=PAD_SENSOR, primary=ContactMatch(mode="geom", pattern=fingertip_pads, entity="robot"),
                     secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
                     fields=("found", "force", "pos"), reduce="netforce", num_slots=1),
    ContactSensorCfg(name=NONPAD_SENSOR, primary=ContactMatch(mode="geom", pattern=".*", entity="robot",
                                                              exclude=(r".*_tac_pad",)),
                     secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
                     fields=("found", "force"), reduce="netforce", num_slots=1),
    ContactSensorCfg(name=SHELL_SENSOR, primary=ContactMatch(mode="geom", pattern=r".*_tac_(front|rear|adapter)",
                                                             entity="robot"),
                     secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
                     fields=("found", "force"), reduce="netforce", num_slots=1),
  )

