"""The blind (joints + touch) right-hand Tac3D cube-yaw task (``Mjlab-Leap-Right-Tac3D-HandCube-Rotate``) as seen from
world-model states: the policy's observation (joints AND the four Tac3D sensors) and the env's reward terms, computed
from (predicted) states so that imagined rollouts train the policy on the objective PPO has.

The world model (``model.WorldModel``) predicts the hand and the cube; the touch the actor reads is not in its state, so
``TactileHead`` predicts it: the four pads' net forces in their sensor frames (what ``tactile.update_readings`` gives
the env before the sensor model) and whether a sensor housing presses the cube, from the predicted state, the command
and the episode context. Imagination then applies the same sensor model the env does (``tactile.tactile_obs``:
per-sensor thresholds, gain, offset and noise while in contact, 20 N saturation, x 0.2 per N) and the same latencies
(joints 0-1 step, touch 1-2 steps).

Env definitions reproduced (``tasks/hand_cube/config/leap_right_tactile``), per second (the reward manager x dt):
  rotate            +1.25 clip(mean of the last 4 world-yaw differences / dt, +-0.25) x (1 within 2 cm of HOME and
                    0.35 rad of flat, else 0.1)
  home_pull         -3 |p - HOME|        home_wall  -400 (|p - HOME| - 0.025)_+^2
  object_linvel     w |v_world|_1        pose_diff  w sum(max(|q - q_reset| - 0.4, 0)^2)   (w: the env's current)
  torque, work      the gear servo law at the end of the step (as ``gear_yaw``)
  pad_force         -0.1 sum clamp(|F_pad| - 6, 0, 10)
  shell_contact     -0.1 [a housing presses the cube > 0.3 N]   (the head's probability)
  pads_in_contact   +0.1 min(#pads > 0.2 N, 3) / 3             (smoothed)
  object_fallen     -10 [cube centre below the palm top]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul, wrap_to_pi

from .model import quat_to_rot6d
from .record import state_slices

H_OBS = 10
N_TAC = 12
TAC_SCALE, TAC_CLIP, F_MAX = 0.2, 4.0, 20.0
YAW_CLIP, W_ROT, GATE_POS, GATE_TILT, GATE_OUT = 0.25, 1.25, 0.02, 0.35, 0.1
W_PULL, W_WALL, WALL = -3.0, -400.0, 0.025
POSE_TOL, W_FALL = 0.4, -10.0
W_PAD, PAD_FREE, PAD_CAP = -0.1, 6.0, 10.0
W_SHELL, SHELL_N = -0.1, 0.3
W_PADS, PADS_N = 0.1, 0.2
LEAD_CLAMP = 0.15
OBS_NOISE = 0.01
TAC_SIGMA = (0.01, 0.01, 0.03)


def tactile_signals(env) -> torch.Tensor:
  """(N, 13) the true touch quantities after the last physics step: the four pads' area-gated net forces in their
  sensor frames (N) and the largest housing force (N)."""
  from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T

  st = T.update_readings(env)
  shell = env.scene.sensors[T.SHELL_SENSOR].data.force.norm(dim=-1).amax(-1)
  return torch.cat([st.f_true.reshape(env.num_envs, -1), shell[:, None]], -1)


class TactileHead(nn.Module):
  """Pad forces (4 x 3, sensor frames) and the housing-contact logit at the end of a step, from the predicted state."""

  def __init__(self, nj: int, dc: int, hidden=(512, 512)):
    super().__init__()
    din = 4 * nj + 15 + dc
    layers, d = [], din
    for h in hidden:
      layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
      d = h
    layers.append(nn.Linear(d, N_TAC + 1))
    self.net = nn.Sequential(*layers)
    self.register_buffer("mu", torch.zeros(din))
    self.register_buffer("sd", torch.ones(din))
    self.S = state_slices(nj)

  def features(self, s2, cmd, ctx):
    S = self.S
    parts = [s2[..., S["q"]], s2[..., S["qd"]], cmd - s2[..., S["q"]], s2[..., S["cmd"]] - s2[..., S["q"]],
             s2[..., S["p"]], quat_to_rot6d(s2[..., S["quat"]]), s2[..., S["v"]], s2[..., S["w"]]]
    if ctx is not None:
      parts.append(ctx)
    return torch.cat(parts, -1)

  @torch.no_grad()
  def fit_stats(self, s2, cmd, ctx):
    f = self.features(s2, cmd, ctx)
    self.mu.copy_(f.mean(0))
    self.sd.copy_(f.std(0).clamp_min(1e-4))

  def forward(self, s2, cmd, ctx):
    """dict(F=(B, 4, 3) pad forces [N], sensor frames; shell_logit=(B,) a housing presses the cube > 0.3 N)."""
    o = self.net((self.features(s2, cmd, ctx) - self.mu) / self.sd)
    B = o.shape[0]
    raw = o[..., :N_TAC].reshape(B, 4, 3)
    return dict(F=raw * 2.0, shell_logit=o[..., N_TAC])

  def loss(self, pred, target):
    F = target[..., :N_TAC].reshape(-1, 4, 3)
    lf = nn.functional.smooth_l1_loss(pred["F"], F, beta=0.2)
    ls = nn.functional.binary_cross_entropy_with_logits(pred["shell_logit"], (target[..., N_TAC] > SHELL_N).float())
    return lf + ls


class TactileYaw:
  def __init__(self, nj: int, q_default: torch.Tensor, base_p: torch.Tensor, base_q: torch.Tensor, origin: torch.Tensor,
               home_env: tuple, palm_top_z: float, dt: float, weights: dict):
    self.nj = nj
    self.S = state_slices(nj)
    self.q_default = q_default
    self.base_p, self.base_q = base_p, base_q
    self.origin = origin
    self.home_w = origin + torch.as_tensor(home_env, dtype=torch.float32, device=origin.device)
    self.palm_top_w = float(origin[2]) + palm_top_z
    self.dt = dt
    self.w = weights  # the env's current reward weights for the curriculum-scheduled terms
    self.frame_dim = 2 * nj + N_TAC
    self.obs_dim = H_OBS * self.frame_dim
    self.info_dim = nj  # the episode's reset joints

  # --- geometry ---
  def world_quat(self, s):
    return quat_mul(self.base_q.expand(s.shape[0], 4), s[..., self.S["quat"]])

  def world_pos(self, s):
    return self.base_p + quat_apply(self.base_q.expand(s.shape[0], 4), s[..., self.S["p"]])

  def yaw(self, s):
    q = self.world_quat(s)
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

  def tilt(self, s):
    q = self.world_quat(s)
    B = q.shape[0]
    up = torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(B, 3)
    c = torch.stack([quat_apply_inverse(q, up)[:, i].abs() for i in range(3)], -1).amax(-1)
    return torch.acos(c.clamp(max=1.0 - 1e-6))

  def home_dist(self, s):
    return (self.world_pos(s) - self.home_w).norm(dim=-1)

  # --- observation ---
  def sample_sensor(self, B: int, device) -> dict:
    u = lambda lo, hi, *sh: lo + (hi - lo) * torch.rand(B, *sh, device=device)  # noqa: E731
    return dict(gain=u(0.85, 1.15, 4, 3), bias=u(-0.05, 0.05, 4, 3), thr=u(0.05, 0.25, 4), noise=u(0.5, 2.0, 4),
                alive=(torch.rand(B, 4, device=device) >= 0.02).float())

  def tactile_obs(self, F, sens: dict, noise: bool = True):
    """(B, 4, 3) pad forces [N] -> (B, 12) the sensor stream the policy reads (``tactile.tactile_obs``)."""
    on = (F.norm(dim=-1) >= sens["thr"])[..., None]
    f = F * sens["gain"]
    if noise:
      sig = torch.tensor(TAC_SIGMA, device=F.device) * sens["noise"][..., None]
      f = f + on * (sens["bias"] + sig * torch.randn_like(F))
    f = torch.where(on, f, torch.zeros_like(f)) * sens["alive"][..., None]
    n = f.norm(dim=-1, keepdim=True)
    f = f * (F_MAX / torch.maximum(n, torch.full_like(n, F_MAX)))
    return (f * TAC_SCALE).clamp(-TAC_CLIP, TAC_CLIP).reshape(F.shape[0], -1)

  def obs_frame(self, q, cmd, tac_obs, noise: bool = True):
    x = q - self.q_default
    if noise:
      x = x + (torch.rand_like(x) * 2 - 1) * OBS_NOISE
    return torch.cat([x, cmd, tac_obs], -1)

  def flatten(self, hist: torch.Tensor) -> torch.Tensor:
    """(B, H_OBS, frame) oldest -> newest -> the env's per-term layout (joint_pos, prev_cmd, tactile)."""
    B, nj = hist.shape[0], self.nj
    return torch.cat([hist[..., :nj].reshape(B, -1), hist[..., nj:2 * nj].reshape(B, -1),
                      hist[..., 2 * nj:].reshape(B, -1)], -1)

  def newest(self, ob: torch.Tensor) -> torch.Tensor:
    """The newest frame of an env actor observation (B, obs_dim)."""
    nj, H = self.nj, H_OBS
    a = ob[:, (H - 1) * nj:H * nj]
    b = ob[:, H * nj + (H - 1) * nj:2 * H * nj]
    c = ob[:, 2 * H * nj + (H - 1) * N_TAC:]
    return torch.cat([a, b, c], -1)

  # --- reward ---
  def dyaw(self, s, s2):
    return wrap_to_pi(self.yaw(s2) - self.yaw(s))

  def servo_torque(self, s2, cmd, plant):
    S, nj = self.S, self.nj
    G, Gd, Imax, Kt = plant[:, :nj], plant[:, nj:2 * nj], plant[:, 2 * nj:3 * nj], plant[:, 3 * nj:]
    q, qd = s2[..., S["q"]], s2[..., S["qd"]]
    lead = (cmd - q).clamp(-LEAD_CLAMP, LEAD_CLAMP)
    cur = torch.maximum(torch.minimum(G * lead - Gd * qd, Imax), -Imax)
    return Kt * cur

  def torque_work_rate(self, s2, cmd, plant):
    tau = self.servo_torque(s2, cmd, plant)
    qd = s2[..., self.S["qd"]]
    return self.w["torque_penalty"] * tau.pow(2).sum(-1) + self.w["work_penalty"] * (tau * qd).sum(-1).pow(2)

  def reward_rates(self, s, s2, info, dyaw_prev3, aux_rate, tac: dict):
    """Per-term reward rates (per second) of the step s -> s2; ``tac``: the head's prediction (or the true values as
    dict(F=(B,4,3), shell_p=(B,)))."""
    S, nj = self.S, self.nj
    d = self.dyaw(s, s2)
    win = torch.cat([dyaw_prev3, d[:, None]], -1)
    rate = win.mean(-1) / self.dt
    dist = self.home_dist(s2)
    inside = (dist <= GATE_POS) & (self.tilt(s2) <= GATE_TILT)
    gate = torch.where(inside, torch.ones_like(rate), torch.full_like(rate, GATE_OUT))
    v_w = quat_apply(self.base_q.expand(s2.shape[0], 4), s2[..., S["v"]])
    over = (s2[..., S["q"]] - info[:, :nj]).abs() - POSE_TOL
    Fn = tac["F"].norm(dim=-1)
    shell_p = tac["shell_p"] if "shell_p" in tac else torch.sigmoid(tac["shell_logit"])
    terms = dict(
      rotate=W_ROT * rate.clamp(-YAW_CLIP, YAW_CLIP) * gate,
      home_pull=W_PULL * dist,
      home_wall=W_WALL * (dist - WALL).clamp(min=0).pow(2),
      object_linvel_penalty=self.w["object_linvel_penalty"] * v_w.abs().sum(-1),
      pose_diff_penalty=self.w["pose_diff_penalty"] * over.clamp_min(0).pow(2).sum(-1),
      torque_work=aux_rate,
      pad_force=W_PAD * (Fn - PAD_FREE).clamp(0, PAD_CAP).sum(-1),
      shell_contact=W_SHELL * shell_p,
      pads_in_contact=W_PADS * torch.sigmoid((Fn - PADS_N) / 0.05).sum(-1).clamp(max=3.0) / 3.0,
      object_fallen=W_FALL * (self.world_pos(s2)[:, 2] < self.palm_top_w).float(),
    )
    return terms, win[:, 1:]

  # --- critic input ---
  def critic_features(self, s, info, dyaw_prev3, ctx, tac_F):
    S, nj = self.S, self.nj
    parts = [s[..., S["q"]], s[..., S["qd"]], s[..., S["cmd"]] - s[..., S["q"]], s[..., S["p"]],
             quat_to_rot6d(s[..., S["quat"]]), s[..., S["v"]], s[..., S["w"]], s[..., S["q"]] - info[:, :nj],
             self.world_pos(s) - self.home_w, self.tilt(s)[:, None], dyaw_prev3, tac_F.reshape(s.shape[0], -1) * TAC_SCALE]
    if ctx is not None:
      parts.append(ctx)
    return torch.cat(parts, -1)
