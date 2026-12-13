"""Deployment policy core: joint positions in, joint position targets out (no simulator in the loop).

Rebuilds, for one robot, exactly what the training env does between a joint-encoder reading and
the next joint target, for the proprio hand_cube yaw tasks (e.g. ``Mjlab-Leap-Right-HandCube-Rotate``):

  observation  ``joint_pos`` = q - default_q  and  ``prev_commanded_joint_pos`` = the current
               target, each with the actor group's history (10 steps, oldest first, backfilled on
               reset), optional delay, clip and scale, concatenated in the task's term order;
  policy       the checkpoint's actor (with its observation normaliser), actions clipped to
               ``clip_actions``;
  action       ``JointPositionDeltaAction``: target += delta(a) per step, then the command-lead
               clamp around the measured q (``max_command_lead``), then the (soft) joint limits --
               the same resolve_* helpers and the same order as in_hand_rotation_mjlab.mdp.actions.

Everything task-specific (joint order, default pose, limits, delta range, lead cap, history
length, the actor network) is read from a one-environment instance of the task itself, so the
deployment cannot drift from the config the checkpoint was trained with. ``deploy/parity_check.py``
checks this class against the simulator step by step.

All arrays here are in the policy's joint order (``DeployPolicy.joint_names``); the robot-side
client converts to and from the hardware order (deploy/real_world/joint_map.py).
"""

from __future__ import annotations

import base64
from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

import mjlab.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.buffers import CircularBuffer, DelayBuffer

import in_hand_rotation_mjlab.tasks  # noqa: F401  (registers tasks)
from in_hand_rotation_mjlab.mdp.actions import (
  JointPositionDeltaAction,
  resolve_delta_ranges,
  resolve_ema_alphas,
  resolve_max_command_lead,
  resolve_target_limit_overrides,
)
from in_hand_rotation_mjlab.tasks.hand_cube import mdp as hand_cube_mdp
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as tactile_mdp
from in_hand_rotation_mjlab.utils.plant import check_checkpoint_plant

ACTION_TERM = "joint_pos"

# Actor terms this deployment knows how to compute: from joint encoder readings, and (tactile tasks) from the four
# Tac3D fingertip sensors' resultant forces (deploy/tactile/tac3d_reader.py).
_SUPPORTED_ACTOR_TERMS = {
  envs_mdp.joint_pos_rel: "joint_pos_rel",
  hand_cube_mdp.joint_pos_commanded: "joint_pos_commanded",
  tactile_mdp.tactile_obs: "tactile",
}


def _prepare_agent_cfg(agent_cfg) -> dict[str, Any]:
  """As scripts/train.py and scripts/play.py: dataclass -> runner dict, minus unused model fields."""
  cfg_dict = asdict(agent_cfg)
  for model_key in ("actor", "critic"):
    model_cfg = cfg_dict.get(model_key)
    if isinstance(model_cfg, dict):
      class_name = model_cfg.get("class_name", "MLPModel")
      if class_name != "CNNModel":
        model_cfg.pop("cnn_cfg", None)
      if class_name != "RNNModel":
        model_cfg.pop("rnn_type", None)
        model_cfg.pop("rnn_hidden_dim", None)
        model_cfg.pop("rnn_num_layers", None)
  return cfg_dict


def _ids_to_list(ids, n: int) -> list[int]:
  if isinstance(ids, slice):
    return list(range(n))[ids]
  if isinstance(ids, torch.Tensor):
    return [int(i) for i in ids.tolist()]
  return [int(i) for i in ids]


class _Term:
  """One actor observation term: its kind, joint ids and its delay/history buffers."""

  def __init__(self, name: str, cfg, joint_ids: list[int], history_length: int, flatten: bool,
               obs_delay: bool, device: str):
    self.name = name
    self.kind = _SUPPORTED_ACTOR_TERMS[cfg.func]
    self.joint_ids = joint_ids
    self.biased = bool(cfg.params.get("biased", False))
    if self.kind == "tactile":
      self.tac_scale = float(cfg.params.get("scale", 0.2))
      self.tac_clip = float(cfg.params.get("clip", 4.0))
    self.clip = cfg.clip
    self.scale = None if cfg.scale is None else torch.as_tensor(cfg.scale, dtype=torch.float32, device=device)
    self.flatten = flatten
    self.delay = None
    if obs_delay and cfg.delay_max_lag > 0:
      self.delay = DelayBuffer(min_lag=cfg.delay_min_lag, max_lag=cfg.delay_max_lag, batch_size=1, device=device,
                               per_env=cfg.delay_per_env, hold_prob=cfg.delay_hold_prob,
                               update_period=cfg.delay_update_period, per_env_phase=cfg.delay_per_env_phase)
    self.history = CircularBuffer(max_len=history_length, batch_size=1, device=device) if history_length > 0 else None

  def reset(self) -> None:
    if self.delay is not None:
      self.delay.reset()
    if self.history is not None:
      self.history.reset()

  def process(self, obs: torch.Tensor) -> torch.Tensor:
    # Same order as mjlab's ObservationManager: (noise: off at deployment) -> clip -> scale -> delay -> history.
    if self.clip is not None:
      obs = obs.clip(min=self.clip[0], max=self.clip[1])
    if self.scale is not None:
      obs = obs * self.scale
    if self.delay is not None:
      self.delay.append(obs)
      obs = self.delay.compute()
    if self.history is not None:
      self.history.append(obs)
      obs = self.history.buffer.reshape(1, -1) if self.flatten else self.history.buffer
    return obs


class DeployPolicy:
  """Stateful single-robot policy: ``reset(q)`` once at the start pose, then ``step(q)`` every control step.

  ``q``: measured joint positions [rad], shape (num_joints,), in ``joint_names`` order.
  ``obs_delay``: replay the training observation delay (0-1 steps, random). Off by default: on the
  robot the real sensing latency already plays that role.
  """

  def __init__(self, task_id: str, checkpoint_file: str, device: str | None = None, obs_delay: bool = False,
               check_plant: bool = True, estimator_file: str | None = None):
    self.task_id = task_id
    self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = 1
    agent_cfg = load_rl_cfg(task_id)
    if check_plant:
      # the run recorded its training cfg, so compare against the task's training plant
      check_checkpoint_plant(checkpoint_file, load_env_cfg(task_id), task=task_id)

    # A one-env instance of the task: the source of every task constant and the policy network.
    env = ManagerBasedRlEnv(cfg=env_cfg, device=self.device)
    self._env = env
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id) or OnPolicyRunner
    runner = runner_cls(vec_env, _prepare_agent_cfg(agent_cfg), device=self.device)
    runner.load(str(checkpoint_file), map_location=self.device)
    self._policy = runner.get_inference_policy(device=self.device)
    self.clip_actions = agent_cfg.clip_actions
    self.step_dt = float(env.step_dt)

    robot = env.scene["robot"]
    self.joint_names: tuple[str, ...] = tuple(robot.joint_names)
    nj = len(self.joint_names)
    self.default_joint_pos = robot.data.default_joint_pos[0].clone()
    self.soft_joint_pos_limits = robot.data.soft_joint_pos_limits[0].clone()
    self.hard_joint_pos_limits = robot.data.joint_pos_limits[0].clone()

    # Action term: integrate deltas on the previous target, as JointPositionDeltaAction.
    term = env.action_manager.get_term(ACTION_TERM)
    if not isinstance(term, JointPositionDeltaAction):
      raise NotImplementedError(f"Action term '{ACTION_TERM}' is {type(term).__name__}, expected JointPositionDeltaAction.")
    acfg = term.cfg
    if getattr(acfg, "use_default_offset", False):
      raise NotImplementedError("use_default_offset=True is not supported (targets start from the measured pose).")
    self.action_cfg = acfg
    self.target_ids = _ids_to_list(term.target_ids, nj)
    self.target_names = tuple(term._target_names)
    if [self.joint_names[i] for i in self.target_ids] != list(self.target_names):
      raise RuntimeError("Action target names do not match their joint ids.")
    if self.target_ids != list(range(nj)):
      raise NotImplementedError("Every joint must be an action target, in joint order (the robot commands all of them).")
    dev = self.device
    self._delta_min, self._delta_max = resolve_delta_ranges(acfg, self.target_names, device=dev)
    self._ema_alpha = resolve_ema_alphas(acfg, self.target_names, device=dev)
    self._ema_enabled = bool(torch.any(self._ema_alpha < 1.0))
    self.max_lead = resolve_max_command_lead(acfg, self.target_names, device=dev)
    lo, hi = (self.soft_joint_pos_limits if acfg.use_soft_joint_pos_limits else self.hard_joint_pos_limits)[self.target_ids].unbind(-1)
    ov_lo, ov_hi = resolve_target_limit_overrides(acfg, self.target_names, device=dev)
    if ov_lo is not None:
      lo, hi = torch.maximum(lo, ov_lo.reshape(-1)), torch.minimum(hi, ov_hi.reshape(-1))
    self._limit_lo, self._limit_hi = lo.clone(), hi.clone()

    # Actor observation group.
    om = env.observation_manager
    group_cfg = env.cfg.observations["actor"]
    if group_cfg.concatenate_terms is False:
      raise NotImplementedError("Actor group must concatenate its terms.")
    self._terms: list[_Term] = []
    for name, tcfg in zip(om._group_obs_term_names["actor"], om._group_obs_term_cfgs["actor"], strict=True):
      if tcfg.func not in _SUPPORTED_ACTOR_TERMS:
        raise NotImplementedError(
          f"Actor term '{name}' ({getattr(tcfg.func, '__name__', tcfg.func)}) needs more than joint encoders; "
          "this deployment supports joint_pos_rel, joint_pos_commanded and tactile_obs only.")
      asset_cfg = tcfg.params.get("asset_cfg")
      if asset_cfg is not None and asset_cfg.name != "robot":
        raise NotImplementedError(f"Actor term '{name}' reads entity '{asset_cfg.name}', not the robot.")
      jids = _ids_to_list(asset_cfg.joint_ids, nj) if asset_cfg is not None else list(range(nj))
      hist = group_cfg.history_length if group_cfg.history_length is not None else tcfg.history_length
      flat = group_cfg.flatten_history_dim if group_cfg.history_length is not None else tcfg.flatten_history_dim
      self._terms.append(_Term(name, tcfg, jids, hist, flat, obs_delay, dev))
    self.actor_obs_dim = int(om.group_obs_dim["actor"][0])
    self.actor_term_names = tuple(t.name for t in self._terms)
    #: the policy reads the four fingertip sensors: step(q, touch) with touch (4, 3) [N] (index, middle, ring, thumb)
    self.needs_touch = any(t.kind == "tactile" for t in self._terms)

    # Optional cube-state estimator on the same actor observation (world_model/cube_estimator.py; tactile tasks).
    self.estimator = None
    self.last_estimate: dict[str, np.ndarray] | None = None
    if estimator_file:
      from in_hand_rotation_mjlab.world_model.cube_estimator import CubeEstimator

      self.estimator = CubeEstimator.from_checkpoint(estimator_file, device=dev)
      if self.estimator.obs_dim != self.actor_obs_dim:
        raise ValueError(f"estimator expects {self.estimator.obs_dim} actor dims, the task has {self.actor_obs_dim}")
      if self.estimator.meta.get("task") not in (None, task_id):
        raise ValueError(f"estimator was trained for {self.estimator.meta.get('task')}, not {task_id}")

    self._target = torch.zeros(len(self.target_ids), device=dev)
    self._ema_action = torch.zeros(len(self.target_ids), device=dev)
    self._initialized = False

  # ------------------------------------------------------------------ internals
  def _q(self, q) -> torch.Tensor:
    if isinstance(q, torch.Tensor):
      q = q.detach().to(device=self.device, dtype=torch.float32).reshape(-1).clone()
    else:
      q = torch.as_tensor(np.asarray(q, dtype=np.float32), device=self.device).reshape(-1)
    if q.numel() != len(self.joint_names):
      raise ValueError(f"Expected {len(self.joint_names)} joint positions, got {q.numel()}.")
    if not torch.all(torch.isfinite(q)):
      raise ValueError("Non-finite joint positions.")
    return q

  def _lead_clamp_and_limits(self, q: torch.Tensor) -> None:
    # Lead clamp first, then joint limits (JointPositionDeltaAction.process_actions).
    if self.max_lead is not None:
      qt = q[self.target_ids]
      self._target = qt + torch.clamp(self._target - qt, -self.max_lead, self.max_lead)
    if self.action_cfg.clip_to_joint_limits:
      self._target = torch.clamp(self._target, min=self._limit_lo, max=self._limit_hi)

  def commanded_joint_pos(self, q: torch.Tensor) -> torch.Tensor:
    """``joint_pos_commanded``: measured q with the action targets in place (all joints here)."""
    cmd = q.clone()
    cmd[self.target_ids] = self._target
    return cmd

  # ------------------------------------------------------------------ API
  def reset(self, q) -> np.ndarray:
    """Start an episode at the measured pose ``q``: target := q (clamped), buffers cleared. Returns the target."""
    q = self._q(q)
    self._target = q[self.target_ids].clone()
    self._lead_clamp_and_limits(q)
    self._ema_action.zero_()
    for t in self._terms:
      t.reset()
    self._initialized = True
    return self.target_np()

  def _touch(self, touch) -> torch.Tensor:
    if touch is None:
      raise ValueError(f"{self.task_id} reads the fingertip sensors: pass touch, (4, 3) N (index, middle, ring, thumb).")
    f = torch.as_tensor(np.asarray(touch, dtype=np.float32) if not isinstance(touch, torch.Tensor) else touch,
                        dtype=torch.float32, device=self.device).reshape(4, 3)
    if not torch.all(torch.isfinite(f)):
      raise ValueError("Non-finite fingertip forces.")
    return f

  def observation(self, q: torch.Tensor, touch=None) -> torch.Tensor:
    """The actor observation for measured ``q`` (and fingertip forces ``touch``); advances the history/delay buffers."""
    parts = []
    f = self._touch(touch) if self.needs_touch else None
    for t in self._terms:
      if t.kind == "joint_pos_rel":
        raw = (q - self.default_joint_pos)[t.joint_ids]
      elif t.kind == "tactile":
        raw = tactile_mdp.tactile_deterministic(f, t.tac_scale, t.tac_clip)
      else:
        raw = self.commanded_joint_pos(q)[t.joint_ids]
      parts.append(t.process(raw.reshape(1, -1)))
    return torch.cat(parts, dim=-1)

  @torch.no_grad()
  def step(self, q, touch=None, return_debug: bool = False):
    """One control step from measured ``q`` (and, for tactile tasks, the fingertip forces ``touch``, (4, 3) N in the
    sensors' frames, index / middle / ring / thumb): returns the next joint target (policy order, rad)."""
    if not self._initialized:
      raise RuntimeError("Call reset(q) before step(q).")
    q = self._q(q)
    obs = self.observation(q, touch)
    if self.estimator is not None:
      est = self.estimator.estimate(obs)
      self.last_estimate = {k: v.reshape(-1).cpu().numpy() for k, v in est.items()}
    if self.actor_obs_dim is not None and obs.shape[-1] != self.actor_obs_dim:
      raise RuntimeError(f"Actor observation has {obs.shape[-1]} dims, the task expects {self.actor_obs_dim}.")
    action = self._policy(TensorDict({"actor": obs}, batch_size=[1])).reshape(-1)
    if not torch.all(torch.isfinite(action)):
      raise RuntimeError("Policy returned a non-finite action.")
    if self.clip_actions is not None:
      action = torch.clamp(action, -self.clip_actions, self.clip_actions)
    normalized = torch.clamp(action, -1.0, 1.0)
    if self._ema_enabled:
      self._ema_action.mul_(1.0 - self._ema_alpha).add_(normalized * self._ema_alpha)
      normalized = self._ema_action
    delta = self._delta_min + 0.5 * (normalized + 1.0) * (self._delta_max - self._delta_min)
    self._target = self._target + delta
    self._lead_clamp_and_limits(q)
    if return_debug:
      return self.target_np(), {"obs": obs.reshape(-1).clone(), "action": action.clone()}
    return self.target_np()

  def target_np(self) -> np.ndarray:
    """The current joint target, all joints in ``joint_names`` order."""
    return self._target.cpu().numpy().copy()

  def metadata(self) -> dict[str, Any]:
    """What a client needs before it starts: joint order, start pose, limits, rate, lead cap."""
    lead = None if self.max_lead is None else self.max_lead.cpu().numpy()
    return {
      "task_id": self.task_id,
      "joint_names": list(self.joint_names),
      "default_joint_pos": encode_array(self.default_joint_pos.cpu().numpy()),
      "soft_joint_pos_limits": encode_array(self.soft_joint_pos_limits.cpu().numpy()),
      "step_dt": self.step_dt,
      "max_command_lead": None if lead is None else encode_array(lead),
      "interpolate_decimation": bool(getattr(self.action_cfg, "interpolate_decimation", False)),
      "actor_terms": list(self.actor_term_names),
      "actor_obs_dim": self.actor_obs_dim,
      "needs_touch": self.needs_touch,
      "estimator": self.estimator is not None,
    }

  def close(self) -> None:
    self._env.close()


# ---------------------------------------------------------------------- wire format
# JSON with base64 arrays (the v1 deployment's format; the ROS client has no torch).
def encode_array(x: np.ndarray) -> dict[str, Any]:
  x = np.ascontiguousarray(x)
  return {"dtype": str(x.dtype), "shape": list(x.shape), "data_b64": base64.b64encode(x.tobytes(order="C")).decode("ascii")}


def decode_array(payload: dict[str, Any]) -> np.ndarray:
  raw = base64.b64decode(str(payload["data_b64"]))
  return np.frombuffer(raw, dtype=np.dtype(str(payload["dtype"]))).copy().reshape(tuple(int(v) for v in payload["shape"]))


__all__ = ["DeployPolicy", "encode_array", "decode_array", "ACTION_TERM"]
