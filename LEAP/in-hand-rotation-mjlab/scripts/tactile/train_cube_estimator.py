"""Train the cube-state estimator (``world_model/cube_estimator.py``) on rollouts of the blind tactile policy.

  MUJOCO_GL=egl uv run python scripts/tactile/train_cube_estimator.py --policy <run>/model_3999.pt

Rolls the policy out in the training env (all randomization on: plant, friction, cube mass, the sensor model with
noise / thresholds / dead sensors / latency, recorded-grasp and displaced starts, kicks every 4-8 s), records the
policy's own actor observation with the true cube state, and fits the estimator (90 % of the envs train, 10 % are held
out). Then checks it on a fresh rollout in the play env, which feeds the deterministic sensor observation the robot
deployment uses. Writes <run>/cube_estimator.pt and cube_estimator.json (held-out errors) next to the policy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import in_hand_rotation_mjlab.tasks  # noqa: F401
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOME, leap_right_tactile_env_cfg
from in_hand_rotation_mjlab.utils.rl import prepare_agent_cfg
from in_hand_rotation_mjlab.world_model.cube_estimator import CubeEstimator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.lab_api.math import yaw_quat

TASK = "Mjlab-Leap-Right-Tac3D-HandCube-Rotate"


def cube_truth(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  cube = env.scene["cube"]
  rel = cube.data.root_link_pos_w - env.scene.env_origins - torch.tensor(HOME, device=env.device)
  q = yaw_quat(cube.data.root_link_quat_w)
  return rel, 2.0 * torch.atan2(q[:, 3], q[:, 0]), T.cube_tilt(env)


def rollout(policy_path: str, play: bool, n_envs: int, steps: int, seed: int, dev: str):
  cfg = leap_right_tactile_env_cfg(play=play, displaced_prob=0.25, push=True)
  if play:  # the play env has no displaced starts; add them so the recovery phase is covered
    cfg.events["reset_displaced"] = EventTermCfg(func=T.reset_displaced_cube, mode="reset",
                                                 params={"home": HOME, "prob": 0.25, "radius": (0.01, 0.03)})
  cfg.scene.num_envs = n_envs
  cfg.seed = seed
  env = ManagerBasedRlEnv(cfg=cfg, device=dev)
  wenv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
  from rsl_rl.runners import OnPolicyRunner

  runner = OnPolicyRunner(wenv, prepare_agent_cfg(load_rl_cfg(TASK)), device=dev)
  runner.load(policy_path, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  obs = wenv.get_observations()
  obs = obs[0] if isinstance(obs, tuple) else obs
  X, Y = [], []
  with torch.no_grad():
    for t in range(steps):
      rel, yaw, tilt = cube_truth(env)  # the state the current observation describes
      X.append(obs["actor"].to(torch.float16).cpu())
      Y.append(CubeEstimator.targets(rel, yaw, tilt).cpu())
      obs, _, _, _ = wenv.step(policy(obs))
      if t % 100 == 0:
        print(f"  {'play' if play else 'train'} rollout step {t}/{steps}", flush=True)
  env.close()
  return torch.stack(X, 1), torch.stack(Y, 1)  # (envs, steps, dim)


def errors(est: CubeEstimator, X: torch.Tensor, Y: torch.Tensor, dev: str) -> dict:
  with torch.no_grad():
    P = torch.cat([est(X[i:i + 65536].to(dev).float()).cpu() for i in range(0, len(X), 65536)])
  d = CubeEstimator.decode(P)
  pos_err = (d["pos"] - Y[:, :3] / 100.0).norm(dim=-1) * 1000.0
  yaw_true = torch.atan2(Y[:, 3], Y[:, 4]) / 4.0
  yaw_err = torch.rad2deg(((d["yaw"] - yaw_true + math.pi / 4) % (math.pi / 2) - math.pi / 4).abs())
  tilt_err = torch.rad2deg((d["tilt"] - Y[:, 5]).abs())
  base_pos = ((Y[:, :3] - Y[:, :3].mean(0)) / 100.0).norm(dim=-1) * 1000.0
  q = lambda x, p: float(torch.quantile(x[torch.randperm(len(x))[:200000]], p))  # noqa: E731
  conf = d["yaw_conf"]
  hi = conf > 0.7
  return {
    "pos_err_mm_mean": float(pos_err.mean()), "pos_err_mm_p90": q(pos_err, 0.9),
    "pos_err_mm_if_guessing_the_mean": float(base_pos.mean()),
    "yaw_err_deg_mean": float(yaw_err.mean()), "yaw_err_deg_median": q(yaw_err, 0.5),
    "yaw_err_deg_if_guessing": 22.5,
    "yaw_err_deg_median_when_conf_gt_0.7": q(yaw_err[hi], 0.5) if hi.any() else None,
    "share_conf_gt_0.7": float(hi.float().mean()),
    "tilt_err_deg_mean": float(tilt_err.mean()),
    "n": len(X),
  }


def main():
  global TASK
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--policy", required=True)
  ap.add_argument("--task", default=TASK, help="task id the policy was trained on (stored with the estimator)")
  ap.add_argument("--envs", type=int, default=1024)
  ap.add_argument("--steps", type=int, default=800, help="control steps per env (20 Hz)")
  ap.add_argument("--epochs", type=int, default=30)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", default=None, help="default: cube_estimator.pt next to the policy")
  a = ap.parse_args()
  TASK = a.task
  dev = a.device
  torch.manual_seed(0)
  t0 = time.time()
  X, Y = rollout(a.policy, False, a.envs, a.steps, 1, dev)
  n_val = max(1, a.envs // 10)
  Xtr, Ytr = X[n_val:].reshape(-1, X.shape[-1]), Y[n_val:].reshape(-1, Y.shape[-1])
  Xva, Yva = X[:n_val].reshape(-1, X.shape[-1]), Y[:n_val].reshape(-1, Y.shape[-1])
  del X, Y
  print(f"collected {len(Xtr)} train / {len(Xva)} held-out samples, obs dim {Xtr.shape[-1]} ({time.time() - t0:.0f} s)",
        flush=True)

  est = CubeEstimator(Xtr.shape[-1]).to(dev)
  est.set_normalizer(Xtr[torch.randperm(len(Xtr))[:200000]].to(dev).float())
  opt = torch.optim.Adam(est.parameters(), lr=1e-3)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
  w = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 10.0], device=dev)  # cm | sin/cos | rad
  bs = 4096
  for ep in range(a.epochs):
    perm = torch.randperm(len(Xtr))
    tot = 0.0
    est.train()
    for i in range(0, len(perm), bs):
      idx = perm[i:i + bs]
      x, y = Xtr[idx].to(dev).float(), Ytr[idx].to(dev)
      loss = (torch.nn.functional.smooth_l1_loss(est(x), y, reduction="none") * w).mean()
      opt.zero_grad()
      loss.backward()
      opt.step()
      tot += float(loss) * len(idx)
    sched.step()
    est.eval()
    if ep % 5 == 4 or ep == a.epochs - 1:
      e = errors(est, Xva, Yva, dev)
      print(f"epoch {ep + 1}: loss {tot / len(perm):.4f} | held-out: pos {e['pos_err_mm_mean']:.1f} mm "
            f"(p90 {e['pos_err_mm_p90']:.1f}), yaw {e['yaw_err_deg_median']:.1f} deg median, "
            f"tilt {e['tilt_err_deg_mean']:.1f} deg", flush=True)
  res = {"train_env_held_out": errors(est, Xva, Yva, dev)}
  del Xtr, Ytr
  Xp, Yp = rollout(a.policy, True, 256, 600, 7, dev)
  res["play_env_deterministic_sensors"] = errors(est, Xp.reshape(-1, Xp.shape[-1]), Yp.reshape(-1, Yp.shape[-1]), dev)
  out = Path(a.out) if a.out else Path(a.policy).with_name("cube_estimator.pt")
  torch.save(est.cpu().checkpoint(task=TASK, home=list(HOME), policy=str(a.policy), metrics=res), out)
  out.with_suffix(".json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))
  print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
  main()
