"""Record start grasps ("holds") for the Tac3D right-hand cube task by closing the hand on the cube in simulation.

  MUJOCO_GL=egl uv run python scripts/tactile/make_hold_pool.py --envs 1024 --rounds 4 \
      --out src/in_hand_rotation_mjlab/tasks/hand_cube/cache/leap_right_tac3d_hold_pool_cube6cm.npz

Closing poses come from a kinematic search first (``candidate_poses``, CPU MuJoCo): per finger, random joint poses
inside the hardware ranges where that finger's gel pad touches a 6 cm cylinder at HOME (the cube at any yaw) and none
of its housing / distal links does (the knuckles may: the cube rests against them). With 5 cm sensor modules on the
fingertips this yields top grasps: the pads press down and back on the cube's upper edges, the thumb's from the other
side. Each round resets every env to the open hand (``OPEN_POSE``) with the cube resting near HOME at a random yaw,
then drives the joint targets towards a candidate per finger, flexed a little deeper so the pads press (the action
term's own delta / lead clamp / joint ranges on the measured gear servo, so the fingers stop where the cube stops
them) for ``--close-s`` and holds for ``--hold-s``. A
state is kept when, over the last half second of the hold, the cube stayed within 1.5 cm of HOME, flat (< 0.2 rad),
slow (< 2 cm/s, < 0.3 rad/s), at least ``--min-pads`` pads sensed 0.2-6 N, and no sensor housing pressed the cube.
Saved: joint_pos (robot joint order), joint_target (action order, physical: the command minus the encoder bias),
cube_pos (env frame), cube_quat (world). Prints the pool's mean cube position (HOME in env_cfgs.py).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import in_hand_rotation_mjlab.tasks  # noqa: F401
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOME, leap_right_tactile_env_cfg
from mjlab.envs import ManagerBasedRlEnv

# closing-target ranges per joint (inside the hardware ranges); index / ring spread is mirrored about the middle
CLOSE = {
  "mcp": (0.3, 1.5), "rot": (-0.35, 0.35), "pip": (0.1, 1.3), "dip": (0.0, 1.1),
  "th_cmc": (0.6, 1.53), "th_axl": (0.3, 1.53), "th_mcp": (-0.25, 1.1), "th_ipl": (-0.25, 1.1),
}


def sample_close(names: list[str], n: int, dev) -> torch.Tensor:
  cols = []
  for nm in names:
    key = nm if nm.startswith("th_") else nm.split("_")[1]
    lo, hi = CLOSE[key]
    cols.append(lo + (hi - lo) * torch.rand(n, device=dev))
  return torch.stack(cols, -1)


def candidate_poses(n_samples: int = 100_000, seed: int = 0) -> dict[str, np.ndarray]:
  """Per finger (if, mf, rf, th): (k, 4) joint poses, in the finger's joint order, where only its pad touches the cube."""
  import mujoco

  from in_hand_rotation_mjlab.robots.leap_hand.leap_right_constants import LEAP_COLLISION, get_spec
  from in_hand_rotation_mjlab.robots.leap_hand.tac3d_fingertip import Tac3dFingertipEditor
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right.env_cfgs import HARDWARE_JOINT_RANGES as lim
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import CUBE_HALF

  spec = get_spec()
  LEAP_COLLISION.edit_spec(spec)
  Tac3dFingertipEditor().edit_spec(spec)
  # the standalone hand's palm sits 0.1 m lower than in the env (the robot's init_state lifts it)
  b = spec.worldbody.add_body(name="obj", pos=[HOME[0], HOME[1], HOME[2] - 0.1])
  b.add_geom(name="cyl", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CUBE_HALF, CUBE_HALF, 0], contype=0, conaffinity=0)
  m = spec.compile()
  d = mujoco.MjData(m)
  cyl = m.geom("cyl").id
  gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""  # noqa: E731
  palm = [g for g in range(m.ngeom) if gname(g).startswith("palm_collision")]
  fr = np.zeros(6)
  rng = np.random.default_rng(seed)
  out = {}
  for f in ("if", "mf", "rf", "th"):
    jn = [f"{f}_{j}" for j in (("cmc", "axl", "mcp", "ipl") if f == "th" else ("mcp", "rot", "pip", "dip"))]
    adr = [m.jnt_qposadr[m.joint(n).id] for n in jn]
    pad = m.geom(f"{f}_tac_pad").id
    others = [g for g in range(m.ngeom) if gname(g).startswith(f + "_") and g != pad and m.geom_contype[g] != 0
              and "_bs_" not in gname(g)]
    lo = np.array([lim[n][0] for n in jn]) * 0.95
    hi = np.array([lim[n][1] for n in jn]) * 0.95
    keep = []
    for q in lo + (hi - lo) * rng.random((n_samples, 4)):
      d.qpos[:] = 0
      d.qpos[adr] = q
      mujoco.mj_kinematics(m, d)
      if not -0.003 <= mujoco.mj_geomDistance(m, d, pad, cyl, 0.05, fr) <= 0.0005:
        continue
      if any(mujoco.mj_geomDistance(m, d, g, cyl, 0.01, fr) < 0.0005 for g in others):
        continue
      if any(mujoco.mj_geomDistance(m, d, g, p, 0.01, fr) < 0.001 for g in others + [pad] for p in palm):
        continue
      keep.append(q)
    out[f] = np.asarray(keep, dtype=np.float32).reshape(-1, 4)
    print(f"candidates {f}: {len(out[f])} / {n_samples}", flush=True)
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--envs", type=int, default=1024)
  ap.add_argument("--rounds", type=int, default=4)
  ap.add_argument("--close-s", type=float, default=2.0)
  ap.add_argument("--hold-s", type=float, default=1.5)
  ap.add_argument("--min-pads", type=int, default=3)
  ap.add_argument("--cube-jitter", type=float, default=0.008)
  ap.add_argument("--samples", type=int, default=100_000, help="kinematic samples per finger")
  ap.add_argument("--render", default=None, help="save a picture of a few kept holds to this prefix")
  ap.add_argument("--out", required=True)
  a = ap.parse_args()

  cfg = leap_right_tactile_env_cfg(play=False, pool_file="", displaced_prob=0.0, push=False)
  cfg.scene.num_envs = a.envs
  cfg.episode_length_s = 1e6
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan",)}
  cfg.events["reset_cube_pose"].params["pose_range"] = {
    "x": (-a.cube_jitter, a.cube_jitter), "y": (-a.cube_jitter, a.cube_jitter), "z": (0.002, 0.004),
    "yaw": (-math.pi, math.pi)}
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  dev = env.device
  robot, cube = env.scene["robot"], env.scene["cube"]
  term = env.action_manager.get_term("joint_pos")
  tid = term._target_ids
  names = [robot.joint_names[i] for i in tid.tolist()]
  dmax = term._delta_max
  home = torch.tensor(HOME, device=dev)
  cand = {f: torch.as_tensor(c, device=dev) for f, c in candidate_poses(a.samples).items()}
  if any(len(c) == 0 for c in cand.values()):
    raise SystemExit("a finger has no candidate pose")
  fingers = {f: [f"{f}_{j}" for j in (("cmc", "axl", "mcp", "ipl") if f == "th" else ("mcp", "rot", "pip", "dip"))]
             for f in cand}
  lims = robot.data.soft_joint_pos_limits[0][tid]
  lo_lim, hi_lim = lims[:, 0], lims[:, 1]
  n_close, n_hold = int(a.close_s / env.step_dt), int(a.hold_s / env.step_dt)
  n_check = max(1, int(0.5 / env.step_dt))
  keep = {k: [] for k in ("joint_pos", "joint_target", "cube_pos", "cube_quat")}
  stats = []
  for rnd in range(a.rounds):
    env.reset()
    q_close = torch.zeros(a.envs, len(names), device=dev)
    for f, c in cand.items():
      cols = [names.index(n) for n in fingers[f]]
      pick = c[torch.randint(0, len(c), (a.envs,), device=dev)]
      q_close[:, cols] = pick
    # press: flex the distal joints a little past the touching pose (the servo's current limit sets the force)
    for n in names:
      if n.endswith(("_pip", "_dip", "th_ipl", "th_mcp")):
        j = names.index(n)
        q_close[:, j] += 0.05 + 0.2 * torch.rand(a.envs, device=dev)
    q_close = torch.minimum(torch.maximum(q_close, lo_lim), hi_lim)
    ok = torch.ones(a.envs, dtype=torch.bool, device=dev)
    for t in range(n_close + n_hold):
      cmd = term._target - robot.data.encoder_bias[:, tid]
      act = ((q_close - cmd) / dmax).clamp(-1, 1)
      _, _, terminated, truncated, _ = env.step(act)
      ok &= ~(terminated | truncated)
      if t >= n_close + n_hold - n_check:
        p = cube.data.root_link_pos_w - env.scene.env_origins
        st = T.update_readings(env)
        Fp = st.f_true.norm(dim=-1)
        shell = env.scene.sensors[T.SHELL_SENSOR].data.force.norm(dim=-1).amax(-1)
        ok &= (p - home).norm(dim=-1) < 0.015
        ok &= T.cube_tilt(env) < 0.2
        ok &= cube.data.root_link_lin_vel_w.norm(dim=-1) < 0.02
        ok &= cube.data.root_link_ang_vel_w.norm(dim=-1) < 0.3
        ok &= ((Fp > 0.2) & (Fp < 6.0)).sum(-1) >= a.min_pads
        ok &= (Fp < 8.0).all(-1)
        ok &= shell < 0.3
    ids = ok.nonzero().squeeze(-1)
    stats.append(len(ids))
    print(f"round {rnd}: kept {len(ids)} / {a.envs}", flush=True)
    if len(ids):
      keep["joint_pos"].append(robot.data.joint_pos[ids].cpu())
      keep["joint_target"].append((term._target[ids] - robot.data.encoder_bias[ids][:, tid]).cpu())
      keep["cube_pos"].append((cube.data.root_link_pos_w[ids] - env.scene.env_origins[ids]).cpu())
      keep["cube_quat"].append(cube.data.root_link_quat_w[ids].cpu())
      if a.render and rnd == 0:
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        from render_state import render_env

        for k in ids[:3].tolist():
          render_env(env, f"{a.render}_{k}.png", env_id=k)
  if not keep["joint_pos"]:
    raise SystemExit("no holds kept: widen the closing ranges or relax the filters")
  out = {k: torch.cat(v).numpy().astype(np.float32) for k, v in keep.items()}
  out["joint_names"] = np.array(list(robot.joint_names))
  out["target_names"] = np.array(names)
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(a.out, **out)
  cp = out["cube_pos"]
  st_pads = None
  print(f"wrote {a.out}: {len(cp)} holds ({sum(stats)} of {a.envs * a.rounds}); cube position mean "
        f"({cp[:, 0].mean():.4f}, {cp[:, 1].mean():.4f}, {cp[:, 2].mean():.4f}) std {cp.std(0).round(4)}")
  qp = out["joint_target"]
  print("closing targets kept, mean per joint:", dict(zip(names, qp.mean(0).round(2).tolist())))


if __name__ == "__main__":
  main()
