"""LEAP experiment 02: roll out Team06's joints-only cube-yaw policy (``proprio_mirror``, unchanged) on a plant and log
every physics step (5 ms), for the estimator (``leap_cube/control/estimator.py``) and its scoring.

The env is the policy's own training env (``leap_right_tac3d_proprio_env_cfg``) with the hand on ``--plant``. Use a
simulated hand's truth with ``--nominal`` (exp 01's ``truth/simhand<k>.json``) to play the "real hand". The policy acts
deterministically at 20 Hz.

Logged (``<output>/rollout.npz``, (T, E, ...) arrays). What the real hand measures, in ``fit.py``'s format and time
alignment (row t's current acts during the step from state t-1 to t):
  cmd, q, qd, cur (T, E, 16)                         joint target, angle, velocity, motor current (JOINTS order)
Truth, for scoring only (never an estimator input):
  pad_F, pad_P (T, E, 4, 3)                          Tac3D pad force ON THE FINGER and point, env frame
  tau_contact (T, E, 16)                             contact torque on the hand joints (all contacts, any link)
  at_limit (T, E, 16)                                a joint-limit constraint is active
  cube_pos (T, E, 3), cube_quat (T, E, 4)            env frame, wxyz
  episode (T, E)                                     episode counter (the env resets in place)
plus ``static.npz`` (fit.py's address arrays) and ``model.mjb``.

  MUJOCO_GL=egl uv run --frozen python ../scripts/evaluate/collect_policy_sim.py \\
      --policy <Team06>/models/proprio_mirror/model_2999.pt \\
      --plant ../artifacts/exp01/sim/explore/truth/simhand0.json --nominal --output ../artifacts/exp02/rollouts/simhand0
"""
import argparse
import json
import sys
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--policy", required=True)
p.add_argument("--plant", default="gear", help="gear | ServoModel JSON")
p.add_argument("--nominal", action="store_true", help="no servo randomization (the plant exactly as given)")
p.add_argument("--no-contact-dr", action="store_true",
               help="no cube mass / centre-of-mass / fingertip-friction randomization (the model's values: a diagnostic)")
p.add_argument("--envs", type=int, default=32)
p.add_argument("--seconds", type=float, default=40.0)
p.add_argument("--seed", type=int, default=123)
p.add_argument("--device", default="cuda:0")
p.add_argument("--output", required=True)
args = p.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)
(out / "args.json").write_text(json.dumps(vars(args), indent=1))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import in_hand_rotation_mjlab.tasks  # noqa: E402,F401
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T  # noqa: E402
from in_hand_rotation_mjlab.utils.rl import prepare_agent_cfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from leap_cube.servo_model import JOINTS  # noqa: E402
from leap_cube.tasks import leap_cube_env_cfg  # noqa: E402

TASK = "Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Proprio"
dev = args.device
cfg = leap_cube_env_cfg(args.plant, touch=False, nominal=args.nominal, base="proprio")
cfg.scene.num_envs = args.envs
cfg.seed = args.seed
cfg.episode_length_s = args.seconds + 5.0
cfg.curriculum = {}
if args.no_contact_dr:
    for k in ("dr_cube_com", "dr_cube_mass", "dr_tac_friction"):
        cfg.events.pop(k, None)
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
wenv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
runner = OnPolicyRunner(wenv, prepare_agent_cfg(load_rl_cfg(TASK)), device=dev)
runner.load(args.policy, map_location=dev)
policy = runner.get_inference_policy(device=dev)

robot, cube = env.scene["robot"], env.scene["cube"]
act = list(robot.actuators)[0]
names = list(robot.joint_names)
jidx = torch.tensor([names.index(j) for j in JOINTS], device=dev)
tnames = list(act._target_names)
tidx = torch.tensor([tnames.index(j) for j in JOINTS], device=dev)
dof = robot.indexing.joint_v_adr[jidx]
qadr = robot.indexing.joint_q_adr[jidx]
origins = env.scene.env_origins
m = env.sim.mj_model
jid = [m.dof_jntid[int(d)] for d in dof.tolist()]
lo = torch.tensor([m.jnt_range[j][0] for j in jid], device=dev)
hi = torch.tensor([m.jnt_range[j][1] for j in jid], device=dev)
np.savez(out / "static.npz", qpos_index=qadr.cpu().numpy(), dof_index=dof.cpu().numpy(),
         pad_body=T.tac(env).body_ids_global.cpu().numpy(), lo=lo.cpu().numpy(), hi=hi.cpu().numpy(),
         dt=np.float64(env.physics_dt), host_period=np.float64(1 / 80), lead_clamp=np.float64(0.15))
mujoco.mj_saveModel(m, str(out / "model.mjb"), None)

FRICTION_DOF, LIMIT_JOINT = 1, 3
episode = torch.zeros(args.envs, dtype=torch.long, device=dev)
rec = {k: [] for k in ("cmd", "q", "qd", "cur", "pad_F", "pad_P", "tau_contact", "at_limit", "cube_pos", "cube_quat",
                       "episode")}


def record():
    d = env.sim.data
    efc = d.efc
    nv = m.nv
    rows = torch.arange(efc.type.shape[1], device=dev)
    valid = rows < d.nefc.unsqueeze(-1)
    own = lambda typ: (efc.type == typ) & valid  # noqa: E731
    fr = torch.zeros(args.envs, nv, device=dev).scatter_add_(1, torch.where(own(FRICTION_DOF), efc.id, 0),
                                                            torch.where(own(FRICTION_DOF), efc.force, 0.0))
    lim_f = torch.zeros(args.envs, nv, device=dev).scatter_add_(1, torch.where(own(LIMIT_JOINT), efc.id, 0),
                                                               torch.where(own(LIMIT_JOINT), efc.force, 0.0))
    # limit rows are indexed by joint id; the hand's joints are single-dof (joint id -> its dof)
    jdof = torch.as_tensor(m.jnt_dofadr, device=dev)
    lim = torch.zeros(args.envs, nv, device=dev)
    lim[:, jdof] = lim_f[:, :len(jdof)]
    q = d.qpos[:, qadr]
    sgn = torch.where(q < 0.5 * (lo + hi), 1.0, -1.0)  # +1 at the lower limit, -1 at the upper
    tau_c = d.qfrc_constraint[:, dof] - fr[:, dof] - sgn * lim[:, dof]
    F, P = T._pad_world(env)
    found = F.norm(dim=-1, keepdim=True) > 1e-6
    P = torch.where(found, P - origins[:, None], torch.zeros_like(P))
    rec["cmd"].append(robot.data.joint_pos_target[:, jidx])
    rec["q"].append(q)
    rec["qd"].append(d.qvel[:, dof])
    rec["cur"].append(act.current[:, tidx])
    rec["pad_F"].append(-F)  # the sensor reports the force on the cube (sim_hand.PAD_FORCE_SIGN)
    rec["pad_P"].append(P)
    rec["tau_contact"].append(tau_c)
    rec["at_limit"].append(lim[:, dof] != 0)
    rec["cube_pos"].append(cube.data.root_link_pos_w - origins)
    rec["cube_quat"].append(cube.data.root_link_quat_w)
    rec["episode"].append(episode.clone())


_update = env.scene.update


def update_and_record(dt):
    _update(dt=dt)
    record()


env.scene.update = update_and_record
obs = wenv.get_observations()
obs = obs[0] if isinstance(obs, tuple) else obs
steps = int(round(args.seconds / env.step_dt))
with torch.no_grad():
    for t in range(steps):
        obs, _, done, _ = wenv.step(policy(obs))
        episode += done.long()
env.scene.update = _update
arr = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
arr["at_limit"] = arr["at_limit"].astype(bool)
np.savez_compressed(out / "rollout.npz", **arr)
env.close()
yaw = np.unwrap(2 * np.arctan2(arr["cube_quat"][..., 3], arr["cube_quat"][..., 0]), axis=0)
same = arr["episode"][-1] == arr["episode"][0]
print(f"[collect] {steps} policy steps x {args.envs} envs -> {out}/rollout.npz; resets {int((arr['episode'][-1]).sum())}; "
      f"mean yaw rate (envs without reset) {float(((yaw[-1] - yaw[0]) / args.seconds)[same].mean()):.3f} rad/s")
