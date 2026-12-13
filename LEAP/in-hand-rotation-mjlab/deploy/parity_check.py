"""Check the deployment stack against the training env, step by step, before touching hardware.

  uv run python deploy/parity_check.py --checkpoint <model.pt>                 # in-process
  uv run --with pyzmq python deploy/parity_check.py --checkpoint <model.pt> --zmq   # + server, wire, remap

Runs the task's play env (one env, the checkpoint's own policy driving it) and, at every control
step, gives the deployment side only what a robot would have -- the joint encoder reading -- then
compares:
  1. the actor observation it builds       vs the env's actor observation,
  2. the policy action                     vs the env's,
  3. the joint target after the step       vs the env action term's target (delta, lead clamp, limits),
  4. the 200 Hz setpoints of deploy/real_world/interp.py vs the setpoints the env sent its actuators
     at each physics substep (interpolation + per-substep lead re-clamp),
  5. (--zmq) the same targets through deploy/policy_server.py, the JSON wire format and the
     right-hand hardware remap of deploy/real_world/joint_map.py.
For tactile tasks the deployment side also gets the simulated sensors' resultant forces (sensor frames, N), the
input the Tac3D reader gives it on the robot, and the server runs with ``--touch client``.
Env resets (the cube drifting off) restart the deployment side too, as a new episode on the robot.
The training observation delay (0-1 random steps) is switched off on both sides so the comparison
is exact. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "real_world"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

from in_hand_rotation_mjlab.tasks.hand_cube import tactile as tactile_mdp  # noqa: E402
from policy import ACTION_TERM, DeployPolicy, _prepare_agent_cfg  # noqa: E402
from interp import SetpointInterpolator  # noqa: E402
from joint_map import POLICY_JOINT_NAMES, JointMap  # noqa: E402

TOL = 1e-5


def _short(names) -> list[str]:
  return [str(n).split("/")[-1] for n in names]


def _parse_args():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--task", default="Mjlab-Leap-Right-HandCube-Rotate")
  p.add_argument("--steps", type=int, default=1200, help="control steps (20 Hz: 1200 = 60 s)")
  p.add_argument("--device", default=None)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--zmq", action="store_true", help="also run the ZMQ server + client path (needs pyzmq)")
  p.add_argument("--hand", default=None, help="joint_map hand for the --zmq remap round trip (default: from the task id)")
  return p.parse_args()


class _Stat:
  def __init__(self, name):
    self.name, self.max, self.n = name, 0.0, 0

  def add(self, a, b):
    d = float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
    self.max, self.n = max(self.max, d), self.n + 1

  @property
  def ok(self):
    return self.n > 0 and self.max <= TOL

  def line(self):
    return f"  {'PASS' if self.ok else 'FAIL'}  {self.name:<58s} max |diff| = {self.max:.2e}  over {self.n}"


def _free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def main() -> int:
  args = _parse_args()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  t_start = time.time()

  # ---- the reference: the task's play env, driven by the checkpoint's policy ------------------------
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = args.seed
  for term in env_cfg.observations["actor"].terms.values():
    term.delay_min_lag = term.delay_max_lag = 0  # exact comparison (the deployment side runs without it too)
  # Recorded-grasp starts (tactile task) begin with joint targets deeper than the joints (the squeeze); the robot
  # starts from the open hand with target = measured pose, so compare that start.
  if env_cfg.events.pop("reset_from_hold_pool", None) is not None:
    print("[parity] episodes start from the open hand (as on the robot), not from recorded grasps")
  agent_cfg = load_rl_cfg(args.task)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(args.task) or OnPolicyRunner)(vec, _prepare_agent_cfg(agent_cfg), device=device)
  runner.load(args.checkpoint, map_location=device)
  env_policy = runner.get_inference_policy(device=device)
  robot = env.scene["robot"]
  term = env.action_manager.get_term(ACTION_TERM)
  substeps = int(env.cfg.decimation)

  # record what the env sends the actuators at every physics substep, and the joint angle it clamps against
  substep_log: list[tuple[np.ndarray, np.ndarray]] = []
  orig_apply = term.apply_actions

  def _recording_apply():
    q_live = robot.data.joint_pos[0].detach().cpu().numpy().copy()
    orig_apply()
    substep_log.append((q_live, robot.data.joint_pos_target[0].detach().cpu().numpy().copy()))

  term.apply_actions = _recording_apply

  # ---- the deployment side ----------------------------------------------------------------------------
  dp = DeployPolicy(args.task, args.checkpoint, device=device, obs_delay=False, check_plant=False)
  lead = None if dp.max_lead is None else dp.max_lead.cpu().numpy()
  interp = SetpointInterpolator(substeps, max_lead=lead, interpolate=bool(term.cfg.interpolate_decimation))

  checks = {
    "joint order (deploy vs env)": list(dp.joint_names) == list(robot.joint_names),
    "joint order (joint_map.POLICY_JOINT_NAMES vs env)": POLICY_JOINT_NAMES == _short(robot.joint_names),
    "default pose (deploy vs env)": torch.allclose(dp.default_joint_pos, robot.data.default_joint_pos[0]),
    "soft joint limits (deploy vs env)": torch.allclose(dp.soft_joint_pos_limits, robot.data.soft_joint_pos_limits[0]),
    "control period (deploy vs env)": abs(dp.step_dt - env.step_dt) < 1e-9,
  }

  client = server = jm = None
  if args.zmq:
    from policy_client import PolicyClient

    port = _free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, os.path.join(HERE, "policy_server.py"), "--checkpoint", args.checkpoint,
                               "--task", args.task, "--bind", endpoint, "--log-every", "0",
                               "--touch", "client"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    client = PolicyClient(endpoint, timeout_ms=10000)
    t0 = time.time()
    while True:
      try:
        client.ping(timeout_ms=2000)
        break
      except TimeoutError:
        if server.poll() is not None or time.time() - t0 > 600:
          print(server.stdout.read() if server.stdout else "", file=sys.stderr)
          raise RuntimeError("policy_server.py did not come up")
    md = client.init()
    checks["joint order (server metadata vs joint_map)"] = _short(md["joint_names"]) == POLICY_JOINT_NAMES
    checks["default pose (server metadata vs env)"] = np.allclose(md["default_joint_pos"], robot.data.default_joint_pos[0].cpu().numpy())
    jm = JointMap(args.hand or ("left" if "-Left-" in args.task else "right"))

  stats = {k: _Stat(k) for k in (
    "1. actor observation", "2. policy action", "3. joint target after each step", "   joint target at reset",
    "4. 200 Hz setpoints (interp.py vs env actuator targets)", "5. ZMQ + remap: joint target after each step",
    "   ZMQ + remap: joint target at reset")}
  lead_active = limit_active = resets = touch_steps = 0
  touch_max = 0.0
  biased_max = 0.0

  def _start_episode():
    q = robot.data.joint_pos_biased[0]
    t_ref = term._target[0].detach().cpu().numpy()
    stats["   joint target at reset"].add(dp.reset(q), t_ref)
    interp.start(t_ref)
    if client is not None:
      t = jm.hw_to_policy(jm.policy_to_hw(client.reset(jm.hw_to_policy(jm.policy_to_hw(q.cpu().numpy())))))
      stats["   ZMQ + remap: joint target at reset"].add(t, t_ref)

  obs = vec.get_observations()
  _start_episode()
  with torch.no_grad():
    for _ in range(args.steps):
      q_t = robot.data.joint_pos_biased[0]  # what the encoders read
      biased_max = max(biased_max, float((q_t - robot.data.joint_pos[0]).abs().max()))
      q_np = q_t.cpu().numpy().copy()

      touch = None
      if dp.needs_touch:  # what the robot's Tac3D reader would hand over: each pad's force, sensor frame, N
        touch = tactile_mdp.update_readings(env).f_true[0].detach().cpu().numpy().copy()
        n = float(np.linalg.norm(touch, axis=1).max())
        touch_steps += int(n >= tactile_mdp.PLAY_THRESHOLD)
        touch_max = max(touch_max, n)
      target_dp, dbg = dp.step(q_t, touch, return_debug=True)
      action_env = env_policy(obs)
      stats["1. actor observation"].add(dbg["obs"].cpu().numpy(), obs["actor"][0].cpu().numpy())
      stats["2. policy action"].add(dbg["action"].cpu().numpy(),
                                    torch.clamp(action_env[0], -agent_cfg.clip_actions, agent_cfg.clip_actions).cpu().numpy())
      target_zmq = None
      if client is not None:
        q_hw = jm.policy_to_hw(q_np)  # the robot's reading, in hardware order
        target_zmq = jm.hw_to_policy(jm.policy_to_hw(client.step(jm.hw_to_policy(q_hw), touch=touch)))

      substep_log.clear()
      obs, _, dones, _ = vec.step(action_env)
      if bool(dones[0]):  # the env reset this episode: its pre-reset target is gone, start over on both sides
        resets += 1
        _start_episode()
        continue

      t_ref = term._target[0].detach().cpu().numpy()
      stats["3. joint target after each step"].add(target_dp, t_ref)
      if target_zmq is not None:
        stats["5. ZMQ + remap: joint target after each step"].add(target_zmq, t_ref)
      if lead is not None and np.any(np.abs(t_ref - q_np) >= lead - 1e-6):
        lead_active += 1
      if np.any(t_ref <= dp._limit_lo.cpu().numpy() + 1e-6) or np.any(t_ref >= dp._limit_hi.cpu().numpy() - 1e-6):
        limit_active += 1

      interp.set_target(target_dp)
      for q_live, sp_env in substep_log:
        stats["4. 200 Hz setpoints (interp.py vs env actuator targets)"].add(interp.next(q_live), sp_env)

  if client is not None:
    client.close(shutdown_server=True)
    try:
      server.wait(timeout=30)
    except subprocess.TimeoutExpired:
      server.kill()
  dp.close()

  print(f"\nParity check: {args.task}\n  checkpoint {args.checkpoint}\n  {args.steps} control steps "
        f"({args.steps * env.step_dt:.0f} s), {resets} env resets, device {device}, {time.time() - t_start:.0f} s\n")
  ok = True
  for name, passed in checks.items():
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    ok &= bool(passed)
  for key, s in stats.items():
    if s.n == 0 and key.startswith(("5.", "   ZMQ")) and not args.zmq:
      print(f"  skip  {key}  (run with --zmq)")
      continue
    print(s.line())
    ok &= s.ok
  print(f"\n  coverage: lead clamp active on {lead_active} steps, a joint at its soft limit on {limit_active} steps, "
        f"encoder bias max {biased_max:.1e} rad (training has none on this task)")
  if dp.needs_touch:
    print(f"  touch: a pad in contact on {touch_steps} of {args.steps} steps, largest pad force {touch_max:.2f} N")
  print(f"\n{'ALL CHECKS PASSED' if ok else 'PARITY FAILED'}")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
