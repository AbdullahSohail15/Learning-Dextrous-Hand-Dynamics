"""The simulated right Tac3D LEAP hand as the "real" hand of identification (experiment 01, stage 1).

E parallel hands in one mjlab scene (the cube task's scene, ``tasks.leap_cube_env_cfg``), each on its own ``ServoModel``
truth (``servo_model.unknown_hand``): the law's per-env tensors, the armature, the viscous damping and the lag are set
per env after the reset. Commands go straight to the joint position targets every physics step (5 ms), like the real
host's 200 Hz setpoint stream; the action manager, rewards, resets and pushes are bypassed. The cube is parked far
from the hand during free motion and placed at HOME for squeeze chunks.

``run`` logs what the real hand can measure (``fit.py`` format): command, joint angle and velocity, motor current, and
each Tac3D pad's contact force and point (env frame). The truth itself is never logged into the data used by the fit;
the collector only keeps the models' names for the scoring scripts.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..servo_model import JOINTS, ServoModel

PARK = (0.40, 0.40, 0.30)  # env frame, m: away from every finger


class SimHand:
    def __init__(self, hands: list[ServoModel], device: str = "cuda:0", seed: int = 0):
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.managers.event_manager import RecomputeLevel

        from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
        from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOME, OPEN_POSE

        from ..tasks import leap_cube_env_cfg

        self.T, self.HOME, self.dev = T, HOME, device
        self.hands = hands
        # the delay buffer must hold every truth's lag (its size is the cfg's max lag); each env's lag is set below
        import dataclasses

        base = dataclasses.replace(hands[0].nominal(), lag=(0, max(h.lag[1] for h in hands)))
        cfg = leap_cube_env_cfg(plant=base, touch=True, play=True, hand_masses="nominal")  # a fixed hand: the masses of model.mjb
        for k in [k for k in cfg.events if k.startswith("reset_from_hold") or k.startswith("reset_displaced")]:
            cfg.events.pop(k)
        cfg.scene.num_envs = len(hands)
        cfg.seed = seed
        self.env = env = ManagerBasedRlEnv(cfg=cfg, device=device)
        env.reset()
        self.robot, self.cube = env.scene["robot"], env.scene["cube"]
        self.act = [a for a in self.robot.actuators][0]
        names = list(self.robot.joint_names)
        self.jidx = torch.tensor([names.index(j) for j in JOINTS], device=device)  # entity order -> JOINTS
        tnames = list(self.act._target_names)
        self.tidx = torch.tensor([tnames.index(j) for j in JOINTS], device=device)  # actuator order -> JOINTS
        self.dof = self.robot.indexing.joint_v_adr[self.jidx]  # global dof addresses, JOINTS order
        self.qadr = self.robot.indexing.joint_q_adr[self.jidx]
        self.open_pose = torch.tensor([OPEN_POSE[j] for j in JOINTS], device=device)
        self.dt = float(env.physics_dt)
        self.E = len(hands)
        # per-env truths (the plant, not the identification)
        for e, h in enumerate(hands):
            for k in ("current_gain", "current_damping", "current_limit", "torque_constant", "gear_friction",
                      "dry_friction", "stiction_friction"):
                v = torch.tensor(h.per_joint[k], dtype=torch.float, device=device)
                getattr(self.act, k)[e, self.tidx] = v
            env.sim.model.dof_armature[e, self.dof] = torch.tensor(h.per_joint["armature"], device=device)
            env.sim.model.dof_damping[e, self.dof] = torch.tensor(h.per_joint["viscous_damping"], device=device)
        self.act.stiction_joints = (self.act.stiction_friction > 0).any(0)
        self.act._has_stiction = bool(self.act.stiction_joints.any())
        env.sim.recompute_constants(RecomputeLevel.set_const_0)
        lags = torch.tensor([h.lag[0] for h in hands], device=device)
        if self.act.has_delay:
            self.act.set_lags(lags, torch.arange(self.E, device=device))
        assert all(h.lag[0] == h.lag[1] for h in hands), "a truth has one lag"
        self.home = torch.tensor(HOME, device=device)
        self.origins = env.scene.env_origins
        self.parked = torch.ones(self.E, dtype=torch.bool, device=device)
        self.goto(self.open_pose.expand(self.E, -1), steps=200)

    # ---------------------------------------------------------------- cube
    def _cube_state(self, pos_local, yaw):
        n = len(yaw)
        st = torch.zeros(n, 13, device=self.dev)
        st[:, :3] = pos_local
        st[:, 3] = torch.cos(yaw / 2)
        st[:, 6] = torch.sin(yaw / 2)
        return st

    def park(self, envs):
        envs = torch.as_tensor(envs, device=self.dev, dtype=torch.long)
        if len(envs):
            pos = self.origins[envs] + torch.tensor(PARK, device=self.dev)
            self.cube.write_root_state_to_sim(self._cube_state(pos, torch.zeros(len(envs), device=self.dev)), envs)
            self.parked[envs] = True

    def place(self, envs, rng: np.random.Generator):
        envs = torch.as_tensor(envs, device=self.dev, dtype=torch.long)
        if len(envs):
            yaw = torch.tensor(rng.uniform(-math.pi, math.pi, len(envs)), dtype=torch.float, device=self.dev)
            pos = self.origins[envs] + self.home + torch.tensor((0.0, 0.0, 0.003), device=self.dev)
            self.cube.write_root_state_to_sim(self._cube_state(pos, yaw), envs)
            self.parked[envs] = False

    # ---------------------------------------------------------------- stepping
    def step(self, targets_joints: torch.Tensor):
        """One physics step with (E, 16) targets in JOINTS order."""
        env = self.env
        if self.parked.any():
            ids = torch.nonzero(self.parked).flatten()
            pos = self.origins[ids] + torch.tensor(PARK, device=self.dev)
            self.cube.write_root_state_to_sim(self._cube_state(pos, torch.zeros(len(ids), device=self.dev)), ids)
        tgt = self.robot.data.joint_pos_target.clone()
        tgt[:, self.jidx] = targets_joints
        self.robot.set_joint_position_target(tgt)
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(dt=self.dt)

    def goto(self, pose, steps=200):
        for _ in range(steps):
            self.step(pose)

    def read(self):
        """Measured channels (E, ...) in JOINTS order; pad force on the finger and point in the env frame."""
        q = self.robot.data.joint_pos[:, self.jidx]
        qd = self.robot.data.joint_vel[:, self.jidx]
        cur = self.act.current[:, self.tidx]
        F, P = self.T._pad_world(self.env)  # force of the pad sensor (primary pad, secondary cube), world
        found = F.norm(dim=-1, keepdim=True) > 1e-6
        P = torch.where(found, P - self.origins[:, None], torch.zeros_like(P))
        return q, qd, cur, PAD_FORCE_SIGN * F, P

    @torch.no_grad()
    def run(self, cmd: np.ndarray, kind: np.ndarray, events: list[list[tuple[int, str]]], rng: np.random.Generator) -> dict:
        """Play (T, E, 16) commands. ``events[e]``: (step, "place" | "park") for env e. Returns the log arrays."""
        Tn = cmd.shape[0]
        out = {k: np.zeros((Tn, self.E, 16), np.float32) for k in ("q", "qd", "cur")}
        out["pad_F"] = np.zeros((Tn, self.E, 4, 3), np.float32)
        out["pad_P"] = np.zeros((Tn, self.E, 4, 3), np.float32)
        ev = {}
        for e, lst in enumerate(events):
            for t, what in lst:
                ev.setdefault(t, []).append((e, what))
        c = torch.as_tensor(cmd, dtype=torch.float, device=self.dev)
        for t in range(Tn):
            for e, what in ev.get(t, ()):
                (self.place([e], rng) if what == "place" else self.park([e]))
            self.step(c[t])
            q, qd, cur, F, P = self.read()
            out["q"][t], out["qd"][t], out["cur"][t] = q.cpu().numpy(), qd.cpu().numpy(), cur.cpu().numpy()
            out["pad_F"][t], out["pad_P"][t] = F.cpu().numpy(), P.cpu().numpy()
        out["cmd"] = cmd.astype(np.float32)
        out["kind"] = kind.astype(np.int8)
        return out

    def static_fields(self) -> dict:
        """The log's address arrays and constants (``fit.py``)."""
        m = self.env.sim.mj_model
        jid = [m.dof_jntid[int(d)] for d in self.dof.tolist()]
        return dict(qpos_index=self.qadr.cpu().numpy(), dof_index=self.dof.cpu().numpy(),
                    pad_body=self.T.tac(self.env).body_ids_global.cpu().numpy(),
                    lo=np.array([m.jnt_range[j][0] for j in jid]), hi=np.array([m.jnt_range[j][1] for j in jid]),
                    dt=np.float64(self.dt), host_period=np.float64(1.0 / self.hands[0].host_rate_hz),
                    lead_clamp=np.float64(self.hands[0].lead_clamp))

    def save_model(self, path):
        import mujoco

        mujoco.mj_saveModel(self.env.sim.mj_model, str(path), None)

    def close(self):
        self.env.close()


#: the pad contact sensor (primary pad, secondary cube) reports the force on the cube: the force on the finger is its
#: negative. Checked on held squeezes (2026-12-12, simhand0): with -1, 87 % of joint-samples at rest in contact satisfy
#: |K_t I - bias + tau_c| <= f0 + mu L + f_s (static friction bound); with +1, 22 %.
PAD_FORCE_SIGN = -1.0
