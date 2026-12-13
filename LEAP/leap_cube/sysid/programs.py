"""Self-exploration programs for the LEAP hand (experiment 01): 3 s chunks of joint commands at the 200 Hz host rate.

  free     1-2 fingers move, the others hold; per moving joint, segments of 0.15-0.8 s: a jump anywhere in the range (current limit, K_t), a small step of
           0.02-0.25 rad (current law, armature), or a slow ramp at 0.05-0.6 rad/s (friction, stiction); cube parked
  squeeze  the cube at HOME; the thumb and 1-3 fingers close past a recorded hold pose (``hold pool`` of the cube task) by
           5-35 % of the open-to-hold distance, hold, ease off, press again (gear friction and K_t under load, with the
           Tac3D pads measuring the force); drawn until the whole path keeps the fingers >= 1 mm apart (``make_squeeze``)

Safety screen (``Screen``): the commanded path, sampled every 0.1 s and between consecutive samples, through the hand's
kinematics (CPU MuJoCo, the hand model only): MuJoCo's collision pass with every geom's margin at ``margin``: no two
geoms of different fingers closer than ``margin`` (the palm is not screened: flexing into it is within the hardware ranges). On the real hand the joints follow their commands to ~0.01 rad, so the commanded path is a
close proxy for the motion.

Design (``choose``): greedy D-optimal. Each candidate free chunk is rolled through the current model (``law.rollout``,
joints decoupled, link inertia and gravity at the commanded pose) to predict the regressor rows of ``fit.regressors``;
the chunk that most increases sum_j log det(F_j + Y_jᵀ Y_j) is kept (F_j: the information of the data so far).
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..servo_model import JOINTS, ServoModel
from . import law

CHUNK_S = 3.0
DT = 0.005


def joint_ranges(margin: float = 0.08):
    from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right.env_cfgs import HARDWARE_JOINT_RANGES

    lo = np.array([HARDWARE_JOINT_RANGES[j][0] for j in JOINTS]) + margin
    hi = np.array([HARDWARE_JOINT_RANGES[j][1] for j in JOINTS]) - margin
    return lo, hi


FINGER_JOINTS = {f: [i for i, j in enumerate(JOINTS) if j.startswith(f + "_")] for f in ("if", "mf", "rf", "th")}


def free_chunk(rng: np.random.Generator, start: np.ndarray, lo, hi, T: int | None = None, speed_scale: float = 1.0,
               fingers: tuple[int, int] = (1, 2)):
    """(T, 16) commands continuing from ``start``: ``fingers`` = (min, max) of fingers that move (all four joints of
    each), the others hold their level. ``speed_scale`` < 1 slows the ramps and shrinks the jumps (the real hand's
    first seconds)."""
    T = T or int(round(CHUNK_S / DT))
    out = np.repeat(np.asarray(start, float)[None], T, 0)
    k = int(rng.integers(fingers[0], fingers[1] + 1))
    moving = [j for f in rng.choice(list(FINGER_JOINTS), size=k, replace=False) for j in FINGER_JOINTS[f]]
    for j in moving:
        t, level = 0, float(start[j])
        while t < T:
            hold = int(rng.uniform(0.15, 0.8) / DT)
            u = rng.random()
            if u < 0.30:  # jump
                new = rng.uniform(lo[j], hi[j])
                new = level + speed_scale * (new - level)
                seg = np.full(hold, new)
            elif u < 0.75:  # small step
                new = np.clip(level + rng.choice([-1, 1]) * rng.uniform(0.02, 0.25), lo[j], hi[j])
                seg = np.full(hold, new)
            else:  # ramp, then hold
                new = rng.uniform(lo[j], hi[j])
                v = rng.uniform(0.05, 0.6) * speed_scale
                n = max(1, int(abs(new - level) / v / DT))
                seg = np.concatenate([np.linspace(level, new, n + 1)[1:], np.full(hold, new)])
            k = min(len(seg), T - t)
            out[t:t + k, j] = seg[:k]
            t += k
            level = float(out[t - 1, j])
    return out


def squeeze_chunk(rng: np.random.Generator, open_pose: np.ndarray, hold_pose: np.ndarray, T: int | None = None):
    """(T, 16) commands, (T,) kind, [(step, event)]: open, place the cube, two presses past ``hold_pose``, open, park."""
    T = T or int(round(CHUNK_S / DT))
    fingers = ["th"] + list(rng.choice(["if", "mf", "rf"], size=int(rng.integers(1, 4)), replace=False))
    act = np.array([j[:2] in fingers for j in JOINTS])
    cmd = np.repeat(open_pose[None], T, 0).astype(float)
    kind = np.full(T, -1, np.int8)
    s = lambda sec: int(round(sec / DT))

    def press(t0, t1, depth):
        target = np.where(act, open_pose + (hold_pose - open_pose) * (1.0 + depth), open_pose)
        ramp = s(0.25)
        for t in range(t0, t1):
            a = min(1.0, (t - t0) / ramp)
            cmd[t] = open_pose + (target - open_pose) * a
        kind[t0:t1] = 1

    press(s(0.6), s(1.6), rng.uniform(0.05, 0.35))
    ease = np.where(act, open_pose + (hold_pose - open_pose) * 0.7, open_pose)
    cmd[s(1.6):s(1.9)] = ease
    kind[s(1.6):s(1.9)] = 1
    for t in range(s(1.9), s(2.7)):
        cmd[t] = ease
    press(s(1.9), s(2.7), rng.uniform(0.05, 0.35))
    events = [(s(0.4), "place"), (T - 1, "park")]
    return cmd, kind, events


def make_squeeze(rng: np.random.Generator, open_pose, pool, screen: "Screen", start, tries: int = 30):
    """A squeeze chunk whose whole commanded path keeps the fingers apart (``screen``, e.g. a 1 mm margin): the cube stops
    the fingers before their targets, so no finger-on-finger contact at the targets means none during the press (the
    pads cannot measure such contact, on the real hand either). None when no draw passes."""
    for _ in range(tries):
        c, kind, ev = squeeze_chunk(rng, open_pose, pool[rng.integers(len(pool))].astype(float))
        if screen.ok(c, start):
            return c, kind, ev
    return None


#: links that must not touch the palm (the thumb's proximal link swings across it)
DISTAL = ("if_md", "if_ds", "if_tac", "mf_md", "mf_ds", "mf_tac", "rf_md", "rf_ds", "rf_tac", "th_px", "th_ds", "th_tac")


class Screen:
    """Self-collision screen of commanded paths on the hand's kinematics (CPU MuJoCo's own collision pass, every geom's
    margin set to ``margin``): a contact closer than ``margin`` between geoms of two different fingers, or between the
    palm and a finger's distal links (``DISTAL``; the base links sit against the palm by construction), fails. Such
    contacts put unmeasured forces on the joints (the Tac3D pads only see the cube)."""

    def __init__(self, mjb, qpos_index, margin: float = 0.003):
        self.m = m = mujoco.MjModel.from_binary_path(str(mjb))
        self.d = mujoco.MjData(m)
        self.qa = np.asarray(qpos_index, int)
        self.margin = margin
        m.geom_margin[:] = margin
        m.geom_gap[:] = 0.0

        def group(body):
            while body > 0:
                base = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body) or "").rsplit("/", 1)[-1]
                for f in ("if", "mf", "rf", "th"):
                    if base.startswith(f + "_"):
                        return f
                body = m.body_parentid[body]
            return None

        self.finger = np.array([group(m.geom_bodyid[g]) or "" for g in range(m.ngeom)], dtype=object)
        bname = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").rsplit("/", 1)[-1]
                 for g in range(m.ngeom)]
        self.palm = np.array([b == "palm" for b in bname])
        self.distal = np.array([b in DISTAL for b in bname])

    def min_distance(self, q: np.ndarray) -> float:
        """The smallest distance among MuJoCo's contacts between two different fingers or the palm and a distal link
        (inf when none)."""
        m, d = self.m, self.d
        d.qpos[self.qa] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        best = np.inf
        for c in d.contact[:d.ncon]:
            fa, fb = self.finger[c.geom1], self.finger[c.geom2]
            g1, g2 = c.geom1, c.geom2
            if (fa and fb and fa != fb) or (self.palm[g1] and self.distal[g2]) or (self.palm[g2] and self.distal[g1]):
                best = min(best, float(c.dist))
        return best

    def ok(self, cmd: np.ndarray, start: np.ndarray, every: int = 20) -> bool:
        pts = [start] + [cmd[t] for t in range(every - 1, len(cmd), every)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            for a in (0.5, 1.0):
                if self.min_distance(p0 + a * (p1 - p0)) < self.margin:
                    return False
        return True


class Designer:
    """Greedy D-optimal choice among free-chunk candidates under the current model (module docstring)."""

    def __init__(self, mjb, qpos_index, dof_index, lo_hi):
        self.m = mujoco.MjModel.from_binary_path(str(mjb))
        self.d = mujoco.MjData(self.m)
        self.qa, self.va = np.asarray(qpos_index, int), np.asarray(dof_index, int)
        self.arm = self.m.dof_armature[self.va].copy()
        self.lo, self.hi = (torch.as_tensor(x, dtype=torch.float64) for x in lo_hi)
        self.M = np.zeros((self.m.nv, self.m.nv))

    def _inertia_gravity(self, q):
        d, m = self.d, self.m
        d.qpos[self.qa] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_crb(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_fullM(m, d, self.M)
        res = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, res)
        return np.diag(self.M)[self.va] - self.arm, res[self.va]

    def predict_rows(self, model: ServoModel, cmds: list[np.ndarray], q0: np.ndarray, every: int = 20):
        """Predicted regressor rows per candidate: list of 16 arrays (N, 6)."""
        B, T = len(cmds), len(cmds[0])
        c = torch.as_tensor(np.stack(cmds, 1))  # (T, B, 16)
        m_link = torch.zeros(T, B, 16, dtype=torch.float64)
        bias = torch.zeros_like(m_link)
        for b in range(B):
            for t0 in range(0, T, every):
                mi, gi = self._inertia_gravity(cmds[b][t0])
                m_link[t0:t0 + every, b] = torch.as_tensor(mi)
                bias[t0:t0 + every, b] = torch.as_tensor(gi)
        p = law.params_tensor(model)
        q0t = torch.as_tensor(np.repeat(q0[None], B, 0))
        ticks = law.tick_mask(T, 0.0, 1 / model.host_rate_hz, DT)
        q = law.rollout(p, c, q0t, torch.zeros_like(q0t), m_link, bias, torch.zeros_like(m_link), self.lo, self.hi,
                        model.lag[0], ticks, host_period=1 / model.host_rate_hz, lead_clamp=model.lead_clamp,
                        stiction_speed=model.stiction_speed, dt=DT)
        # the fit's alignment (fit.py): row t = the step from state t-1 to t
        q_pre = torch.cat([q0t[None], q[:-1]], 0)
        qd = (q - q_pre) / DT
        qd_pre = torch.cat([torch.zeros_like(qd[:1]), qd[:-1]], 0)
        qdd = (qd - qd_pre) / DT
        goal = law.driver_goal(c, q_pre, model.lag[0], 0.0, 1 / model.host_rate_hz, model.lead_clamp, DT)
        I = law.current(goal, q_pre, qd_pre, p)
        rows = []
        for b in range(B):
            per = []
            for j in range(16):
                v, v0 = qd[:, b, j].numpy(), qd_pre[:, b, j].numpy()
                sgn = np.sign(v)
                L = np.abs(bias[:, b, j].numpy())
                A = np.stack([I[:, b, j].numpy(), -qdd[:, b, j].numpy(), -v, -sgn, -L * sgn,
                              -(np.abs(v0) < model.stiction_speed).astype(float) * sgn], 1)
                per.append(A[(np.abs(v) > 0.01) & (np.abs(v0) > 0.01) & (np.sign(v0) == sgn)])
            rows.append(per)
        return rows, q[-1].numpy()

    @staticmethod
    def score(F: list[np.ndarray], rows: list[np.ndarray], ridge: float = 1e-9) -> float:
        s = 0.0
        for j in range(16):
            G = F[j] + rows[j].T @ rows[j]
            sign, logdet = np.linalg.slogdet(G + ridge * np.eye(6) * max(1.0, np.trace(G) / 6))
            s += logdet
        return s


def info_from_data(seqs, terms, stiction_speed=0.05) -> list[np.ndarray]:
    """F_j = sum of Y_jᵀ Y_j over the fit's (masked) rows of the data collected so far."""
    from .fit import regressors

    F = [np.zeros((6, 6)) for _ in range(16)]
    for s, t in zip(seqs, terms):
        for j, (A, y, m) in enumerate(regressors(s, t, stiction_speed)):
            F[j] += A[m].T @ A[m]
    return F
