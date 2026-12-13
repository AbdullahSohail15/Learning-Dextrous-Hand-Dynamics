"""Experiment 02, step 1 (amendment 1): a physics particle filter over the cube, driven by proprioception.

Each particle is a CPU MuJoCo copy of the scene (hand + 6 cm cube on the palm) with its own cube state and a friction
level for the palm and fingertip housings (the gel pads keep the model's value). Every physics step (5 ms) the hand's
joints are set to the measured q, qd: the hand is kinematic, made stiff by a large armature so a finger cannot yield
to the cube within a step. MuJoCo moves the cube through the contacts. Each particle's cube-contact torque on the hand
joints, tau_p = sum over cube contacts J^T f, is accumulated.

Every ``update`` (one decision, e.g. 50 ms) the particles are weighted by the identified servo model and, with the
Tac3D pads (amendment 2), by the measured pad forces against each particle's simulated pad forces. The interval of
the external joint torque (``estimator.TorqueEstimator.interval``: exact while a joint slides, the gear-friction band at
rest), averaged over the decision, scores the averaged tau_p:

    log w_p += - sum_j  dist(tau_p,j, [lo_j, hi_j])^2 / (2 sigma^2)

Joints near a limit (infinite interval) do not count. A weak prior keeps the cube near HOME (``home_sigma``, at
1/20 of its weight per decision). When the effective sample size drops below ``ess_frac`` N, the
particles are resampled (systematic), and the copies get jitter on the cube pose.

Outputs (``estimate``):
- the weighted cube centre (x, y; env frame, m);
- yaw: the weighted mean of the particles' own increments since the last update, accumulated (unwrapped, rad);
- yaw modulo 90 deg (circular mean of 4 yaw);
- per finger, the probability that the cube touches it with more than ``f_touch`` N.

Units: m, rad, s, N, N m. The simulator's state of the real (or "real") hand is never read. Only q, qd and the current,
through the torque interval, enter.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

FINGERS = ("if", "mf", "rf", "th")
HOME = np.array([-0.0118, 0.0375, 0.262])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _yaw(quat):
    return 2.0 * math.atan2(quat[3], quat[0])


class CubeParticleFilter:
    def __init__(self, mjb, qpos_index, dof_index, n: int = 64, frictions=(0.35, 0.5, 0.65, 0.8), sigma: float = 0.01,
                 ess_frac: float = 0.5, jitter=(0.001, math.radians(2.0)), init_xy: float = 0.005, f_touch: float = 0.5,
                 hand_armature: float = 10.0, home_sigma: float | None = 0.015, seed: int = 0):
        self.qa, self.va = np.asarray(qpos_index, int), np.asarray(dof_index, int)
        self.n, self.sigma, self.ess_frac, self.jitter, self.init_xy, self.f_touch = n, sigma, ess_frac, jitter, init_xy, f_touch
        self.rng = np.random.default_rng(seed)
        self.home_sigma = home_sigma
        self.models = []
        for mu in frictions:
            m = mujoco.MjModel.from_binary_path(str(mjb))
            if hand_armature is not None:
                m.dof_armature[self.va] = hand_armature  # kinematic hand: a finger does not yield within a step
            m.dof_frictionloss[self.va] = 0.0
            m.dof_damping[self.va] = 0.0
            for g in range(m.ngeom):
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if mu is not None and name.startswith("robot/") and m.geom_contype[g] + m.geom_conaffinity[g] > 0 \
                        and not name.endswith("_tac_pad"):
                    m.geom_friction[g, 0] = mu
            self.models.append(m)
        m0 = self.models[0]
        self.cube_body = m0.body("cube/cube").id
        cj = [j for j in range(m0.njnt) if m0.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.cq, self.cv = m0.jnt_qposadr[cj[0]], m0.jnt_dofadr[cj[0]]
        self.finger_of_body = np.full(m0.nbody, -1)
        for b in range(m0.nbody):
            base = (mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b) or "").rsplit("/", 1)[-1]
            for k, f in enumerate(FINGERS):
                if base.startswith(f + "_"):
                    self.finger_of_body[b] = k
        self.pad_finger = np.full(m0.ngeom, -1)  # gel pad geom -> finger (the Tac3D sensing surface)
        for g in range(m0.ngeom):
            name = (mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_GEOM, g) or "").rsplit("/", 1)[-1]
            for k, f in enumerate(FINGERS):
                if name == f"{f}_tac_pad":
                    self.pad_finger[g] = k
        self.tac_body = np.array([m0.body(f"robot/{f}_tac").id for f in FINGERS])
        self.datas = [mujoco.MjData(self.models[k % len(self.models)]) for k in range(n)]
        self.model_of = np.arange(n) % len(self.models)
        self._jac = np.zeros((3, m0.nv))
        self._fr = np.zeros(6)
        self.reset_accumulators()
        self.logw = np.zeros(n)
        self.yaw_est = 0.0
        self.initialized = False

    # ------------------------------------------------------------------ state
    def reset(self, q, qd, centre=None, yaw=None):
        """New particles around ``centre`` (default HOME), yaw uniform (or ``yaw``), at rest; the hand at q, qd."""
        c = HOME[:2] if centre is None else np.asarray(centre)
        for p, d in enumerate(self.datas):
            m = self.models[self.model_of[p]]
            mujoco.mj_resetData(m, d)
            d.qpos[self.qa], d.qvel[self.va] = q, qd
            xy = c + self.rng.uniform(-self.init_xy, self.init_xy, 2)
            a = self.rng.uniform(0, 2 * math.pi) if yaw is None else yaw
            d.qpos[self.cq:self.cq + 3] = (xy[0], xy[1], HOME[2] + 0.001)
            d.qpos[self.cq + 3:self.cq + 7] = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
            mujoco.mj_forward(m, d)
        self.logw[:] = 0.0
        self.yaw_prev = np.array([_yaw(d.qpos[self.cq + 3:self.cq + 7]) for d in self.datas])
        self.yaw_est = 0.0
        self.reset_accumulators()
        self.initialized = True

    def reset_accumulators(self):
        self.tau_sum = np.zeros((self.n, 16))
        self.touch_sum = np.zeros((self.n, 4))
        self.pad_sum = np.zeros((self.n, 4, 3))
        self.k = 0

    # ------------------------------------------------------------------ physics
    def _cube_torque(self, m, d):
        tau, touch, pad = np.zeros(m.nv), np.zeros(4), np.zeros((4, 3))
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.cube_body not in (b1, b2):
                continue
            hb = b2 if b1 == self.cube_body else b1
            fk = self.finger_of_body[hb]
            if fk < 0:
                continue  # the palm (no joint) or the floor
            mujoco.mj_contactForce(m, d, i, self._fr)
            f = c.frame.reshape(3, 3).T @ self._fr[:3]  # world; the force of geom1 on geom2
            mujoco.mj_jac(m, d, self._jac, None, c.pos, hb)
            f_hand = f if hb == b2 else -f
            tau += self._jac.T @ f_hand
            touch[fk] = max(touch[fk], abs(self._fr[0]))
            g = c.geom2 if hb == b2 else c.geom1
            pk = self.pad_finger[g]
            if pk >= 0:  # gel pad: the force on the finger in the sensor (*_tac body) frame
                pad[pk] += d.xmat[self.tac_body[pk]].reshape(3, 3).T @ f_hand
        return tau[self.va], touch, pad

    def step(self, q, qd):
        """One physics step of every particle with the hand at the measured (pre-step) q, qd."""
        for p, d in enumerate(self.datas):
            m = self.models[self.model_of[p]]
            d.qpos[self.qa], d.qvel[self.va] = q, qd
            d.ctrl[:] = 0.0
            mujoco.mj_step(m, d)
            tau, touch, pad = self._cube_torque(m, d)
            self.tau_sum[p] += tau
            self.pad_sum[p] += pad
            self.touch_sum[p] = np.maximum(self.touch_sum[p], touch)
        self.k += 1

    # ------------------------------------------------------------------ weighting
    def update(self, lo, hi, pads=None, pad_sigma=(0.3, 0.2), pad_threshold=0.15):
        """Weight by the decision's averaged torque interval (lo, hi: (16,), N m) and, if given, the measured Tac3D
        forces ``pads`` (4, 3; on the finger, sensor frame, N; averaged over the decision; zeros = no reading), then
        resample if needed. Pad term: the particle's pad force, thresholded like the sensor (``pad_threshold``),
        against the reading, Gaussian with sigma = pad_sigma[0] + pad_sigma[1] |reading| per axis."""
        if self.k == 0:
            return
        tau = self.tau_sum / self.k
        if lo is not None:
            dist = np.maximum(0.0, np.maximum(lo - tau, tau - hi))
            dist = np.where(np.isfinite(lo) & np.isfinite(hi), dist, 0.0)
            self.logw += -(dist ** 2).sum(1) / (2 * self.sigma ** 2)
        if pads is not None:
            sim = self.pad_sum / self.k
            sim = np.where(np.linalg.norm(sim, axis=-1, keepdims=True) >= pad_threshold, sim, 0.0)
            sig = pad_sigma[0] + pad_sigma[1] * np.abs(pads)[None]
            self.logw += -(((sim - pads[None]) / sig) ** 2).sum((1, 2)) / 2
        if self.home_sigma:  # the task keeps the cube near HOME (a weak prior, per decision)
            xy = np.array([d.qpos[self.cq:self.cq + 2] for d in self.datas])
            self.logw += -((xy - HOME[:2]) ** 2).sum(1) / (2 * self.home_sigma ** 2) * 0.05
        self.logw -= self.logw.max()
        w = np.exp(self.logw)
        w /= w.sum()
        yaw_now = np.array([_yaw(d.qpos[self.cq + 3:self.cq + 7]) for d in self.datas])
        dyaw = _wrap(yaw_now - self.yaw_prev)
        self.yaw_est += float(w @ dyaw)
        self.last = dict(w=w, touch=self.touch_sum.copy(), yaw=yaw_now)
        self.yaw_prev = yaw_now
        if 1.0 / (w ** 2).sum() < self.ess_frac * self.n:
            self._resample(w)
            self.yaw_prev = np.array([_yaw(d.qpos[self.cq + 3:self.cq + 7]) for d in self.datas])
        self.reset_accumulators()

    def _resample(self, w):
        u = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), self.n - 1)
        states = [(self.datas[i].qpos.copy(), self.datas[i].qvel.copy(), self.model_of[i]) for i in idx]
        for p, (qp, qv, mi) in enumerate(states):
            d = self.datas[p]
            if self.model_of[p] != mi:  # a different friction level: a data of that model
                d = self.datas[p] = mujoco.MjData(self.models[mi])
                self.model_of[p] = mi
            d.qpos[:], d.qvel[:] = qp, qv
            if p > 0 and idx[p] == idx[p - 1]:  # a copy: jitter the cube pose
                d.qpos[self.cq:self.cq + 2] += self.rng.normal(0, self.jitter[0], 2)
                a = _yaw(d.qpos[self.cq + 3:self.cq + 7]) + self.rng.normal(0, self.jitter[1])
                d.qpos[self.cq + 3:self.cq + 7] = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
            mujoco.mj_forward(self.models[mi], d)
        self.logw[:] = 0.0

    # ------------------------------------------------------------------ outputs
    def estimate(self) -> dict:
        w = self.last["w"] if hasattr(self, "last") else np.full(self.n, 1 / self.n)
        xy = np.array([d.qpos[self.cq:self.cq + 2] for d in self.datas])
        yaw = np.array([_yaw(d.qpos[self.cq + 3:self.cq + 7]) for d in self.datas])
        c4 = math.atan2(float(w @ np.sin(4 * yaw)), float(w @ np.cos(4 * yaw))) / 4
        touch = (self.last["touch"] > self.f_touch) if hasattr(self, "last") else np.zeros((self.n, 4), bool)
        return dict(xy=w @ xy, yaw=self.yaw_est, yaw_mod90=c4, touch_prob=w @ touch, ess=float(1 / (w ** 2).sum()),
                    xy_spread=float(np.sqrt(w @ ((xy - w @ xy) ** 2).sum(1))))
