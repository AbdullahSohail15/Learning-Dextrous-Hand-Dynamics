"""Experiment 02, step 1: contact and cube state from proprioception, with the hand's identified servo model.

Inputs per sample: joint angles q (rad), velocities qd (rad/s), motor currents I (A), all in ``servo_model.JOINTS``
order, and the sample time. Nothing else: no touch, no camera, no simulator state. Units: rad, s, A, N, N m, m.

1. External joint torque (``TorqueEstimator``). Exp 01's equation (``sysid/fit.py``) read backwards. Over the
   interval from the previous sample (state 0) to this one (state 1), with x = tau_c - bias the link-side load the gear
   carries:

       u = K_t I_1 - (M_link(q_0) + a) (qd_1 - qd_0) / h - b qd_1                       (motor side, net of inertia)
       sliding (qd_0, qd_1 same sign, |qd| > V_MIN):   x - s mu |x| = s (f0 + f_s [|qd_0| < v_s]) - u,   s = sign(qd_1)
            => x = R / (1 - s mu sign(R)),   R = s c0 - u                                 (unique, mu < 1)
       at rest: the gear's friction is anywhere in +-(f0 + f_s + mu |x|): x lies in an interval [lo, hi] (its
            half-width is reported). The point estimate (``rest``):
              "min"     the interval's point closest to no contact (tau_c = 0): a lower bound on the contact torque
                        (the default: no false contact in free motion)
              "sticky"  the previous estimate clipped into the interval (a stopped joint keeps the friction it had;
                        the first sample assumes no contact, x = -bias)
              "mid"     the interval's midpoint

   tau_c = x + bias(q_0, qd_0). The estimate and its half-width are low-pass filtered (time constant ``tau_filter``).
   Joints within ``LIMIT_MARGIN`` of a limit get an infinite half-width (the limit's constraint torque is unknown).
   At the physics rate (h = 5 ms) this is exactly the fit's time alignment. At lower rates it is the same equation
   over the longer interval.

2. Pad forces (``pad_forces``). Each finger's 4 joint torques are the transpose of its pad's 3 x 4 Jacobian times the
   force on the pad: weighted least squares (weights 1 / (sigma0^2 + (hw_weight * half-width)^2), ridge ``ridge``),
   with covariance.
   The Tac3D gel is a sphere of radius ``PAD_RADIUS`` about ``PAD_CENTRE`` (each ``*_tac`` body's frame; measured on the
   mesh), outward normal +z. A pad is in contact when the inward force -F.n exceeds ``f_min`` and 2 sigma.

3. Cube (``CubeTracker``). The 6 cm cube rests on the palm at HOME height: planar state (x, y, yaw).
   - Predict: the least-squares rigid motion (v, omega_z) of the contacting pads' sphere centres (no slip).
   - Correct: Gauss-Newton on sum_i (n_k(i)(yaw) . (s_i - c) - (h + R))^2 plus the prediction as a prior. s_i is the
     pad sphere's centre, k(i) the side face the pad is on (the one facing it), n_k = (cos(yaw + k pi/2),
     sin(yaw + k pi/2)).
   Yaw is unwrapped (its 90 deg symmetry does not matter for a rate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..servo_model import ServoModel

V_MIN = 0.01  # rad/s, as fit.py: slower is "at rest" (friction direction unknown)
LIMIT_MARGIN = 0.02  # rad
FINGERS = ("if", "mf", "rf", "th")  # pad order (T.TAC_FINGERS)
FINGER_JOINTS = (slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 16))
PAD_CENTRE = np.array([0.0020, 0.0, -0.0190])  # the gel sphere's centre, *_tac body frame, m
PAD_RADIUS = 0.030  # m (sphere fit to the pad mesh's outer surface: rms 0.0 mm)
PAD_NORMAL = np.array([0.0, 0.0, 1.0])  # outward, *_tac body frame
CUBE_HALF = 0.03
HOME = np.array([-0.0118, 0.0375, 0.262])  # env frame (Team06 env_cfgs.HOME)


class HandDynamics:
    """The hand's rigid-body terms from the compiled model (kinematics + CAD masses: the prior, no fitted values)."""

    def __init__(self, mjb, qpos_index, dof_index, pad_body):
        self.m = mujoco.MjModel.from_binary_path(str(mjb))
        self.d = mujoco.MjData(self.m)
        self.qa, self.va = np.asarray(qpos_index, int), np.asarray(dof_index, int)
        self.pad_body = np.asarray(pad_body, int)
        self.arm = self.m.dof_armature[self.va].copy()
        jid = [self.m.dof_jntid[v] for v in self.va]
        self.lo = np.array([self.m.jnt_range[j][0] for j in jid])
        self.hi = np.array([self.m.jnt_range[j][1] for j in jid])
        self._M = np.zeros((self.m.nv, self.m.nv))
        self._jac = np.zeros((3, self.m.nv))

    def at(self, q, qd) -> dict:
        """M_link (16, 16) without the model's armature, bias (16,), and per pad: sphere centre s (4, 3), outward
        normal n (4, 3), Jacobian of s (4, 3, 16), velocity of s (4, 3), pad (sensor) frame rotation R (4, 3, 3), sensor ->
        env. Env frame."""
        m, d = self.m, self.d
        d.qpos[self.qa] = q
        d.qvel[:] = 0.0
        d.qvel[self.va] = qd
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_crb(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_fullM(m, d, self._M)
        M = self._M[np.ix_(self.va, self.va)] - np.diag(self.arm)
        res = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, res)
        s, n, J, Rs = np.zeros((4, 3)), np.zeros((4, 3)), np.zeros((4, 3, 16)), np.zeros((4, 3, 3))
        for k, b in enumerate(self.pad_body):
            R = Rs[k] = d.xmat[b].reshape(3, 3)
            s[k] = d.xpos[b] + R @ PAD_CENTRE
            n[k] = R @ PAD_NORMAL
            mujoco.mj_jac(m, d, self._jac, None, s[k], b)
            J[k] = self._jac[:, self.va]
        return dict(M=M, bias=res[self.va], s=s, n=n, J=J, sd=np.einsum("kij,j->ki", J, qd), R=Rs)


@dataclass
class TorqueEstimator:
    model: ServoModel
    dyn: HandDynamics
    tau_filter: float = 0.025  # s
    rest: str = "min"  # "min" | "sticky" | "mid" (module docstring; "min" scored best on gate G0a data, 12 Dec)
    exact_dt: float = 0.005  # the physics step: at this sample interval the current is the step's own (fit.py)
    _prev: dict | None = field(default=None, init=False)
    _x: np.ndarray | None = field(default=None, init=False)
    interval: tuple | None = field(default=None, init=False)  # (lo, hi) of tau_c at the last sample, unfiltered
    tau: np.ndarray | None = field(default=None, init=False)
    hw: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self):
        v = self.model.value
        self.Kt, self.a, self.b = v("torque_constant"), v("armature"), v("viscous_damping")
        self.f0, self.mu, self.fs = v("dry_friction"), v("gear_friction"), v("stiction_friction")
        self.vs = self.model.stiction_speed

    def reset(self):
        self._prev, self.tau, self.hw, self._x, self.interval = None, None, None, None, None

    def update(self, t, q, qd, cur, terms0: dict | None = None):
        """One sample. Returns (tau_c (16,), half-width (16,)) or (None, None) on the first sample. ``terms0``: the
        previous sample's ``HandDynamics.at`` if the caller already has it."""
        q, qd, cur = (np.asarray(x, float) for x in (q, qd, cur))
        if self._prev is None:
            self._prev = dict(t=t, q=q, qd=qd, cur=cur)
            return None, None
        p = self._prev
        h = t - p["t"]
        T0 = terms0 if terms0 is not None else self.dyn.at(p["q"], p["qd"])
        I = cur if h <= 1.5 * self.exact_dt else 0.5 * (cur + p["cur"])
        qdd = (qd - p["qd"]) / h
        u = self.Kt * I - T0["M"] @ qdd - self.a * qdd - self.b * qd
        s1, s0 = np.sign(qd), np.sign(p["qd"])
        sliding = (np.abs(qd) > V_MIN) & (np.abs(p["qd"]) > V_MIN) & (s1 == s0)
        c0 = self.f0 + self.fs * (np.abs(p["qd"]) < self.vs)
        R = s1 * c0 - u
        x_slide = R / (1.0 - s1 * self.mu * np.sign(R))
        # at rest: x in [lo, hi] with |x + u| <= c0r + mu |x|, c0r = f0 + fs
        c0r = self.f0 + self.fs
        up = c0r - u
        hi = np.where(up >= 0, up / (1 - self.mu), up / (1 + self.mu))
        dn = -c0r - u
        lo = np.where(dn >= 0, dn / (1 + self.mu), dn / (1 - self.mu))
        x_free = -T0["bias"]  # no contact
        if self.rest == "mid":
            x_rest = 0.5 * (lo + hi)
        elif self.rest == "min" or self._x is None:
            x_rest = np.clip(x_free, lo, hi)
        else:
            x_rest = np.clip(self._x, lo, hi)
        x = np.where(sliding, x_slide, x_rest)
        self._x = x
        hw = np.where(sliding, 0.0, 0.5 * (hi - lo))
        near = (q < self.dyn.lo + LIMIT_MARGIN) | (q > self.dyn.hi - LIMIT_MARGIN)
        hw = np.where(near, np.inf, hw)
        tau = x + T0["bias"]
        # this sample's interval of the contact torque, unfiltered (the observer's likelihood): exact while sliding
        lo_t = np.where(sliding, x_slide, lo) + T0["bias"]
        hi_t = np.where(sliding, x_slide, hi) + T0["bias"]
        self.interval = (np.where(near, -np.inf, lo_t), np.where(near, np.inf, hi_t))
        a = 1.0 - math.exp(-h / self.tau_filter)
        if self.tau is None:
            self.tau, self.hw = tau, hw
        else:
            self.tau = self.tau + a * (tau - self.tau)
            prev_hw = np.where(np.isinf(self.hw), hw, self.hw)
            with np.errstate(invalid="ignore"):
                self.hw = np.where(np.isinf(hw), np.inf, prev_hw + a * (hw - prev_hw))
        self._prev = dict(t=t, q=q, qd=qd, cur=cur)
        return self.tau, self.hw


def pad_forces(tau, hw, terms: dict, sigma0=0.005, ridge=1e-6, f_min=0.3, k_sigma=2.0):
    """Force on each finger's pad (4, 3), its covariance (4, 3, 3), the inward force -F.n (4,), and contact flags (4,).
    tau, hw: (16,) joint torque estimate and half-width (N m); terms: ``HandDynamics.at`` at the same state."""
    F, C, fn, on = np.zeros((4, 3)), np.zeros((4, 3, 3)), np.zeros(4), np.zeros(4, bool)
    for k, js in enumerate(FINGER_JOINTS):
        A = terms["J"][k][:, js].T  # (4, 3): tau_j = A F
        hwk = np.nan_to_num(hw[js], posinf=1e3)
        w = 1.0 / (sigma0 ** 2 + hwk ** 2)
        N = A.T @ (w[:, None] * A) + ridge * np.eye(3)
        C[k] = np.linalg.inv(N)
        F[k] = C[k] @ (A.T @ (w * tau[js]))
        n = terms["n"][k]
        fn[k] = -F[k] @ n
        sig = math.sqrt(max(n @ C[k] @ n, 0.0))
        on[k] = (fn[k] > f_min) and (fn[k] > k_sigma * sig)
    return F, C, fn, on


def _faces(yaw):
    a = yaw + np.arange(4) * (math.pi / 2)
    return np.stack([np.cos(a), np.sin(a)], 1)  # (4, 2) outward side-face normals


@dataclass
class CubeTracker:
    """Planar cube state (centre x, y in the env frame, m; yaw, rad, unwrapped) from the pads in contact."""

    sigma_c: float = 0.004  # m, prior on the predicted centre per update
    sigma_yaw: float = 0.15  # rad, prior on the predicted yaw per update
    sigma_geo: float = 0.002  # m, the contact constraint's noise
    top_skip: float = 0.005  # m: a pad centre above the cube's top face minus this does not touch a side face
    c: np.ndarray = field(default_factory=lambda: HOME[:2].copy())
    yaw: float = 0.0
    omega: float = 0.0
    initialized: bool = False
    n_used: int = 0
    resid: float = 0.0

    def reset(self):
        self.c, self.yaw, self.omega, self.initialized = HOME[:2].copy(), 0.0, 0.0, False

    def _side(self, s):
        return s[2] < HOME[2] + CUBE_HALF - self.top_skip + PAD_RADIUS

    def _residuals(self, c, yaw, S):
        if not len(S):
            return np.zeros(0), np.zeros((0, 3))
        nf = _faces(yaw)
        k = np.argmax((S - c) @ nf.T, 1)  # the face that faces the pad
        n = nf[k]
        r = ((S - c) * n).sum(1) - (CUBE_HALF + PAD_RADIUS)
        dn = np.stack([-n[:, 1], n[:, 0]], 1)  # d n / d yaw
        Jr = np.concatenate([-n, ((S - c) * dn).sum(1, keepdims=True)], 1)  # d r / d (cx, cy, yaw)
        return r, Jr

    def _init_yaw(self, S):
        best = (np.inf, 0.0)
        for yaw in np.linspace(0, math.pi / 2, 18, endpoint=False):
            c, y = self.c.copy(), yaw
            for _ in range(5):
                c, y = self._gn(c, y, S, self.c, yaw, 0.02, 10.0)
            r, _ = self._residuals(c, y, S)
            cost = float((r ** 2).sum())
            if cost < best[0]:
                best = (cost, y, c)
        return best

    def _gn(self, c, yaw, S, c_pr, yaw_pr, sc, sy):
        r, Jr = self._residuals(c, yaw, S)
        W = 1.0 / self.sigma_geo ** 2
        H = W * Jr.T @ Jr + np.diag([1 / sc ** 2, 1 / sc ** 2, 1 / sy ** 2])
        g = W * Jr.T @ r + np.array([(c[0] - c_pr[0]) / sc ** 2, (c[1] - c_pr[1]) / sc ** 2, (yaw - yaw_pr) / sy ** 2])
        dx = -np.linalg.solve(H, g)
        return c + dx[:2], yaw + float(dx[2])

    def update(self, terms: dict, on: np.ndarray, dt: float):
        """terms: ``HandDynamics.at`` (pad sphere centres s and their velocities sd); on: (4,) contact flags."""
        idx = [k for k in range(4) if on[k] and self._side(terms["s"][k])]
        S = terms["s"][idx, :2]
        V = terms["sd"][idx, :2]
        self.n_used = len(idx)
        if not self.initialized:
            if len(idx) >= 3:
                _, self.yaw, self.c = self._init_yaw(S)
                self.initialized = True
            return
        # predict: rigid motion of the contacting pads (no slip)
        c_pr, yaw_pr, om = self.c.copy(), self.yaw, 0.0
        if len(idx) >= 2:
            rel = S - self.c
            A = np.zeros((2 * len(idx), 3))
            A[0::2, 0] = 1
            A[1::2, 1] = 1
            A[0::2, 2] = -rel[:, 1]
            A[1::2, 2] = rel[:, 0]
            sol = np.linalg.lstsq(A, V.reshape(-1), rcond=None)[0]
            c_pr = self.c + dt * sol[:2]
            om = float(sol[2])
            yaw_pr = self.yaw + dt * om
        elif len(idx) == 1:  # one pad pushing: the cube moves with the pad's normal velocity component
            n = self.c - S[0]
            n /= max(np.linalg.norm(n), 1e-9)
            c_pr = self.c + dt * max(float(V[0] @ n), 0.0) * n
        self.omega = om
        # correct: the contact constraints
        c, yaw = c_pr, yaw_pr
        if len(idx):
            for _ in range(3):
                c, yaw = self._gn(c, yaw, S, c_pr, yaw_pr, self.sigma_c, self.sigma_yaw)
            r, _ = self._residuals(c, yaw, S)
            self.resid = float(np.sqrt((r ** 2).mean()))
        self.c, self.yaw = c, yaw


@dataclass
class Estimator:
    """Steps 1-3 for one hand. ``update`` per sample; ``state`` is the latest estimate."""

    model: ServoModel
    dyn: HandDynamics
    tau_filter: float = 0.025
    f_min: float = 0.3
    sigma0: float = 0.005
    rest: str = "min"
    hw_weight: float = 0.25  # the band's half-width counts as this many sigmas in the pad-force fit

    def __post_init__(self):
        self.torque = TorqueEstimator(self.model, self.dyn, self.tau_filter, self.rest)
        self.cube = CubeTracker()
        self._t = None
        self._terms = None
        self.state = None

    def reset(self):
        self.torque.reset()
        self.cube.reset()
        self._t, self._terms, self.state = None, None, None

    def update(self, t, q, qd, cur) -> dict | None:
        terms = self.dyn.at(q, qd)
        tau, hw = self.torque.update(t, q, qd, cur, terms0=self._terms)
        dt = None if self._t is None else t - self._t
        self._t, self._terms = t, terms
        if tau is None:
            return None
        F, C, fn, on = pad_forces(tau, self.hw_weight * hw, terms, sigma0=self.sigma0, f_min=self.f_min)
        self.cube.update(terms, on, dt)
        self.state = dict(tau=tau, hw=hw, F=F, fn=fn, contact=on, cube_xy=self.cube.c.copy(), yaw=self.cube.yaw,
                          omega=self.cube.omega, cube_ok=self.cube.initialized, n_used=self.cube.n_used,
                          resid=self.cube.resid)
        return self.state
