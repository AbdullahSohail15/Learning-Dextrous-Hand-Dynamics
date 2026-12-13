"""Identify the LEAP servo model (``servo_model.py``) from self-exploration logs, as SHADOW exp 49 does for the tendon hand:
least squares on the measured current first, then the plant parameters by bounded robust least squares on the equation
error, then a block bootstrap for the training randomization. The same code fits simulated and real logs.

Log format (``.npz``, one sequence per env / session, physics rate dt = 5 ms; written by ``sim_hand.py`` and, later, by
the real-hand logger; joints in ``servo_model.JOINTS`` order):
  cmd (T, E, 16)        the host's joint command at each step, rad
  q, qd (T, E, 16)      measured joint angles, rad, and velocities, rad/s
  cur (T, E, 16)        measured motor current, A
  pad_F, pad_P (T, E, 4, 3)  each Tac3D pad's contact force ON THE FINGER, N, and its point, m, in the hand-root frame
                        (index, middle, ring, thumb); zero where untouched
  kind (T, E)           0 free motion, 1 squeeze (cube in hand), -1 transition (excluded)
  qpos_index (16,), dof_index (16,), pad_body (4,)   addresses of the hand joints and pad bodies in ``model.mjb``
  dt (), host_period (), lead_clamp ()
plus ``model.mjb`` (the compiled MuJoCo model of the hand: kinematics + CAD masses x hand_mass_scale; the prior).

Time alignment (as a physics step): row t's current and contact forces act during the step from state t-1 to state t
(the logged q, qd are post-step). So the dynamics terms are evaluated at state t-1 and the step's acceleration is the
backward difference qdd_t = (qd_t - qd_{t-1}) / dt. The tasks integrate with MuJoCo's implicitfast, which applies the
viscous damping to the new velocity, so the damping column is qd_t (= qd_{t-1} + dt qdd_t). Regression per joint j on
samples that slide through the step (|qd| > V_MIN before and after, no reversal, away from the joint limits):

    K_t I_t - a qdd_t - b qd_t - (f0 + mu L + f_s [|qd_{t-1}| < v_s]) sign(qd_t) = (M_link qdd_t)_j + bias_j - tau_c,j
    L = |tau_c,j - bias_j|,   tau_c = sum_pads J_pad^T F_pad,   M_link, bias, J at state t-1

Unknowns theta_j = (K_t, a, b, f0, mu, f_s) >= 0, mu <= 0.9. The scale is anchored by the known link inertia, gravity
and the pad forces: free motion alone identifies the ratios, presses identify K_t and mu (experiment 01, H2).
Simulator ground truth is never read here.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.optimize import lsq_linear

from ..servo_model import JOINTS, PARAMS, ServoModel, prior_model
from . import law

V_MIN = 0.01  # rad/s: samples slower than this are excluded from the plant fit (friction is not sliding)
LIMIT_MARGIN = 0.05  # rad: the joint-limit constraint acts slightly before the limit
THETA = ("torque_constant", "armature", "viscous_damping", "dry_friction", "gear_friction", "stiction_friction")
UPPER = dict(torque_constant=5.0, armature=0.05, viscous_damping=1.0, dry_friction=0.5, gear_friction=0.9,
             stiction_friction=0.2)


# ---------------------------------------------------------------- data
def prev(x: np.ndarray) -> np.ndarray:
    """x shifted one step later along time (row t holds x_{t-1}; row 0 repeats x_0): the pre-step state."""
    return np.concatenate([x[:1], x[:-1]], 0)


def load_logs(paths) -> dict:
    """Concatenate logs along the env axis (equal T required) or keep them as a list of sequences."""
    seqs = []
    for p in paths:
        d = dict(np.load(p, allow_pickle=False))
        E = d["q"].shape[1]
        for e in range(E):
            seqs.append({k: (d[k][:, e] if d[k].ndim >= 2 and d[k].shape[:2] == d["q"].shape[:2] else d[k])
                         for k in d})
    return seqs


def dynamics_terms(mjb: str | Path, seq: dict, stride: int = 1) -> dict:
    """Per row t, at the pre-step state t-1: m_link (T, 16) diagonal link inertia, Mqdd (T, 16) link-inertia torque of the
    step's acceleration, bias (T, 16) gravity + Coriolis, tau_c (T, 16) pad-contact joint torque. From the prior model
    only (kinematics + CAD masses)."""
    m = mujoco.MjModel.from_binary_path(str(mjb))
    d = mujoco.MjData(m)
    qa, va = seq["qpos_index"].astype(int), seq["dof_index"].astype(int)
    bodies = seq["pad_body"].astype(int)
    q, qd, qdd = prev(seq["q"]), prev(seq["qd"]), seq["qdd"]  # state t-1, the step's acceleration
    T = len(q)
    arm = m.dof_armature[va].copy()
    out = {k: np.zeros((T, 16)) for k in ("m_link", "Mqdd", "bias", "tau_c")}
    M = np.zeros((m.nv, m.nv))
    jacp = np.zeros((3, m.nv))
    for t in range(0, T, stride):
        d.qpos[qa] = q[t]
        d.qvel[:] = 0.0
        d.qvel[va] = qd[t]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_crb(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_fullM(m, d, M)
        Mh = M[np.ix_(va, va)] - np.diag(arm)
        out["m_link"][t] = np.diag(Mh)
        out["Mqdd"][t] = Mh @ qdd[t]
        res = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, res)  # bias = Coriolis + gravity (flg_acc = 0)
        out["bias"][t] = res[va]
        F, P = seq["pad_F"][t], seq["pad_P"][t]
        tc = np.zeros(m.nv)
        for k in range(4):
            if np.abs(F[k]).sum() < 1e-6:
                continue
            mujoco.mj_jac(m, d, jacp, None, P[k], bodies[k])
            tc += jacp.T @ F[k]
        out["tau_c"][t] = tc[va]
    if stride > 1:  # hold between computed samples
        for k, v in out.items():
            idx = (np.arange(T) // stride) * stride
            out[k] = v[idx]
    return out


def accel(qd: np.ndarray, dt: float, smooth: int = 1) -> np.ndarray:
    """The step's acceleration, backward differences (qd_t - qd_{t-1}) / dt of qd (moving-average smoothed over
    ``smooth`` steps first: 1 = none, for simulated logs; the real encoder velocity needs a few)."""
    if smooth > 1:
        k = np.ones(smooth) / smooth
        qd = np.apply_along_axis(lambda x: np.convolve(x, k, mode="same"), 0, qd)
    return (qd - prev(qd)) / dt


# ---------------------------------------------------------------- 1. the current law
@dataclasses.dataclass
class CurrentFit:
    lag: int
    phase0: list  # per sequence, s
    current_gain: np.ndarray
    current_damping: np.ndarray
    current_limit: np.ndarray
    rms_A: np.ndarray  # per joint, unsaturated samples
    saturated: np.ndarray  # per joint: share of samples at the limit


def fit_current(seqs, host_period=1 / 80, lead_clamp=0.15, lags=range(0, 9), n_phase=10, i_lim=0.55) -> CurrentFit:
    """Grid over the command delay (shared) and the driver's tick phase (per sequence); per joint LS of
    I_t = G (goal_t - q_{t-1}) - Gd qd_{t-1} on the samples below 95 % of the driver's current limit ``i_lim`` (the
    limit itself is the driver setting: the 0.15 rad lead clamp caps free-motion currents at G x 0.15 well below it, so
    free motion cannot measure it; ``saturated`` reports how often it was reached)."""
    dt = float(seqs[0]["dt"])
    best = None
    phases = np.linspace(0.0, host_period, n_phase, endpoint=False)
    pre = [(torch.as_tensor(prev(s["q"])), prev(s["qd"])) for s in seqs]
    ok = [np.abs(s["cur"]) < 0.95 * i_lim for s in seqs]
    for lag in lags:
        phase_best, rows = [], []
        for s, (q0, qd0), okk in zip(seqs, pre, ok):
            cmd = torch.as_tensor(s["cmd"])
            errs, cands = [], []
            for ph in phases:
                e = (law.driver_goal(cmd[:, None], q0[:, None], lag, ph, host_period, lead_clamp, dt)[:, 0] - q0).numpy()
                r = 0.0
                for j in range(16):
                    A = np.stack([e[okk[:, j], j], -qd0[okk[:, j], j]], 1)
                    if len(A) < 10:
                        continue
                    x, *_ = np.linalg.lstsq(A, s["cur"][okk[:, j], j], rcond=None)
                    r += float(((A @ x - s["cur"][okk[:, j], j]) ** 2).mean())
                errs.append(r)
                cands.append((ph, e))
            k = int(np.argmin(errs))
            phase_best.append(cands[k][0])
            rows.append(cands[k][1])
        E = np.concatenate(rows)
        QD = np.concatenate([p[1] for p in pre])
        I = np.concatenate([s["cur"] for s in seqs])
        OK = np.concatenate(ok)
        G, Gd, rms, sat = (np.zeros(16) for _ in range(4))
        for j in range(16):
            sat[j] = float((np.abs(I[:, j]) >= 0.99 * i_lim).mean())
            A = np.stack([E[OK[:, j], j], -QD[OK[:, j], j]], 1)
            x, *_ = np.linalg.lstsq(A, I[OK[:, j], j], rcond=None)
            G[j], Gd[j] = x
            rms[j] = np.sqrt(((A @ x - I[OK[:, j], j]) ** 2).mean())
        score = float((rms ** 2).sum())
        if best is None or score < best[0]:
            best = (score, CurrentFit(lag, phase_best, G, Gd, np.full(16, i_lim), rms, sat))
    return best[1]


# ---------------------------------------------------------------- 2. the plant
def regressors(seq, terms, stiction_speed=0.05):
    """Per joint: (A (N, 6), y (N,), mask (T,)) of the equation-error regression (module docstring)."""
    q, qd, qdd, I = seq["q"], seq["qd"], seq["qdd"], seq["cur"]
    qd0 = prev(qd)
    lo, hi = seq["lo"], seq["hi"]
    kind = seq.get("kind", np.zeros(len(q)))
    out = []
    for j in range(16):
        sgn = np.sign(qd[:, j])
        L = np.abs(terms["tau_c"][:, j] - terms["bias"][:, j])
        stick = (np.abs(qd0[:, j]) < stiction_speed).astype(float)
        A = np.stack([I[:, j], -qdd[:, j], -qd[:, j], -sgn, -L * sgn, -stick * sgn], 1)
        y = terms["Mqdd"][:, j] + terms["bias"][:, j] - terms["tau_c"][:, j]
        mask = (np.abs(qd[:, j]) > V_MIN) & (np.abs(qd0[:, j]) > V_MIN) & (np.sign(qd0[:, j]) == sgn) \
            & (q[:, j] > lo[j] + LIMIT_MARGIN) & (q[:, j] < hi[j] - LIMIT_MARGIN) \
            & (kind >= 0) & np.isfinite(A).all(1) & np.isfinite(y)
        mask[0] = False
        out.append((A, y, mask))
    return out


def solve_joint(A, y, iters=4, huber=2.0):
    """Bounded robust LS: column-scaled lsq_linear, Huber IRLS on the residual."""
    scale = np.sqrt((A ** 2).mean(0)) + 1e-12
    As = A / scale
    lb = np.zeros(6)
    ub = np.array([UPPER[k] for k in THETA]) * scale
    w = np.ones(len(y))
    for _ in range(iters):
        sw = np.sqrt(w)
        x = lsq_linear(As * sw[:, None], y * sw, bounds=(lb, ub), method="bvls").x
        r = As @ x - y
        s = 1.4826 * np.median(np.abs(r)) + 1e-12
        a = np.abs(r) / (huber * s)
        w = np.where(a <= 1, 1.0, 1.0 / a)
    # the solver's bound tolerance is in scaled units: a column of tiny scale can leave its bound after unscaling
    theta = np.clip(x / scale, 0.0, np.array([UPPER[k] for k in THETA]))
    r = A @ theta - y
    return theta, float(np.sqrt((r ** 2).mean())), int(len(y))


def fit_plant(seqs, terms, idx=None, stiction_speed=0.05):
    """theta (16, 6) per joint over the samples of all sequences (``idx``: per-sequence sample index arrays, for
    the bootstrap)."""
    regs = [regressors(s, t, stiction_speed) for s, t in zip(seqs, terms)]
    theta, rms, n = np.zeros((16, 6)), np.zeros(16), np.zeros(16, int)
    for j in range(16):
        As, ys = [], []
        for k, r in enumerate(regs):
            A, y, m = r[j]
            sel = np.flatnonzero(m) if idx is None else idx[k][m[idx[k]]]
            As.append(A[sel])
            ys.append(y[sel])
        A, y = np.concatenate(As), np.concatenate(ys)
        if len(y) < 20:
            theta[j] = np.nan
            continue
        theta[j], rms[j], n[j] = solve_joint(A, y)
    return theta, rms, n


def block_bootstrap(seqs, terms, n_boot=20, block_s=1.0, seed=0, stiction_speed=0.05):
    rng = np.random.default_rng(seed)
    dt = float(seqs[0]["dt"])
    B = max(1, int(round(block_s / dt)))
    draws = []
    for _ in range(n_boot):
        idx = []
        for s in seqs:
            T = len(s["q"])
            nb = max(1, T // B)
            starts = rng.integers(0, max(1, T - B), nb)
            idx.append(np.concatenate([np.arange(a, min(a + B, T)) for a in starts]))
        draws.append(fit_plant(seqs, terms, idx, stiction_speed)[0])
    return np.stack(draws)  # (n_boot, 16, 6)


# ---------------------------------------------------------------- 3. all of it
def prepare(seqs, mjb, smooth=1, stride=1):
    terms = []
    for s in seqs:
        s["qdd"] = accel(s["qd"], float(s["dt"]), smooth)
        terms.append(dynamics_terms(mjb, s, stride))
    return terms


def identify(seqs, mjb, name: str, n_boot=20, lag_extra=3, spread_k=2.0, spread_floor=0.10, terms=None,
             log=print) -> ServoModel:
    """The full fit. Returns a ServoModel whose ``meta['fit']`` holds the diagnostics. ``terms``: the sequences'
    ``prepare`` output when already computed (``qdd`` must then be in the sequences)."""
    prior = prior_model()
    host_period = float(seqs[0].get("host_period", 1 / 80))
    lead = float(seqs[0].get("lead_clamp", 0.15))
    cf = fit_current(seqs, host_period, lead)
    log(f"[fit] current law: lag {cf.lag} steps, G {np.round(cf.current_gain, 2).tolist()}, "
        f"rms {1000 * cf.rms_A.mean():.1f} mA, saturated {100 * cf.saturated.mean():.1f}%")
    terms = terms if terms is not None else prepare(seqs, mjb)
    theta, rms, n = fit_plant(seqs, terms)
    boot = block_bootstrap(seqs, terms, n_boot) if n_boot > 0 else np.full((1, 16, 6), np.nan)
    rel_std = np.nanstd(boot, 0) / np.maximum(np.abs(theta), 1e-9)
    pj = {k: list(v) for k, v in prior.per_joint.items()}
    pj["current_gain"], pj["current_damping"] = cf.current_gain.clip(1e-3).tolist(), cf.current_damping.clip(0).tolist()
    pj["current_limit"] = cf.current_limit.tolist()
    for c, k in enumerate(THETA):
        v = theta[:, c]
        fallback = np.asarray(prior.per_joint[k])
        v = np.where(np.isfinite(v), v, fallback)
        if k == "dry_friction":
            v = np.maximum(v, 1e-4)  # MuJoCo builds friction rows only where frictionloss > 0
        if k == "torque_constant":
            v = np.maximum(v, 0.05)
        pj[k] = v.tolist()
    model = ServoModel(name=name, per_joint=pj, lag=(cf.lag, cf.lag + lag_extra),
                       meta={"source": "leap_cube.sysid.fit.identify", "fit": {
                           "current": {"lag": cf.lag, "phase0_s": list(map(float, cf.phase0)),
                                       "rms_A": cf.rms_A.tolist(), "saturated": cf.saturated.tolist()},
                           "plant": {"rms_Nm": rms.tolist(), "n_samples": n.tolist(), "theta_order": list(THETA),
                                     "boot_rel_std": np.nan_to_num(rel_std, nan=-1).tolist()},
                           "n_sequences": len(seqs), "seconds": float(sum(len(s["q"]) for s in seqs) * float(seqs[0]["dt"])),
                       }})
    model = model.with_spread({k: rel_std[:, c] for c, k in enumerate(THETA)}, k=spread_k, floor=spread_floor)
    return model


# ---------------------------------------------------------------- 4. open-loop check
@torch.no_grad()
def openloop_error(model: ServoModel, seqs, terms, phases, window_s=0.5, stride_s=0.25, kinds=(0, 1), lag=None):
    """RMS joint error (rad) of ``model``'s open-loop rollouts over windows of every sequence, per joint and overall.
    Windows start from the measured state (angle, velocity, the goal the driver holds); m_link, bias and tau_c are
    teacher-forced (law.rollout). ``phases``: each sequence's driver tick phase (from the current-law fit)."""
    p = law.params_tensor(model)
    lag = model.lag[0] if lag is None else lag
    period = 1.0 / model.host_rate_hz
    errs = []
    for s, t, ph in zip(seqs, terms, phases):
        dt = float(s["dt"])
        W, S = int(round(window_s / dt)), int(round(stride_s / dt))
        T = len(s["q"])
        kind = s.get("kind", np.zeros(T))
        starts = [a for a in range(lag + 1, T - W, S) if np.all(np.isin(kind[a:a + W], kinds))]
        if not starts:
            continue
        ticks_all = law.tick_mask(T, ph, period, dt)
        cmd = torch.as_tensor(s["cmd"])
        q = torch.as_tensor(s["q"])
        q_pre = torch.as_tensor(prev(s["q"]))
        goal_all = law.driver_goal(cmd[:, None], q_pre[:, None], lag, ph, period, model.lead_clamp, dt)[:, 0]
        st = torch.as_tensor(starts)
        sp = st - 1  # the state before the window's first step
        sl = lambda x: torch.stack([torch.as_tensor(x)[a:a + W] for a in starts], 1)  # (W, B, 16)
        hist = torch.stack([cmd[a - lag:a] for a in starts], 1) if lag > 0 else None
        ticks = torch.stack([ticks_all[a:a + W] for a in starts], 1)  # (W, B)
        pred = law.rollout(p, sl(s["cmd"]), q[sp], torch.as_tensor(s["qd"])[sp], sl(t["m_link"]), sl(t["bias"]),
                           sl(t["tau_c"]), torch.as_tensor(s["lo"]), torch.as_tensor(s["hi"]), lag, ticks,
                           cmd_hist=hist, goal0=goal_all[sp], host_period=period, lead_clamp=model.lead_clamp,
                           stiction_speed=model.stiction_speed, dt=dt)
        errs.append((pred - sl(s["q"])).numpy())
    if not errs:
        return None
    e = np.concatenate(errs, 1)  # (W, B, 16)
    return {"rms_rad": float(np.sqrt((e ** 2).mean())), "per_joint_rms_rad": np.sqrt((e ** 2).mean((0, 1))).tolist(),
            "final_rms_rad": float(np.sqrt((e[-1] ** 2).mean())), "windows": int(e.shape[1])}


def phase_for(model: ServoModel, seq, n_phase: int = 20) -> float:
    """The driver tick phase of a sequence under ``model`` (its lag, G, Gd): the grid value whose current-law residual
    on the unsaturated samples is smallest. A nuisance parameter of the open-loop check, estimated the same way for
    every model."""
    cmd, q = torch.as_tensor(seq["cmd"]), torch.as_tensor(prev(seq["q"]))
    qd0 = prev(seq["qd"])
    period = 1.0 / model.host_rate_hz
    G, Gd, Im = (np.asarray(model.per_joint[k]) for k in ("current_gain", "current_damping", "current_limit"))
    best = (np.inf, 0.0)
    for ph in np.linspace(0.0, period, n_phase, endpoint=False):
        g = law.driver_goal(cmd[:, None], q[:, None], model.lag[0], ph, period, model.lead_clamp, float(seq["dt"]))[:, 0]
        I = np.clip(G * (g.numpy() - q.numpy()) - Gd * qd0, -Im, Im)
        ok = np.abs(seq["cur"]) < 0.95 * Im
        r = float(((I - seq["cur"])[ok] ** 2).mean())
        if r < best[0]:
            best = (r, float(ph))
    return best[1]
