"""The servo law of ``servo_model.py`` as batched torch: goal reconstruction and a per-joint open-loop rollout.

Arrays are (T, B, 16): time, independent sequences (windows / envs), joints in ``servo_model.JOINTS`` order. dt = 5 ms
(the physics step of the mjlab tasks). Units rad, rad/s, A, N m.

``driver_goal`` replays the driver: command delayed by ``lag`` steps, sampled every ``host_period`` with the tick
phase ``phase0`` (s since the last tick at step 0), clamped to +-lead_clamp of the measured angle at the tick.

``rollout`` integrates each joint on its own (the coupling through the mass matrix and the contact forces is
teacher-forced from the measured trajectory: m_link(q), bias(q, qd) and tau_c are inputs), with the implicit Coulomb
update MuJoCo's friction rows approximate:

    v* = (m qd + dt (K_t I - bias + tau_c)) / m',   qd' = sign(v*) max(|v*| - dt F / m', 0),   q' = q + dt qd'
    m' = m + dt b (implicit damping, as MuJoCo's implicitfast),  F = f0 + mu |tau_c - bias| + f_s [|qd| < v_s],
    m = m_link + armature
"""
from __future__ import annotations

import numpy as np
import torch

DT = 0.005


def tick_mask(T: int, phase0: float, host_period: float = 1 / 80, dt: float = DT) -> torch.Tensor:
    """(T,) bool: the steps at which the driver samples a new goal (as gear_servo.py: the clock advances by dt, then
    a tick is due when it passes the host period; step 0 always samples)."""
    n = torch.floor((phase0 + (torch.arange(T, dtype=torch.float64) + 1) * dt + 1e-9) / host_period)
    prev = torch.cat([torch.tensor([float(np.floor((phase0 + 1e-9) / host_period))]), n[:-1]])
    out = n > prev
    out[0] = True
    return out


def driver_goal(cmd: torch.Tensor, q: torch.Tensor, lag: int, phase0: float, host_period: float = 1 / 80,
                lead_clamp: float = 0.15, dt: float = DT) -> torch.Tensor:
    """(T, B, J) the goal the driver holds at each step, from the logged command and measured angles."""
    T = cmd.shape[0]
    a = torch.cat([cmd[:1].expand(lag, *cmd.shape[1:]), cmd[:T - lag]], 0) if lag > 0 else cmd
    ticks = tick_mask(T, phase0, host_period, dt)
    last = torch.cummax(torch.where(ticks, torch.arange(T), torch.zeros(T, dtype=torch.long)), 0).values
    return q[last] + torch.clamp(a[last] - q[last], -lead_clamp, lead_clamp)


def current(goal, q, qd, p):
    """Servo current, A (``p``: dict of (J,) or (B, J) tensors)."""
    return torch.clamp(p["current_gain"] * (goal - q) - p["current_damping"] * qd, -p["current_limit"], p["current_limit"])


@torch.no_grad()
def rollout(p: dict, cmd, q0, qd0, m_link, bias, tau_c, lo, hi, lag: int, ticks, cmd_hist=None, goal0=None,
            host_period=1 / 80, lead_clamp=0.15, stiction_speed=0.05, dt=DT):
    """Open-loop prediction of q (T, B, J) from the commands (T, B, J), the start state (B, J) and the teacher-forced
    m_link, bias, tau_c (T, B, J). ``ticks`` (T,) driver sample steps. ``cmd_hist`` (lag, B, J): the commands issued
    before the window (the delay buffer), default the first command. ``goal0`` (B, J): the goal held at the start."""
    T = cmd.shape[0]
    if lag > 0:
        hist = cmd_hist if cmd_hist is not None else cmd[:1].expand(lag, *cmd.shape[1:])
        a = torch.cat([hist, cmd], 0)[:T]
    else:
        a = cmd
    q, qd = q0.clone(), qd0.clone()
    goal = goal0.clone() if goal0 is not None else q0 + torch.clamp(a[0] - q0, -lead_clamp, lead_clamp)
    m = m_link + p["armature"]
    out = torch.empty_like(cmd)
    ticks = torch.as_tensor(ticks, dtype=torch.bool)
    ticks = ticks.view(T, *([1] * (q.dim()))) if ticks.dim() == 1 else ticks.view(T, -1, *([1] * (q.dim() - 1)))
    for t in range(T):
        goal = torch.where(ticks[t], q + torch.clamp(a[t] - q, -lead_clamp, lead_clamp), goal)
        I = current(goal, q, qd, p)
        drive = p["torque_constant"] * I - bias[t] + tau_c[t]
        fric = p["dry_friction"] + p["gear_friction"] * (tau_c[t] - bias[t]).abs() \
            + p["stiction_friction"] * (qd.abs() < stiction_speed)
        meff = m[t] + dt * p["viscous_damping"]  # implicit damping (MuJoCo implicitfast): -b qd_new
        v = (m[t] * qd + dt * drive) / meff
        qd = torch.sign(v) * torch.clamp(v.abs() - dt * fric / meff, min=0.0)
        q = q + dt * qd
        at_lo, at_hi = q <= lo, q >= hi
        q = torch.clamp(q, lo, hi)
        qd = torch.where((at_lo & (qd < 0)) | (at_hi & (qd > 0)), torch.zeros_like(qd), qd)
        out[t] = q
    return out


def params_tensor(model, device="cpu") -> dict:
    """A ServoModel's per-joint values as (16,) tensors."""
    from ..servo_model import PARAMS

    return {k: torch.tensor(model.per_joint[k], dtype=torch.float64, device=device) for k in PARAMS}
