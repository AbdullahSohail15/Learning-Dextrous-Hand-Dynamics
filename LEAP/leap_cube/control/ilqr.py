"""Batched iLQR / TVLQR on the LEAP servo law, one scalar-input problem per (env, joint) (LEAP experiment 02, amendment 2).

The law is ``sysid/law.py``'s, written as a step with analytic derivatives. Per joint, state x = (q, q̇, g), with g the goal
the driver holds; the input a is the command reaching the driver at this step (the issued command, ``lag`` steps
earlier). One step (dt = 5 ms), with tick = the driver samples this step:

    g' = q + clip(a − q, ±L) if tick else g
    I  = clip(G (g' − q) − G_d q̇, ±I_max)
    w  = (m q̇ + dt (K_t I − bias + τ_c)) / m',     m = m_link + armature,  m' = m + dt b
    q̇' = sign(w) max(|w| − dt F / m', 0),          F = f0 + μ |τ_c − bias| + f_s [|q̇| < v_s]
    q' = clip(q + dt q̇', lo, hi)                   (q̇' = 0 when pressing into a limit)

m_link, bias and τ_c are held over the horizon (from the measured state, as in the evaluator). Derivatives are those of the
active branch: zero through a saturated current, a stuck joint, a clamped lead or a limit. Units: rad, rad/s, A, N m.

``ilqr`` minimises Σ_t w_q (q_{t+1} − r_{t+1})² + ρ (a_t − ā_t)² over the free inputs (the steps at and after ``lag``; the
first ``lag`` inputs are commands already issued). It returns the plan, its states and the gains of the last backward pass,
which ``tvlqr_command`` uses between decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

DT = 0.005


@dataclass
class Exo:
    """Inputs held over the horizon, (B, J) each, and the per-step driver ticks (T, B, 1) bool."""
    m: torch.Tensor  # m_link + armature
    bias: torch.Tensor
    tau_c: torch.Tensor
    ticks: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor


def step(p: dict, x: tuple, a: torch.Tensor, tick: torch.Tensor, e: Exo, lead: float = 0.15, vs: float = 0.05,
         jac: bool = False):
    """One step. ``x`` = (q, v, g), (B, J) each. Returns x' and, with ``jac``, A (B, J, 3, 3) and Bu (B, J, 3)."""
    q, v, g = x
    d = a - q
    inside = d.abs() < lead
    g_new = torch.where(tick, q + d.clamp(-lead, lead), g)
    G, Gd, Imax = p["current_gain"], p["current_damping"], p["current_limit"]
    Ipre = G * (g_new - q) - Gd * v
    unsat = Ipre.abs() < Imax
    I = torch.maximum(torch.minimum(Ipre, Imax), -Imax)
    Kt, b = p["torque_constant"], p["viscous_damping"]
    F = p["dry_friction"] + p["gear_friction"] * (e.tau_c - e.bias).abs() + p["stiction_friction"] * (v.abs() < vs)
    meff = e.m + DT * b
    w = (e.m * v + DT * (Kt * I - e.bias + e.tau_c)) / meff
    slip = w.abs() > DT * F / meff
    v_new = torch.where(slip, torch.sign(w) * (w.abs() - DT * F / meff), torch.zeros_like(w))
    q_free = q + DT * v_new
    at_lo, at_hi = q_free <= e.lo, q_free >= e.hi
    clamped = at_lo | at_hi
    q_new = torch.minimum(torch.maximum(q_free, e.lo), e.hi)
    press = (at_lo & (v_new < 0)) | (at_hi & (v_new > 0))
    v_new = torch.where(press, torch.zeros_like(v_new), v_new)
    if not jac:
        return (q_new, v_new, g_new)
    z = torch.zeros_like(q)
    one = torch.ones_like(q)
    tk = tick.expand_as(q)
    dg_dq = torch.where(tk, torch.where(inside, z, one), z)
    dg_du = torch.where(tk, inside.to(q.dtype), z)
    dg_dg = torch.where(tk, z, one)
    us = unsat.to(q.dtype)
    dI = (us * G * (dg_dq - 1.0), -us * Gd, us * G * dg_dg, us * G * dg_du)  # d/dq, dv, dg, du
    sl = slip.to(q.dtype)
    dw = (DT * Kt * dI[0] / meff, (e.m + DT * Kt * dI[1]) / meff, DT * Kt * dI[2] / meff, DT * Kt * dI[3] / meff)
    dv = tuple(sl * t for t in dw)
    free = (~clamped).to(q.dtype)
    dq = (free * (1.0 + DT * dv[0]), free * DT * dv[1], free * DT * dv[2], free * DT * dv[3])
    dv = tuple(torch.where(press, z, t) for t in dv)
    A = torch.stack([torch.stack(dq[:3], -1), torch.stack(dv[:3], -1), torch.stack([dg_dq, z, dg_dg], -1)], -2)
    Bu = torch.stack([dq[3], dv[3], dg_du], -1)
    return (q_new, v_new, g_new), A, Bu


def rollout(p, x0, a, e: Exo, lead=0.15):
    """States (T + 1, B, J, 3) for inputs a (T, B, J)."""
    xs = [torch.stack(x0, -1)]
    x = x0
    for t in range(a.shape[0]):
        x = step(p, x, a[t], e.ticks[t], e, lead)
        xs.append(torch.stack(x, -1))
    return torch.stack(xs)


def _cost(xs, a, ref, abar, free, wq, rho):
    """Per (B, J) cost of a trajectory."""
    c = wq * ((xs[1:, ..., 0] - ref[1:]) ** 2).sum(0)
    return c + rho * (((a - abar) ** 2) * free).sum(0)


@torch.no_grad()
def ilqr(p: dict, x0: tuple, a0: torch.Tensor, ref: torch.Tensor, abar: torch.Tensor, lag: int, e: Exo, *,
         wq: float = 1.0, rho: float = 1e-3, iters: int = 5, reg: float = 1e-9, lead: float = 0.15):
    """Plan inputs (T, B, J). ``a0``: the initial guess (its first ``lag`` rows are the commands already issued, kept),
    ``ref``: (T + 1, B, J) reference angles (row 0 unused), ``abar``: (T, B, J) the regularising command.
    Returns dict(a, xs, K (T, B, J, 3), k, cost (B, J), cost0 (B, J))."""
    T = a0.shape[0]
    free = (torch.arange(T, device=a0.device) >= lag).to(a0.dtype).view(T, 1, 1)
    a = a0.clone()
    xs = rollout(p, x0, a, e, lead)
    cost = _cost(xs, a, ref, abar, free, wq, rho)
    cost0 = cost.clone()
    alphas = torch.tensor([1.0, 0.5, 0.25, 0.1], dtype=a.dtype, device=a.device)
    K = torch.zeros(*a.shape, 3, dtype=a.dtype, device=a.device)
    for _ in range(iters):
        # linearise along the current trajectory
        As, Bs = [], []
        for t in range(T):
            x = tuple(xs[t, ..., i] for i in range(3))
            _, A, Bu = step(p, x, a[t], e.ticks[t], e, lead, jac=True)
            As.append(A)
            Bs.append(Bu)
        # backward pass; state cost on q at t + 1
        Vx = torch.zeros(*a.shape[1:], 3, dtype=a.dtype, device=a.device)
        Vxx = torch.zeros(*a.shape[1:], 3, 3, dtype=a.dtype, device=a.device)
        Vx[..., 0] = 2 * wq * (xs[T, ..., 0] - ref[T])
        Vxx[..., 0, 0] = 2 * wq
        k = torch.zeros_like(a)
        for t in range(T - 1, -1, -1):
            A, Bu = As[t], Bs[t]
            Qx = torch.einsum("...ji,...j->...i", A, Vx)
            Qxx = torch.einsum("...ji,...jk,...kl->...il", A, Vxx, A)
            Qu = torch.einsum("...j,...j->...", Bu, Vx) + 2 * rho * (a[t] - abar[t]) * free[t]
            Quu = torch.einsum("...j,...jk,...k->...", Bu, Vxx, Bu) + 2 * rho * free[t] + reg
            Qux = torch.einsum("...j,...jk->...k", Bu, torch.einsum("...jk,...kl->...jl", Vxx, A))
            kt = -Qu / Quu * free[t]
            Kt = -Qux / Quu.unsqueeze(-1) * free[t].unsqueeze(-1)
            k[t], K[t] = kt, Kt
            Vx = Qx + Kt * (Quu * kt).unsqueeze(-1) + Kt * Qu.unsqueeze(-1) + Qux * kt.unsqueeze(-1)
            Vxx = Qxx + Quu[..., None, None] * Kt.unsqueeze(-1) * Kt.unsqueeze(-2) \
                + Kt.unsqueeze(-1) * Qux.unsqueeze(-2) + Qux.unsqueeze(-1) * Kt.unsqueeze(-2)
            Vxx = 0.5 * (Vxx + Vxx.transpose(-1, -2))
            if t > 0:
                Vx[..., 0] += 2 * wq * (xs[t, ..., 0] - ref[t])
                Vxx[..., 0, 0] += 2 * wq
        # forward passes for every step size at once; each (env, joint) keeps its best
        best_cost, best_a, best_xs = cost, a, xs
        for al in alphas:
            x = x0
            xn = [torch.stack(x0, -1)]
            an = torch.empty_like(a)
            for t in range(T):
                dx = torch.stack(x, -1) - xs[t]
                an[t] = a[t] + al * k[t] + (K[t] * dx).sum(-1)
                x = step(p, x, an[t], e.ticks[t], e, lead)
                xn.append(torch.stack(x, -1))
            xn = torch.stack(xn)
            c = _cost(xn, an, ref, abar, free, wq, rho)
            better = c < best_cost
            best_cost = torch.where(better, c, best_cost)
            best_a = torch.where(better.unsqueeze(0), an, best_a)
            best_xs = torch.where(better.view(1, *better.shape, 1), xn, best_xs)
        improved = (best_cost < cost - 1e-12).any()
        a, xs, cost = best_a, best_xs, best_cost
        if not bool(improved):
            break
    return dict(a=a, xs=xs, K=K, cost=cost, cost0=cost0)


def tvlqr_command(plan: dict, s: int, lag: int, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The command to issue at substep ``s`` of the decision: it reaches the driver as input s + lag. Feedback on the
    measured (q, q̇) deviation from the plan at substep s, with the gain of input s + lag (the deviation is assumed to
    persist over the delay); the driver's goal is not fed back."""
    t = s + lag
    x_star = plan["xs"][s]
    Kt = plan["K"][t]
    return plan["a"][t] + Kt[..., 0] * (q - x_star[..., 0]) + Kt[..., 1] * (v - x_star[..., 1])
