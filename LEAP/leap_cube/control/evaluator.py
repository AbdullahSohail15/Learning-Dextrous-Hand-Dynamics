"""Contact-only candidate evaluation on a servo model (LEAP experiment 02, amendment 2). No cube state.

Each candidate target (physical joint angles, ``servo_model.JOINTS`` order) is held from now on and simulated through the
servo law (``ilqr.step`` = ``sysid/law.py``) from the measured state. The horizon is the model's lag plus 10 physics steps,
so that every candidate drives the hand for a full 50 ms after the commands already in the delay. Link inertia, bias and
contact torque are held at their current values. Score, higher is better:

    J_k = prior_k − w_sat · sat_k − w_lim · lim_k − w_F · Σ_i [F̂_ik − F_max]_+ − w_c · Σ_{i in contact} [−Δp_ik·f̂_i − 2 mm]_+

  prior_k   −½ ‖(a_k − μ)/std_π‖² / 16 (``proposer.Proposer``)
  sat_k     share of (joint, step) with the predicted servo current at its limit
  lim_k     Σ_joints mean over steps of the predicted excursion past the soft limits (hard limits ∓ 0.02 rad), rad
  F̂_ik      |F_i| + k_pad · max(0, Δp_ik·f̂_i): Tac3D force plus an assumed gel stiffness k_pad (N/mm) times the pad's predicted
            motion into the contact (mm, J_pad Δq at the current pose)
  f̂_i       unit direction in which pad i pushes the cube (env frame; from the Tac3D reading, force on the pad −R F_s)
  contact   |F_i| > f_on
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import ilqr as L


@dataclass
class Weights:
    w_sat: float = 1.0
    w_lim: float = 10.0  # /rad
    w_F: float = 1.0  # /N
    w_c: float = 0.5  # /mm
    k_pad: float = 1.0  # N/mm, assumed (not measured)
    f_max: float = 6.0  # N
    f_on: float = 0.3  # N
    slack_mm: float = 2.0
    soft_margin: float = 0.02  # rad


def push_directions(R: torch.Tensor, F_sensor: torch.Tensor):
    """(E, 4, 3, 3) pad rotations (sensor -> env) and (E, 4, 3) Tac3D readings (force on the pad, sensor frame) ->
    unit push directions on the cube (E, 4, 3) and magnitudes (E, 4)."""
    f = -torch.einsum("ekij,ekj->eki", R, F_sensor)
    mag = f.norm(dim=-1)
    return f / mag.unsqueeze(-1).clamp(min=1e-9), mag


@torch.no_grad()
def score(p: dict, x0: tuple, exo: L.Exo, hist: torch.Tensor, targets: torch.Tensor, prior: torch.Tensor,
          J: torch.Tensor, push: torch.Tensor, Fmag: torch.Tensor, w: Weights | None = None, steps: int = 10):
    """``x0`` (q, q̇, g) (E, 16) each; ``exo`` for E envs with ticks (lag + steps, E, 1); ``hist`` (lag, E, 16) the commands
    already in the delay; ``targets`` (E, K, 16); ``prior`` (E, K); ``J`` (E, 4, 3, 16); ``push`` (E, 4, 3); ``Fmag``
    (E, 4). Returns J (E, K) and its terms."""
    w = w or Weights()
    E, K, NJ = targets.shape
    lag = hist.shape[0]
    T = lag + steps
    a = torch.cat([hist.unsqueeze(2).expand(lag, E, K, NJ), targets.unsqueeze(0).expand(steps, E, K, NJ)], 0)
    a = a.reshape(T, E * K, NJ)
    rep = lambda t: t.unsqueeze(1).expand(E, K, *t.shape[1:]).reshape(E * K, *t.shape[1:])  # noqa: E731
    ex = L.Exo(m=rep(exo.m), bias=rep(exo.bias), tau_c=rep(exo.tau_c),
               ticks=exo.ticks[:T].unsqueeze(2).expand(T, E, K, 1).reshape(T, E * K, 1), lo=exo.lo, hi=exo.hi)
    xs = L.rollout(p, tuple(rep(x) for x in x0), a, ex)  # (T + 1, EK, 16, 3)
    q, v, g = xs[:-1, ..., 0], xs[:-1, ..., 1], xs[1:, ..., 2]
    Ipre = p["current_gain"] * (g - q) - p["current_damping"] * v
    sat = (Ipre.abs() >= p["current_limit"]).double()[lag:].mean((0, 2)).view(E, K)
    qn = xs[lag + 1:, ..., 0]
    lo_s, hi_s = exo.lo + w.soft_margin, exo.hi - w.soft_margin
    lim = ((lo_s - qn).clamp(min=0) + (qn - hi_s).clamp(min=0)).mean(0).sum(-1).view(E, K)
    dq = (xs[-1, ..., 0] - xs[0, ..., 0]).view(E, K, NJ)
    dp = 1000.0 * torch.einsum("ekxj,eKj->eKkx", J, dq)  # (E, K, 4, 3) mm
    along = torch.einsum("eKkx,ekx->eKk", dp, push)
    on = (Fmag > w.f_on).unsqueeze(1)
    Fhat = Fmag.unsqueeze(1) + w.k_pad * along.clamp(min=0)
    force = ((Fhat - w.f_max).clamp(min=0) * on).sum(-1)
    loss = ((-along - w.slack_mm).clamp(min=0) * on).sum(-1)
    Jk = prior - w.w_sat * sat - w.w_lim * lim - w.w_F * force - w.w_c * loss
    return Jk, dict(prior=prior, sat=sat, lim=lim, force=force, contact_loss=loss)
