"""CBF safety filter on the issued joint command (LEAP experiment 02, amendment 2). Batched over envs; joints in
``servo_model.JOINTS`` order; rad, N, N m.

Constraints on the command c (E, 16), relative to the previous issued command c_prev:

  box     lo + margin <= c <= hi − margin                                  (joint limits)
  force   per finger i with a Tac3D reading |F_i| > f_on:
          d̂_iᵀ D (c − c_prev) <= α h_i,   h_i = F_max − |F_i|,   D = diag(K_t G)
          d̂_i: the unit joint-space direction J_padᵀ f̂_i (f̂_i: the direction the pad pushes the cube). D (c − c_prev) is
          the change of the commanded (unsaturated) servo torque, so the push along the contact may grow only while the
          force is below F_max, and must shrink once it is above.

The projection onto the intersection is approximated by alternating projections (halfspaces, then the box). If the residual
violation after ``iters`` rounds is above ``tol``, the env is infeasible and the caller holds (``hold-and-replan``).
"""
from __future__ import annotations

import torch


class ForceCBF:
    def __init__(self, lo, hi, kt_g, margin: float = 0.02, f_max: float = 6.0, alpha: float = 0.05,
                 f_on: float = 0.3, iters: int = 10, tol: float = 1e-3):
        self.lo, self.hi = lo + margin, hi - margin
        self.D = kt_g  # (16,) or (E, 16)
        self.f_max, self.alpha, self.f_on, self.iters, self.tol = f_max, alpha, f_on, iters, tol
        self.n = None

    def set_contacts(self, J: torch.Tensor, push_dir: torch.Tensor, F: torch.Tensor):
        """Per decision. ``J`` (E, 4, 3, 16) pad Jacobians, ``push_dir`` (E, 4, 3) unit push directions, ``F`` (E, 4) Tac3D
        force magnitudes. Builds the halfspaces n_iᵀ c <= n_iᵀ c_prev + β_i (β set per call)."""
        d = torch.einsum("ekxj,ekx->ekj", J, push_dir)
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        self.n = d * self.D.unsqueeze(-2)  # (E, 4, 16): d̂ᵀ D
        self.beta = self.alpha * (self.f_max - F)  # (E, 4)
        self.active = F > self.f_on

    def filter(self, c: torch.Tensor, c_prev: torch.Tensor):
        """Returns (filtered command (E, 16), feasible (E,) bool)."""
        x = torch.maximum(torch.minimum(c, self.hi), self.lo)
        if self.n is None or not bool(self.active.any()):
            return x, torch.ones(c.shape[0], dtype=torch.bool, device=c.device)
        n, act = self.n, self.active
        bound = torch.einsum("ekj,ej->ek", n, c_prev) + self.beta
        nn = (n * n).sum(-1).clamp(min=1e-12)
        for _ in range(self.iters):
            for k in range(n.shape[1]):
                viol = (torch.einsum("ej,ej->e", n[:, k], x) - bound[:, k]).clamp(min=0) * act[:, k]
                x = x - (viol / nn[:, k]).unsqueeze(-1) * n[:, k]
            x = torch.maximum(torch.minimum(x, self.hi), self.lo)
        resid = ((torch.einsum("ekj,ej->ek", n, x) - bound).clamp(min=0) * act).amax(-1)
        return x, resid <= self.tol
