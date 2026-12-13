"""Candidate actions from an unchanged Team06 PPO policy (LEAP experiment 02, amendment 2: ``tac3d_recover``).

Candidate 0 is the actor's mean μ; candidates 1..K−1 are μ + σ · std_π · ε, ε ~ N(0, I), clipped to [−1, 1], where std_π is
the checkpoint's ``distribution.std_param`` (rsl_rl "scalar" std). Every candidate is decoded as the training env's
``JointPositionDeltaAction`` would decode it, without committing anything:

    target_k = clip_limits( q + clip(target_prev + δ(a_k) − q, ±max_lead) ),   δ(a) = δ_min + ½ (a + 1)(δ_max − δ_min)

in the action term's joint order and coordinates (the policy's: measured angles, with the encoder bias). EMA must be off
(true for ``tac3d_recover``). The env commits the chosen candidate by stepping with its action, which reproduces this target.
"""
from __future__ import annotations

import torch


def actor_std(checkpoint: str) -> torch.Tensor:
    """(A,) the policy's action std from an rsl_rl checkpoint (scalar or log std)."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    if "distribution.std_param" in sd:
        return sd["distribution.std_param"].float().clone()
    if "distribution.log_std_param" in sd:
        return sd["distribution.log_std_param"].float().exp()
    raise KeyError(f"no std parameter in {checkpoint}: {list(sd)}")


class Proposer:
    """``term``: the env's ``JointPositionDeltaAction`` (read for its decode constants only)."""

    def __init__(self, term, std: torch.Tensor, K: int = 16, sigma: float = 0.5, seed: int = 0):
        if getattr(term, "_ema_enabled", False):
            raise NotImplementedError("the action EMA is on: candidates would need the EMA state")
        self.term, self.K, self.sigma = term, int(K), float(sigma)
        self.std = std.to(term._target.device)
        self.gen = torch.Generator(device=term._target.device).manual_seed(seed)

    def decode(self, a: torch.Tensor) -> torch.Tensor:
        """(E, K, A) actions -> (E, K, A) targets, from the term's current target and the measured q."""
        t = self.term
        n = a.clamp(-1.0, 1.0)
        target = t._target.unsqueeze(1) + t._delta_min + 0.5 * (n + 1.0) * (t._delta_max - t._delta_min)
        if t._max_lead is not None:
            q = t._entity.data.joint_pos[:, t._target_ids].unsqueeze(1)
            target = q + (target - q).clamp(-t._max_lead, t._max_lead)
        if t.cfg.clip_to_joint_limits:
            lo, hi = t._joint_limits(slice(None))
            target = torch.maximum(torch.minimum(target, hi.unsqueeze(1)), lo.unsqueeze(1))
        return target

    def candidates(self, mean: torch.Tensor, K: int | None = None):
        """``mean`` (E, A) -> actions (E, K, A), targets (E, K, A), prior (E, K) = −½‖(a − μ)/std‖² / A."""
        K = self.K if K is None else int(K)
        E, A = mean.shape
        eps = torch.randn(E, K, A, generator=self.gen, device=mean.device)
        eps[:, 0] = 0.0
        a = (mean.unsqueeze(1) + self.sigma * self.std * eps).clamp(-1.0, 1.0)
        prior = -0.5 * (((a - mean.unsqueeze(1)) / self.std) ** 2).sum(-1) / A
        return a, self.decode(a), prior
