"""Experiment 05: CEM-MPC on the delay-aware servo model (servo_model_ext), for the real hand.

The real hand applies a command ~87 ms after it is written (R1 ext fit), so the commands of the last KD steps are still in flight and are
part of the state: x = (p deg, v deg/s, u_{t-KD} .. u_{t-1} deg) (E, 12 + 6 KD). ModelStepExt shifts the command history; CEM is the
exp-03 CEM (inspire_dynamics.control.CEM) with the state width taken from x0 (the original hard-codes 12).
"""
from __future__ import annotations

import torch

from . import control as C
from . import servo_model_ext as se

D2R = C.D2R


class ModelStepExt:
    """f(x, u) in degrees for one extended theta (1, 6, 9) + delay (1,)."""

    def __init__(self, theta, delay, lo, hi, switches):
        self.th, self.delay, self.lo, self.hi, self.sw = theta, delay, lo, hi, switches
        self.nx = 12 + 6 * se.KD

    def __call__(self, x, u):
        E = x.shape[0]
        p, v = x[:, :6] * D2R, x[:, 6:12] * D2R
        hist = (x[:, 12:] * D2R).view(E, se.KD, 6)
        pn, vn = se.step(self.th, self.delay, p[None], v[None], hist[None], (u * D2R)[None], self.lo, self.hi, **self.sw)
        hn = torch.cat([hist[:, 1:], (u * D2R)[:, None]], 1)
        return torch.cat([pn[0], vn[0], hn.reshape(E, -1)], -1) / D2R


class CEM(C.CEM):
    """exp-03 CEM, state width from x0."""

    @torch.no_grad()
    def plan(self, x0, up, ref):
        E, nx = x0.shape; R = C._ref(ref, self.H)
        mean = (self.mean if self.mean is not None and self.mean.shape[0] == E else R[:, [2, 5, 8, 11]].clone())
        std = torch.full_like(mean, self.std); bestJ = torch.full((E,), float("inf")); bestK = mean.clone()
        w = torch.full((self.H,), 1.0 / self.H); w[-1] += 2.0
        Rr = R[:, None].expand(E, self.n, self.H, 6).reshape(-1, self.H, 6)
        for it in range(self.iters):
            K = mean[:, None] + std[:, None] * torch.randn(E, self.n, 4, 6, generator=self.g)
            K[:, 0] = mean; K[:, 1] = R[:, [2, 5, 8, 11]]; K[:, 2] = bestK
            K = torch.maximum(torch.minimum(K, self.high), self.low); U = self._expand(K)
            x = x0[:, None].expand(E, self.n, nx).reshape(-1, nx); Uf = U.reshape(-1, self.H, 6); J = 0
            for t in range(self.H):
                x = self.f(x, Uf[:, t]); J = J + w[t] * (x[:, :6] - Rr[:, t]).square().mean(-1)
            dU = torch.diff(torch.cat([up[:, None, None].expand(E, self.n, 1, 6), U], 2), dim=2)
            J = J.view(E, self.n) + self.smooth * dU.square().sum((2, 3))
            el = J.topk(self.elite, dim=1, largest=False).indices
            KE = torch.gather(K, 1, el[..., None, None].expand(-1, -1, 4, 6)); mean = KE.mean(1); std = KE.std(1).clamp_min(0.5)
            jb = J.gather(1, el[:, :1])[:, 0]; imp = jb < bestJ; bestJ = torch.where(imp, jb, bestJ)
            bestK = torch.where(imp[:, None, None], KE[:, 0], bestK)
        self.mean = torch.cat([bestK[:, 1:], bestK[:, -1:]], 1)
        return self._expand(bestK)
