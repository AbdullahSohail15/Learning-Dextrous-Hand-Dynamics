"""Experiment 05: servo_model extended with three real-hand effects (ideas from Bjelonic et al., IJRR, arXiv 2509.06342 (PACE), and R0):

  delay      one lumped command delay T_d (s, 0..KD*DT) for the hand: the target commanded at step t reaches the servo T_d later, so
             within a step the servo tracks the targets of up to KD earlier steps (each switch is a differentiable ramp over one
             120 Hz substep). PACE fits a global delay. (First fit, 1-step cap: the delay hit the 50 ms cap -> KD = 3.)
  bias       per-servo target offset b (rad): the servo goes to a + b (PACE: joint bias; R0: e.g. thumb yaw stops at raw 971 of 1000).
  asymmetry  separate speed limits for closing (p increasing) and opening (p decreasing) (R0: fingers close ~30% faster).

theta (M, 6, 9) = log K, log D, log m, log v_close, log u_max, g1, g2, bias (1e-2 rad), log v_open; delay is a separate (M,) tensor
(seconds, clamped to [0, 0.05]). Switches (use_delay, use_bias, use_asym) turn each effect off for the ablation (off = base model).
Windows need the target applied before the window start (a_{s-1}), so gather_ext returns it as well.
"""
from __future__ import annotations

import math
import torch

from .servo_model import SUB, DT, H

KD = 3          # commands of up to 3 earlier steps can still be in flight (delay <= 150 ms)

NAMES = ["logK", "logD", "logm", "logvclose", "logumax", "g1", "g2", "bias", "logvopen"]


def from_base(th7, delay=0.0):
    """Base theta (M, 6, 7) -> extended theta (M, 6, 9) with bias 0 and v_open = v_close; delay (M,)."""
    M = th7.shape[0]
    th = torch.cat([th7, torch.zeros(M, 6, 1), th7[..., 3:4].clone()], -1)
    return th, torch.full((M,), float(delay))


def unpack(th):
    return dict(K=th[..., 0].exp(), D=th[..., 1].exp(), m=th[..., 2].exp(), vclose=th[..., 3].exp(), umax=th[..., 4].exp(),
                g1=th[..., 5] * 1e-3, g2=th[..., 6] * 1e-3, bias=th[..., 7] * 1e-2, vopen=th[..., 8].exp())


def step(th, delay, p, v, a_hist, a, lo, hi, use_delay=True, use_bias=True, use_asym=True):
    """One 20 Hz step. th (M, 6, 9), delay (M,), p, v, a (M, B, 6); a_hist (M, B, KD, 6) targets of steps t-KD .. t-1 (oldest first)."""
    P = {k: x[:, None] for k, x in unpack(th).items()}
    C = torch.cat([a_hist, a[:, :, None]], 2)                          # (M, B, KD+1, 6) commands c_0 (t-KD) .. c_KD (t)
    if use_bias:
        C = C + P["bias"][:, :, None]
    C = torch.maximum(torch.minimum(C, hi), lo)
    vmax_c = P["vclose"]; vmax_o = P["vopen"] if use_asym else P["vclose"]
    d = delay.clamp(0.0, KD * DT)[:, None, None] if use_delay else torch.zeros(th.shape[0], 1, 1)
    for j in range(SUB):
        tau = (j + 1) * H
        if use_delay:
            tgt = C[:, :, 0]
            for i in range(1, KD + 1):                                  # command c_i arrives at (i - KD) * DT + d after the step start
                w = ((tau - (i - KD) * DT - d) / H).clamp(0.0, 1.0)
                tgt = tgt + w * (C[:, :, i] - C[:, :, i - 1])
        else:
            tgt = C[:, :, KD]
        g = P["g1"] * torch.cos(p) + P["g2"] * torch.sin(p)
        vs = (P["m"] * v + H * (P["K"] * (tgt - p) - g)) / (P["m"] + H * P["D"] + H * H * P["K"])
        tau_ = P["m"] * (vs - v) / H + g
        vc = v + H * (torch.sign(tau_) * P["umax"] - g) / P["m"]
        vs = torch.where(tau_.abs() > P["umax"], vc, vs)
        vs = torch.maximum(torch.minimum(vs, vmax_c), -vmax_o)
        pn = p + H * vs; pc = torch.maximum(torch.minimum(pn, hi), lo)
        v = torch.where(pc != pn, torch.zeros_like(vs), vs); p = pc
    return p, v


def rollout(th, delay, p0, v0, a_hist0, A, lo, hi, **sw):
    """a_hist0 (M, B, KD, 6): targets of the KD steps before the window. A (M, B, T, 6). -> P (M, B, T, 6)."""
    out = []; p, v, ah = p0, v0, a_hist0
    for t in range(A.shape[2]):
        p, v = step(th, delay, p, v, ah, A[:, :, t], lo, hi, **sw)
        ah = torch.cat([ah[:, :, 1:], A[:, :, t:t + 1]], 2); out.append(p)
    return torch.stack(out, 2)


def gather_ext(p, a, s, W=12):
    """As servo_model.gather, plus the KD targets before the window start (windows with s < KD are dropped)."""
    s = s[s >= KD]
    idx = s[:, None] + torch.arange(W)[None]; hidx = s[:, None] + torch.arange(-KD, 0)[None]
    return p[s], (p[s] - p[s - 1]) / DT, a[hidx], a[idx], p[idx + 1]


def fit(th0, d0, data, lo, hi, iters=600, lr=0.03, batch=1024, delta_deg=0.5, seed=0, prior=None, prior_sigma=None, prior_weight=0.0, **sw):
    """data: list of M tuples (p0, v0, a0, A, Y). Fits theta and delay jointly (Huber on degrees, 0.6 s rollouts)."""
    g = torch.Generator().manual_seed(seed)
    th = th0.clone().requires_grad_(True); dl = d0.clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [th], "lr": lr}, {"params": [dl], "lr": 2e-3}])
    nB = [d[0].shape[0] for d in data]; B = min(batch, max(nB))
    for it in range(iters):
        sel = [torch.randint(n, (B,), generator=g) for n in nB]
        st = [torch.stack([d[k][s] for d, s in zip(data, sel)]) for k in range(5)]
        Pp = rollout(th, dl, st[0], st[1], st[2], st[3], lo, hi, **sw)
        e = (Pp - st[4]) * (180 / math.pi)
        loss_m = torch.nn.functional.huber_loss(e, torch.zeros_like(e), delta=delta_deg, reduction="none").mean((1, 2, 3))
        tot = loss_m.sum()
        if prior is not None and prior_weight > 0:
            tot = tot + prior_weight * (((th - prior) / prior_sigma) ** 2).mean((1, 2)).sum()
        opt.zero_grad(); tot.backward(); opt.step()
        with torch.no_grad():
            th[..., 2].clamp_(math.log(1e-6), math.log(1e-2)); th[..., 0].clamp_(math.log(0.3), math.log(300))
            th[..., 7].clamp_(-10, 10); dl.clamp_(0.0, KD * DT)
    return th.detach(), dl.detach(), loss_m.detach()


@torch.no_grad()
def window_error(th, delay, data, lo, hi, **sw):
    med, per = [], []
    for m, d in enumerate(data):
        Pp = rollout(th[m:m + 1], delay[m:m + 1], d[0][None], d[1][None], d[2][None], d[3][None], lo, hi, **sw)[0]
        E = (Pp - d[4]).abs() * 180 / math.pi
        med.append(float(E.mean((1, 2)).median())); per.append(E[:, -1].median(0).values.tolist())
    return med, per
