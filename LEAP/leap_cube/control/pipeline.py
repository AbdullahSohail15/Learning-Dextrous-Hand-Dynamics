"""PPO proposes, a servo model evaluates, the combined controller acts (LEAP experiment 02, amendment 2). Contact-only.

One decision every 50 ms (``decide``), then one command every 5 ms physics step (``command``):

  decide    candidates (``proposer``) -> scores on the plan model (``evaluator``) -> best candidate -> reference: the
            ``gear_2026_10`` response to it over H = 20 steps -> iLQR on the plan model tracking that reference
            (``ilqr``; plant matching: the hand should move as the policy's training plant would)
  command   TVLQR around the plan -> CBF filter (joint limits, Tac3D pad-force barrier; ``cbf``) -> issue, or hold
            the last safe command for the rest of the decision when the plan is not finite or the filter is infeasible

``Config.feedback`` / ``Config.cbf`` (default on) switch the TVLQR correction and the CBF off for the amendment 3 ablation.
``summary`` reports how far each layer moves the command (mean |.|, rad): the plan's feedforward from the chosen target
(``ff_shift``), the TVLQR correction (``fb_shift``) and the CBF (``cbf_shift``).

Everything here is in ``servo_model.JOINTS`` order and physical joint angles (the servo's own encoder; the policy's encoder
bias is removed by the caller), on the CPU in float64: rad, rad/s, A, N, N m. The contact torque is the exp 01 inversion
(``estimator.TorqueEstimator``, rest mode "min"), fed one sample per physics step (``observe``). The plan model's lag is
the identified one (``model.lag[0]``); the reference uses the same lag (a delay is not matched).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..servo_model import ServoModel
from ..sysid import law
from . import evaluator as EV
from . import ilqr as L
from .cbf import ForceCBF
from .estimator import HandDynamics, TorqueEstimator

H = 20  # iLQR horizon, physics steps
STEPS = 10  # physics steps per decision


def model_lag(model: ServoModel, identified: bool) -> int:
    """The plan lag, physics steps: an identified fit stores its lag as the low end of its training range (lag, lag + 3);
    a model with only a training range (``gear_2026_10``: 1-5) uses the middle."""
    lo, hi = model.lag
    return int(lo) if identified else (int(lo) + int(hi)) // 2


@dataclass
class Config:
    K: int = 16
    evaluate: bool = True  # False: the mean only (arm K1)
    feedback: bool = True  # False: the plan's feedforward command only, no TVLQR correction (amendment 3 ablation)
    cbf: bool = True  # False: no CBF filter (and so no infeasibility holds; amendment 3 ablation)
    wq: float = 1.0
    rho: float = 1e-3
    iters: int = 5
    weights: EV.Weights = field(default_factory=EV.Weights)


class Pipeline:
    def __init__(self, plan_model: ServoModel, ref_model: ServoModel, dyn: HandDynamics, n_envs: int,
                 lag: int, cfg: Config = Config()):
        self.cfg, self.E, self.dyn = cfg, n_envs, dyn
        self.p = law.params_tensor(plan_model)
        self.pr = law.params_tensor(ref_model)
        self.lag = int(lag)
        self.lo = torch.as_tensor(dyn.lo, dtype=torch.float64)
        self.hi = torch.as_tensor(dyn.hi, dtype=torch.float64)
        self.cbf = ForceCBF(self.lo, self.hi, self.p["torque_constant"] * self.p["current_gain"])
        self.est = [TorqueEstimator(plan_model, dyn) for _ in range(n_envs)]
        self.hist = None  # (lag, E, 16) issued commands, oldest first
        self.plan = None
        self.held = torch.zeros(n_envs, dtype=torch.bool)
        self.last = None
        self.stats = dict(decide_ms=[], command_ms=[], holds=0, decisions=0, nonmean=0, cost_ratio=[],
                          ff_shift=[], fb_shift=[], cbf_shift=[])
        self.target = None

    # ------------------------------------------------------------------ state
    def reset(self, ids, q: torch.Tensor):
        """Envs ``ids`` (re)start at angles q (E, 16): estimator cleared, delay buffer filled with q."""
        if self.hist is None:
            self.hist = q.unsqueeze(0).repeat(max(self.lag, 1), 1, 1).clone()
            self.last = q.clone()
        for i in ids:
            self.est[i].reset()
            self.hist[:, i] = q[i]
            self.last[i] = q[i]

    def observe(self, t: float, q: np.ndarray, qd: np.ndarray, cur: np.ndarray):
        """One physics-step sample (E, 16) arrays (angles, velocities, motor currents) for the contact torque."""
        for i, e in enumerate(self.est):
            e.update(t, q[i], qd[i], cur[i])

    def tau_c(self) -> torch.Tensor:
        return torch.as_tensor(np.stack([e.tau if e.tau is not None else np.zeros(16) for e in self.est]))

    # ------------------------------------------------------------------ decision
    @torch.no_grad()
    def decide(self, q, qd, goal, ticks, F_sensor, targets, prior):
        """``q``, ``qd``, ``goal`` (E, 16): measured state and the goal the driver holds; ``ticks`` (H, E, 1) the driver's
        sample steps; ``F_sensor`` (E, 4, 3) Tac3D readings; ``targets`` (E, K, 16) candidate targets (physical);
        ``prior`` (E, K). Returns the chosen candidate per env (E,) long."""
        t0 = time.perf_counter()
        E = q.shape[0]
        terms = [self.dyn.at(q[i].numpy(), qd[i].numpy()) for i in range(E)]
        m_link = torch.as_tensor(np.stack([np.diag(t["M"]) for t in terms]))
        bias = torch.as_tensor(np.stack([t["bias"] for t in terms]))
        J = torch.as_tensor(np.stack([t["J"] for t in terms]))
        R = torch.as_tensor(np.stack([t["R"] for t in terms]))
        push, Fmag = EV.push_directions(R, F_sensor)
        exo = L.Exo(m=m_link + self.p["armature"], bias=bias, tau_c=self.tau_c(), ticks=ticks, lo=self.lo, hi=self.hi)
        x0 = (q, qd, goal)
        hist = self.hist[-self.lag:] if self.lag > 0 else self.hist[:0]
        if self.cfg.evaluate and targets.shape[1] > 1:
            Jk, _ = EV.score(self.p, x0, exo, hist, targets, prior, J, push, Fmag, self.cfg.weights)
            best = Jk.argmax(1)
        else:
            best = torch.zeros(E, dtype=torch.long)
        target = targets[torch.arange(E), best]  # (E, 16)
        self.target = target
        # reference: the training plant's response to the chosen target; plan: the plan model tracking it
        a0 = torch.cat([hist, target.unsqueeze(0).expand(H - self.lag, E, 16)], 0)
        exo_r = L.Exo(m=m_link + self.pr["armature"], bias=bias, tau_c=exo.tau_c, ticks=ticks, lo=self.lo, hi=self.hi)
        ref = L.rollout(self.pr, x0, a0, exo_r)[..., 0]
        plan = L.ilqr(self.p, x0, a0, ref, a0, self.lag, exo, wq=self.cfg.wq, rho=self.cfg.rho, iters=self.cfg.iters)
        ok = torch.isfinite(plan["a"]).all(0).all(-1) & torch.isfinite(plan["K"]).all(0).all(-1).all(-1)
        self.plan = plan
        self.cbf.set_contacts(J, push, Fmag)
        self.held = ~ok
        st = self.stats
        st["decisions"] += E
        st["holds"] += int((~ok).sum())
        st["nonmean"] += int((best != 0).sum())
        st["cost_ratio"].append(float(plan["cost"].sum() / plan["cost0"].sum().clamp(min=1e-12)))
        st["decide_ms"].append(1e3 * (time.perf_counter() - t0))
        return best

    @torch.no_grad()
    def command(self, s: int, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """The command (E, 16) to issue at physics step ``s`` (0..9) of the decision."""
        t0 = time.perf_counter()
        ff = self.plan["a"][s + self.lag]
        c = L.tvlqr_command(self.plan, s, self.lag, q, qd) if self.cfg.feedback else ff.clone()
        c0 = c
        if self.cfg.cbf:
            c, feasible = self.cbf.filter(c, self.last)
        else:
            feasible = torch.ones(c.shape[0], dtype=torch.bool)
        # how far each layer moves the command, mean |.| over envs and joints, rad
        self.stats["ff_shift"].append(float((ff - self.target).abs().mean()))
        self.stats["fb_shift"].append(float((c0 - ff).abs().mean()))
        self.stats["cbf_shift"].append(float((c - c0).abs().mean()))
        newly = ~feasible & ~self.held
        self.stats["holds"] += int(newly.sum())
        self.held = self.held | ~feasible
        c = torch.where(self.held.unsqueeze(-1), self.last, c)
        self.last = c.clone()
        if self.lag > 0:
            self.hist = torch.cat([self.hist[1:], c.unsqueeze(0)], 0)
        self.stats["command_ms"].append(1e3 * (time.perf_counter() - t0))
        return c

    def summary(self) -> dict:
        st = self.stats
        dm, cm = np.array(st["decide_ms"]), np.array(st["command_ms"])
        n = max(st["decisions"], 1)
        return dict(lag=self.lag, decisions=st["decisions"], hold_share=st["holds"] / n, nonmean_share=st["nonmean"] / n,
                    ilqr_cost_ratio_median=float(np.median(st["cost_ratio"])) if st["cost_ratio"] else None,
                    ff_shift_rad=float(np.mean(st["ff_shift"])) if st["ff_shift"] else None,
                    fb_shift_rad=float(np.mean(st["fb_shift"])) if st["fb_shift"] else None,
                    cbf_shift_rad=float(np.mean(st["cbf_shift"])) if st["cbf_shift"] else None,
                    decide_ms_p50=float(np.percentile(dm, 50)) if dm.size else None,
                    decide_ms_p95=float(np.percentile(dm, 95)) if dm.size else None,
                    command_ms_p50=float(np.percentile(cm, 50)) if cm.size else None,
                    command_ms_p95=float(np.percentile(cm, 95)) if cm.size else None)
