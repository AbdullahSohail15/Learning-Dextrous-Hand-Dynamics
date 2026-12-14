"""Demo: a simulated Inspire hand with the RealHand interface, driven by the learned real-hand servo model (+delay, R1 fit).

Used by the gesture GUI in --sim mode: the 'hand' is the identified model of our real RH56E2 (87 ms command delay, fitted
stiffness, damping, inertia, torque cap, speed limits) stepped at 20 Hz in real time, with 0.1 deg measurement noise.
Self-contact: if the hull model says the pose penetrates (thumb margin excluded), the simulated force reads 400 g, so the same
contact-retreat logic as on the real hand fires.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import servo_model_ext as se
from .real_hand import HandFaultError, CONTROL_DT


class SimHand:
    def __init__(self, fx, kin, lo, hi, log=print, noise_deg=0.1, seed=0):
        self.th, self.delay, self.sw = fx["theta"], fx["delay"], fx["switches"]
        self.kin, self.lo, self.hi, self.log = kin, lo, hi, log
        self.rng = np.random.default_rng(seed); self.noise = np.radians(noise_deg)
        self.armed = False; self.k = 0; self.t_next = None; self.timing = []; self.history = []
        self.ps = torch.zeros(1, 1, 6); self.vs = torch.zeros(1, 1, 6); self.hist = torch.zeros(1, 1, se.KD, 6)
        self.p = np.zeros(6); self.last_force = np.zeros(6); self.missed = 0; self.last_step_ok = True

    def __enter__(self): return self
    def __exit__(self, *e): self.close()
    def close(self): self.armed = False

    def arm(self, **kw):
        self.armed = True; self.k = 0; self.t_next = None; self.log("simulated hand armed (learned model, +delay)")
        self.p = self._meas(); return self.p

    def _meas(self):
        return self.ps[0, 0].numpy().astype(float) + self.rng.normal(0, self.noise, 6)

    def read_p(self):
        if not self.armed: time.sleep(0.02)
        return self._meas()

    def hold(self):
        p = self.ps[0, 0].clone(); self.hist[:] = p; return p.numpy().astype(float)

    def retreat(self, back_steps=10, quiet_g=100.0, wait_s=1.0):
        cands = [p for p, f in self.history[:-back_steps] if f < quiet_g] if len(self.history) > back_steps else []
        tgt = torch.tensor(cands[-1] if cands else np.zeros(6), dtype=torch.float32)
        for _ in range(int(wait_s / CONTROL_DT)): self._step(tgt)
        self.last_force = np.zeros(6); self.history = [(self.ps[0, 0].numpy().copy(), 0.0)]; self.t_next = None
        self.log(f"retreated to {np.degrees(tgt.numpy()).round(1)} deg"); return self._meas(), self.last_force

    def _step(self, a):
        a = torch.as_tensor(a, dtype=torch.float32).view(1, 1, 6)
        self.ps, self.vs = se.step(self.th, self.delay, self.ps, self.vs, self.hist, a, self.lo, self.hi, **self.sw)
        self.hist = torch.cat([self.hist[:, :, 1:], a[:, :, None]], 2)

    def advance(self, a):
        if not self.armed: raise HandFaultError("not armed")
        now = time.monotonic()
        if self.t_next is None: self.t_next = now
        if now < self.t_next: time.sleep(self.t_next - now)
        t0 = time.monotonic(); self.p = self._meas()
        pen = float(self.kin.penetration(torch.tensor(self.ps[0, 0].numpy()[None], dtype=torch.float32)).max())
        self.last_force = np.full(6, 400.0) if pen > 1e-3 else np.abs(self.rng.normal(0, 5, 6))
        self._step(torch.tensor(np.asarray(a, np.float32)))
        t1 = time.monotonic(); self.timing.append((t0, t1, t1))
        self.history.append((self.p.copy(), float(np.abs(self.last_force).max())))
        if len(self.history) > 200: self.history = self.history[-100:]
        self.k += 1; self.t_next += CONTROL_DT
        if t1 > self.t_next + CONTROL_DT: self.t_next = t1
        return self.p.copy(), self.last_force.copy()

    def timing_report(self):
        if len(self.timing) < 3: return {}
        t = np.array(self.timing); per = np.diff(t[:, 0]) * 1000
        return dict(steps=len(t), period_ms_median=float(np.median(per)), period_ms_max=float(per.max()))
