"""Demo: the two controller stacks for gestures on the real hand (and the simulated hand), both on the learned delay model.

  cem    Stack 1 — staged collision-checked waypoints (gestures_real.path) + CEM-MPC on the learned +delay model (control_ext).
  full   Stack 2 — RRT-Connect in servo space (global, 8 mm thumb margin in the collision check) + iLQR-MPC with TVLQR feedback
         between re-solves (local) + discrete-time CBF self-collision filter on every command (safety), all on the learned +delay
         model (the exp-03 "full" stack; RRT here is a local RRT-Connect, SHADOW's BatchRRTConnect is not on this machine).
  direct  internal helper only (returns the hand to a start pose between paired runs); not a compared controller.

Every controller exposes: start(p, goal) -> waypoints (list of (6,) rad) and command(k, x, prev, ref) -> u (1, 6) deg, plus timing.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import control as C, control_ext as CX, servo_model_ext as se

D2R = C.D2R


# ------------------------------------------------------------------------------------------------ RRT-Connect (servo space, rad)
def rrt_connect(G, start, goal, seed=0, step=0.12, iters=3000, tol=5e-4):
    """Collision-free path start -> goal under G's margins (thumb 8 mm). Returns waypoints (excluding start) or None."""
    rng = np.random.default_rng(seed); lo, hi = G.lo, G.hi
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    ok_edge = lambda a, b: G.line_pen(a, b) <= max(tol, G.pen(a) + 1e-4)   # never deeper than where the edge starts (start may be a fist)
    if G.pen(goal) > tol: return None
    if ok_edge(start, goal): return [goal]
    TA, PA, TB, PB = [start], [-1], [goal], [-1]

    def extend(T, P, q):
        i = int(np.argmin(np.linalg.norm(np.array(T) - q, axis=1))); a = T[i]; d = q - a; n = np.linalg.norm(d)
        b = q if n <= step else a + d / n * step
        if ok_edge(a, b): T.append(b); P.append(i); return len(T) - 1
        return None

    def connect(T, P, q):
        last = None
        while True:
            j = extend(T, P, q)
            if j is None: return last
            last = j
            if np.linalg.norm(T[j] - q) < 1e-9: return j

    swapped = False
    for _ in range(iters):
        q = goal if rng.uniform() < 0.1 else rng.uniform(lo, hi)
        ia = extend(TA, PA, q)
        if ia is not None:
            ib = connect(TB, PB, TA[ia])
            if ib is not None and np.linalg.norm(TB[ib] - TA[ia]) < 1e-9:
                pa, i = [], ia
                while i != -1: pa.append(TA[i]); i = PA[i]
                pb, i = [], ib
                while i != -1: pb.append(TB[i]); i = PB[i]
                path = pa[::-1] + pb[1:]
                if swapped: path = path[::-1]
                return _shortcut(path, ok_edge, rng)[1:]
        TA, PA, TB, PB = TB, PB, TA, PA; swapped = not swapped
    return None


def _shortcut(path, ok_edge, rng, n=60):
    path = list(path)
    for _ in range(n):
        if len(path) < 3: break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and ok_edge(path[i], path[j]): path = path[:i + 1] + path[j:]
    return path


# ------------------------------------------------------------------------------------------------ iLQR / CBF on the delay model
class ILQRExt(C.ILQR):
    """exp-03 iLQR with the state width taken from x0 (delay model: 12 + 6 KD)."""

    def plan(self, x0, up0, ref, shift=0):
        self.nx = x0.shape[1]
        return super().plan(x0, up0, ref, shift)

    def _jac(self, X, U):
        E = X.shape[0]; nx, nu = self.nx, self.nu; eq, ev, eu = self.eps; dev = X.device
        dx = torch.cat([torch.full((6,), eq), torch.full((6,), ev), torch.full((nx - 12,), eq)]).to(dev); n = 1 + nx + nu
        x = X[:, :self.H]; u = U
        xs = x[:, :, None].expand(E, self.H, n, nx).clone(); us = u[:, :, None].expand(E, self.H, n, nu).clone()
        xs[:, :, 1:1 + nx] += torch.diag(dx); us[:, :, 1 + nx:] += torch.eye(nu, device=dev) * eu
        y = self.f(xs.reshape(-1, nx), us.reshape(-1, nu)).view(E, self.H, n, nx)
        fx = ((y[:, :, 1:1 + nx] - y[:, :, :1]) / dx[:, None]).transpose(2, 3); fu = ((y[:, :, 1 + nx:] - y[:, :, :1]) / eu).transpose(2, 3)
        return torch.nan_to_num(fx), torch.nan_to_num(fu)


class CBFExt(C.CBF):
    """exp-03 CBF with the real-hand thumb margin in the barrier and the delay-model state width."""

    def __init__(self, kin, f, low, high, thumb_pair, margin, **kw):
        super().__init__(kin, f, low, high, **kw); self.tp = thumb_pair.float(); self.margin = margin

    def clearance(self, qdeg):
        return -(self.kin.depth(qdeg * D2R) + self.tp * self.margin)

    @torch.no_grad()
    def filter(self, x, u_nom, tol):
        nx = x.shape[1]
        if nx == 12: return super().filter(x, u_nom, tol)
        f0 = self.f
        # the base filter hard-codes a 12-wide state: wrap f so it sees (p, v) and carries the command history internally
        hist = x[:, 12:]

        def f12(y, u):
            E = y.shape[0]; h = hist.repeat_interleave(E // hist.shape[0], 0) if E != hist.shape[0] else hist
            z = f0(torch.cat([y, h], 1), u); return z[:, :12]
        self.f = f12
        try:
            return super().filter(x[:, :12], u_nom, tol)
        finally:
            self.f = f0


# ------------------------------------------------------------------------------------------------ controllers
class Controller:
    name = "base"; label = "base"

    def __init__(self, G, model, lo, hi, kin=None):
        self.G, self.model, self.lo, self.hi, self.kin = G, model, lo, hi, kin
        self.lod, self.hid = lo / D2R, hi / D2R
        self.plan_ms, self.extra = [], {}

    def reset_stats(self):
        self.plan_ms = []; self.extra = {}

    def start(self, p, goal):
        return self.G.path(p, goal)


class Direct(Controller):
    name, label = "direct", "move along the waypoints (internal: returns the hand to a start pose)"

    def command(self, k, x, prev, ref):
        return ref


class CEMStack(Controller):
    name, label = "cem", "Stack 1: CEM-MPC (learned model + delay)"

    def start(self, p, goal):
        self.ctl = CX.CEM(self.model, self.lod, self.hid, seed=0); self.queue = None
        return self.G.path(p, goal)

    def command(self, k, x, prev, ref):
        if k % 3 == 0 or self.queue is None:
            t0 = time.perf_counter(); self.queue = self.ctl.plan(x, prev, ref); self.plan_ms.append((time.perf_counter() - t0) * 1000)
        return self.queue[:, k % 3]


class FullStack(Controller):
    name, label = "full", "Stack 2: RRT + iLQR + CBF (learned model + delay)"

    def start(self, p, goal):
        t0 = time.perf_counter(); wps = rrt_connect(self.G, p, goal, seed=int(time.time()) % 1000)
        self.extra["rrt_ms"] = (time.perf_counter() - t0) * 1000; self.extra["rrt_wps"] = len(wps) if wps else 0
        if wps is None: wps = self.G.path(p, goal); self.extra["rrt_fallback"] = True
        self.ilqr = ILQRExt(self.model, self.lod, self.hid, iters_first=4)
        self.cbf = CBFExt(self.kin, self.model, self.lod, self.hid, self.G.thumb_pair, self.G.tm - 0.002)   # goals keep 8 mm; barrier at 6 mm
        self.cur_ref = None; self.j = 0
        self.tol = torch.tensor([max(5e-4, self.G.pen(p) + 2e-4)])
        return wps

    def command(self, k, x, prev, ref):
        new_ref = self.cur_ref is None or not torch.equal(ref, self.cur_ref)
        if k % 3 == 0 or new_ref:
            t0 = time.perf_counter()
            self.ilqr.plan(x, prev, ref, shift=0 if new_ref else 3); self.j = 0; self.cur_ref = ref.clone()
            self.plan_ms.append((time.perf_counter() - t0) * 1000)
        u = self.ilqr.feedback(min(self.j, self.ilqr.H - 1), x); self.j += 1
        t1 = time.perf_counter(); uf = self.cbf.filter(x, u, self.tol); self.extra.setdefault("cbf_ms", []).append((time.perf_counter() - t1) * 1000)
        self.extra["cbf_modified"] = self.cbf.stats["modified"]; self.extra["cbf_fallback"] = self.cbf.stats["fallback"]
        return uf


class LabCEM(CEMStack):
    """Stack 1's CEM-MPC on the model saved by the Model Lab (reloaded at every start). Because a deliberately wrong model makes the
    planner command poses it otherwise would not, every command is guarded before it is sent: the thumb is pulled back to the 8 mm
    thumb-finger margin (gestures_real.real_safe), and if the straight move from the measured pose would still enter the margin the hand
    holds instead."""
    name, label = "lab", "CEM-MPC on the Model Lab model"

    def start(self, p, goal):
        from . import model_tweak as mt
        d = mt.load(); m = self.model
        state = d["state"] if d else mt.default_state(float(m.delay[0]) * 1000)
        th, dl = mt.tweak(m.th, state)
        self.lab_model = CX.ModelStepExt(th, dl, m.lo, m.hi, mt.switches(m.sw))
        self.ctl = CX.CEM(self.lab_model, self.lod, self.hid, seed=0); self.queue = None
        self.extra.update(lab_model=mt.describe(state, float(m.delay[0]) * 1000), lab_saved=(d or {}).get("saved"), guard_holds=0, guard_thumb=0)
        return self.G.path(p, goal)

    def command(self, k, x, prev, ref):
        u = super().command(k, x, prev, ref)
        a = (u[0] * D2R).numpy().astype(float); p_now = (x[0, :6] * D2R).numpy().astype(float)
        a_safe, sc = self.G.real_safe(a)
        if sc is not None and sc < 1.0: self.extra["guard_thumb"] += 1
        if self.G.line_pen(p_now, a_safe) > max(5e-4, self.G.pen(p_now) + 1e-4):
            self.extra["guard_holds"] += 1; a_safe = p_now
        return torch.tensor(a_safe / D2R, dtype=torch.float32)[None]


def make_controllers(G, model, lo, hi, kin):
    return {c.name: c(G, model, lo, hi, kin) for c in (CEMStack, FullStack, LabCEM, Direct)}
