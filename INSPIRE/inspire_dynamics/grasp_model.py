"""Experiment 05 stage R3: adaptive grasp of objects of any size with the learned servo model + tactile, on the real hand.

Strategy (probe, then choose the digits the object needs; nothing is fixed in advance):
  READY_WAIT  hand open, polling the palm tactile; palm contact (debounced) starts a grasp.
  PROBE       the four fingers close gently with the thumb held open; each stops on contact or at its collision-aware limit.
              Which fingers touched, and how deep, measures the object's size and position.
  DECIDE      (mode "auto")  >= 3 fingers touched and wrapped deep (mean stop angle >= wrap_deg)  -> WRAP   (fingers only, no thumb)
                             >= 3 fingers touched but shallow (a tall/wide object)                -> POWER  (add the thumb in opposition)
                             2 fingers touched incl. index or middle                              -> TRIPOD (thumb + index + middle)
                             0-1 fingers touched (small object)                                   -> PINCH  (thumb + index only)
              A grasp type can also be forced (mode "wrap" / "power" / "tripod" / "pinch").
  WRAP -> HOLDING. POWER: thumb yaw to power_yaw_deg, then thumb pitch closes until contact -> HOLDING.
  TRIPOD / PINCH: fingers reopen, thumb yaw to the precision yaw, then thumb pitch + index (+ middle) close until contact -> HOLDING.
Contact per joint (any of): model (lags the learned delay model's one-cycle prediction by > res_deg: blocked, anywhere along the
finger), force (tared > force_g), tactile (patch pressed), limit (reached its collision-aware depth with nothing found).
A stopped joint is commanded backoff_deg back (stops pushing); while holding, a joint above hold_force_g for 0.5 s eases off.
release() opens the hand; when the palm has been clear for release_clear_s it re-zeroes and waits again.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import servo_model_ext as se
from .real_hand import HW_OF_SERVO, CONTROL_DT

YAW, PITCH, IDX, MID, RING, LIT = range(6)
FINGERS = [IDX, MID, RING, LIT]
NAMES = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
PATCH = {PITCH: "thumb", IDX: "index", MID: "middle", RING: "ring", LIT: "little"}
D2R = math.pi / 180

DEFAULTS = dict(wrap_deg=35.0, power_yaw_deg=40.0, tripod_yaw_deg=60.0, pinch_yaw_deg=None, res_deg=2.0, force_g=180.0, hold_force_g=350.0, backoff_deg=2.0, guard_clear_mm=4.5, limit_tol_deg=1.0,
                palm=dict(taxel_delta=100, min_taxels=3, strong_delta=400), finger=dict(taxel_delta=100, min_taxels=2, strong_delta=400),
                palm_debounce=2, release_clear_s=1.0, tol_deg=3.0, thumb_timeout_s=4.0, close_timeout_s=8.0)


def contact_metric(vals, base, rule):
    d = np.asarray(vals, float) - np.asarray(base, float)
    pressed = int((d > rule["taxel_delta"]).sum()); mx = float(d.max()) if d.size else 0.0
    return (pressed >= rule["min_taxels"] or mx > rule["strong_delta"]), pressed, mx


class ModelGrasp:
    def __init__(self, H, G, kin, FX, cfg=None, log=print):
        self.H, self.G, self.kin, self.FX, self.log = H, G, kin, FX, log
        self.c = dict(DEFAULTS, **(cfg or {}))
        self.lo, self.hi = G.lo.copy(), G.hi.copy()
        self.state = "DISARMED"
        self.base = {}; self.ftare = np.zeros(6)
        self.cmd = None; self.cmd_sent = None; self.hist = None              # command now (rad) and the last KD commands (20 Hz grid) for the model
        self.p_prev = None; self.v_prev = np.zeros(6); self.t_prev = None
        self.pred = None; self.res = np.zeros(6)
        self.joint = {}; self.active = set(); self.limit = np.zeros(6)
        self.palm = (False, 0, 0.0); self.palm_hits = 0; self.clear_since = None; self.phase_t0 = 0.0
        self.rr = 0; self.mode = None; self.grasp_log = []; self.cur = None; self.events = []
        self.request = "auto"; self.decision = None; self.after_thumb = None
        self.ready_pose = np.clip(G.goal["open"], self.lo, self.hi)
        self.pinch = np.clip(G.sim["pinch_index"], self.lo, self.hi)   # the contact pose (not the 8 mm real-safe one): contact is the goal

    # ------------------------------------------------------------------ helpers
    def _say(self, m):
        self.events.append(time.strftime("%H:%M:%S ") + m); self.events = self.events[-8:]; self.log(m)

    def _reset_joints(self):
        self.joint = {j: dict(locked=False, reason="", lock_deg=None, peak_g=0.0, peak_res=0.0, pressed=0) for j in range(6)}

    def tare(self, n=3):
        acc = {}; f = np.zeros(6)
        for _ in range(n):
            for name in ("palm", "thumb", "index", "middle", "ring", "little"):
                v = np.asarray(self.H.hand.read_tactile(name), float); acc[name] = acc.get(name, 0) + v / n
            f += (np.asarray(self.H.hand.read("FORCE_ACT"), float)[HW_OF_SERVO]) / n
        self.base = acc; self.H.force_tare = f; self.ftare = f
        self._say("tactile + force re-zeroed")

    def _tactile(self, name, rule):
        v = self.H.hand.read_tactile(name)
        return contact_metric(v, self.base.get(name, np.zeros(len(v))), rule)

    def _predict(self, dt):
        """One-cycle-ahead prediction of the measured pose from the previous state and the commands in flight (learned delay model)."""
        n = int(max(1, round(dt / CONTROL_DT)))
        p = torch.tensor(self.p_prev, dtype=torch.float32)[None, None]; v = torch.tensor(self.v_prev, dtype=torch.float32)[None, None]
        hist = [torch.tensor(h, dtype=torch.float32) for h in self.hist]
        a = torch.tensor(self.cmd_sent, dtype=torch.float32)          # the command written last cycle (in flight now)
        lo, hi = torch.tensor(self.lo, dtype=torch.float32), torch.tensor(self.hi, dtype=torch.float32)
        for _ in range(n):
            ah = torch.stack(hist[-se.KD:])[None, None]
            p, v = se.step(self.FX["theta"], self.FX["delay"], p, v, ah, a[None, None], lo, hi, **self.FX["switches"])
            hist.append(a.clone())
        self.hist = [h.numpy() for h in hist[-se.KD:]]
        return p[0, 0].numpy()

    def _limits(self, p, joints):
        """Deepest closing angle per joint (others held at p) keeping >= limit_clear_mm hull clearance (thumb margin applies)."""
        lim = self.hi.copy()
        for j in joints:
            lo_, hi_ = p[j], self.hi[j]
            for _ in range(12):
                mid = 0.5 * (lo_ + hi_); q = p.copy(); q[j] = mid
                ok = self.G.pen(q) <= max(1e-4, self.G.pen(p) + 1e-4)
                lo_, hi_ = (mid, hi_) if ok else (lo_, mid)
            lim[j] = lo_
        return lim

    def _lock(self, j, p, reason):
        J = self.joint[j]
        if J["locked"]:
            return
        J.update(locked=True, reason=reason, lock_deg=float(np.degrees(p[j])))
        self.cmd[j] = max(self.lo[j], p[j] - self.c["backoff_deg"] * D2R)
        self.active.discard(j)
        self._say(f"{NAMES[j]}: stopped at {np.degrees(p[j]):.1f}° ({reason}, force {J['peak_g']:.0f} g, lag {J['peak_res']:.1f}°)")

    # ------------------------------------------------------------------ public
    def arm(self):
        p = self.H.arm(); self.cmd = p.copy(); self.cmd_sent = p.copy(); self.hist = [p.copy() for _ in range(se.KD)]
        self.p_prev, self.t_prev = p.copy(), time.monotonic(); self._reset_joints()
        self._go_open("OPENING")

    def _go_open(self, state):
        self.cmd = self.ready_pose.copy(); self.state = state; self.phase_t0 = time.monotonic(); self.active = set()

    def release(self):
        if self.state in ("PROBE", "THUMB", "CLOSING", "HOLDING", "PINCHING"):
            self._finish_log("released")
            self._go_open("RELEASING"); self.clear_since = None
            self._say("releasing")

    def stop(self):
        p = self.H.p.copy(); self.cmd = p; self.active = set(); self._say("stopped — holding")

    def status(self):
        J = {NAMES[j]: dict(self.joint.get(j, {}), cmd_deg=float(np.degrees(self.cmd[j])) if self.cmd is not None else None,
                            res_deg=float(self.res[j])) for j in range(6)}
        return dict(state=self.state, mode=self.mode, request=self.request, decision=self.decision, palm=dict(contact=self.palm[0], pressed=self.palm[1], max_delta=round(self.palm[2])),
                    joints=J, p_deg=None if self.H.p is None else np.degrees(self.H.p).round(1).tolist(),
                    pred_deg=None if self.pred is None else np.degrees(self.pred).round(1).tolist(),
                    events=list(self.events), last=self.grasp_log[-1] if self.grasp_log else None)

    # ------------------------------------------------------------------ one cycle
    def step(self):
        now = time.monotonic(); dt = now - self.t_prev
        self.pred = self._predict(dt) if self.p_prev is not None else None
        p, f = self.H.advance(self.cmd)
        self.cmd_sent = self.cmd.copy()
        f = np.asarray(f, float)
        self.res = np.degrees(self.pred - p) if self.pred is not None else np.zeros(6)
        self.v_prev = (p - self.p_prev) / max(dt, 1e-3); self.p_prev, self.t_prev = p.copy(), now
        for j in range(6):
            J = self.joint[j]; J["peak_g"] = max(J["peak_g"], f[j]); J["peak_res"] = max(J["peak_res"], self.res[j])
        getattr(self, "_" + self.state.lower())(p, f)
        if self.cur is not None:
            self.cur["trace"].append(dict(t=round(now, 3), p=np.degrees(p).round(2).tolist(), cmd=np.degrees(self.cmd).round(2).tolist(),
                                          pred=None if self.pred is None else np.degrees(self.pred).round(2).tolist(), f=f.round(0).tolist()))
        return p

    def _at(self, p, tgt, joints=range(6)):
        return all(abs(np.degrees(p[j] - tgt[j])) < self.c["tol_deg"] for j in joints)

    def _opening(self, p, f):
        if self._at(p, self.ready_pose) or time.monotonic() - self.phase_t0 > 5:
            self.tare(); self._reset_joints(); self.state = "READY_WAIT"; self.palm_hits = 0
            self._say("ready — touch the palm with the object")

    def _ready_wait(self, p, f):
        self.palm = self._tactile("palm", self.c["palm"])
        self.palm_hits = self.palm_hits + 1 if self.palm[0] else 0
        if self.palm_hits >= self.c["palm_debounce"]:
            self.cur = dict(start=time.strftime("%Y-%m-%d %H:%M:%S"), trace=[], palm=self.palm[1:], requested=self.request)
            self._reset_joints(); self.decision = None
            if self.request in ("tripod", "pinch"):
                self._say(f"palm contact → {self.request} (selected)")
                self._precision(p, self.request, "selected by the operator")
            else:
                self.mode = "probe"; self._say("palm contact → probing with the fingers (thumb stays open)")
                goal = self.hi.copy(); goal[YAW] = p[YAW]; goal[PITCH] = p[PITCH]
                self._start_closing(p, FINGERS, "PROBE", goal)

    def _probe(self, p, f):
        self._detect(p, f)
        if self.active and time.monotonic() - self.phase_t0 < self.c["close_timeout_s"]:
            return
        for j in list(self.active): self._lock(j, p, "limit")
        touched = [j for j in FINGERS if self.joint[j]["reason"] in ("model", "force", "tactile")]
        depth = float(np.mean([np.degrees(p[j]) for j in touched])) if touched else None
        if self.request in ("wrap", "power"):
            kind, why = self.request, "selected by the operator"
        elif len(touched) >= 3 and depth >= self.c["wrap_deg"]:
            kind, why = "wrap", f"{len(touched)} fingers wrapped it at {depth:.0f}° — the thumb is not needed"
        elif len(touched) >= 3:
            kind, why = "power", f"{len(touched)} fingers touched only at {depth:.0f}° (tall/wide object) — adding the thumb"
        elif len(touched) == 2 and (IDX in touched or MID in touched):
            kind, why = "tripod", f"2 fingers ({', '.join(NAMES[j] for j in touched)}) touched — thumb + index + middle"
        elif len(touched) == 2:
            kind, why = "power", f"2 fingers on the little-finger side touched — adding the thumb"
        else:
            kind, why = "pinch", f"{len(touched)} finger(s) touched — small object: thumb + index only"
        self.decision = dict(kind=kind, why=why, touched=[NAMES[j] for j in touched], depth_deg=None if depth is None else round(depth, 1))
        self._say("decision: " + kind + " — " + why)
        if kind == "wrap":
            self.mode = "wrap"; self._hold_enter(p, touched)
        elif kind == "power":
            self.mode = "power"; self.cmd = p.copy(); self.cmd[YAW] = min(self.hi[YAW], self.c["power_yaw_deg"] * D2R)
            for j in FINGERS:                                  # keep the fingers where they stopped
                self.cmd[j] = p[j] - self.c["backoff_deg"] * D2R if self.joint[j]["locked"] else p[j]
            self.state = "THUMB"; self.phase_t0 = time.monotonic(); self.after_thumb = ("power", [PITCH])
        else:
            self._precision(p, kind, why)

    def _precision(self, p, kind, why):
        self.mode = kind
        yaw = self.c["pinch_yaw_deg"] * D2R if (kind == "pinch" and self.c["pinch_yaw_deg"]) else \
            (self.pinch[YAW] if kind == "pinch" else self.c["tripod_yaw_deg"] * D2R)
        self.cmd = self.ready_pose.copy(); self.cmd[YAW] = min(self.hi[YAW], yaw)
        for j in range(1, 6): self.joint[j].update(locked=False, reason="", lock_deg=None, fired=[])
        self.state = "THUMB"; self.phase_t0 = time.monotonic()
        self.after_thumb = (kind, [PITCH, IDX] + ([MID] if kind == "tripod" else []))

    def _thumb(self, p, f):
        settled = self._at(p, self.cmd) or time.monotonic() - self.phase_t0 > self.c["thumb_timeout_s"]
        if not settled:
            return
        kind, joints = self.after_thumb
        if kind == "power":
            goal = self.hi.copy(); self._start_closing(p, joints, "CLOSING", goal)
        else:
            goal = self.hi.copy(); goal[PITCH] = min(self.hi[PITCH], self.pinch[PITCH] + 0.1); goal[IDX] = min(self.hi[IDX], self.pinch[IDX] + 0.15)
            if kind == "tripod": goal[MID] = goal[IDX]
            self._start_closing(p, joints, "PINCHING", goal)

    def _start_closing(self, p, joints, state, goal):
        # power grasp: collision-aware limits; pinch: the pinch pose itself (thumb-index contact is the goal there)
        self.limit = np.minimum(self._limits(p, joints), goal) if state in ("CLOSING", "PROBE") else goal.copy()
        self.pen0 = self.G.pen(p)
        self.active = set(joints); self.cmd = p.copy()
        for j in joints:
            self.cmd[j] = self.limit[j]
        self.state = state; self.phase_t0 = time.monotonic(); self.rr = 0
        self._say(f"{state.lower()}: closing {', '.join(NAMES[j] for j in joints)} "
                  f"(limits {', '.join(f'{np.degrees(self.limit[j]):.0f}°' for j in joints)})")

    def _detect(self, p, f):
        """Contact checks for the closing joints; tactile on one active joint per cycle."""
        act = sorted(self.active)
        tj = act[self.rr % len(act)] if act else None; self.rr += 1
        for j in act:
            J = self.joint[j]
            moving_to = np.degrees(self.cmd[j] - p[j]) > self.c["tol_deg"]
            fired = []
            if moving_to and self.res[j] > self.c["res_deg"]: fired.append("model")
            if f[j] > self.c["force_g"]: fired.append("force")
            if j == tj and j in PATCH:
                hit, J["pressed"], _ = self._tactile(PATCH[j], self.c["finger"])
                if hit: fired.append("tactile")
            if fired:
                J["fired"] = fired; self._lock(j, p, fired[0]); continue      # credited to the first in this order: model, force, tactile
            if abs(np.degrees(self.limit[j] - p[j])) < self.c["limit_tol_deg"]:
                self._lock(j, p, "limit")
        # geometric guard (power grasp only): stop before real thumb-finger contact. The 8 mm thumb margin includes the 4.2 mm the real
        # thumb reaches past the hulls, so the guard fires when the hull clearance drops below guard_clear_mm (pen > margin - guard).
        if self.active and self.state in ("CLOSING", "PROBE") and self.G.pen(p) > max(self.pen0 + 1e-3, self.G.tm - self.c["guard_clear_mm"] / 1000):
            for j in list(self.active):
                self._lock(j, p, "limit")

    def _closing(self, p, f):
        self._detect(p, f)
        if not self.active or time.monotonic() - self.phase_t0 > self.c["close_timeout_s"]:
            for j in list(self.active): self._lock(j, p, "limit")
            self._hold_enter(p, [j for j in range(1, 6) if self.joint[j]["reason"] in ("model", "force", "tactile")])

    _pinching = _closing

    def _hold_enter(self, p, found):
        tips = self.kin.tips(torch.tensor(p, dtype=torch.float32)[None])[0].numpy()        # thumb, index, middle, ring, pinky (m)
        fi = [{IDX: 1, MID: 2, RING: 3, LIT: 4}[j] for j in found if j in FINGERS]
        aperture = float(min(np.linalg.norm(tips[0] - tips[i]) for i in fi) * 1000) if (fi and self.mode != "wrap") else None
        self.state = "HOLDING"; self.over = {}
        fi = fi if self.mode != "wrap" else []
        self.cur.update(mode=self.mode, decision=getattr(self, "decision", None), contacts={NAMES[j]: self.joint[j]["reason"] for j in range(1, 6)},
                        fired={NAMES[j]: self.joint[j].get("fired", []) for j in range(1, 6)},
                        peak_lag_deg={NAMES[j]: round(self.joint[j]["peak_res"], 2) for j in range(1, 6)},
                        stop_deg={NAMES[j]: self.joint[j]["lock_deg"] for j in range(1, 6)},
                        peak_g={NAMES[j]: round(self.joint[j]["peak_g"]) for j in range(6)},
                        aperture_mm=None if aperture is None else round(aperture, 1), duration_s=round(time.monotonic() - self.phase_t0, 2))
        self._say(f"holding ({self.mode}); {len(found)} contact(s)" + (f"; thumb–finger tip gap ≈ {aperture:.0f} mm" if aperture else "")
                  if found else f"holding ({self.mode}); no contact found")

    def _holding(self, p, f):
        now = time.monotonic(); changed = False
        for j in range(1, 6):
            if f[j] > self.c["hold_force_g"]:
                t = self.over.setdefault(j, now)
                if now - t > 0.5 and self.cmd[j] - self.c["backoff_deg"] * D2R > self.lo[j]:
                    self.cmd[j] -= self.c["backoff_deg"] * D2R; self.over.pop(j); changed = True
                    self._say(f"{NAMES[j]}: {f[j]:.0f} g while holding → eased {self.c['backoff_deg']:.0f}°")
            else:
                self.over.pop(j, None)

    def _releasing(self, p, f):
        if not self._at(p, self.ready_pose) and time.monotonic() - self.phase_t0 < 5:
            return
        self.palm = self._tactile("palm", self.c["palm"])
        if self.palm[0]:
            self.clear_since = None; return
        self.clear_since = self.clear_since or time.monotonic()
        if time.monotonic() - self.clear_since >= self.c["release_clear_s"]:
            self.tare(); self._reset_joints(); self.state = "READY_WAIT"; self.palm_hits = 0; self.mode = None
            self._say("palm clear → ready")

    def _finish_log(self, how):
        if self.cur is not None:
            self.cur["end"] = how; self.grasp_log.append({k: v for k, v in self.cur.items() if k != "trace"})
            self.finished = self.cur; self.cur = None
