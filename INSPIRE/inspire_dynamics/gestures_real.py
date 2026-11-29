"""Experiment 05: the gesture library made safe for the real hand, and collision-checked staged paths between poses.

Real-hand thumb margin: the real thumb reaches >= 4.2 mm past the dex-urdf hulls (R1, 28 Nov), so thumb-finger pairs must keep
`thumb_margin` (8 mm) of hull clearance. Gestures below it get their thumb (yaw, pitch) scaled back toward open until they clear it,
with the fingers unchanged (R2: fist x0.625, tripod x0.80, pinch_index x0.85, ...).
Staged path: open the thumb pitch and fingers, then thumb yaw, thumb pitch, fingers (or another order), and take the first order whose
straight servo-space segments all keep the margin.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FINGER_LINKS = {l for f in ("index", "middle", "ring", "pinky") for l in (f"{f}_proximal", f"{f}_intermediate")}
STAGES = [("pitch_fingers_open", [1, 2, 3, 4, 5], "zero"), ("yaw", [0], "target"), ("pitch", [1], "target"), ("fingers", [2, 3, 4, 5], "target")]
ORDERS = [[0, 1, 2, 3], [0, 3, 1, 2], [0, 1, 3, 2], [0, 2, 3, 1]]


class RealGestures:
    def __init__(self, kin, lo, hi, thumb_margin=0.008):
        self.kin, self.lo, self.hi, self.tm = kin, np.asarray(lo, float), np.asarray(hi, float), thumb_margin
        self.thumb_pair = torch.tensor([a.startswith("thumb") and b in FINGER_LINKS for a, b in kin.pairs])
        lib = json.load(open(ROOT / "assets/inspire_hand/gesture_library.json"))
        self.order = lib["servo_order"]; self.names = list(lib["gestures"])
        self.sim = {g: np.asarray(v["a"], float) for g, v in lib["gestures"].items()}
        self.goal, self.scaled = {}, {}
        for g in self.names:
            self.goal[g], sc = self.real_safe(self.sim[g])
            if sc is not None and sc < 1.0:
                self.scaled[g] = round(sc, 3)

    def _depth(self, a):
        return self.kin.depth(torch.tensor(np.atleast_2d(a), dtype=torch.float32))

    def pen(self, a):
        """Max penetration (m) where thumb-finger pairs count as penetrating below the thumb margin."""
        return float((self._depth(a) + self.thumb_pair.float() * self.tm).clamp_min(0).max())

    def thumb_clear(self, a):
        return float(-self._depth(a)[:, self.thumb_pair].max())

    def real_safe(self, a):
        a = np.clip(np.asarray(a, float), self.lo, self.hi)
        for sc in np.linspace(1.0, 0.0, 41):
            b = a.copy(); b[:2] = a[:2] * sc
            if self.thumb_clear(b) >= self.tm:
                return b, float(sc)
        return a, None

    def line_pen(self, a, b, margin=True):
        n = int(max(2, np.abs(b - a).max() / np.radians(1.0)))
        L = a + np.linspace(0, 1, n)[:, None] * (b - a)
        return self.pen(L) if margin else float(self.kin.penetration(torch.tensor(L, dtype=torch.float32)).max())

    def path(self, cur, tgt, tol=5e-4):
        """Waypoints from cur to tgt (excluding cur). Direct if the straight line keeps the margin, else the first safe staged order.
        The start may already be inside the thumb margin (e.g. a fist): a segment is accepted if it never gets deeper than where it
        starts (plus tol) and the target itself keeps the margin. None if no order is safe."""
        cur, tgt = np.asarray(cur, float), np.asarray(tgt, float)
        if self.pen(tgt) > tol:
            return None
        start_tol = max(tol, self.pen(cur) + 1e-4)
        if self.line_pen(cur, tgt) <= start_tol and self.pen(tgt) <= tol:
            return [tgt]
        for order in ORDERS:
            wps = [cur.copy()]; ok = True
            for si in order:
                _, idx, mode = STAGES[si]; w = wps[-1].copy()
                w[idx] = np.minimum(w[idx], 0.0) if mode == "zero" else tgt[idx]
                w[idx] = np.maximum(w[idx], self.lo[idx])
                if self.line_pen(wps[-1], w) > max(tol, self.pen(wps[-1]) + 1e-4):
                    ok = False; break
                wps.append(w)
            if ok:
                return wps[1:]
        return None
