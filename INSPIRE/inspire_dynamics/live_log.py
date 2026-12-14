"""Demo: optional live log for the real-hand scripts (R0 calibration, R1 exploration, held-out test).

When a script gets --live-log PATH it appends one JSON line per 20 Hz step: {"phase", "t" (s), "p" (deg, 6), "a" (deg, 6), "f" (g, 6)}.
The self-exploration window of the gesture GUI tails this file for its live curves. Without --live-log nothing is written.
"""
from __future__ import annotations

import json
import math
import time


class LiveLog:
    def __init__(self, path=None, phase=""):
        self.fh = open(path, "a", buffering=1) if path else None
        self.phase, self.t0 = phase, time.monotonic()

    def __call__(self, p, a, f, phase=None):
        if self.fh is None:
            return
        d = lambda v: [round(math.degrees(float(x)), 2) for x in v]
        self.fh.write(json.dumps(dict(phase=phase or self.phase, t=round(time.monotonic() - self.t0, 3), p=d(p), a=d(a),
                                      f=[round(float(x), 1) for x in f])) + "\n")
