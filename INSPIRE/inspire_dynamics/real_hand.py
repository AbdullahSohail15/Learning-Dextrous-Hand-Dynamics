"""Experiment 05: the real Inspire RH56E2 as the environment of experiments 02-04 (replaces InspireSim; no Isaac import).

Servo space as in simulation: p (6,) rad in ACTUATED order (thumb yaw, thumb pitch, index, middle, ring, pinky). The hand reports
ANGLE_ACT 0..1000 per hardware DOF (little, ring, middle, index, thumb_bend, thumb_rotation); the servo map converts:
    p_i = hi_i * (r_open_i - r) / (r_open_i - r_closed_i)            (r_open = raw at the URDF lower limit, r_closed at the upper)
One 20 Hz step (advance): read ANGLE_ACT (the measurement at the tick) -> write ANGLE_SET (the target held over the next 50 ms, as the
model assumes) -> read FORCE_ACT (every step if it fits, else every other step) -> sleep to the next tick. The hand's SPEED_SET (sigma)
paces the motion; FORCE_SET caps the fingertip force. Safety: arming writes sigma/FORCE_SET and reads them back; every target is clipped to
the servo map's reachable raw range; an actuator error bit or a lost serial link holds the hand and raises.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = json.load(open(ROOT / "assets/inspire_hand/inspire_hand_right_meta.json"))
ACTUATED = META["actuated"]
# model servo i -> hardware DOF index (inspire_rh56e2_driver.protocol.HW_DOF order: little, ring, middle, index, thumb_bend, thumb_rotation)
HW_OF_SERVO = [5, 4, 3, 2, 1, 0]
SERVO = dict(stiffness=10.0, damping=0.07, armature=1e-4)   # as inspire_dynamics.sim.SERVO (N m/rad, N m s/rad, kg m^2)
CONTROL_DT = 1 / 20
DEFAULT_MAP = ROOT / "assets/inspire_hand/servo_map_real.json"


def spec_params():
    """The values known before identification (as sim.spec_params, without importing Isaac)."""
    import torch
    lim = META["spec_limits"]
    return dict(K=torch.full((6,), SERVO["stiffness"]), D=torch.full((6,), SERVO["damping"]), armature=torch.full((6,), SERVO["armature"]),
                effort=torch.tensor([lim[n]["effort"] for n in ACTUATED]), vmax=torch.tensor([lim[n]["velocity"] for n in ACTUATED]))


class ServoMap:
    """raw (HW order, 0..1000) <-> p (model order, rad)."""

    def __init__(self, hi, path=DEFAULT_MAP):
        self.hi = np.asarray(hi, float)
        d = json.load(open(path)) if Path(path).exists() else {}
        self.r_open = np.asarray(d.get("raw_open", [1000.0] * 6), float)       # model order
        self.r_closed = np.asarray(d.get("raw_closed", [0.0] * 6), float)
        self.raw_min = np.asarray(d.get("raw_reach_min", [0.0] * 6), float)    # reachable raw range (R0), model order
        self.raw_max = np.asarray(d.get("raw_reach_max", [1000.0] * 6), float)
        self.source = str(path) if d else "default (raw 1000 = open = URDF lower limit, raw 0 = closed = upper limit)"

    def p_of_raw_hw(self, raw_hw):
        r = np.asarray(raw_hw, float)[HW_OF_SERVO]
        return self.hi * (self.r_open - r) / (self.r_open - self.r_closed)

    def raw_hw_of_p(self, p):
        r = self.r_open - np.asarray(p, float) / self.hi * (self.r_open - self.r_closed)
        r = np.clip(np.round(r), self.raw_min, self.raw_max)
        out = [0] * 6
        for i, h in enumerate(HW_OF_SERVO):
            out[h] = int(r[i])
        return out

    def p_limits(self):
        """Reachable range in rad (model order): (lo, hi)."""
        a, b = self.p_of_raw_hw_model(self.raw_max), self.p_of_raw_hw_model(self.raw_min)
        return np.minimum(a, b), np.maximum(a, b)

    def p_of_raw_hw_model(self, raw_model):
        return self.hi * (self.r_open - np.asarray(raw_model, float)) / (self.r_open - self.r_closed)


class HandFaultError(RuntimeError):
    pass


class RealHand:
    """The real hand at 20 Hz. Use as a context manager; arm() before advance()."""

    def __init__(self, port="/dev/ttyUSB0", hand_id=1, sigma=500, force_set=500, servo_map=DEFAULT_MAP, hi=None,
                 force_every=2, log=print):
        from inspire_rh56e2_driver import RH56E2
        self.RH56E2 = RH56E2
        self.hand = RH56E2(port, 115200, hand_id, timeout_s=0.06)
        if hi is None:
            from .torch_kin import InspireKin
            hi = InspireKin("cpu").hi.numpy()
        self.map = ServoMap(hi, servo_map)
        self.sigma, self.force_set, self.force_every, self.log = int(sigma), int(force_set), int(force_every), log
        self.armed = False
        self.force_tare = np.zeros(6)
        self.k = 0
        self.t_next = None
        self.last_force = np.zeros(6)
        self.timing = []          # (t_read, t_write_done, t_end) per step, monotonic seconds
        self.p = None
        self.history = []         # (p, |force| max) of recent steps, for retreat()
        self.last_step_ok = True  # False if this step's serial I/O failed (p is then the previous reading): mask it
        self.missed = 0           # consecutive failed steps; 3 in a row -> HandFaultError

    # ---------------------------------------------------------------- lifecycle
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            if self.armed:
                self.hold()
        except Exception as exc:  # the serial link may be gone; the E-stop is the backstop
            self.log(f"hold on close failed: {exc}")
        self.armed = False
        self.hand.close()

    def arm(self, tare_samples=10):
        err = self.hand.read("ERROR")
        if any(err):
            raise HandFaultError(f"actuator error bits {err}; clear them (rh56e2 clear-errors) and let the hand cool")
        sp, fs = [self.sigma] * 6, [self.force_set] * 6
        self.hand.write("SPEED_SET", sp)
        self.hand.write("FORCE_SET", fs)
        if self.hand.read("SPEED_SET") != sp or self.hand.read("FORCE_SET") != fs:
            raise HandFaultError("SPEED_SET/FORCE_SET read-back mismatch")
        angle = self.hand.read("ANGLE_ACT")
        self.hand.write("ANGLE_SET", angle)            # hold where it is
        f = np.zeros(6)
        for _ in range(tare_samples):
            f += np.asarray(self.hand.read("FORCE_ACT"), float)
        self.force_tare = (f / tare_samples)[HW_OF_SERVO]
        self.p = self.map.p_of_raw_hw(angle)
        self.armed = True
        self.k = 0
        self.t_next = None
        self.log(f"real hand armed: sigma={self.sigma} FORCE_SET={self.force_set} g, p={np.degrees(self.p).round(1)} deg")
        return self.p

    def hold(self):
        angle = self.hand.read("ANGLE_ACT")
        self.hand.write("ANGLE_SET", angle)
        return self.map.p_of_raw_hw(angle)

    def retreat(self, back_steps=10, quiet_g=100.0, wait_s=1.5):
        """After a contact: command the most recent pose at least `back_steps` old whose force was below `quiet_g` (a contact-free pose
        the hand just came from), wait, then hold. Holding a self-contact leaves the servos squeezing each other (27-28 Nov lesson)."""
        cands = [p for p, f in self.history[:-back_steps] if f < quiet_g] if len(self.history) > back_steps else []
        tgt = cands[-1] if cands else np.zeros(6)
        self.hand.write("ANGLE_SET", self.map.raw_hw_of_p(tgt))
        time.sleep(wait_s)
        p = self.hold()
        f = np.asarray(self.hand.read("FORCE_ACT"), float)[HW_OF_SERVO] - self.force_tare
        self.log(f"retreated to {np.degrees(tgt).round(1)} deg; now {np.degrees(p).round(1)}, force {f.round(0)} g")
        self.t_next = None
        self.last_force = f                  # the pre-retreat reading must not leak into the next step (force is read every other step)
        self.history = [(p.copy(), float(np.abs(f).max()))]
        return p, f

    # ---------------------------------------------------------------- 20 Hz step
    def read_p(self):
        return self.map.p_of_raw_hw(self.hand.read("ANGLE_ACT"))

    def advance(self, a):
        """Hold target a (6,) rad for one 50 ms step. Returns the servo positions measured at the START of the step (the state the
        target was applied to) and the tared force (g, model order, last read)."""
        if not self.armed:
            raise HandFaultError("not armed")
        now = time.monotonic()
        if self.t_next is None:
            self.t_next = now
        if now < self.t_next:
            time.sleep(self.t_next - now)
        try:
            t_read = time.monotonic()
            raw = self.hand.read("ANGLE_ACT")
            self.p = self.map.p_of_raw_hw(raw)
            self.hand.write("ANGLE_SET", self.map.raw_hw_of_p(a))
            t_w = time.monotonic()
            if self.k % self.force_every == 0:
                self.last_force = np.asarray(self.hand.read("FORCE_ACT"), float)[HW_OF_SERVO] - self.force_tare
            if self.k % 20 == 0:                      # actuator errors once per second
                err = self.hand.read("ERROR")
                if any(err):
                    self.armed = False
                    try:
                        self.hold()
                    finally:
                        raise HandFaultError(f"actuator error bits {err}")
        except HandFaultError:
            raise
        except Exception as exc:
            # a single dropped reply (seen 28 Nov after 2.5 min of exploration) must not end a run; a dead link must
            self.missed += 1
            if self.missed >= 3 or getattr(self.hand, "link_lost", None):
                self.armed = False
                raise HandFaultError(f"serial failure ({self.missed} steps in a row): {exc}") from exc
            self.log(f"step {self.k}: serial reply missed ({exc}); continuing")
            self.last_step_ok = False
            t_w = time.monotonic()
        else:
            self.missed = 0
            self.last_step_ok = True
        t_end = time.monotonic()
        self.timing.append((t_read, t_w, t_end))
        self.history.append((self.p.copy(), float(np.abs(self.last_force).max())))
        if len(self.history) > 200: self.history = self.history[-100:]
        self.k += 1
        self.t_next += CONTROL_DT
        if t_end > self.t_next + CONTROL_DT:           # fell behind by a full period: resynchronise
            self.t_next = t_end
        return self.p.copy(), self.last_force.copy()

    def timing_report(self):
        if len(self.timing) < 3:
            return {}
        t = np.array(self.timing)
        period = np.diff(t[:, 0]) * 1000
        io = (t[:, 2] - t[:, 0]) * 1000
        return dict(steps=len(t), period_ms_median=float(np.median(period)), period_ms_p95=float(np.percentile(period, 95)),
                    period_ms_max=float(period.max()), io_ms_median=float(np.median(io)), io_ms_p95=float(np.percentile(io, 95)))
