"""Tactile-triggered grasp with smooth, hand-paced motion.

States (call step() repeatedly; it does its own serial I/O):

  OPENING        move smoothly to the ready (open) pose, tare tactile + force        -> READY
  READY          poll palm tactile only (~20 Hz); palm contact (debounced)           -> ROTATING_THUMB
  ROTATING_THUMB thumb rotation swings to grasp_thumb_rotation_deg (fingers wait)     -> CLOSING
  CLOSING        each finger + thumb_bend gets ONE target (its closed limit) and moves
                 continuously at closing_speed (hand-side SPEED_SET -> smooth). Before each
                 finger's tactile read, the force of ALL moving fingers is re-read (~90 ms
                 period). A finger is stopped immediately (target = where it is now +
                 lock_backoff_raw) on:
                   tactile contact | force > force_backstop_g | stalled | closed limit.   all locked -> HOLDING
  HOLDING        keep lock targets; if a finger keeps squeezing above hold_force_max_g,
                 back it off by hold_relief_raw (motor protection)
  RELEASING      open smoothly to ready, wait until the palm is clear for
                 release_clear_s, re-tare                                              -> READY

Bound on travel after contact: closing_speed/0.6 [raw/s] x (time between two tactile reads
of that finger). Actuator-side FORCE_SET is the hard force limit; SafeHand faults disarm.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from . import protocol as P
from .hand import RH56E2
from .safety import DriverConfig, SafeHand

FINGER_DOFS = ("little", "ring", "middle", "index", "thumb_bend")   # tactile-controlled
TR = P.HW_DOF.index("thumb_rotation")


@dataclass
class ContactRule:
    taxel_delta: float      # a taxel is "pressed" if value - baseline > taxel_delta
    min_taxels: int         # contact if at least this many taxels are pressed
    strong_delta: float     # ... or any single taxel exceeds baseline by this much


@dataclass
class GraspConfig:
    driver_config: str
    ready_raw: list
    closed_raw: list
    grasp_thumb_rotation_deg: float
    thumb_rotation_range_deg: float
    speed_set: list            # arm-time SPEED_SET = per-channel ceiling for all phases
    approach_speed: int        # SPEED_SET for opening / releasing
    thumb_rotation_speed: int
    closing_speed: int
    force_set: list            # actuator-side force limit (g)
    force_backstop_g: float
    stall_window_s: float
    stall_min_progress_raw: int
    lock_backoff_raw: int
    hold_force_max_g: float
    hold_relief_raw: int
    hold_relief_max: int
    thumb_rotate_timeout_s: float
    palm: ContactRule
    finger: ContactRule
    palm_debounce: int
    release_clear_s: float
    tare_samples: int
    tolerance_raw: int
    source_path: str = ""

    @classmethod
    def load(cls, path) -> "GraspConfig":
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        ints = lambda k: [int(v) for v in d[k]]
        cfg = cls(
            driver_config=d["driver_config"], ready_raw=ints("ready_raw"), closed_raw=ints("closed_raw"),
            grasp_thumb_rotation_deg=float(d["grasp_thumb_rotation_deg"]),
            thumb_rotation_range_deg=float(d["thumb_rotation_range_deg"]),
            speed_set=ints("speed_set"), approach_speed=int(d["approach_speed"]),
            thumb_rotation_speed=int(d["thumb_rotation_speed"]), closing_speed=int(d["closing_speed"]),
            force_set=ints("force_set"), force_backstop_g=float(d["force_backstop_g"]),
            stall_window_s=float(d["stall_window_s"]), stall_min_progress_raw=int(d["stall_min_progress_raw"]),
            lock_backoff_raw=int(d["lock_backoff_raw"]), hold_force_max_g=float(d["hold_force_max_g"]),
            hold_relief_raw=int(d["hold_relief_raw"]), hold_relief_max=int(d["hold_relief_max"]),
            thumb_rotate_timeout_s=float(d["thumb_rotate_timeout_s"]),
            palm=ContactRule(**d["palm_contact"]), finger=ContactRule(**d["finger_contact"]),
            palm_debounce=int(d["palm_debounce"]), release_clear_s=float(d["release_clear_s"]),
            tare_samples=int(d["tare_samples"]), tolerance_raw=int(d["tolerance_raw"]),
            source_path=str(path.resolve()),
        )
        for name in ("ready_raw", "closed_raw", "speed_set", "force_set"):
            if len(getattr(cfg, name)) != 6:
                raise ValueError(f"{name} needs 6 values (HW order {P.HW_DOF})")
        if any(not 0 <= f <= 1000 for f in cfg.force_set):
            raise ValueError("grasp force_set must be 0..1000 g")
        for k in ("approach_speed", "thumb_rotation_speed", "closing_speed"):
            if not 1 <= getattr(cfg, k) <= min(cfg.speed_set):
                raise ValueError(f"{k} must be 1..min(speed_set)")
        if not 0 <= cfg.grasp_thumb_rotation_deg <= cfg.thumb_rotation_range_deg:
            raise ValueError("grasp_thumb_rotation_deg outside thumb rotation range")
        return cfg

    @property
    def grasp_thumb_rotation_raw(self) -> int:
        # raw 1000 = thumb fully out (0 deg), raw 0 = fully rotated across the palm (range deg)
        return int(round(1000 * (1 - self.grasp_thumb_rotation_deg / self.thumb_rotation_range_deg)))

    def resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else Path(self.source_path).parent / p


def contact_metric(values, baseline, rule: ContactRule):
    """-> (is_contact, pressed_taxels, max_delta)"""
    deltas = [v - b for v, b in zip(values, baseline)]
    pressed = sum(1 for d in deltas if d > rule.taxel_delta)
    mx = max(deltas) if deltas else 0
    return (pressed >= rule.min_taxels or mx > rule.strong_delta), pressed, mx


@dataclass
class FingerStatus:
    locked: bool = False
    reason: str = ""          # "contact" | "force" | "stall" | "limit"
    lock_raw: int = -1
    pressed: int = 0
    max_delta: float = 0.0
    reliefs: int = 0


class TactileGrasp:
    def __init__(self, hand: RH56E2, gcfg: GraspConfig, log=print):
        self.g = gcfg
        dcfg = DriverConfig.load(gcfg.resolve(gcfg.driver_config))
        dcfg.speed_set = [float(v) for v in gcfg.speed_set]
        dcfg.force_set = [float(v) for v in gcfg.force_set]
        self.hand = hand
        self.safe = SafeHand(hand, dcfg, log=log)
        self.log = log
        self.state = "DISARMED"
        self.baseline: dict[str, list[float]] = {}
        self.force_tare = [0.0] * 6
        self.fingers = {d: FingerStatus() for d in FINGER_DOFS}
        self.palm = (False, 0, 0.0)
        self._palm_hits = 0
        self._clear_since = None
        self._target = None            # last commanded HW target vector
        self._progress = {}            # dof -> (t, angle) for stall detection
        self._over_since = {}          # dof -> time force first exceeded hold_force_max_g
        self._phase_t0 = 0.0
        self.last_state = None
        self.cycle_s = 0.0

    # ------------------------------------------------------------ public API
    def arm(self):
        self.safe.arm(confirm=True)
        self._target = list(self.safe._last_cmd)
        self._go_ready("OPENING")

    def disarm(self, reason="disarm requested"):
        self.safe.disarm(reason)
        self.state = "DISARMED"

    def release(self):
        if self.state in ("ROTATING_THUMB", "CLOSING", "HOLDING"):
            self._go_ready("RELEASING")
            self._clear_since = None

    def tare(self):
        """Average tactile + force with nothing touching. Hand must be open and untouched."""
        sums = {name: None for name in P.TACTILE}
        force = [0.0] * 6
        for _ in range(self.g.tare_samples):
            for name in P.TACTILE:
                v = self.hand.read_tactile(name)
                sums[name] = v if sums[name] is None else [a + b for a, b in zip(sums[name], v)]
            st = self.hand.read_state()
            force = [a + b for a, b in zip(force, st.force)]
        n = self.g.tare_samples
        self.baseline = {k: [x / n for x in v] for k, v in sums.items()}
        self.force_tare = [f / n for f in force]
        self.log(f"tactile tared ({n} samples); force tare {[round(f) for f in self.force_tare]} g")

    def status(self) -> dict:
        return {
            "state": self.state,
            "armed": self.safe.armed,
            "palm": {"contact": self.palm[0], "pressed": self.palm[1], "max_delta": round(self.palm[2])},
            "fingers": {d: {"locked": f.locked, "reason": f.reason, "lock_raw": f.lock_raw,
                            "pressed": f.pressed, "max_delta": round(f.max_delta), "reliefs": f.reliefs}
                        for d, f in self.fingers.items()},
            "angle": self.last_state.angle if self.last_state else None,
            "force": self.last_state.force if self.last_state else None,
            "thumb_target_raw": self.g.grasp_thumb_rotation_raw,
            "cycle_ms": round(self.cycle_s * 1000),
        }

    # ------------------------------------------------------------ control loop
    def step(self):
        t0 = time.monotonic()
        if not self.safe.armed:
            self.state = "DISARMED"
            self.last_state = self.hand.read_state()
            return self.status()
        st = self.safe.read_state()          # HandFault -> SafeHand disarms + raises
        self.last_state = st
        getattr(self, f"_step_{self.state.lower()}")(st)
        self.cycle_s = time.monotonic() - t0
        return self.status()

    # ------------------------------------------------------------ helpers
    def _send(self, target, speed):
        """One smooth, hand-paced move: set SPEED_SET for the moving channels, write the target."""
        self.safe.set_speed(speed)
        self.safe.command_raw(target, paced_by_hand=True)
        self._target = list(target)

    def _speeds(self, default, overrides=None):
        sp = [default] * 6
        for i, v in (overrides or {}).items():
            sp[i] = v
        return sp

    def _at(self, st, goal, idx=range(6)):
        return all(abs(st.angle[i] - goal[i]) <= self.g.tolerance_raw for i in idx)

    def _palm_contact(self):
        v = self.hand.read_tactile("palm")
        self.palm = contact_metric(v, self.baseline.get("palm", [0] * len(v)), self.g.palm)
        return self.palm[0]

    def _go_ready(self, state):
        self._send(self.g.ready_raw, self._speeds(self.g.approach_speed))
        self.state = state
        self._phase_t0 = time.monotonic()

    def _reset_fingers(self):
        self.fingers = {d: FingerStatus() for d in FINGER_DOFS}
        self._palm_hits = 0
        self._progress = {}
        self._over_since = {}

    def _lock(self, dof, angle, force_g, reason):
        i = P.HW_DOF.index(dof)
        f = self.fingers[dof]
        f.locked, f.reason = True, reason
        # stop where the finger is now, backed off slightly so the motor stops pushing
        f.lock_raw = int(min(angle + self.g.lock_backoff_raw, self.g.ready_raw[i]))
        self._target[i] = f.lock_raw
        self.safe.command_raw(self._target, paced_by_hand=True)   # stop this finger immediately
        self.log(f"{dof}: locked at {angle} -> hold {f.lock_raw} ({reason}, pressed={f.pressed}, "
                 f"force={force_g:.0f} g)")

    def _force_sweep(self):
        """Fast check (2 short reads, ~30 ms): lock any moving finger whose force passed the backstop."""
        angle = self.hand.read("ANGLE_ACT")
        force = self.hand.read("FORCE_ACT")
        for dof in FINGER_DOFS:
            i = P.HW_DOF.index(dof)
            fg = force[i] - self.force_tare[i]
            if not self.fingers[dof].locked and fg > self.g.force_backstop_g:
                self._lock(dof, angle[i], fg, "force")
        return angle, force

    # ------------------------------------------------------------ states
    def _step_opening(self, st):
        if self._at(st, self.g.ready_raw):
            self.tare()
            self._reset_fingers()
            self.state = "READY"
            self.log("READY (waiting for palm contact)")

    def _step_ready(self, st):
        if self._palm_contact():
            self._palm_hits += 1
            if self._palm_hits >= self.g.palm_debounce:
                self._reset_fingers()
                tgt = [a for a in st.angle]            # fingers hold where they are
                tgt[TR] = self.g.grasp_thumb_rotation_raw
                self._send(tgt, self._speeds(self.g.approach_speed, {TR: self.g.thumb_rotation_speed}))
                self.state = "ROTATING_THUMB"
                self._phase_t0 = time.monotonic()
                self.log(f"palm contact -> rotating thumb to {self.g.grasp_thumb_rotation_deg:.0f} deg "
                         f"(raw {self.g.grasp_thumb_rotation_raw})")
        else:
            self._palm_hits = 0

    def _step_rotating_thumb(self, st):
        done = self._at(st, self._target, [TR])
        timeout = time.monotonic() - self._phase_t0 > self.g.thumb_rotate_timeout_s
        if done or timeout:
            if timeout and not done:
                self.log(f"thumb rotation stopped at {st.angle[TR]} (target {self._target[TR]}); closing anyway")
            tgt = list(self._target)
            for dof in FINGER_DOFS:
                tgt[P.HW_DOF.index(dof)] = self.g.closed_raw[P.HW_DOF.index(dof)]
            sp = self._speeds(self.g.closing_speed, {TR: self.g.thumb_rotation_speed})
            self._send(tgt, sp)
            now = time.monotonic()
            self._progress = {d: (now, st.angle[P.HW_DOF.index(d)]) for d in FINGER_DOFS}
            self.state = "CLOSING"
            self.log("thumb in position -> CLOSING")

    def _step_closing(self, st):
        """Tactile of each moving finger, with a force sweep of ALL moving fingers before each
        tactile read: force is checked every ~90 ms, tactile of a given finger every ~90 ms x
        (number of moving fingers). Any lock is commanded immediately."""
        now = time.monotonic()
        angle, force = st.angle, st.force
        for dof in FINGER_DOFS:
            i = P.HW_DOF.index(dof)
            f = self.fingers[dof]
            if f.locked:
                continue
            angle, force = self._force_sweep()
            if f.locked:                       # locked by the sweep just now
                continue
            patch = P.TACTILE_OF_DOF[dof]
            vals = self.hand.read_tactile(patch)
            touch, f.pressed, f.max_delta = contact_metric(vals, self.baseline.get(patch, [0] * len(vals)), self.g.finger)
            fg = force[i] - self.force_tare[i]
            t_prev, a_prev = self._progress[dof]
            stalled = False
            if now - t_prev >= self.g.stall_window_s:
                stalled = (a_prev - angle[i] < self.g.stall_min_progress_raw
                           and angle[i] > self.g.closed_raw[i] + self.g.tolerance_raw)
                self._progress[dof] = (now, angle[i])
            if touch:
                self._lock(dof, angle[i], fg, "contact")
            elif stalled:
                self._lock(dof, angle[i], fg, "stall")
            elif angle[i] <= self.g.closed_raw[i] + self.g.tolerance_raw:
                self._lock(dof, angle[i], fg, "limit")
        if all(f.locked for f in self.fingers.values()):
            self.state = "HOLDING"
            self.log("all fingers locked -> HOLDING")

    def _step_holding(self, st):
        now = time.monotonic()
        changed = False
        for dof in FINGER_DOFS:
            i = P.HW_DOF.index(dof)
            f = self.fingers[dof]
            force = st.force[i] - self.force_tare[i]
            if force > self.g.hold_force_max_g and f.reliefs < self.g.hold_relief_max:
                t = self._over_since.setdefault(dof, now)
                if now - t >= 0.5:
                    f.lock_raw = min(f.lock_raw + self.g.hold_relief_raw, self.g.ready_raw[i])
                    f.reliefs += 1
                    self._target[i] = f.lock_raw
                    self._over_since.pop(dof)
                    changed = True
                    self.log(f"{dof}: squeezing {force:.0f} g -> relief to {f.lock_raw} ({f.reliefs})")
            else:
                self._over_since.pop(dof, None)
        if changed:
            self.safe.command_raw(self._target, paced_by_hand=True)

    def _step_releasing(self, st):
        if not self._at(st, self.g.ready_raw):
            return
        if self._palm_contact():
            self._clear_since = None
            return
        now = time.monotonic()
        self._clear_since = self._clear_since or now
        if now - self._clear_since >= self.g.release_clear_s:
            self.tare()  # tactile pads keep some residue after a grasp; re-zero while open and clear
            self._reset_fingers()
            self.state = "READY"
            self.log("palm clear -> READY")
