"""Configuration, joint mapping and the armed/safe command layer.

Safety model (matches the experiment package README, "Hardware transport boundary"):
  * Starts DISARMED. Nothing moves until arm(confirm=True) is called explicitly.
  * arm() refuses if the hand reports any actuator error, then writes conservative
    SPEED_SET / FORCE_SET (hand-side speed and grip-force limits) and holds position.
  * Every command is clipped to [raw_min, raw_max] per channel and rate-limited
    against the previous command (independent of any upstream rate limiter).
  * Any actuator error bit -> hold current position + disarm + HandFault.
  * hold() commands the current measured angle (stops motion). open_hand() moves to
    the configured open pose. The physical E-stop (cutting hand power) remains the
    primary stop; this software cannot remove actuator power.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from . import protocol as P
from .hand import RH56E2, HandState

JOINT_NAMES = ("thumb_joint1", "thumb_joint2", "index_joint", "middle_joint", "ring_joint", "pinky_joint")


class HandFault(RuntimeError):
    pass


class NotArmed(RuntimeError):
    pass


def _six(v, name, lo=None, hi=None):
    v = [float(x) for x in v]
    if len(v) != 6:
        raise ValueError(f"{name} needs 6 values")
    if lo is not None and any(x < lo for x in v) or hi is not None and any(x > hi for x in v):
        raise ValueError(f"{name} outside [{lo}, {hi}]: {v}")
    return v


@dataclass
class DriverConfig:
    port: str
    baud: int
    hand_id: int
    timeout_s: float
    joint_to_hw: dict            # package joint name -> HW DOF name
    raw_at_lower_rad: list       # per package joint; raw value when joint is at lower_rad
    raw_at_upper_rad: list       # per package joint; raw value when joint is at upper_rad
    raw_min: list                # per HW DOF, hard clip
    raw_max: list                # per HW DOF, hard clip
    speed_set: list              # per HW DOF SPEED_SET written on arm (0..1000)
    force_set: list              # per HW DOF FORCE_SET written on arm (grams, 0..3000)
    max_raw_rate_per_s: float    # software rate limit (raw units / s)
    feedback_timeout_s: float
    calibration_path: str
    hardware_verified: bool
    source_path: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "DriverConfig":
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        cfg = cls(
            port=d["port"], baud=int(d["baud"]), hand_id=int(d["hand_id"]),
            timeout_s=float(d["timeout_s"]), joint_to_hw=dict(d["joint_to_hw"]),
            raw_at_lower_rad=_six(d["raw_at_lower_rad"], "raw_at_lower_rad", 0, 1000),
            raw_at_upper_rad=_six(d["raw_at_upper_rad"], "raw_at_upper_rad", 0, 1000),
            raw_min=_six(d["raw_min"], "raw_min", 0, 1000),
            raw_max=_six(d["raw_max"], "raw_max", 0, 1000),
            speed_set=_six(d["speed_set"], "speed_set", 0, 1000),
            force_set=_six(d["force_set"], "force_set", 0, 3000),
            max_raw_rate_per_s=float(d["max_raw_rate_per_s"]),
            feedback_timeout_s=float(d["feedback_timeout_s"]),
            calibration_path=str(d["calibration_path"]),
            hardware_verified=bool(d.get("hardware_verified", False)),
            source_path=str(path.resolve()),
        )
        if sorted(cfg.joint_to_hw) != sorted(JOINT_NAMES):
            raise ValueError(f"joint_to_hw must map exactly {JOINT_NAMES}")
        if sorted(cfg.joint_to_hw.values()) != sorted(P.HW_DOF):
            raise ValueError(f"joint_to_hw must cover each HW DOF once: {P.HW_DOF}")
        if any(lo >= hi for lo, hi in zip(cfg.raw_min, cfg.raw_max)):
            raise ValueError("raw_min must be < raw_max")
        if cfg.max_raw_rate_per_s <= 0:
            raise ValueError("max_raw_rate_per_s must be positive")
        return cfg

    def resolve_calibration(self) -> Path:
        p = Path(self.calibration_path)
        if not p.is_absolute():
            p = Path(self.source_path).parent / p
        return p


class JointMap:
    """Package joint space (radians, package order) <-> hand raw angle (0..1000, HW order)."""

    def __init__(self, cfg: DriverConfig):
        cal = json.loads(cfg.resolve_calibration().read_text(encoding="utf-8"))
        if list(cal["joint_order"]) != list(JOINT_NAMES):
            raise ValueError(f"calibration joint_order must be {JOINT_NAMES}")
        self.lower = _six(cal["lower_rad"], "lower_rad")
        self.upper = _six(cal["upper_rad"], "upper_rad")
        self.calibration_verified = bool(cal.get("hardware_verified", False))
        self.hw_index = [P.HW_DOF.index(cfg.joint_to_hw[j]) for j in JOINT_NAMES]
        self.raw_lo = cfg.raw_at_lower_rad
        self.raw_hi = cfg.raw_at_upper_rad

    def rad_to_hw_raw(self, q_rad) -> list[int]:
        q = _six(q_rad, "q_rad")
        out = [-1] * 6
        for j in range(6):
            span = self.upper[j] - self.lower[j]
            t = min(1.0, max(0.0, (q[j] - self.lower[j]) / span))
            out[self.hw_index[j]] = int(round(self.raw_lo[j] + t * (self.raw_hi[j] - self.raw_lo[j])))
        return out

    def hw_raw_to_rad(self, raw_hw) -> list[float]:
        raw = list(raw_hw)
        q = []
        for j in range(6):
            r = raw[self.hw_index[j]]
            den = self.raw_hi[j] - self.raw_lo[j]
            t = 0.0 if den == 0 else (r - self.raw_lo[j]) / den
            q.append(self.lower[j] + t * (self.upper[j] - self.lower[j]))
        return q


class SafeHand:
    MAX_DT_S = 0.1  # a long pause never permits a bigger step than 0.1 s worth of motion

    def __init__(self, hand: RH56E2, cfg: DriverConfig, jmap: JointMap | None = None, log=print):
        self.hand = hand
        self.cfg = cfg
        self.jmap = jmap or JointMap(cfg)
        self.log = log
        self.armed = False
        self._last_cmd: list[int] | None = None
        self._last_t = 0.0
        self._last_feedback = 0.0
        self._speed_now: list[int] | None = None

    # ------------------------------------------------------------ state
    def read_state(self) -> HandState:
        st = self.hand.read_state()
        self._last_feedback = time.monotonic()
        if st.has_fault and self.armed:
            self._fault(f"actuator fault {st.faults}")
        return st

    def feedback_stale(self) -> bool:
        return time.monotonic() - self._last_feedback > self.cfg.feedback_timeout_s

    # ------------------------------------------------------------ arming
    def arm(self, confirm: bool = False) -> HandState:
        if not confirm:
            raise NotArmed("arm() requires confirm=True (manual arming step)")
        st = self.read_state()
        if st.has_fault:
            raise HandFault(f"refusing to arm: actuator faults {st.faults} (clear with clear_errors())")
        self.hand.write("SPEED_SET", [int(v) for v in self.cfg.speed_set])
        self.hand.write("FORCE_SET", [int(v) for v in self.cfg.force_set])
        # read back: hand-paced motion (command_raw(paced_by_hand=True)) relies on these limits
        if self.hand.read("SPEED_SET") != [int(v) for v in self.cfg.speed_set] or \
                self.hand.read("FORCE_SET") != [int(v) for v in self.cfg.force_set]:
            raise HandFault("SPEED_SET/FORCE_SET read-back mismatch; refusing to arm")
        self._speed_now = [int(v) for v in self.cfg.speed_set]
        hold = [int(min(max(a, lo), hi)) for a, lo, hi in zip(st.angle, self.cfg.raw_min, self.cfg.raw_max)]
        self.hand.write("ANGLE_SET", hold)
        self._last_cmd = hold
        self._last_t = time.monotonic()
        self.armed = True
        self.log(f"ARMED: speed={self.cfg.speed_set} force={self.cfg.force_set} holding {hold}")
        return st

    def disarm(self, reason: str = "disarm requested"):
        if self.armed:
            try:
                self.hold()
            except Exception as exc:  # comms may be gone; E-stop is the backstop
                self.log(f"hold during disarm failed: {exc}")
        self.armed = False
        self.log(f"DISARMED: {reason}")

    def _fault(self, reason: str):
        self.disarm(reason)
        raise HandFault(reason)

    def _require_armed(self):
        if not self.armed:
            raise NotArmed("hand is not armed")

    # ------------------------------------------------------------ commands
    def hold(self):
        angle = self.hand.read_angles()
        hold = [int(min(max(a, lo), hi)) for a, lo, hi in zip(angle, self.cfg.raw_min, self.cfg.raw_max)]
        self.hand.write("ANGLE_SET", hold)
        self._last_cmd = hold
        self._last_t = time.monotonic()

    def set_speed(self, speed_hw) -> list[int]:
        """Change SPEED_SET while armed; each channel is capped at the arm-time cfg.speed_set."""
        self._require_armed()
        sp = [int(min(max(s, 1), cap)) for s, cap in zip(speed_hw, self.cfg.speed_set)]
        if sp != self._speed_now:
            self.hand.write("SPEED_SET", sp)
            self._speed_now = sp
        return sp

    def command_raw(self, target_hw, paced_by_hand: bool = False) -> list[int]:
        """target_hw: 6 values in HW order, 0..1000, or -1 / None to leave a channel alone.

        paced_by_hand=False: software rate limit (max_raw_rate_per_s) — for streamed targets.
        paced_by_hand=True : send the final target in one write; the hand's own SPEED_SET
            (written + read back on arm, capped by set_speed) paces the motion smoothly.
            Clipping to raw_min/raw_max still applies.
        """
        self._require_armed()
        target = [(-1 if v is None else int(round(v))) for v in target_hw]
        if len(target) != 6:
            raise ValueError("need 6 targets")
        now = time.monotonic()
        dt = min(max(now - self._last_t, 0.0), self.MAX_DT_S)
        max_step = self.cfg.max_raw_rate_per_s * dt
        out = []
        for i, v in enumerate(target):
            if v == -1:
                out.append(-1)
                continue
            v = min(max(v, self.cfg.raw_min[i]), self.cfg.raw_max[i])
            if not paced_by_hand:
                prev = self._last_cmd[i]
                v = int(round(min(max(v, prev - max_step), prev + max_step)))
            out.append(int(v))
        self.hand.write("ANGLE_SET", out)
        self._last_cmd = [p if v == -1 else v for p, v in zip(self._last_cmd, out)]
        self._last_t = now
        return out

    def command_joints_rad(self, q_rad) -> list[int]:
        return self.command_raw(self.jmap.rad_to_hw_raw(q_rad))

    def move_raw_blocking(self, target_hw, rate_hz: float = 50.0, tol: int = 10,
                          timeout_s: float = 15.0) -> HandState:
        """Stream a rate-limited ramp to target_hw and wait until reached (or timeout)."""
        self._require_armed()
        period = 1.0 / rate_hz
        t_end = time.monotonic() + timeout_s
        goal = [(-1 if v is None else int(v)) for v in target_hw]
        goal = [v if v == -1 else int(min(max(v, lo), hi))
                for v, lo, hi in zip(goal, self.cfg.raw_min, self.cfg.raw_max)]
        while True:
            self.command_raw(goal)
            st = self.read_state()
            done = all(g == -1 or abs(a - g) <= tol for a, g in zip(st.angle, goal))
            if done:
                return st
            if time.monotonic() > t_end:
                self.hold()
                self.log(f"move timed out; holding. target={goal} actual={st.angle} force={st.force}")
                return st
            time.sleep(period)

    def open_hand(self, **kw) -> HandState:
        open_raw = self.jmap.rad_to_hw_raw(self.jmap.lower)
        return self.move_raw_blocking(open_raw, **kw)

    def clear_errors(self):
        # CLEAR_ERROR is a non-motion register; allowed while disarmed.
        self.hand.write("CLEAR_ERROR", 1)
