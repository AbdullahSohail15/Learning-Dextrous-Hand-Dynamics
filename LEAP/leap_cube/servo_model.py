"""The LEAP servo model as plain data: one JSON file per hand (identified, simulated "unknown hand", or a gear version).

The law is the measured Dynamixel XC330-M288 law of ``in_hand_rotation_mjlab/robots/leap_hand/gear_servo.py``, with every
parameter per joint instead of one value shared by the 16 joints (LEAP experiment 01, ``LEAP/experiments/01_*.md``):

    driver   every 1/host_rate_hz s: goal_j = q_j + clip(a_j(t - lag) - q_j, +-lead_clamp)
    servo    I_j = clip(current_gain_j (goal_j - q_j) - current_damping_j qdot_j, +-current_limit_j)
    plant    (m_j(q) + armature_j) qddot_j = torque_constant_j I_j - viscous_damping_j qdot_j - g_j(q) + tau_contact_j
             - (dry_friction_j + gear_friction_j |load_j| + stiction_friction_j [|qdot_j| < stiction_speed]) sign(qdot_j)

Units: A, rad, s, N m, kg m^2. ``lag`` is in physics steps (5 ms). ``current_gain`` / ``current_damping`` already include
the driver's 0.75 scale on the abduction joints. m_j(q) and g_j(q) come from the hand's kinematics and CAD masses x
``hand_mass_scale`` (prior, not identified).

``spread`` holds, per parameter and joint, the relative half-width of the training randomization: value x U(1 - w, 1 + w).
Identification sets it from the bootstrap spread of the fit (2 x relative std, floored); a "truth" model for evaluation
uses ``nominal()`` (all zero).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "leap-servo-model/1"
#: the policy's / mjlab's semantic joint order (``leap_plant.LEAP_JOINT_ORDER``)
JOINTS = ("if_mcp", "if_rot", "if_pip", "if_dip", "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
          "rf_mcp", "rf_rot", "rf_pip", "rf_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl")
SIDE_JOINTS = ("if_rot", "mf_rot", "rf_rot")  # the driver's reduced-gain abduction joints
PARAMS = ("current_gain", "current_damping", "current_limit", "torque_constant", "gear_friction", "dry_friction",
          "stiction_friction", "armature", "viscous_damping")
#: parameters the hand identifies (the others are driver settings, checked but not randomized by default)
LEARNED = ("torque_constant", "gear_friction", "dry_friction", "stiction_friction", "armature", "viscous_damping")


@dataclass
class ServoModel:
    name: str
    per_joint: dict[str, list[float]]  # PARAMS -> 16 values in JOINTS order
    spread: dict[str, list[float]] = field(default_factory=dict)  # PARAMS -> 16 relative half-widths (missing: 0)
    lag: tuple[int, int] = (1, 5)  # training range of the command delay, physics steps
    stiction_speed: float = 0.05  # rad/s
    hand_mass_scale: float = 0.724  # x the XML hand's link masses (the real hand's 540 g, gear_2026_10)
    host_rate_hz: float = 80.0
    lead_clamp: float = 0.15  # rad
    meta: dict = field(default_factory=dict)  # provenance, fit diagnostics
    joints: tuple[str, ...] = JOINTS

    def __post_init__(self):
        self.lag = (int(self.lag[0]), int(self.lag[1]))
        assert 0 <= self.lag[0] <= self.lag[1], self.lag
        assert tuple(self.joints) == JOINTS, "joint order must be leap_plant.LEAP_JOINT_ORDER"
        for k in PARAMS:
            assert k in self.per_joint and len(self.per_joint[k]) == 16, f"{self.name}: per_joint[{k}] needs 16 values"
            self.per_joint[k] = [float(v) for v in self.per_joint[k]]
            self.spread[k] = [float(v) for v in self.spread.get(k, [0.0] * 16)]
            assert len(self.spread[k]) == 16 and all(0.0 <= w < 1.0 for w in self.spread[k]), (k, self.spread[k])
        assert all(v > 0 for v in self.per_joint["dry_friction"]), "dry_friction must be > 0 (MuJoCo friction rows)"
        assert all(0 <= v < 1 for v in self.per_joint["gear_friction"]), "gear_friction must be in [0, 1)"
        assert all(v >= 0 for k in PARAMS for v in self.per_joint[k]), "all servo parameters are non-negative"

    # ---- views
    def value(self, key: str) -> np.ndarray:
        return np.asarray(self.per_joint[key], float)

    def nominal(self) -> "ServoModel":
        """The same plant with nothing randomized and the lag fixed at the middle of its range (evaluation on a truth)."""
        mid = (self.lag[0] + self.lag[1]) // 2
        return dataclasses.replace(self, spread={k: [0.0] * 16 for k in PARAMS}, lag=(mid, mid),
                                   per_joint={k: list(v) for k, v in self.per_joint.items()})

    def with_spread(self, rel_std: dict[str, np.ndarray], k: float = 2.0, floor: float = 0.10, cap: float = 0.6,
                    keys=LEARNED) -> "ServoModel":
        """Training randomization from a fit's relative standard deviations: w = clip(k * rel_std, floor, cap)."""
        spread = {p: [0.0] * 16 for p in PARAMS}
        for p in keys:
            r = np.asarray(rel_std.get(p, np.zeros(16)), float)
            spread[p] = np.clip(k * np.nan_to_num(r, nan=cap), floor, cap).tolist()
        return dataclasses.replace(self, spread=spread, per_joint={kk: list(v) for kk, v in self.per_joint.items()})

    # ---- io
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["lag"] = list(self.lag)
        d["joints"] = list(self.joints)
        return {"schema": SCHEMA, **d}

    def save(self, path: str | Path, overwrite: bool = False) -> Path:
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists (results are never overwritten: choose a new path)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @staticmethod
    def load(path: str | Path) -> "ServoModel":
        d = json.loads(Path(path).read_text())
        assert d.pop("schema", None) == SCHEMA, f"{path}: not a {SCHEMA} file"
        d["joints"] = tuple(d.get("joints", JOINTS))
        d["lag"] = tuple(d["lag"])
        return ServoModel(**d)


def from_gear(servo=None, lag: tuple[int, int] | None = None, name: str | None = None) -> ServoModel:
    """A ``LeapGearServo`` version (default gear_2026_10, the plant every Team06 policy trained on) as a per-joint model,
    with the version's training randomization folded into ``spread`` where it is a symmetric scale."""
    from in_hand_rotation_mjlab.robots.leap_hand.leap_plant import LEAP_GEAR_SERVO_2026_10, LEAP_GEAR_SERVO_DR

    servo = servo or LEAP_GEAR_SERVO_2026_10
    side = np.array([j in SIDE_JOINTS for j in JOINTS])
    sc = np.where(side, servo.rot_scale, 1.0)
    stj = np.array([j in servo.stiction_joints for j in JOINTS])
    pj = dict(current_gain=servo.current_gain * sc, current_damping=servo.current_damping * sc,
              current_limit=np.full(16, servo.current_limit), torque_constant=np.full(16, servo.torque_constant),
              gear_friction=np.full(16, servo.gear_friction), dry_friction=np.full(16, servo.dry_friction),
              stiction_friction=np.where(stj, servo.stiction_friction, 0.0), armature=np.full(16, servo.armature),
              viscous_damping=np.full(16, servo.viscous_damping))
    dr = LEAP_GEAR_SERVO_DR.get(servo.name)
    lag = lag or (dr.lag if dr else (servo.delay_min_lag, servo.delay_max_lag))
    return ServoModel(name=name or servo.name, per_joint={k: np.asarray(v, float).tolist() for k, v in pj.items()},
                      lag=tuple(lag), stiction_speed=servo.stiction_speed, hand_mass_scale=servo.hand_mass_scale,
                      host_rate_hz=servo.host_rate_hz, lead_clamp=servo.lead_clamp,
                      meta={"source": f"leap_plant.{servo.name}"})


def prior_model() -> ServoModel:
    """N0, the spec-sheet model identification starts from (nothing measured on any hand): the driver's settings
    (800 mA/rad, 200 mA s/rad, 550 mA; abduction x 0.75), the XC330-M288 data sheet's 0.53 N m/A, the reflected rotor
    inertia 288.35^2 x 1.7e-8 kg m^2, no gear or viscous friction, a token dry friction, no stiction, no delay."""
    side = np.array([j in SIDE_JOINTS for j in JOINTS])
    sc = np.where(side, 0.75, 1.0)
    pj = dict(current_gain=0.8 * sc, current_damping=0.2 * sc, current_limit=np.full(16, 0.55),
              torque_constant=np.full(16, 0.53), gear_friction=np.zeros(16), dry_friction=np.full(16, 1e-3),
              stiction_friction=np.zeros(16), armature=np.full(16, 288.35 ** 2 * 1.7e-8), viscous_damping=np.zeros(16))
    return ServoModel(name="n0_spec", per_joint={k: v.tolist() for k, v in pj.items()}, lag=(0, 0),
                      meta={"source": "spec sheet / driver settings (leap_plant.py constants)"})


#: per-joint perturbation ranges of the simulated "unknown hands" (experiment plan, stage 1): x scale or absolute
UNKNOWN_HAND_RANGES = dict(torque_constant=("scale", 0.75, 1.0), gear_friction=("abs", 0.35, 0.65),
                           dry_friction=("scale", 0.5, 2.0), armature=("scale", 0.6, 1.5),
                           viscous_damping=("scale", 0.7, 1.4), stiction_friction=("abs", 0.0, 0.02))
UNKNOWN_HAND_LAG = (0, 6)


def unknown_hand(seed: int, base: ServoModel | None = None) -> ServoModel:
    """A simulated "unknown hand": the base (gear_2026_10) with every learned parameter drawn per joint. Its truth is
    for scoring only (never read by identification or control code)."""
    base = base or from_gear()
    rng = np.random.default_rng(seed)
    pj = {k: np.asarray(v, float) for k, v in base.per_joint.items()}
    drawn = {}
    for k, (mode, lo, hi) in UNKNOWN_HAND_RANGES.items():
        u = rng.uniform(lo, hi, 16)
        pj[k] = pj[k] * u if mode == "scale" else u
        drawn[k] = u.tolist()
    lag = int(rng.integers(UNKNOWN_HAND_LAG[0], UNKNOWN_HAND_LAG[1] + 1))
    return ServoModel(name=f"simhand{seed}", per_joint={k: v.tolist() for k, v in pj.items()}, lag=(lag, lag),
                      stiction_speed=base.stiction_speed, hand_mass_scale=base.hand_mass_scale,
                      host_rate_hz=base.host_rate_hz, lead_clamp=base.lead_clamp,
                      meta={"source": f"unknown_hand(seed={seed}) from {base.name}", "draws": drawn,
                            "truth": True})
