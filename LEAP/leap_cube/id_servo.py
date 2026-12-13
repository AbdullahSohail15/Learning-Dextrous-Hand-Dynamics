"""The identified LEAP servo as an mjlab actuator: the measured gear-servo law with per-joint parameters.

``LeapIdServoActuator`` is ``gear_servo.LeapGearServoActuator`` (driver lead clamp at 80 Hz, current-based position law
with its current limit, K_t, load-dependent gear friction, stiction) with each parameter a per-joint vector taken from a
``ServoModel`` (``servo_model.py``). MuJoCo still integrates the links, the cube, the contacts and the Tac3D sensor
model, so the learned law produces torques and contact can push back (the soft hybrid; SHADOW exp 40's kinematic
replay dropped the cube 98 % of the time).

``use_servo_model(cfg, model)`` moves a hand_cube task onto a model, like ``leap_plant.use_leap_gear_servo`` does for a
gear version: it replaces the hand's actuators, scales the link masses, and installs the model's randomization under
the event names the plant pins already record (``dr_leap_gear_servo``, ``dr_reflected_inertia``, ``dr_motor_damping``).
Units: A, rad, s, N m, kg m^2; lag in physics steps.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from in_hand_rotation_mjlab.robots.leap_hand.gear_servo import (
    GEAR_SERVO_PARAMS, LeapGearServoActuator, LeapGearServoActuatorCfg)
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.spec import create_motor_actuator

from .servo_model import JOINTS, PARAMS, ServoModel

_SERVO_KEYS = ("current_gain", "current_damping", "current_limit", "torque_constant", "gear_friction", "dry_friction",
               "stiction_friction")  # the per-env tensors of the law (GEAR_SERVO_PARAMS order)
assert set(_SERVO_KEYS) == set(GEAR_SERVO_PARAMS)


@dataclass(kw_only=True)
class LeapIdServoActuatorCfg(LeapGearServoActuatorCfg):
    """``LeapGearServoActuatorCfg`` with per-joint values (``*_j``, in ``target_names_expr`` order). The scalar fields
    of the parent hold the joint means (summaries only); the actuator uses the per-joint ones."""

    model_name: str = ""
    current_gain_j: tuple[float, ...] = ()
    current_damping_j: tuple[float, ...] = ()
    current_limit_j: tuple[float, ...] = ()
    torque_constant_j: tuple[float, ...] = ()
    gear_friction_j: tuple[float, ...] = ()
    dry_friction_j: tuple[float, ...] = ()
    stiction_friction_j: tuple[float, ...] = ()
    armature_j: tuple[float, ...] = ()
    viscous_damping_j: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.target_names_expr)
        for k in PARAMS:
            v = getattr(self, f"{k}_j")
            assert len(v) == n, f"{k}_j: {len(v)} values for {n} joints"
        assert all(v > 0 for v in self.dry_friction_j), "dry_friction must be > 0 (friction rows exist only where it is)"
        assert all(0 <= v < 1 for v in self.gear_friction_j), "gear_friction must be in [0, 1)"
        super().__post_init__()

    def per_joint(self, key: str, names) -> list[float]:
        idx = {n: i for i, n in enumerate(self.target_names_expr)}
        vals = getattr(self, f"{key}_j")
        return [vals[idx[n]] for n in names]

    def build(self, entity, target_ids, target_names):
        return LeapIdServoActuator(self, entity, target_ids, target_names)


class LeapIdServoActuator(LeapGearServoActuator):
    """The gear-servo law with per-joint parameters (``LeapIdServoActuatorCfg``)."""

    def edit_spec(self, spec, target_names) -> None:
        cfg = self.cfg
        effort = 4.0 * max(k * i for k, i in zip(cfg.torque_constant_j, cfg.current_limit_j))
        arm, dry, visc = (cfg.per_joint(k, target_names) for k in ("armature", "dry_friction", "viscous_damping"))
        for name, a, f, d in zip(target_names, arm, dry, visc):
            self._mjs_actuators.append(create_motor_actuator(
                spec, name, effort_limit=effort, armature=a, frictionloss=f, viscous_damping=d))
            joint = spec.joint(name)
            joint.solref_friction = cfg.friction_solref
            joint.solimp_friction = (*cfg.friction_solimp, 0.5, 2.0)

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        cfg, n = self.cfg, data.nworld
        for k in _SERVO_KEYS:
            v = torch.tensor(cfg.per_joint(k, self._target_names), dtype=torch.float, device=device)
            setattr(self, k, v.unsqueeze(0).expand(n, -1).clone())
        self.stiction_joints = self.stiction_friction[0] > 0
        self._has_stiction = bool(self.stiction_joints.any())
        self.defaults = {k: getattr(self, k).clone() for k in GEAR_SERVO_PARAMS}

    def cfg_spread(self, spread: dict, key: str) -> list[float]:
        """``spread[key]`` (``target_names_expr`` order) in this actuator's joint order; missing: zeros."""
        vals = spread.get(key) or [0.0] * len(self.cfg.target_names_expr)
        idx = {n: i for i, n in enumerate(self.cfg.target_names_expr)}
        return [float(vals[idx[n]]) for n in self._target_names]


def actuator_cfg(model: ServoModel, joint_names=JOINTS) -> LeapIdServoActuatorCfg:
    """The model's actuator over the 16 semantic joints."""
    pj = {k: tuple(model.per_joint[k]) for k in PARAMS}
    mean = lambda k: float(sum(pj[k]) / len(pj[k]))
    return LeapIdServoActuatorCfg(
        target_names_expr=tuple(joint_names), model_name=model.name,
        current_gain=mean("current_gain"), current_damping=mean("current_damping"), current_limit=mean("current_limit"),
        torque_constant=mean("torque_constant"), gear_friction=mean("gear_friction"),
        dry_friction=max(mean("dry_friction"), 1e-6), armature=mean("armature"), viscous_damping=mean("viscous_damping"),
        side_joints=(), side_gain_scale=1.0, host_period=1.0 / model.host_rate_hz, lead_clamp=model.lead_clamp,
        stiction_speed=model.stiction_speed, delay_min_lag=model.lag[0], delay_max_lag=model.lag[1], delay_hold_prob=1.0,
        **{f"{k}_j": pj[k] for k in PARAMS},
    )


@requires_model_fields("dof_frictionloss")  # the actuator rewrites it per env every step
def randomize_id_servo(env, env_ids, spread: dict, lag: tuple[int, int] | None = None, asset_cfg=None) -> None:
    """Per env and joint: value = model value x U(1 - w, 1 + w), w = ``spread[param][joint]`` (``target_names_expr``
    order); gear friction kept in [0, 0.9], stiction >= 0; ``lag`` (physics steps) per env. Every task on this actuator
    needs the event (it is what expands dof_frictionloss per env, which the actuator rewrites every step)."""
    from in_hand_rotation_mjlab.mdp.events import _resolve_env_ids
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    asset_cfg = asset_cfg or SceneEntityCfg("robot")
    env_ids = _resolve_env_ids(env, env_ids)
    if len(env_ids) == 0:
        return
    for act in env.scene[asset_cfg.name].actuators:
        if not isinstance(act, LeapIdServoActuator):
            continue
        for k in _SERVO_KEYS:
            w = torch.tensor(act.cfg_spread(spread, k), dtype=torch.float, device=env.device)
            if not bool((w > 0).any()):
                getattr(act, k)[env_ids] = act.defaults[k][env_ids]
                continue
            u = 2.0 * torch.rand((len(env_ids), w.numel()), device=env.device) - 1.0
            v = act.defaults[k][env_ids] * (1.0 + w * u)
            if k == "gear_friction":
                v = v.clamp(0.0, 0.9)
            getattr(act, k)[env_ids] = v.clamp_min(0.0)
        if lag is not None and act.has_delay:
            act.set_lags(torch.randint(int(lag[0]), int(lag[1]) + 1, (len(env_ids),), device=env.device), env_ids)


def id_servo_events(model: ServoModel, entity: str = "robot") -> dict:
    """The randomization a task on ``model`` needs (names as the gear versions', so ``utils/plant.py`` records them):
    the servo law per env and joint, the lag, the armature (startup) and the viscous damping (per reset).
    Armature and damping take one scale range for all joints: the widest of the model's per-joint spreads."""
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from in_hand_rotation_mjlab import mdp

    joints = SceneEntityCfg(entity, joint_names=(".*",))
    w = lambda k: float(max(model.spread.get(k, [0.0])))
    spread = {k: list(model.spread[k]) for k in _SERVO_KEYS}
    return dict(
        dr_leap_gear_servo=EventTermCfg(func=randomize_id_servo, mode="reset", params=dict(
            spread=spread, lag=tuple(model.lag), asset_cfg=SceneEntityCfg(entity))),
        dr_reflected_inertia=EventTermCfg(func=mdp.randomize_dof_armature, mode="startup", params=dict(
            ranges=(1.0 - w("armature"), 1.0 + w("armature")), distribution="uniform", operation="scale",
            asset_cfg=joints)),
        dr_motor_damping=EventTermCfg(func=mdp.randomize_dof_damping, mode="reset", params=dict(
            ranges=(1.0 - w("viscous_damping"), 1.0 + w("viscous_damping")), distribution="uniform",
            operation="scale", asset_cfg=joints)),
    )


def use_servo_model(cfg, model: ServoModel, entity: str = "robot"):
    """Move a hand_cube env cfg (standalone right/left hand, semantic joint names) onto ``model``. Returns ``cfg``.

    The hand's actuators become one ``LeapIdServoActuatorCfg``; the link masses take the model's scale; the IdealPd-only
    and gear-version events are replaced by ``id_servo_events``. Observations, actions and rewards are the task's own.
    """
    from in_hand_rotation_mjlab.robots.leap_hand.leap_plant import _IDEAL_PD_ONLY_EVENTS, leap_hand_spec_fn
    from mjlab.actuator import IdealPdActuatorCfg

    ent = cfg.scene.entities[entity]
    hand = set(JOINTS)
    is_hand = lambda a: isinstance(a, (IdealPdActuatorCfg, LeapGearServoActuatorCfg)) and set(a.target_names_expr) <= hand
    assert any(is_hand(a) for a in ent.articulation.actuators), f"no LEAP hand actuators (semantic names) on {entity!r}"
    others = tuple(a for a in ent.articulation.actuators if not is_hand(a))
    art = replace(ent.articulation, actuators=(*others, actuator_cfg(model)))
    cfg.scene.entities[entity] = replace(ent, articulation=art, spec_fn=leap_hand_spec_fn(ent.spec_fn, model))
    for name in [k for k, ev in cfg.events.items() if getattr(ev.func, "__name__", "") in _IDEAL_PD_ONLY_EVENTS]:
        cfg.events.pop(name)
    cfg.events.update(id_servo_events(model, entity))  # same keys as the gear version's: replaced in place
    return cfg


def model_from_actuator_cfg(a: LeapIdServoActuatorCfg) -> dict:
    """The per-joint values a cfg carries (for summaries / checks)."""
    return {k: list(getattr(a, f"{k}_j")) for k in PARAMS} | {"name": a.model_name}
