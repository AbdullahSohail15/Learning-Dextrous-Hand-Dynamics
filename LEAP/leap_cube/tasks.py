"""The cube scene on any servo plant: the simulated "real hand" of LEAP experiment 02 (and of the identification's
``sysid/sim_hand.py``).

  plant   "gear"   gear_2026_10 with its training randomization (the borrowed model every Team06 cube policy trained on)
          <json>   a ``ServoModel`` (servo_model.py): an identified model, or a simulated "unknown hand" (with ``nominal``: its truth)
  touch   False removes the Tac3D term from the actor's observation (the critic, rewards and pad sensors are unchanged)

  base    "recover"  Team06's ``leap_right_tac3d_recover_env_cfg`` (tactile actor, HOME anchoring, kicks, displaced starts)
          "proprio"  Team06's ``leap_right_tac3d_proprio_env_cfg``: the env the joints-only ``proprio_mirror`` policy trained in
                     (experiment 02's proposer), here on any plant
"""
from __future__ import annotations

from .servo_model import ServoModel

#: the evaluation scenarios of Team06's eval_tactile_yaw.py (push speeds as there: 0.1-0.25 m/s, displaced 1-3 cm)
EVAL_PUSH_SPEED = (0.1, 0.25)
EVAL_DISPLACED_RADIUS = (0.01, 0.03)


def leap_cube_env_cfg(plant: str | ServoModel = "gear", touch: bool = True, play: bool = False,
                      displaced_prob: float | None = None, push: bool | None = None, nominal: bool = False,
                      base: str = "recover", hand_masses: str | None = None):
    """The experiment's env cfg. ``plant``: "gear" or a ``ServoModel`` / path to one. ``nominal``: no servo
    randomization (evaluation on a truth). ``displaced_prob`` / ``push``: evaluation scenario overrides
    (None: the training recipe's). ``hand_masses``: "random" keeps the recipe's +-20 % link-mass randomization,
    "nominal" removes it (a fixed hand: the CAD masses x hand_mass_scale, as in the fit's ``model.mjb``); default
    "nominal" when ``nominal`` else "random"."""
    from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import (
        HOME, leap_right_tac3d_proprio_env_cfg, leap_right_tac3d_recover_env_cfg)
    from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
    from mjlab.managers.event_manager import EventTermCfg

    cfg = {"recover": leap_right_tac3d_recover_env_cfg, "proprio": leap_right_tac3d_proprio_env_cfg}[base](play=play)
    if not touch:
        cfg.observations["actor"].terms.pop("tactile", None)
    if plant != "gear":
        from .id_servo import use_servo_model

        model = plant if isinstance(plant, ServoModel) else ServoModel.load(plant)
        use_servo_model(cfg, model.nominal() if nominal else model)
    elif nominal:
        from in_hand_rotation_mjlab.robots.leap_hand.leap_plant import LEAP_GEAR_SERVO_2026_10_NOMINAL
        from in_hand_rotation_mjlab.tasks.hand_cube.hand_cube_env_cfg import measured_gear_plant

        measured_gear_plant(cfg, dr=LEAP_GEAR_SERVO_2026_10_NOMINAL)
    E = cfg.events
    if (hand_masses or ("nominal" if nominal else "random")) == "nominal":
        E.pop("dr_robot_link_masses", None)
    if displaced_prob is not None:
        if displaced_prob <= 0:
            E.pop("reset_displaced", None)
        else:
            E["reset_displaced"] = EventTermCfg(func=T.reset_displaced_cube, mode="reset", params={
                "home": HOME, "prob": displaced_prob, "radius": EVAL_DISPLACED_RADIUS})
    if push is not None:
        if not push:
            E.pop("push_cube", None)
        else:
            E["push_cube"] = EventTermCfg(func=T.push_cube, mode="interval", interval_range_s=(4.0, 8.0),
                                          params={"speed": EVAL_PUSH_SPEED})
    return cfg
