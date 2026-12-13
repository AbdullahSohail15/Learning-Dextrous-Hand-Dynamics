"""Right LEAP hand with Tac3D-DL1 fingertips: blind (joints + touch) yaw rotation of a 6 cm cube, with recovery.

Built on the yaw task (``hand_cube_env_cfg.make_hand_cube_embodiment_env_cfg``) and moved onto the real right hand:
  * robot: right LEAP hand, stock tips replaced by Tac3D-DL1 modules (``robots/leap_hand/tac3d_fingertip.py``),
    the leap_hand_controller's joint ranges (``leap_right.HARDWARE_JOINT_RANGES``), the measured gear servo
    (``measured_gear_plant``: current-limited servo law, gearbox friction, the driver's 0.15 rad lead clamp, the real
    link masses; the sensors' 39 g each come on top);
  * object: the 6 cm cube used on the real hand (mass 0.07-0.14 kg, randomized);
  * actor (blind): joint positions (encoder bias, noise, 0-1 step lag), the commanded targets, and the four sensors'
    resultant forces (``tactile.tactile_obs``: thresholds, gain, noise, 20 N saturation, 1-2 step lag), history 10;
  * critic (privileged): the yaw task's critic + the true pad forces and contact positions, the cube's offset from
    HOME and its 4-fold yaw phase;
  * rewards: the yaw task's, with the rotation paid only near HOME (``yaw_rate_home_gated``), a pull towards HOME and
    a wall beyond 2.5 cm, pad force above 6 N (sensors rated 10 N), cube contact on the unsensed housings, a small
    bonus for pads in contact;
  * resets: recorded holds (``scripts/tactile/make_hold_pool.py``) when the pool exists, else the open hand with the
    cube on the palm; 25 % of episodes start with the cube displaced 1-3 cm from HOME, and the cube is kicked
    (0.1-0.25 m/s) every 4-8 s: the policy learns to bring it back into the hand's manipulable region.
"""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from in_hand_rotation_mjlab import PACKAGE_PATH
from in_hand_rotation_mjlab.robots import get_leap_right_hand_cfg
from in_hand_rotation_mjlab.robots.leap_hand.leap_plant import LEAP_DRIVER_LEAD_CLAMP, LEAP_SERVO_S2R_2026_10
from in_hand_rotation_mjlab.robots.leap_hand.tac3d_fingertip import Tac3dFingertipEditor, tac_geom_patterns
from in_hand_rotation_mjlab.tasks.hand_cube import mdp as hand_cube_mdp
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right.env_cfgs import HARDWARE_JOINT_RANGES, with_joint_ranges
from in_hand_rotation_mjlab.tasks.hand_cube.hand_cube_env_cfg import (
  MEASURED_PLANT_2026_10,
  make_hand_cube_embodiment_env_cfg,
  measured_gear_plant,
)

CUBE_HALF = 0.03  # the real 6 cm cube
#: env frame. The palm's top surface (palm collision boxes) and the cube's HOME: where it rests on the palm between
#: the fingers in the recorded holds (``make_hold_pool.py`` prints the pool's mean).
PALM_TOP_Z = 0.2346
HOME = (-0.0118, 0.0375, 0.262)
HOLD_POOL = "tasks/hand_cube/cache/leap_right_tac3d_hold_pool_cube6cm.npz"

#: the open hand the episodes start from without a hold pool (and the pool recorder closes from): fingers lightly
#: curled, thumb opposed; inside the hardware ranges, clear of a cube resting at HOME.
OPEN_POSE = {
  "if_mcp": 0.25, "if_rot": -0.15, "if_pip": 0.35, "if_dip": 0.25,
  "mf_mcp": 0.25, "mf_rot": 0.0, "mf_pip": 0.35, "mf_dip": 0.25,
  "rf_mcp": 0.25, "rf_rot": 0.15, "rf_pip": 0.35, "rf_dip": 0.25,
  "th_cmc": 1.3, "th_axl": 1.0, "th_mcp": 0.2, "th_ipl": 0.2,
}


def _right_tac3d_hand(servo):
  cfg = get_leap_right_hand_cfg(servo=servo)
  return replace(cfg, collisions=tuple(cfg.collisions) + (Tac3dFingertipEditor(),))


def leap_right_tactile_env_cfg(play: bool = False, pool_file: str | None = None,
                               displaced_prob: float = 0.25, push: bool = True,
                               contact_weight: float = 0.1) -> ManagerBasedRlEnvCfg:
  """``contact_weight``: the pads-in-contact bonus (0.1: the first policy, ``Mjlab-Leap-Right-Tac3D-HandCube-Rotate``;
  0.6: ``...-Rotate-Contact06``)."""
  cfg = make_hand_cube_embodiment_env_cfg(
    robot_cfg_fn=partial(_right_tac3d_hand, LEAP_SERVO_S2R_2026_10),
    grasp_init_joint_pos=OPEN_POSE,
    cube_spawn_pos=HOME,
    grasp_cache_file=None,
    negate_yaw_rate=False,
    play=play,
    cube_half_size=CUBE_HALF,
    cube_mass=0.1,
    sim2real=MEASURED_PLANT_2026_10,
    max_command_lead=LEAP_DRIVER_LEAD_CLAMP,
  )
  with_joint_ranges(cfg, HARDWARE_JOINT_RANGES)
  measured_gear_plant(cfg)
  cfg.sim.nconmax = 80  # four big fingertips: more contacts than the stock hand
  cfg.sim.njmax = 800

  # --- sensors: pads / everything else / housings vs the cube (the stock-tip sensor goes) ---
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "fingertip_cube_contact") + \
      T.contact_sensors(tac_geom_patterns())
  for k in [k for k in cfg.metrics if k.startswith("fingertip_")]:
    cfg.metrics.pop(k)

  # --- observations ---
  actor = cfg.observations["actor"].terms
  actor["tactile"] = ObservationTermCfg(
    func=T.tactile_obs, params={"scale": 0.2, "clip": 4.0, "randomize": not play},
    delay_min_lag=1, delay_max_lag=2, delay_hold_prob=0.5, delay_update_period=0)
  critic = cfg.observations["critic"].terms
  critic["tactile_true"] = ObservationTermCfg(func=T.tactile_true)
  critic["tactile_pos"] = ObservationTermCfg(func=T.tactile_contact_pos)
  critic["cube_home_offset"] = ObservationTermCfg(func=T.cube_home_offset, params={"home": HOME})
  critic["cube_yaw4"] = ObservationTermCfg(func=T.cube_yaw_sincos4)

  # --- rewards ---
  R = cfg.rewards
  R.pop("rotate_finite_diff")
  R["rotate"] = RewardTermCfg(func=T.yaw_rate_home_gated, weight=1.25,
                              params={"home": HOME, "history_steps": 4, "clip": 0.25, "negate": False,
                                      "pos_threshold": 0.02, "tilt_threshold": 0.35, "outside_factor": 0.1})
  R["home_pull"] = RewardTermCfg(func=T.home_distance_penalty, weight=-3.0, params={"home": HOME})
  R["home_wall"] = RewardTermCfg(func=T.home_distance_penalty, weight=-400.0,
                                 params={"home": HOME, "margin": 0.025, "power": 2})
  R["pad_force"] = RewardTermCfg(func=T.pad_force_excess, weight=-0.1, params={"free": 6.0, "cap": 10.0})
  R["shell_contact"] = RewardTermCfg(func=T.shell_contact, weight=-0.1, params={"f_min": 0.3})
  R["pads_in_contact"] = RewardTermCfg(func=T.pads_in_contact, weight=contact_weight, params={"f_min": 0.2, "n_max": 3})
  R["object_fallen"] = RewardTermCfg(func=T.cube_below, weight=-10.0, params={"palm_top_z": PALM_TOP_Z, "depth": 0.0})

  # --- terminations (the cube's distance from HOME, not from the episode start) ---
  cfg.terminations.pop("cube_pose_deviation")
  cfg.terminations["cube_fell"] = TerminationTermCfg(func=T.cube_dropped, params={"palm_top_z": PALM_TOP_Z, "depth": 0.0})
  cfg.terminations["cube_far"] = TerminationTermCfg(func=T.cube_far_from_home, params={"home": HOME, "max_distance": 0.06})

  # --- events ---
  E = cfg.events
  E.pop("dr_shared_contact_friction", None)
  E.pop("dr_split_contact_friction", None)
  E["dr_tac_friction"] = EventTermCfg(func=T.randomize_tac_friction, mode="reset",
                                      params={"pad_range": (0.7, 1.5), "other_range": (0.3, 0.8)})
  E["dr_cube_mass"].params["mass_range"] = (0.7, 1.4)
  E["reset_tactile_model"] = EventTermCfg(func=T.reset_tactile_model, mode="reset", params={})
  # the cube's size is the real cube's (no size curriculum); a small pose jitter for the pool-free reset
  E["reset_cube_pose"].params["pose_range"] = {"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (0.002, 0.004),
                                                "yaw": (-3.14, 3.14)}
  pool = pool_file if pool_file is not None else os.environ.get("TAC_HOLD_POOL", str(PACKAGE_PATH / HOLD_POOL))
  if pool and os.path.exists(pool):
    E["reset_from_hold_pool"] = EventTermCfg(func=T.reset_from_hold_pool, mode="reset", params={"pool_file": pool})
  if displaced_prob > 0 and not play:
    E["reset_displaced"] = EventTermCfg(func=T.reset_displaced_cube, mode="reset",
                                        params={"home": HOME, "prob": displaced_prob, "radius": (0.01, 0.03)})
  if push and not play:
    E["push_cube"] = EventTermCfg(func=T.push_cube, mode="interval", interval_range_s=(4.0, 8.0),
                                  params={"speed": (0.1, 0.25)})

  cfg.metrics["home_distance"] = MetricsTermCfg(func=T.cube_home_distance, params={"home": HOME})
  cfg.metrics["pads_in_contact"] = MetricsTermCfg(func=T.pads_in_contact, params={"f_min": 0.2, "n_max": 4})
  cfg.metrics["pad_force_max"] = MetricsTermCfg(func=T.pad_force_max)
  return cfg


def leap_right_tac3d_recover_env_cfg(play: bool = False, pool_file: str | None = None) -> ManagerBasedRlEnvCfg:
  """The contact-0.6 tactile task, retuned to bring a drifting cube back to HOME (fine-tuned from its checkpoint).

  On the real hand the contact-0.6 policy let the cube settle 2.5-3 cm off HOME, touching one pad, and never pulled
  it back. Changes from ``leap_right_tactile_env_cfg(contact_weight=0.6)``:
    * rewards: ``home_pull`` -3 -> -10; new ``home_progress`` (the cube's approach speed towards HOME, weight 10:
      3 cm/s back pays about as much as full-speed rotation); ``pads_in_contact`` paid in full only within 2 cm of
      HOME (x0.1 beyond, the rotation reward's gate);
    * training only: displaced starts 1-4 cm in 50 % of episodes (was 1-3 cm, 25 %), kicks up to 0.4 m/s (was 0.25)
      so the cube really leaves the grasp mid-episode, and joint-encoder offsets of +-0.03 rad (calibration error).
  Observations and actions are unchanged, so the deployment code and the cube estimator work as for the other tasks.
  """
  cfg = leap_right_tactile_env_cfg(play=play, pool_file=pool_file, displaced_prob=0.5, push=True, contact_weight=0.6)
  R = cfg.rewards
  R["home_pull"].weight = -10.0
  R["pads_in_contact"] = RewardTermCfg(func=T.pads_in_contact_home_gated, weight=0.6,
                                       params={"home": HOME, "f_min": 0.2, "n_max": 3, "pos_threshold": 0.02,
                                               "outside_factor": 0.1})
  R["home_progress"] = RewardTermCfg(func=T.home_approach_speed, weight=10.0, params={"home": HOME})
  if not play:
    cfg.events["reset_displaced"].params["radius"] = (0.01, 0.04)
    cfg.events["push_cube"].params["speed"] = (0.1, 0.4)
    # first, so the start-pose resets (hold pool, displaced) see this episode's bias when they set the joint targets
    bias = EventTermCfg(func=envs_mdp.dr.encoder_bias, mode="reset",
                        params={"bias_range": (-0.03, 0.03), "asset_cfg": SceneEntityCfg("robot")})
    events = dict(cfg.events)
    cfg.events.clear()
    cfg.events.update({"dr_encoder_bias": bias, **events})
  return cfg


def leap_right_tac3d_proprio_env_cfg(play: bool = False, pool_file: str | None = None) -> ManagerBasedRlEnvCfg:
  """The authors' left-hand yaw recipe (``Mjlab-Leap-Left-Custom-HandCube-Rotate-Gear``, the policy deployed on their
  real hand: ``ckpts/yaw/ppo_gear_yaw.pt``), mirrored onto this right hand as it is now.

  Kept exactly from the recipe: the actor's inputs (joint positions + commanded targets, history 10; no touch), the
  critic, the six rewards and their curriculum (rotation paid relative to the episode's start pose, counter-clockwise
  for the right hand), the terminations, the measured servo / plant randomization (``MEASURED_PLANT_2026_10`` +
  ``measured_gear_plant``) and the driver's lead clamp.
  Changed because the hardware differs: the Tac3D fingertips (geometry, 39 g each) and their gel/housing friction, the
  6 cm cube, the right-hand controller's joint ranges, and the start grasps (this hand's recorded holds instead of
  the left hand's grasp cache). No home anchoring, kicks or displaced starts (the recipe has none).
  """
  cfg = make_hand_cube_embodiment_env_cfg(
    robot_cfg_fn=partial(_right_tac3d_hand, LEAP_SERVO_S2R_2026_10),
    grasp_init_joint_pos=OPEN_POSE,
    cube_spawn_pos=HOME,
    grasp_cache_file=None,
    negate_yaw_rate=False,
    play=play,
    cube_half_size=CUBE_HALF,
    cube_mass=0.1,
    sim2real=MEASURED_PLANT_2026_10,
    max_command_lead=LEAP_DRIVER_LEAD_CLAMP,
  )
  with_joint_ranges(cfg, HARDWARE_JOINT_RANGES)
  measured_gear_plant(cfg)
  cfg.sim.nconmax = 80
  cfg.sim.njmax = 800
  # contact sensing on the Tac3D pads (metrics only: the actor and the rewards do not use touch)
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "fingertip_cube_contact") + \
      T.contact_sensors(tac_geom_patterns())
  for k in [k for k in cfg.metrics if k.startswith("fingertip_")]:
    cfg.metrics.pop(k)
  E = cfg.events
  E.pop("dr_shared_contact_friction", None)
  E.pop("dr_split_contact_friction", None)
  E["dr_tac_friction"] = EventTermCfg(func=T.randomize_tac_friction, mode="reset",
                                      params={"pad_range": (0.7, 1.5), "other_range": (0.3, 0.8)})
  E["reset_cube_pose"].params["pose_range"] = {"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (0.002, 0.004),
                                                "yaw": (-3.14, 3.14)}
  pool = pool_file if pool_file is not None else os.environ.get("TAC_HOLD_POOL", str(PACKAGE_PATH / HOLD_POOL))
  if pool and os.path.exists(pool):
    E["reset_from_hold_pool"] = EventTermCfg(func=T.reset_from_hold_pool, mode="reset", params={"pool_file": pool})
  cfg.metrics["home_distance"] = MetricsTermCfg(func=T.cube_home_distance, params={"home": HOME})
  cfg.metrics["pads_in_contact"] = MetricsTermCfg(func=T.pads_in_contact, params={"f_min": 0.2, "n_max": 4})
  cfg.metrics["pad_force_max"] = MetricsTermCfg(func=T.pad_force_max)
  return cfg
