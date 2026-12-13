"""LEAP Right hand cube rotation environment configuration."""

from functools import partial

import mujoco

from in_hand_rotation_mjlab.robots.leap_hand.leap_plant import LEAP_SERVO_CURRENT_PD, LeapServo
from in_hand_rotation_mjlab.robots import get_leap_right_hand_cfg
from in_hand_rotation_mjlab.tasks.hand_cube.hand_cube_env_cfg import (
    Sim2RealCfg,
    make_hand_cube_embodiment_env_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg


# LEAP Right specific parameters (mirror of left for now)
GRASP_INIT_JOINT_POS = {
    "if_mcp": 0.1,
    "if_rot": -0.4,  # Mirrored
    "if_pip": 1.3,
    "if_dip": 0.0,
    "mf_mcp": 0.1,
    "mf_rot": 0.0,
    "mf_pip": 1.3,
    "mf_dip": 0.0,
    "rf_mcp": 0.1,
    "rf_rot": 0.4,  # Mirrored
    "rf_pip": 1.3,
    "rf_dip": 0.0,
    "th_cmc": 1.45,
    "th_axl": 1.5,  # Mirrored
    "th_mcp": 0.579,
    "th_ipl": 1.37,
}

CUBE_SPAWN_POS = (-0.01, 0.035, 0.29)  # Modified
GRASP_CACHE_FILE = "tasks/hand_cube/cache/leap_right_grasp_cache.npz"

# The real hand's joint ranges, as leap_hand_controller (Msornerrrr/leap_hand_controller,
# leap_hand_utils.LEAP_limits("right")) clips every command, in the policy's joint names (the driver lists
# Dynamixel id order [rot, mcp, pip, dip] per finger). The stock right_hand.xml allows about twice the finger
# spread (rot +-1.05 rad): a policy trained on it learned to spread the index and ring fingers to ~1 rad,
# which the driver clips to 0.52 on the robot. These are also the left-custom model's ranges (the authors'
# real hand). Physically enforced in the sim, so the soft limits (x0.95) keep every target inside the clip.
HARDWARE_JOINT_RANGES = {
    **{f"{f}_mcp": (-0.261799, 1.91986) for f in ("if", "mf", "rf")},
    **{f"{f}_rot": (-0.523599, 0.523599) for f in ("if", "mf", "rf")},
    **{f"{f}_pip": (-0.261799, 1.91986) for f in ("if", "mf", "rf")},
    **{f"{f}_dip": (-0.261799, 1.91986) for f in ("if", "mf", "rf")},
    "th_cmc": (0.0, 1.571),
    "th_axl": (0.0, 1.571),
    "th_mcp": (-0.349066, 1.74533),
    "th_ipl": (-0.349066, 1.74533),
}


def _spec_with_joint_ranges(spec_fn, ranges: dict[str, tuple[float, float]]) -> mujoco.MjSpec:
    spec = spec_fn()
    found = set()
    for joint in spec.joints:
        name = joint.name.split("/")[-1]
        if name in ranges:
            joint.range = list(ranges[name])
            joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            found.add(name)
    missing = set(ranges) - found
    if missing:
        raise ValueError(f"joint ranges for unknown joints: {sorted(missing)}")
    return spec


def with_joint_ranges(cfg: ManagerBasedRlEnvCfg, ranges: dict[str, tuple[float, float]]) -> ManagerBasedRlEnvCfg:
    """Override the robot model's joint ranges (and with them the soft limits that clip every target)."""
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(_spec_with_joint_ranges, robot.spec_fn, dict(ranges))
    return cfg


def leap_right_hand_cube_rotate_env_cfg(
    play: bool = False,
    servo: LeapServo = LEAP_SERVO_CURRENT_PD,
    sim2real: Sim2RealCfg | None = None,
    max_command_lead: float | None = None,
) -> ManagerBasedRlEnvCfg:
    """Create LEAP Right hand cube rotation environment configuration."""
    return make_hand_cube_embodiment_env_cfg(
        robot_cfg_fn=partial(get_leap_right_hand_cfg, servo=servo),
        grasp_init_joint_pos=GRASP_INIT_JOINT_POS,
        cube_spawn_pos=CUBE_SPAWN_POS,
        grasp_cache_file=GRASP_CACHE_FILE,
        negate_yaw_rate=False,  # Right hand: counter-clockwise rotation is positive
        play=play,
        sim2real=sim2real,
        max_command_lead=max_command_lead,
    )
