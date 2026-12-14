"""Measure a five-finger 50 mm ball hold in MuJoCo using the real servo calibration."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim_tactile_hold import LABELS, META, TactileCup, show
from real_hold_preflight import ACTUATORS, Setup, check_pose

CONTACT_N = 0.020
PEAK_LIMIT_N = 1.25
ACQUISITION_S = 0.5
HOLD_S = 5.0
DOWNWARD_LIMIT_MM = 2.0
LATERAL_LIMIT_MM = 10.0


def place(cup, initial, target, center):
    model, data = cup.model, cup.data
    mujoco.mj_resetData(model, data)
    data.qpos[cup.joints] = initial
    for child, coupling in META["coupling"].items():
        data.joint(child).qpos[0] = (
            data.joint(coupling["source"]).qpos[0] * coupling["multiplier"] + coupling["offset"]
        )
    data.qpos[cup.ball_q:cup.ball_q + 7] = [*center, 1, 0, 0, 0]
    data.ctrl[:] = target
    mujoco.mj_forward(model, data)


def verify(cup, setup, grasp, center):
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected a finite three-coordinate ball center in metres")
    poses = [check_pose(setup, grasp[key]) for key in ("angles", "targets")]
    initial, target = [np.deg2rad(item["quantized_deg"]) for item in poses]
    route_pen_mm = 1000 * setup.guard.line_pen(initial, target)
    commands_ok = (
        route_pen_mm <= 1e-4
        and all(not p["outside_joint_limits"] and p["quantized_guard_violation_mm"] <= 1e-4 for p in poses)
    )

    place(cup, initial, target, center)
    data = cup.data
    acquisition_steps = round(ACQUISITION_S / cup.dt)
    hold_steps = round(HOLD_S / cup.dt)
    feedback = []
    samples = []
    loads_min = np.full(5, np.inf)
    peak = drop = lateral = 0.0
    contact_steps = 0
    streak = longest_streak = 0
    sample_period = max(1, round(.02 / cup.dt))
    for tick in range(acquisition_steps + hold_steps):
        mujoco.mj_step(cup.model, data)
        position = cup.center.copy()
        pose = data.qpos[cup.joints].copy()
        feedback.append(pose)
        loads, _ = cup.tactile()
        digit_loads = np.array([loads[digit] for digit in LABELS[:5]])
        drop = max(drop, 1000 * (center[2] - position[2]))
        lateral = max(lateral, 1000 * abs(position[1]))
        peak = max(peak, float(digit_loads.max()))
        if tick >= acquisition_steps:
            loads_min = np.minimum(loads_min, digit_loads)
            full_contact = bool(np.all(digit_loads >= CONTACT_N))
            contact_steps += full_contact
            streak = streak + 1 if full_contact else 0
            longest_streak = max(longest_streak, streak)
        if (tick + 1) % sample_period == 0:
            samples.append(dict(time_s=data.time, ball_center_mm=(1000 * position).tolist(),
                                normal_load_n=loads))
        if not np.isfinite(position).all() or drop > 50:
            break

    feedback = np.asarray(feedback)
    clearance = 1000 * setup.guard.thumb_clear(feedback)
    feedback_bounds = bool(np.all(feedback >= setup.lo.numpy() - 1e-6)
                           and np.all(feedback <= setup.hi.numpy() + 1e-6))
    feedback_ok = feedback_bounds and setup.guard.pen(feedback) <= 1e-7
    joint_range_deg = np.degrees([feedback.min(axis=0), feedback.max(axis=0)]).T.tolist()
    return {
        "passed": bool(commands_ok and feedback_ok and contact_steps == hold_steps
                       and peak <= PEAK_LIMIT_N and drop <= DOWNWARD_LIMIT_MM and lateral <= LATERAL_LIMIT_MM),
        "command_checks_passed": commands_ok,
        "feedback_checks_passed": feedback_ok,
        "feedback_within_limits": feedback_bounds,
        "measured_joint_ranges_deg": dict(zip(ACTUATORS, joint_range_deg)),
        "initial_and_target_checks": poses,
        "command_route_guard_violation_mm": route_pen_mm,
        "min_measured_thumb_clearance_mm": clearance,
        "min_required_thumb_clearance_mm": setup.guard.tm * 1000,
        "min_per_digit_load_n": dict(zip(LABELS[:5], loads_min.tolist())) if np.isfinite(loads_min).all() else None,
        "required_per_digit_load_n": CONTACT_N,
        "peak_per_digit_load_n": peak,
        "max_downward_drift_mm": float(drop),
        "max_lateral_offset_mm": float(lateral),
        "five_contact_time_s": contact_steps * cup.dt,
        "longest_continuous_five_contact_time_s": longest_streak * cup.dt,
        "required_hold_time_s": HOLD_S,
        "acquisition_time_s": ACQUISITION_S,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grasp", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    setup = Setup()
    cup = TactileCup()
    grasp = json.loads(args.grasp.read_text())
    report = verify(cup, setup, grasp, grasp["center"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
    if args.view:
        initial, target = [
            np.deg2rad(p["quantized_deg"]) for p in report["initial_and_target_checks"]
        ]
        show(cup, reset_pose=lambda: place(cup, initial, target, grasp["center"]),
             mode="50 mm calibrated cup")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
