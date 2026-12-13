"""Check a simulated five-finger hold against the real RH56E2 calibration."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rh56_ball_hold_gui import ACTUATORS, RealHand, Setup


def check_pose(setup, angles):
    pose = np.asarray(angles, dtype=float)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise ValueError("Expected six finite joint angles in radians")
    outside = (pose < setup.lo.numpy()) | (pose > setup.hi.numpy())
    encoder_target = setup.mapping.raw_hw_of_p(pose)
    quantized = setup.mapping.p_of_raw_hw(encoder_target)
    return {
        "requested_deg": np.degrees(pose).tolist(),
        "outside_joint_limits": [name for name, flag in zip(ACTUATORS, outside) if flag],
        "requested_clearance_mm": 1000 * setup.guard.thumb_clear(pose),
        "quantized_deg": np.degrees(quantized).tolist(),
        "quantized_clearance_mm": 1000 * setup.guard.thumb_clear(quantized),
        "quantized_guard_violation_mm": 1000 * setup.guard.pen(quantized),
    }


def read_hand(port, setup):
    samples = []
    with RealHand(port, servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
        device = hand.hand
        for _ in range(3):
            angle = device.read("ANGLE_ACT")
            pose = setup.mapping.p_of_raw_hw(np.asarray(angle))
            samples.append({
                "angle_raw_hardware_order": angle,
                "clearance_mm": setup.guard.thumb_clear(pose) * 1000,
                "fault_bytes_hardware_order": device.read("ERROR"),
                "current_raw_hardware_order": device.read("CURRENT"),
                "temperature_bytes_hardware_order": device.read("TEMP"),
            })
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp", type=Path, default=HERE / "five_finger_cup_robust.json")
    parser.add_argument("--port", help="Optionally record read-only RH56E2 feedback")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    setup = Setup()
    grasp = json.loads(args.grasp.read_text())
    report = {
        "time": datetime.now().astimezone().isoformat(),
        "grasp_file": str(args.grasp.resolve()),
        "calibration_file": str(setup.calibration),
        "joint_order": ACTUATORS,
        "minimum_clearance_mm": 1000 * setup.guard.tm,
        "initial": check_pose(setup, grasp["angles"]),
        "target": check_pose(setup, grasp["targets"]),
        "motion_commands_sent": False,
    }
    keys = ("initial", "target")
    report["endpoints_passed"] = all(
        not report[key]["outside_joint_limits"]
        and report[key]["requested_clearance_mm"] >= report["minimum_clearance_mm"]
        and report[key]["quantized_guard_violation_mm"] <= 1e-4
        for key in keys
    )
    if args.port:
        report["port"] = args.port
        try:
            report["hardware_samples"] = read_hand(args.port, setup)
        except (OSError, RuntimeError, ValueError) as exc:
            report["hardware_read_error"] = str(exc)

    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized)
    print(serialized, end="")
    return 0 if report["endpoints_passed"] and "hardware_read_error" not in report else 1


if __name__ == "__main__":
    raise SystemExit(main())
