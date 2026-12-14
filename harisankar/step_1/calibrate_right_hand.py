"""Step 1 (R0): measure the Inspire RH56E2 right hand's range and loop timing.

GitHub's R0 first measures the 20 Hz serial loop while holding still, then
moves one actuator at a time toward each endpoint and back to its start.
The existing R0 routine screens target poses against the hand geometry.
Review the measured endpoints and trace before using a candidate for R1.

Run with --fake to test the workflow. For hardware, use --port and --at-bench
with the hand clear, near open, and a stable, correctly rated 24 V supply.
The upstream R0 routine monitors fault and force feedback.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


STEP = Path(__file__).resolve().parent
REPO = STEP.parents[1]
R0 = REPO / "INSPIRE/scripts/real/r00_range_timing.py"
DRIVER = REPO / "REAL_WORLD/inspire_rh56e2_driver"
MOVES = ("open", "closed", "back_from_open", "back_from_closed")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", action="store_true", help="Run on the simulated serial hand")
    mode.add_argument("--port", help="Physical hand's USB-to-RS-485 serial device")
    parser.add_argument("--at-bench", action="store_true",
                        help="Confirm the operator is beside the hand with access to power cutoff")
    parser.add_argument("--speed", type=int, default=150, choices=range(1, 301), metavar="1-300")
    parser.add_argument("--force", type=int, default=200, choices=range(1, 301), metavar="1-300")
    args = parser.parse_args()
    if args.port and not args.at_bench:
        parser.error("physical mode requires --at-bench")
    if not R0.is_file() or not DRIVER.is_dir():
        parser.exit(1, f"GitHub checkout missing required R0 files under {REPO}\n")

    source = "fake" if args.fake else "right_hand"
    output = STEP / "runs" / f"{source}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    measured_map = output / "servo_map_measured.json"
    cmd = [sys.executable, "-u", str(R0), "--at-bench", "--sigma", str(args.speed),
           "--force-set", str(args.force), "--output", str(output), "--write-map", str(measured_map)]
    cmd += ["--fake"] if args.fake else ["--port", args.port]
    env = os.environ.copy()
    paths = [str(DRIVER)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)

    print(f"R0 output: {output}", flush=True)
    result = subprocess.run(cmd, cwd=REPO / "INSPIRE", env=env, check=False)
    if result.returncode:
        parser.exit(1, f"R0 stopped (exit {result.returncode}). Inspect {output}\n")

    report_path, = output.glob("*/r00.json")
    report = json.loads(report_path.read_text())
    issues = []
    for joint, moves in report["servos"].items():
        for label in MOVES:
            move = moves[label]
            if "skipped" in move or move.get("blocked") or move.get("seconds", 0) >= 6:
                issues.append(f"{joint} {label}: {move}")
    servo_map = report["servo_map"]
    if any(lo >= hi for lo, hi in zip(servo_map["raw_reach_min"], servo_map["raw_reach_max"])):
        issues.append("At least one joint has no usable measured span")

    print(f"Report: {report_path}")
    if issues:
        print("R0 needs review. A calibration candidate was not produced.")
        for issue in issues:
            print(f"  {issue}")
        return 1
    if args.fake:
        print(f"Simulated calibration: {output / 'servo_map_fake.json'}")
    else:
        candidate = output / "right_hand_calibration.candidate.json"
        shutil.copyfile(measured_map, candidate)
        print(f"Right-hand calibration candidate for review: {candidate}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
