"""Step 2 (R1): identify six-servo dynamics from Inspire RH56E2 motion.

Reuse GitHub's R1: generate short candidate motions, screen them for
clearance, choose informative candidates by D-optimal design, record joint
commands and responses, and fit a servo model. A separate motion sequence
evaluates predictions against a nominal model. This is the Inspire version
of the Shadow Hand Stage 1 workflow.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


STEP = Path(__file__).resolve().parent
REPO = STEP.parents[1]
R1 = STEP / "r02_explore_right.py"
DRIVER = REPO / "REAL_WORLD/inspire_rh56e2_driver"
DEFAULT_MAP = REPO / "INSPIRE/assets/inspire_hand/servo_map_real.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", action="store_true")
    mode.add_argument("--port")
    parser.add_argument("--at-bench", action="store_true",
                        help="Operator is beside the hand with access to power cutoff")
    parser.add_argument("--servo-map", type=Path, help="Reviewed right-hand R0 calibration")
    args = parser.parse_args()
    if args.port and (not args.at_bench or args.servo_map is None):
        parser.error("physical mode requires --at-bench and --servo-map")
    calibration = (args.servo_map or DEFAULT_MAP).expanduser().resolve()
    if not calibration.is_file():
        parser.error(f"calibration file not found: {calibration}")
    if not R1.is_file() or not DRIVER.is_dir():
        parser.exit(1, f"GitHub checkout missing R1 files under {REPO}\n")

    settings = json.loads(calibration.read_text())["measured_speed_raw_per_s_at_sigma"]
    speed = int(settings["sigma"])
    kind = "fake" if args.fake else "right_hand"
    output = STEP / "runs" / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(DRIVER), env.get("PYTHONPATH")) if part
    )
    cmd = [sys.executable, "-u", str(R1), "--at-bench", "--servo-map", str(calibration),
           "--sigma", str(speed), "--force-set", "200", "--abort-g", "250",
           "--max-contacts", "1", "--recover-open", "--rounds", "5,5", "--test-chunks", "3", "--iters", "120",
           "--output", str(output)]
    cmd += ["--fake"] if args.fake else ["--port", args.port]
    print(f"R1 output: {output}", flush=True)
    result = subprocess.run(cmd, cwd=REPO / "INSPIRE", env=env, check=False)
    if result.returncode:
        parser.exit(result.returncode, f"R1 process stopped. Inspect {output}\n")
    report_path, = output.glob("*/report.json")
    report = json.loads(report_path.read_text())
    print(f"Report: {report_path}")
    if report["status"] != "complete" or "N0_err_deg" not in report:
        parser.exit(1, f"R1 has no completed held-out evaluation: {report.get('evaluation', report['status'])}\n")
    print(f"Model: {report_path.with_name('fits.pt')}")
    print(f"Recording: {report_path.with_name('explore.npz')}")


if __name__ == "__main__":
    main()
