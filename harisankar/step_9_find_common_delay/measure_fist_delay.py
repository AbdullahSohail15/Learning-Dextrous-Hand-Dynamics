"""Measure the physical Open → Fist response to one target write per trial."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

STEP = Path(__file__).resolve().parent
sys.path[:0] = [str(STEP.parent / part) for part in ("step_8", "step_7")]
from benchmark_gestures import choices
from compare_gesture import JOINTS
from compare_three_controllers import (
    D2R, FORCE_SETTING_G, FORCE_STOP_G, HW_OF_SERVO, RealHand, Setup,
    plt, prepare, safe_command,
)

FINGERS = range(2, 6)
ONSET_DEG = 0.3


def feedback(hand):
    force = np.asarray(hand.hand.read("FORCE_ACT"), dtype=float)[HW_OF_SERVO] - hand.force_tare
    faults = hand.hand.read("ERROR")
    if any(faults):
        raise RuntimeError(f"Actuator faults {faults}")
    if np.abs(force).max() > FORCE_STOP_G:
        raise RuntimeError(f"Tared force {np.abs(force).max():.1f} g exceeded {FORCE_STOP_G} g")
    return force


def measure_pose(hand):
    start = time.monotonic()
    pose = hand.read_p()
    return start, time.monotonic(), pose


def detect_onsets(read, measured_deg, baseline_deg, target_deg, write):
    displacement = (measured_deg - baseline_deg) * np.sign(target_deg - baseline_deg)
    onsets = {}
    for finger in FINGERS:
        above = displacement[:, finger] >= ONSET_DEG
        hits = np.flatnonzero(above[:-1] & above[1:])
        if len(hits):
            i = int(hits[0])
            earliest = 0.0 if i == 0 else max(0.0, (read[i - 1, 0] - write[1]) * 1000)
            latest = float((read[i, 1] - write[0]) * 1000)
            onsets[JOINTS[finger]] = dict(earliest_ms=earliest, latest_ms=latest,
                                         midpoint_ms=(earliest + latest) / 2, first_sample=i)
    return onsets


def run_trial(hand, setup, target, folder):
    stable_pose = np.stack([measure_pose(hand)[2] for _ in range(5)])
    if np.rad2deg(np.ptp(stable_pose[:, 2:], axis=0)).max() >= ONSET_DEG:
        raise RuntimeError("Near-open baseline was still moving")
    baseline = np.median(stable_pose, axis=0)
    force = feedback(hand)
    command, adjusted = safe_command(setup, baseline, target, force)
    if adjusted or setup.planner_geometry.line_pen(baseline, command) > 1e-7:
        raise RuntimeError("The full Fist step failed its clearance check")
    raw = setup.mapping.raw_hw_of_p(command)
    write_start = time.monotonic()
    hand.hand.write("ANGLE_SET", raw)
    write = np.array([write_start, time.monotonic()])
    reads, poses, forces = [], [], [(0.0, force)]
    settle_start = None
    row = {"status": "stopped", "target_raw": raw}
    try:
        while time.monotonic() - write_start < 8:
            start, end, pose = measure_pose(hand)
            reads.append((start, end))
            poses.append(pose)
            if setup.guard.pen(pose) > 1e-7:
                raise RuntimeError("Measured pose crossed the thumb clearance guard")
            if len(reads) % 3 == 0:
                forces.append((time.monotonic() - write_start, feedback(hand)))
            rmse = float(np.sqrt(np.mean(((pose - command) / D2R) ** 2)))
            if rmse >= 2:
                settle_start = None
            elif settle_start is None:
                settle_start = end
            elif end - settle_start >= 0.5:
                forces.append((time.monotonic() - write_start, feedback(hand)))
                row.update(status="complete", final_goal_rmse_deg=rmse)
                break
        else:
            raise RuntimeError("Fist did not settle within eight seconds")
    except (RuntimeError, OSError) as error:
        row["stop_reason"] = str(error)
        raise
    finally:
        read = np.asarray(reads).reshape(-1, 2)
        measured = np.asarray(poses).reshape(-1, 6) / D2R
        force_time, force_values = (np.asarray(v) for v in zip(*forces))
        onsets = detect_onsets(read, measured, baseline / D2R, command / D2R, write)
        row.update(onsets=onsets, samples=len(read),
                   max_tared_force_g=float(np.abs(force_values).max()),
                   first_second_poll_period_median_ms=float(np.median(np.diff(read[read[:, 0] < write_start + 1, 0])) * 1000)
                   if np.count_nonzero(read[:, 0] < write_start + 1) > 1 else None)
        np.savez_compressed(folder / "trace.npz", read_interval_s=read - write_start,
                            measured_deg=measured, baseline_deg=baseline / D2R, target_deg=command / D2R,
                            write_ack_interval_s=write - write_start, force_time_s=force_time, force_g=force_values)
        (folder / "result.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row


def summarize(report, folder):
    complete = [trial for trial in report["trials"] if trial["status"] == "complete"]
    usable = [trial for trial in complete if len(trial["onsets"]) == len(FINGERS)]
    if usable:
        fields = ("earliest_ms", "midpoint_ms", "latest_ms")
        intervals = np.array([[[trial["onsets"][JOINTS[j]][key] for key in fields] for j in FINGERS]
                              for trial in usable])
        trial_medians = np.median(intervals, axis=1)
        report["typical_finger_onset_ms"] = dict(zip(fields, np.median(trial_medians, axis=0).tolist()))
        report["first_finger_onset_ms"] = dict(zip(fields, np.median(intervals.min(axis=1), axis=0).tolist()))
        report["per_finger_onset_ms"] = {JOINTS[j]: dict(zip(fields, median.tolist()))
                                       for j, median in zip(FINGERS, np.median(intervals, axis=0))}
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        trials = [trial["trial"] for trial in usable]
        for i, j in enumerate(FINGERS):
            low, midpoint, high = intervals[:, i].T
            ax.errorbar(midpoint, np.asarray(trials) + (i - 1.5) * 0.13,
                        xerr=[midpoint - low, high - midpoint], marker="o", linestyle="none",
                        capsize=3, label=JOINTS[j])
        ax.set(xlabel="Time from Fist target write to first detectable motion (ms)",
               ylabel="Physical trial", yticks=trials, title="Open → Fist | Finger response timing")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(frameon=False)
        fig.savefig(folder / "fist_onset_comparison.png", dpi=170, facecolor="white")
        plt.close(fig)
    report["usable_trials"] = len(usable)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if not args.at_bench or args.trials < 2:
        parser.error("Use --at-bench and at least two trials")
    if not Path(args.port).exists():
        parser.error(f"Serial port absent: {args.port}")

    import torch
    torch.set_num_threads(1)
    setup = Setup()
    case = next(case for case in choices(setup) if case["name"] == "fist")
    rehearsal = json.loads((STEP.parent / "step_8/mujoco_summary.json").read_text())
    prepared_case = next(c for c in rehearsal["gestures"] if c["name"] == "fist")
    if (rehearsal["config"] != setup.config()
            or prepared_case["controllers"]["direct"]["status"] != "complete"
            or any(prepared_case[key] != case[key] for key in ("start_raw", "target_raw"))):
        raise RuntimeError("No matching Step 8 Fist rehearsal")
    start, target = (setup.mapping.p_of_raw_hw(case[key]) for key in ("start_raw", "target_raw"))
    if setup.planner_geometry.line_pen(start, target) > 1e-7:
        raise RuntimeError("Step 8 Fist target failed its clearance check")
    folder = STEP / "runs" / f"physical_fist_delay_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    report = dict(gesture="Open → Fist", bench_protocol="Step 8", trials_requested=args.trials,
                  sigma=setup.sigma, onset_threshold_deg=ONSET_DEG, onset_confirmation_samples=2,
                  start_raw=case["start_raw"], target_raw=case["target_raw"], trials=[])
    try:
        with RealHand(args.port, sigma=setup.sigma, force_set=FORCE_SETTING_G,
                      servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
            if setup.guard.pen(hand.read_p()) > 1e-7:
                raise RuntimeError("Initial pose missed the Step 8 clearance margin")
            hand.arm()
            prepare(hand, start, setup.guard, setup.mapping)
            hand.arm()
            for trial in range(1, args.trials + 1):
                print(f"Physical Open → Fist {trial}/{args.trials}", flush=True)
                part = folder / f"trial_{trial:02d}"
                part.mkdir()
                try:
                    run_trial(hand, setup, target, part)
                finally:
                    result = part / "result.json"
                    if result.is_file():
                        report["trials"].append(dict(trial=trial, **json.loads(result.read_text())))
                prepare(hand, start, setup.guard, setup.mapping)
            feedback(hand)
    except (RuntimeError, OSError) as error:
        report["stop_reason"] = str(error)
        raise
    finally:
        summarize(report, folder)
        print(f"Summary: {folder / 'summary.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
