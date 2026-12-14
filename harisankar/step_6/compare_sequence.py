"""Compare direct control and learned-model CEM-MPC on a continuous RH56E2 sequence."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "step_5"))
from compare_starting_poses import near_open_pose
from benchmark_controllers import (
    COLORS, CONTROLLERS, D2R, GREEN, NAMES, RUN, InspireKin, ModelStep,
    RealGestures, RealHand, ServoMap, angles_tensor, direct_control, joint_plot,
    overview_plot, plt, run_controller, save_run,
)

TRANSITIONS = ("Open → Point", "Point → Thumbs Up", "Thumbs Up → Open")
SEQUENCE = "Open → Point → Thumbs Up → Open"


def targets_for(geometry):
    opened = near_open_pose(geometry)
    thumbs_up = geometry.goal["thumbs_up"].copy()
    thumbs_up[:2] = opened[:2]
    return opened, (geometry.goal["point"], thumbs_up, opened)


def advance_hand(hand, command):
    measured, force = hand.advance(command)
    if not hand.last_step_ok:
        raise RuntimeError("serial reply missed")
    return measured, force, hand.timing[-1][0]


def prepare(hand, opened, geometry, mapping, *, observe=None):
    start = hand.read_p()
    route = geometry.path(start, opened)
    if not route:
        raise RuntimeError("No clearance-checked route to the open start")
    hand.t_next = None
    def advance(command):
        result = advance_hand(hand, command)
        if observe is not None:
            observe(result[0])
        return result

    _, status, _ = direct_control(start, route, geometry, mapping, advance, settle_samples=10)
    if status == "stopped: force threshold":
        hand.retreat()
    if status != "complete":
        raise RuntimeError(f"Preparation {status}")
    measured = hand.read_p()
    if np.max(np.abs(measured - opened)) / D2R >= 2:
        raise RuntimeError("Settled pose is over 2° from the open reference")
    return measured


def execute_sequence(hand, controller, start, targets, geometry, mapping, predictor, lo, hi):
    phases = []
    latest = start
    samples = 0
    measured_limit = 0.0

    def waypoints():
        nonlocal measured_limit
        for label, target in zip(TRANSITIONS, targets):
            route = geometry.path(latest, target)
            phases.append((label, latest.copy(), target, samples, route))
            if not route:
                return
            measured_limit = max(0.0005, geometry.pen(latest) + 0.0001) + 0.001
            yield from route

    def advance(command):
        nonlocal latest, samples
        measured, force, stamp = advance_hand(hand, command)
        if np.abs(force).max() <= 250 and geometry.pen(measured) > measured_limit:
            raise RuntimeError("measured pose exceeded clearance tolerance")
        latest = measured
        samples += 1
        return measured, force, stamp

    hand.t_next = None
    if controller == "direct":
        rows, status, adjusted = direct_control(start, waypoints(), geometry, mapping, advance)
    else:
        rows, status, adjusted = run_controller(start, waypoints(), predictor, geometry,
                                                lo, hi, mapping, advance, real=True)
    if phases and not phases[-1][4]:
        status = "stopped: no clearance-checked transition route"
    if status == "stopped: force threshold":
        hand.retreat()
    elif hand.armed:
        hand.hold()
    return rows, phases, status, adjusted


def save_sequence(folder, rows, phases, status, adjusted, metadata):
    folder.mkdir(parents=True)
    results = []
    for index, (label, start, target, begin, route) in enumerate(phases):
        end = phases[index + 1][3] if index + 1 < len(phases) else len(rows)
        phase_status = "complete" if index + 1 < len(phases) else status
        phase_folder = folder / f"transition_{index + 1:02d}"
        phase_folder.mkdir()
        phase = dict(metadata, transition=label, sequence_start_s=rows[begin][0] - rows[0][0] if end > begin else None,
                     sample_index=begin, initial_deg=(start / D2R).tolist(), goal_deg=(target / D2R).tolist(),
                     waypoints_deg=(np.asarray(route) / D2R).tolist() if route else [])
        if end > begin:
            save_run(phase_folder, rows[begin:end], phase_status, None, start, target, phase)
            results.append(json.loads((phase_folder / "results.json").read_text()))
        else:
            results.append(dict(phase, status=phase_status, ticks=0))
    result = dict(metadata, status=status, adjusted_commands=adjusted, transitions=results,
                  elapsed_s=rows[-1][0] - rows[0][0] if rows else None)
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def load_trace(folder, result):
    sections = []
    for index, phase in enumerate(result["transitions"], 1):
        if not phase["ticks"]:
            continue
        with np.load(folder / f"transition_{index:02d}" / "trace.npz", allow_pickle=False) as trace:
            sections.append({**dict(trace), "time_s": trace["time_s"] + phase["sequence_start_s"]})
    return sections


def timeline(sections, key):
    return np.concatenate([trace[key] for trace in sections])


def plot_trials(output, pairs):
    comparisons = []
    for pair in pairs:
        folder = output / f"trial_{pair['trial']:02d}"
        title = f"{SEQUENCE} | Trial {pair['trial']}"
        both = {}
        for name, result in pair["controllers"].items():
            sections = load_trace(folder / name, result)
            if not sections:
                continue
            both[name] = sections
            times = timeline(sections, "time_s")
            desired = np.concatenate([np.tile(trace["goal_deg"], (len(trace["time_s"]), 1)) for trace in sections])
            joint_plot(folder / name / "joint_tracking.png", f"{title} | {NAMES[name]}",
                       [(times, timeline(sections, "joint_deg"), "Measured", COLORS[name], "-"),
                        (times, timeline(sections, "command_deg"), "Command", GREEN, "--"),
                        (times, desired, "Gesture target", "#5c6573", ":")])
        if len(both) == 2:
            comparison = folder / "comparison"
            comparison.mkdir(exist_ok=True)
            joint_plot(comparison / "joint_angles.png", title,
                       [(timeline(both[name], "time_s"), timeline(both[name], "joint_deg"),
                         NAMES[name], COLORS[name], "-") for name in CONTROLLERS])
            plot_error_force(comparison / "error_and_force.png", title, both)
            for d, c in zip(pair["controllers"]["direct"]["transitions"], pair["controllers"]["cem_mpc"]["transitions"]):
                if d["status"] == c["status"] == "complete":
                    label = d["transition"].replace(" → ", "\n→ ")
                    comparisons.append({"transition": label, "controllers": {"direct": d, "cem_mpc": c}})
    if comparisons:
        overview_plot(output / "comparison_overview.png", comparisons, "transition", "Continuous gesture sequence")


def plot_error_force(path, title, both):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for name in CONTROLLERS:
        for index, trace in enumerate(both[name]):
            t = trace["time_s"]
            label = NAMES[name] if index == 0 else "_nolegend_"
            axes[0].plot(t, trace["rmse_deg"], color=COLORS[name], label=label)
            axes[1].plot(t, np.abs(trace["force_g"]).max(axis=1), color=COLORS[name], label=label)
            if index:
                for ax in axes:
                    ax.axvline(t[0], color=COLORS[name], linestyle=":", alpha=0.4)
    axes[0].axhline(2, color="#5c6573", linestyle="--", label="2° threshold")
    axes[0].set_ylabel("Joint RMSE to current goal (°)")
    axes[1].set_ylabel("Peak across tared joint readings (g)")
    for ax in axes:
        ax.set_xlabel("Sequence time (s)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle(f"{title}\nDotted vertical lines mark changes of goal", fontweight="bold")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port")
    mode.add_argument("--fake", action="store_true")
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.port and not args.at_bench:
        parser.error("physical mode requires --at-bench")

    torch.set_num_threads(1)
    calibration = RUN / "calibration_used.json"
    fit = torch.load(RUN / "fits.pt", weights_only=True, map_location="cpu")
    kin = InspireKin("cpu")
    mapping = ServoMap(kin.hi.numpy(), calibration)
    lower, upper = mapping.p_limits()
    lo, hi = kin.lo.maximum(angles_tensor(lower)), kin.hi.minimum(angles_tensor(upper))
    geometry = RealGestures(kin, lo.numpy(), hi.numpy())
    predictor = ModelStep(fit["fits"]["CL"][-1]["theta"], lo, hi)
    opened, targets = targets_for(geometry)
    if any(not geometry.path(a, b) for a, b in zip((opened, *targets), targets)):
        raise RuntimeError("The planned sequence did not pass the clearance checks")
    kind = "fake" if args.fake else "physical"
    output = STEP / "runs" / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print(f"Step 6 results: {output}", flush=True)
    pairs = []
    try:
        with ExitStack() as stack:
            port = args.port
            if args.fake:
                from inspire_rh56e2_driver.fake_hand import FakeHand
                fake = FakeHand(1).start()
                stack.callback(fake.stop)
                port = fake.port
            hand = stack.enter_context(RealHand(port, sigma=fit["sigma"], force_set=200,
                                                servo_map=calibration, hi=kin.hi.numpy()))
            hand.arm()
            prepare(hand, opened, geometry, mapping)
            hand.arm()
            for trial in range(1, args.repeats + 1):
                order = CONTROLLERS if trial % 2 else tuple(reversed(CONTROLLERS))
                pair = {"trial": trial, "order": order, "controllers": {}}
                pairs.append(pair)
                first_start = None
                for name in order:
                    print(f"Sequence {trial} | {NAMES[name]}", flush=True)
                    start = prepare(hand, opened, geometry, mapping)
                    if first_start is None:
                        first_start = start
                    else:
                        gap = float(np.max(np.abs(start - first_start)) / D2R)
                        if gap > 2:
                            start = prepare(hand, opened, geometry, mapping)
                            gap = float(np.max(np.abs(start - first_start)) / D2R)
                        pair["start_max_difference_deg"] = gap
                        if gap > 2:
                            raise RuntimeError(f"Sequence pair {trial} starts differ by {gap:.2f}°")
                    metadata = dict(mode="real_robot" if args.port else "fake", controller=name, trial=trial,
                                    sigma=int(fit["sigma"]), force_tare_g=hand.force_tare.tolist(),
                                    learned_model=str(RUN / "fits.pt") if name == "cem_mpc" else None)
                    sample_data = execute_sequence(hand, name, start, targets, geometry, mapping, predictor, lo, hi)
                    folder = output / f"trial_{trial:02d}" / name
                    result = save_sequence(folder, *sample_data, metadata)
                    pair["controllers"][name] = result
                    if result["status"] != "complete":
                        raise RuntimeError(f"Sequence {trial}, {NAMES[name]} {result['status']}")
    finally:
        (output / "summary.json").write_text(json.dumps(pairs, indent=2) + "\n")
        plot_trials(output, pairs)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
