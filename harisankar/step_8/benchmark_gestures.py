"""Run the Checkpoint 3 Inspire gesture comparison with a passing MuJoCo rehearsal."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "step_7"))
from compare_three_controllers import (
    COLORS, CONTROLLERS, D2R, FEEDBACK_POLICY, FORCE_SETTING_G, FORCE_STOP_G, HARD_MARGIN_M, NAMES,
    TARGET_MARGIN_M, Hardware, RealHand, Setup, Simulation, execute_sequence, joint_plot,
    plt, store_sequence,
)
from compare_starting_poses import point_cases

GESTURES = (
    ("open", "Open"), ("thumbs_up", "Thumbs Up"), ("call", "Call"), ("fist", "Fist"),
    ("point", "Point"), ("victory", "Victory"), ("rock", "Rock"), ("three", "Three"),
    ("four", "Four"), ("pinch_index", "Index Pinch"), ("cylinder", "Cylinder"), ("tripod", "Tripod"),
)


def quantize(setup, pose):
    return setup.mapping.p_of_raw_hw(setup.mapping.raw_hw_of_p(pose))


def choices(setup):
    geometry = setup.geometry(TARGET_MARGIN_M)
    partly_curled = quantize(setup, point_cases(geometry)[1][2])
    upper = setup.hi.numpy() - np.radians([3, 1, 1, 1, 1, 1])
    result = []
    for number, (name, label) in enumerate(GESTURES, 1):
        start = partly_curled if name == "open" else setup.opened
        target = quantize(setup, np.clip(geometry.goal[name], setup.opened, upper))
        start_raw = setup.mapping.raw_hw_of_p(start)
        target_raw = setup.mapping.raw_hw_of_p(target)
        if geometry.thumb_clear(target) < 0.012 or geometry.kin.penetration(target) > 0:
            raise RuntimeError(f"{label} target failed the endpoint clearance check")
        if not setup.planner_geometry.path(start, target) or not setup.guard.path(target, setup.opened):
            raise RuntimeError(f"{label} lacks a clearance-checked approach or return")
        result.append(dict(number=number, name=name, label=label, start_raw=start_raw, target_raw=target_raw,
                           start_deg=(start / D2R).tolist(), target_deg=(target / D2R).tolist(),
                           target_thumb_clearance_mm=geometry.thumb_clear(target) * 1000))
    return result


def plot_gesture(folder, mode, group):
    ready = {key: folder / "experiment_results" / mode / key / "trace.npz"
             for key in group["controllers"]}
    if not any(path.is_file() for path in ready.values()):
        return
    plot_root = folder / "plots" / mode
    plot_root.mkdir(parents=True, exist_ok=True)
    comparison = folder / "comparison"
    comparison.mkdir(exist_ok=True)
    metrics = ["rmse_deg", "thumb_clearance_mm"] + (["force_g"] if mode == "physical" else [])
    units = ["Joint RMSE (°)", "Modeled thumb clearance (mm)", "Peak tared force reading (g)"]
    limits = [2, HARD_MARGIN_M * 1000, FORCE_STOP_G]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(8.5, 2.45 * len(metrics)), sharex=True, layout="constrained")
    for name, path in ready.items():
        if not path.is_file():
            continue
        stopped = group["controllers"][name]["status"] != "complete"
        legend = f"{NAMES[name]} (stopped)" if stopped else NAMES[name]
        with np.load(path, allow_pickle=False) as trace:
            time_s = trace["time_s"]
            joint_plot(plot_root / f"{name}.png", f"{group['label']} | {legend} | {mode.title()}",
                       [(time_s, trace["measured_deg"], "Measured", COLORS[name], "-"),
                        (time_s, trace["command_deg"], "Command", "#515963", "--")],
                       trace["phase_targets_deg"][0])
            for ax, key in zip(axes, metrics):
                values = trace[key]
                if key == "force_g":
                    values = np.abs(values).max(axis=1)
                ax.plot(time_s, values, color=COLORS[name], label=legend, linewidth=1.65)
                if stopped:
                    ax.scatter(time_s[-1], values[-1], color=COLORS[name], marker="x", zorder=5)
    for ax, label, limit in zip(axes, units, limits):
        ax.axhline(limit, color="#636a77", linestyle="--", linewidth=1)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Elapsed time (s)")
    fig.suptitle(f"{group['label']} | {mode.title()} controller comparison", fontweight="bold")
    fig.savefig(comparison / f"{mode}.png", dpi=170, facecolor="white")
    plt.close(fig)
    result_path = comparison / f"{mode}.json"
    result_path.write_text(json.dumps(group, indent=2, allow_nan=False) + "\n")


def staged_open_targets(setup, pose):
    # Physical servos need not move together along a straight joint-space line.
    # Open each thumb joint on its own before reopening the four fingers.
    for order in ((1, 0), (0, 1)):
        staged = [pose]
        for joint in order:
            if abs(staged[-1][joint] - setup.opened[joint]) > 2 * D2R:
                via = staged[-1].copy()
                via[joint] = setup.opened[joint]
                staged.append(via)
        staged.append(setup.opened)
        if all(setup.planner_geometry.line_pen(a, b) <= 1e-7 for a, b in zip(staged, staged[1:])):
            return staged[1:]
    raise RuntimeError("No clearance-checked staged return to near-open")


def return_to_open(setup, environment):
    for target in staged_open_targets(setup, environment.hand.read_p()):
        environment.ready(target)


def run_one(setup, environment, folder, mode, goal, name):
    requested = setup.mapping.p_of_raw_hw(goal["start_raw"])
    target = setup.mapping.p_of_raw_hw(goal["target_raw"])
    start = environment.ready(requested)
    data = execute_sequence(setup, environment, name, start, goal["number"], tasks=((goal["label"], target),))
    result_dir = folder / "experiment_results" / mode / name
    result = store_sequence(result_dir, mode, name, 1, *data, environment.contacts)
    result["measured_start_deg"] = (start / D2R).tolist()
    if mode == "physical":
        environment.hand.hold()
        time.sleep(0.4)
        settled, force, _ = environment.sample()
        settled_rmse = float(np.sqrt(np.mean(((settled - target) / D2R) ** 2)))
        result.update(post_hold_clearance_mm=setup.guard.thumb_clear(settled) * 1000,
                      post_hold_rmse_deg=settled_rmse)
        if setup.guard.pen(settled) > 1e-7 or np.abs(force).max() > FORCE_STOP_G:
            result["status"] = "stopped: failed the post-hold clearance or force check"
        elif settled_rmse >= 2:
            result["status"] = "stopped: post-hold joint RMSE was above 2°"
    if environment.contacts:
        result["status"] = "stopped: MuJoCo reported contact in the rehearsal"
    (result_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if mode == "physical" and result["status"] == "complete":
        return_to_open(setup, environment)
    return result


def benchmark(setup, environment, output, mode, library, resume=False, controllers=CONTROLLERS):
    summary = output / f"{mode}_summary.json"
    report = dict(mode=mode, config=setup.config(), feedback_policy=FEEDBACK_POLICY,
                  controllers=list(controllers), targets=library, gestures=[], passed=False)
    if resume:
        report = json.loads(summary.read_text())
        report.pop("stop_reason", None)
    by_name = {group["name"]: group for group in report["gestures"]}
    try:
        for goal in library:
            index = goal["number"] - 1
            offset = index % len(controllers)
            order = controllers[offset:] + controllers[:offset]
            folder = output / f"gesture_{goal['number']:02d}_{goal['name']}"
            folder.mkdir(parents=True, exist_ok=True)
            group = by_name.get(goal["name"])
            if group is None:
                group = dict(goal, order=order, controllers={})
                report["gestures"].append(group)
            if len(group["controllers"]) == len(controllers):
                continue
            try:
                starts = [run["measured_start_deg"] for run in group["controllers"].values()]
                for name in order:
                    if name in group["controllers"]:
                        continue
                    print(f"{mode} | {goal['number']:02d} {goal['label']} | {NAMES[name]}", flush=True)
                    run = run_one(setup, environment, folder, mode, goal, name)
                    group["controllers"][name] = run
                    starts.append(run["measured_start_deg"])
                    gap = float(np.ptp(starts, axis=0).max())
                    group["max_start_difference_deg"] = gap
                    print(f"  {run['status']}; final {run.get('final_rmse_deg', float('nan')):.3f}°; starts {gap:.3f}° apart", flush=True)
                    if mode == "physical" and (run["status"] != "complete" or gap > 2):
                        raise RuntimeError(f"{goal['label']} | {NAMES[name]} did not pass all benchmark checks")
            finally:
                plot_gesture(folder, mode, group)
                summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        report["coverage_complete"] = len(report["gestures"]) == len(library) and all(
            len(g["controllers"]) == len(controllers) for g in report["gestures"]
        )
        report["passed"] = report["coverage_complete"] and all(
            g["max_start_difference_deg"] <= 2 and len(g["controllers"]) == len(controllers)
            and all(r["status"] == "complete" for r in g["controllers"].values()) for g in report["gestures"]
        )
    except (RuntimeError, OSError) as error:
        report["stop_reason"] = str(error)
        raise
    finally:
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise RuntimeError(f"Some {mode} cases did not pass. See {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--port")
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--rehearsal", type=Path)
    parser.add_argument("--output", type=Path, default=STEP)
    parser.add_argument("--resume", action="store_true", help="Keep recorded passes and stops and run the remaining cases")
    parser.add_argument("--feedback-only", action="store_true", help="Run CEM-MPC and the full stack")
    args = parser.parse_args()
    if args.port and (not args.at_bench or args.rehearsal is None):
        parser.error("physical motion requires --at-bench and a passing --rehearsal summary")
    torch.set_num_threads(1)
    setup = Setup()
    library = choices(setup)
    controllers = CONTROLLERS[1:] if args.feedback_only else CONTROLLERS
    mode = "mujoco" if args.simulate else "physical"
    output = args.output.resolve()
    if args.resume:
        saved = json.loads((output / f"{mode}_summary.json").read_text())
        if (saved["mode"] != mode or saved["targets"] != library or saved["config"] != setup.config()
                or saved.get("feedback_policy") != FEEDBACK_POLICY or saved.get("controllers") != list(controllers)):
            parser.error("the saved run has different controllers, feedback policy, targets, model, or limits")
    elif list(output.glob(f"gesture_*/experiment_results/{mode}")):
        parser.error(f"{mode} results already exist under {output}; specify a fresh --output")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Step 8 {mode} results: {output}", flush=True)
    if args.simulate:
        benchmark(setup, Simulation(setup), output, mode, library, resume=args.resume, controllers=controllers)
    else:
        rehearsal = json.loads(args.rehearsal.read_text())
        if (rehearsal["mode"] != "mujoco" or not rehearsal["passed"] or rehearsal["targets"] != library
                or rehearsal["config"] != setup.config() or rehearsal.get("feedback_policy") != FEEDBACK_POLICY
                or not set(controllers).issubset(rehearsal.get("controllers", ()))):
            raise RuntimeError("rehearsal must pass with the same controllers, feedback policy, starts, targets, model, and limits")
        with RealHand(args.port, sigma=setup.sigma, force_set=FORCE_SETTING_G,
                      servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
            if setup.guard.pen(hand.read_p()) > 1e-7:
                raise RuntimeError("initial pose missed the clearance margin")
            hand.arm()
            environment = Hardware(setup, hand)
            return_to_open(setup, environment)
            hand.arm()  # Take the shared tared-force reference at near open.
            benchmark(setup, environment, output, mode, library, resume=args.resume, controllers=controllers)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
