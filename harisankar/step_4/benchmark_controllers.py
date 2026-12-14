"""Step 4: compare direct joint targets and learned-model CEM-MPC on the right RH56E2."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys
import time

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "step_3"))
from compare_gesture import (
    BLUE, GREEN, ORANGE, D2R, RUN, InspireKin, ModelStep, RealGestures, RealHand,
    ServoMap, angles_tensor, joint_plot, np, plt, run_controller, save_run, torch,
)

GESTURES = ("open", "thumbs_up", "point")
CONTROLLERS = ("direct", "cem_mpc")
NAMES = {"direct": "Direct control", "cem_mpc": "CEM-MPC"}
COLORS = {"direct": ORANGE, "cem_mpc": BLUE}


def direct_control(start, waypoints, geometry, mapping, advance, settle_samples=1):
    """Send each screened waypoint unchanged and wait for measured feedback."""
    rows = []
    for target in waypoints:
        command = mapping.p_of_raw_hw(mapping.raw_hw_of_p(target))
        permitted = max(0.0005, geometry.pen(start) + 0.0001)
        if geometry.line_pen(start, command) > permitted:
            return rows, "stopped: direct command failed clearance check", 0
        deadline = time.monotonic() + 10
        settled = 0
        while time.monotonic() < deadline:
            try:
                measured, force, stamp = advance(command)
            except (RuntimeError, OSError) as error:
                return rows, f"stopped: {error}", 0
            rows.append((stamp, measured / D2R, command / D2R, force))
            if np.abs(force).max() > 250:
                return rows, "stopped: force threshold", 0
            if geometry.pen(measured) > permitted + 0.001:
                return rows, "stopped: measured pose exceeded clearance tolerance", 0
            if np.max(np.abs(measured - target)) / D2R < 2:
                settled += 1
            else:
                settled = 0
            if settled >= settle_samples:
                start = measured
                break
        else:
            return rows, "stopped: waypoint timeout", 0
    return rows, "complete", 0


def error_plot(path, title, pair):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in CONTROLLERS:
        t, _, _, error = pair[name]["trace"]
        with np.load(pair[name]["folder"] / "trace.npz", allow_pickle=False) as stored:
            force = np.abs(stored["force_g"]).max(axis=1)
        axes[0].plot(t, error, color=COLORS[name], label=NAMES[name], linewidth=2)
        axes[1].plot(t, force, color=COLORS[name], label=NAMES[name], linewidth=2)
    axes[0].axhline(2, color="#5c6573", linestyle=":", label="2° threshold")
    axes[0].set(title="Tracking error", ylabel="Joint RMSE to goal (deg)")
    axes[1].set(title="Largest joint force reading", ylabel="Absolute tared reading (g)")
    for ax in axes:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle(title, fontweight="bold")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def overview_plot(path, results, group_key="gesture", title=None):
    metrics = (
        ("final_rmse_deg", "Final joint RMSE (°)"),
        ("time_to_2_deg_s", "Time to RMSE below 2° (s)"),
        ("peak_tared_force_g", "Peak tared force reading (g)"),
    )
    if all(pair["controllers"][name]["peak_tared_force_g"] is None
           for pair in results for name in CONTROLLERS):
        metrics = metrics[:2]
    groups = tuple(dict.fromkeys(pair[group_key] for pair in results))
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4.5), layout="constrained")
    for ax, (key, label) in zip(axes, metrics):
        for name, offset in zip(CONTROLLERS, (-0.17, 0.17)):
            for index, group in enumerate(groups):
                values = [pair["controllers"][name][key] for pair in results
                          if pair[group_key] == group]
                values = [value for value in values if value is not None]
                if not values:
                    continue
                position = x[index] + offset
                ax.bar(position, np.mean(values), width=0.31, color=COLORS[name],
                       alpha=0.8, label=NAMES[name] if index == 0 else "_nolegend_")
                ax.scatter(position + np.linspace(-0.045, 0.045, len(values)), values,
                           color="#252938", edgecolor="white", linewidth=0.7, s=25, zorder=3)
        ax.set_xticks(x, [group.replace("_", " ").title() for group in groups])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    mode = "Physical right RH56E2" if results[0]["controllers"]["direct"]["mode"] == "real_robot" else "Fake RH56E2"
    title = title or "Direct control and learned-model CEM-MPC"
    fig.suptitle(f"{mode} | {title}\nBars show means and dots show individual trials",
                 fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main(*, step_dir=STEP, make_cases=None, description=__doc__, default_repeats=2):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port")
    mode.add_argument("--fake", action="store_true")
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=default_repeats)
    args = parser.parse_args()
    if args.port and not args.at_bench:
        parser.error("physical mode requires --at-bench")

    torch.set_num_threads(1)
    fit = torch.load(RUN / "fits.pt", map_location="cpu", weights_only=True)
    calibration = RUN / "calibration_used.json"
    kin = InspireKin("cpu")
    mapping = ServoMap(kin.hi.numpy(), calibration)
    lower, upper = mapping.p_limits()
    lo = kin.lo.maximum(angles_tensor(lower))
    hi = kin.hi.minimum(angles_tensor(upper))
    geometry = RealGestures(kin, lo.numpy(), hi.numpy())
    predictor = ModelStep(fit["fits"]["CL"][-1]["theta"], lo, hi)
    compare_starts = make_cases is not None
    if compare_starts:
        cases = make_cases(geometry)
    else:
        with np.load(STEP.parent / "step_3/real_robot/trace.npz", allow_pickle=False) as trace:
            curled_start = np.radians(trace["initial_deg"])
        cases = [(gesture, gesture, curled_start if gesture == "open" else geometry.goal["open"])
                 for gesture in GESTURES]

    kind = "fake" if args.fake else "physical"
    output = step_dir / "runs" / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    results = []
    with ExitStack() as stack:
        port = args.port
        if args.fake:
            from inspire_rh56e2_driver.fake_hand import FakeHand
            fake = FakeHand(1).start()
            stack.callback(fake.stop)
            port = fake.port
        hand = stack.enter_context(RealHand(port, sigma=fit["sigma"], force_set=200,
                                            servo_map=calibration, hi=kin.hi.numpy()))
        hand.read_p()
        hand.arm()
        output.mkdir(parents=True)
        print(f"{step_dir.name.replace('_', ' ').title()} results: {output}", flush=True)

        def advance(command):
            measured, force = hand.advance(command)
            if not hand.last_step_ok:
                raise RuntimeError("serial reply missed")
            return measured, force, hand.timing[-1][0]

        def execute(controller, start, waypoints, *, settling=False):
            hand.t_next = None
            if controller == "direct":
                result = direct_control(start, waypoints, geometry, mapping, advance, 10 if settling else 1)
            else:
                def guarded_advance(command):
                    measured, force, stamp = advance(command)
                    if geometry.pen(measured) > measured_pen_limit:
                        raise RuntimeError("measured pose exceeded clearance tolerance")
                    return measured, force, stamp

                measured_pen_limit = max(0.0005, geometry.pen(start) + 0.0001) + 0.001
                result = run_controller(start, waypoints, predictor, geometry,
                                        lo, hi, mapping, guarded_advance if compare_starts else advance, real=True)
            if result[1] == "stopped: force threshold":
                hand.retreat()
            elif result[1] == "complete" and not settling:
                hand.hold()
            return result

        def prepare(preset):
            initial = hand.read_p()
            preparation = geometry.path(initial, preset)
            if not preparation:
                raise RuntimeError("No clearance-checked preparation route")
            controller = "direct" if compare_starts else "cem_mpc"
            rows, state, _ = execute(controller, initial, preparation, settling=compare_starts)
            if state != "complete":
                if rows:
                    final_error = float(np.max(np.abs(rows[-1][1] - preset / D2R)))
                    raise RuntimeError(f"Preparation {state}; last maximum joint error {final_error:.2f}°")
                raise RuntimeError(f"Preparation {state}")
            if not compare_starts:
                time.sleep(0.4)
            measured = hand.read_p()
            if compare_starts and np.max(np.abs(measured - preset)) / D2R >= 2:
                raise RuntimeError("Settled starting pose is over 2° from its preset")
            return measured

        if compare_starts:
            prepare(cases[0][2])
            hand.arm()  # Common force tare for every trial, measured at the first preset.

        for case_index, (label, gesture, preset) in enumerate(cases):
            target = geometry.goal[gesture]
            shared_route = geometry.path(preset, target) if compare_starts else None
            if compare_starts and not shared_route:
                raise RuntimeError(f"{label}: no clearance-checked route from preset")
            title = gesture.replace("_", " ").title()
            if compare_starts:
                title += f" from {label.replace('_', ' ')}"
            for repeat in range(1, args.repeats + 1):
                pair = {}
                starts = []
                first = repeat + (case_index if compare_starts else 0)
                order = CONTROLLERS if first % 2 else tuple(reversed(CONTROLLERS))
                for name in order:
                    pair_dir = output / label / f"trial_{repeat:02d}"
                    folder = pair_dir / name
                    folder.mkdir(parents=True)
                    print(f"{title}, trial {repeat}: preparing {NAMES[name]}", flush=True)
                    start = prepare(preset)
                    if compare_starts and starts and np.max(np.abs(start - starts[0])) / D2R > 2:
                        start = prepare(preset)
                        if np.max(np.abs(start - starts[0])) / D2R > 2:
                            raise RuntimeError(f"{label}: measured starts differ by more than 2°")
                    starts.append(start.copy())
                    route = shared_route if compare_starts else geometry.path(start, target)
                    if not route:
                        raise RuntimeError(f"{gesture}: no clearance-checked route from measured start")
                    if compare_starts and geometry.line_pen(start, route[0]) > 0.0005:
                        raise RuntimeError(f"{label}: measured start cannot follow the shared route")
                    rows, state, adjusted = execute(name, start, route)
                    metadata = dict(mode="real_robot" if args.port else "fake", gesture=gesture,
                                    controller=name, trial=repeat, sigma=int(fit["sigma"]),
                                    learned_model=str(RUN / "fits.pt") if name == "cem_mpc" else None)
                    if compare_starts:
                        metadata.update(start_condition=label, preset_deg=(preset / D2R).tolist(),
                                        waypoints_deg=(np.asarray(route) / D2R).tolist(),
                                        force_tare_g=hand.force_tare.tolist())
                    if rows:
                        run_trace = save_run(folder, rows, state, adjusted, start, target, metadata)
                        pair[name] = {"trace": run_trace, "folder": folder}
                        joint_plot(folder / "joint_tracking.png", f"{title} | {NAMES[name]}",
                                   [(run_trace[0], run_trace[1], "Measured", COLORS[name], "-"),
                                    (run_trace[0], run_trace[2], "Command", GREEN, "--")], target / D2R)
                    if state != "complete":
                        raise RuntimeError(f"{gesture}, {name}: {state}; partial data in {folder}")

                start_delta = float(np.max(np.abs(starts[0] - starts[1])) / D2R)
                comparison = pair_dir / "comparison"
                comparison.mkdir()
                trial_title = f"{title} | Trial {repeat}"
                joint_plot(comparison / "joint_angles.png", trial_title,
                           [(pair[name]["trace"][0], pair[name]["trace"][1], NAMES[name], COLORS[name], "-")
                            for name in CONTROLLERS], target / D2R)
                error_plot(comparison / "error_and_force.png", trial_title, pair)
                results.append({
                    "gesture": gesture, "trial": repeat, "order": order,
                    "start_max_difference_deg": start_delta,
                    "starts_matched_within_2_deg": start_delta <= 2,
                    "controllers": {
                        name: json.loads((pair[name]["folder"] / "results.json").read_text())
                        for name in CONTROLLERS
                    },
                })
                if compare_starts:
                    results[-1]["start_condition"] = label
                (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if compare_starts:
        overview_plot(output / "comparison_overview.png", results, "start_condition", "Point from two starting poses")
    else:
        overview_plot(output / "comparison_overview.png", results)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
