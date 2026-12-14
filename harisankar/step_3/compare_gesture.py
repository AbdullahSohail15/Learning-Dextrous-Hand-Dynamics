"""Step 3: compare CEM-MPC using the R1 right-hand model in a model rollout and on the RH56E2."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent))
from rh56_cem_gesture import CONTROL_DT, D2R, InspireKin, RealGestures, RealHand, ServoMap
from inspire_dynamics.control import CEM, ModelStep

RUN = STEP.parent / "step_2/runs/right_hand_20261208_123213_067458/20261208_123214"
JOINTS = ("Thumb rotation", "Thumb bend", "Index", "Middle", "Ring", "Little")
BLUE, ORANGE, GREEN = "#17659b", "#bf5929", "#278268"


def angles_tensor(angles):
    return torch.tensor(angles, dtype=torch.float32)


def screen_cem_command(current, proposed, geometry, mapping=None, *, limit_m=None):
    allowed = max(0.0005, geometry.pen(current) + 0.0001) if limit_m is None else limit_m
    for scale in (1.0, 0.5, 0.25, 0.0):
        command = current + scale * (proposed - current)
        if mapping is not None:
            command = mapping.p_of_raw_hw(mapping.raw_hw_of_p(command))
        if geometry.line_pen(current, command) <= allowed:
            return command, scale < 1
    raise RuntimeError("no clearance-checked command")


def run_controller(start, waypoints, predict, geometry, lo, hi, mapping, advance, real=False):
    ctrl = CEM(predict, lo / D2R, hi / D2R, seed=0)
    pose = np.asarray(start) / D2R
    speed = np.zeros(6)
    prev = angles_tensor(pose)[None]
    rows = []
    state = "complete"
    adjusted = 0
    for waypoint in waypoints:
        goal = angles_tensor(waypoint / D2R)[None]
        for step in range(160):
            current = pose * D2R
            if step % 3 == 0:
                u = ctrl.plan(angles_tensor(np.r_[pose, speed])[None], prev, goal)
            command_rad = u[0, step % 3].numpy() * D2R
            try:
                command, scaled = screen_cem_command(current, command_rad, geometry, mapping)
            except RuntimeError as error:
                state = f"stopped: {error}"
                break
            adjusted += int(scaled)
            try:
                measured, force, stamp = advance(command)
            except (RuntimeError, OSError) as error:
                state = f"stopped: {error}"
                break
            measured = np.asarray(measured) / D2R
            # RealHand returns the sample taken before transmitting this row's command.
            rows.append((stamp, measured, command / D2R, force))
            if real and np.abs(force).max() > 250:
                state = "stopped: force threshold"
                break
            speed, pose = (measured - pose) / CONTROL_DT, measured
            prev = angles_tensor(command / D2R)[None]
            if np.max(np.abs(pose - goal.numpy()[0])) < 2:
                break
        else:
            state = "stopped: waypoint timeout"
        if state != "complete":
            break
    return rows, state, adjusted


def save_run(folder, rows, status, adjusted, start, goal, metadata):
    if not rows:
        raise RuntimeError(status)
    time_s, angle, command, force = map(np.asarray, zip(*rows))
    time_s -= time_s[0]
    goal_deg = goal / D2R
    error = np.sqrt(np.mean((angle - goal_deg) ** 2, axis=1))
    below = np.flatnonzero(error < 2)
    metrics = dict(metadata, status=status, final_rmse_deg=float(error[-1]),
                   time_to_2_deg_s=float(time_s[below[0]]) if below.size else None,
                   peak_tared_force_g=float(np.abs(force).max()) if metadata["mode"] == "real_robot" else None,
                   adjusted_commands=adjusted, ticks=len(time_s))
    np.savez_compressed(folder / "trace.npz", time_s=time_s, joint_deg=angle,
                        command_deg=command, goal_deg=goal_deg,
                        initial_deg=np.asarray(start) / D2R, force_g=force, rmse_deg=error)
    (folder / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(folder.name, json.dumps(metrics), flush=True)
    return time_s, angle, command, error


def joint_plot(path, title, traces, goal=None):
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}):
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, layout="constrained")
        for i, ax in enumerate(axes.flat):
            for t, y, label, color, style in traces:
                ax.plot(t, y[:, i], style, label=label, color=color, linewidth=1.65)
            if goal is not None:
                ax.axhline(goal[i], color="#5c6573", linewidth=1, linestyle=":", label="Goal")
            ax.set_title(JOINTS[i], loc="left")
            ax.grid(alpha=0.2)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.supxlabel("Time (s)")
        fig.supylabel("Model joint angle (deg)")
        fig.suptitle(title, x=0.08, ha="left", fontsize=16, fontweight="bold")
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)


def comparison_plot(path, sim, real):
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    ax.plot(sim[0], sim[3], color=BLUE, label="Learned-model simulation", linewidth=2)
    ax.plot(real[0], real[3], color=ORANGE, label="Physical right hand", linewidth=2)
    ax.axhline(2, linestyle=":", color="#5c6573", label="2° success threshold")
    ax.set(xlabel="Time (s)", ylabel="Joint RMSE to goal (deg)", title="Open gesture tracking error")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def prediction_plot(path, t, measured, predicted, goal):
    joint_plot(path, "Nominal 50 ms prediction vs next physical sample",
               [(t[1:], predicted, "Predicted (50 ms model)", BLUE, "--"),
                (t, measured, "Measured response", ORANGE, "-")], goal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Physical serial port, also used to read the paired starting pose")
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--simulation-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Separate folder for this run's plots and traces")
    parser.add_argument("--start-from-trace", type=Path,
                        help="Use CEM-MPC to prepare the starting pose saved in this trace")
    args = parser.parse_args()
    if not args.simulation_only and not args.at_bench:
        parser.error("physical motion requires --at-bench")
    if args.start_from_trace and (args.simulation_only or args.output is None):
        parser.error("--start-from-trace requires a physical run and a separate --output folder")
    output = args.output or STEP
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
        for name in ("simulation", "real_robot", "comparison"):
            (output / name).mkdir()
    torch.set_num_threads(1)
    fit = torch.load(RUN / "fits.pt", weights_only=True, map_location="cpu")
    r0 = RUN / "calibration_used.json"
    kin = InspireKin("cpu")
    mapping = ServoMap(kin.hi.numpy(), r0)
    lower, upper = mapping.p_limits()
    lo, hi = kin.lo.maximum(angles_tensor(lower)), kin.hi.minimum(angles_tensor(upper))
    geometry = RealGestures(kin, lo.numpy(), hi.numpy())
    goal = geometry.goal["open"]
    predictor = ModelStep(fit["fits"]["CL"][-1]["theta"], lo, hi)
    model_metadata = dict(gesture="open", model=str(RUN / "fits.pt"), variant="CL",
                          command_delay_fitted=False, servo_speed_setting=fit["sigma"])

    with RealHand(args.port, sigma=fit["sigma"], force_set=200, servo_map=r0,
                  hi=kin.hi.numpy()) as hand:
        def real_step(target):
            measured, force = hand.advance(target)
            if not hand.last_step_ok:
                raise RuntimeError("serial reply missed")
            return measured, force, hand.timing[-1][0]

        start = hand.read_p()
        faults = hand.hand.read("ERROR")
        if any(faults):
            raise RuntimeError(f"Physical preflight faults: {faults}")
        if args.start_from_trace:
            with np.load(args.start_from_trace, allow_pickle=False) as trace:
                requested_start = np.radians(trace["initial_deg"])
            preparation = geometry.path(start, requested_start)
            if not preparation:
                raise RuntimeError("No clearance-checked route to the previous starting pose")
            preparation_rows, preparation_status, _ = run_controller(
                hand.arm(), preparation, predictor, geometry, lo, hi, mapping, real_step, real=True
            )
            if preparation_status == "stopped: force threshold":
                hand.retreat()
            if preparation_status != "complete":
                raise RuntimeError(f"Could not prepare the starting pose: {preparation_status}")
            start = hand.hold()
            reset_error = float(np.max(np.abs(start - requested_start)) / D2R)
            if reset_error >= 2:
                raise RuntimeError(f"Prepared pose is {reset_error:.2f}° from the previous start")
            model_metadata["max_error_vs_previous_start_deg"] = reset_error
            model_metadata["preparation_ticks"] = len(preparation_rows)
            print(f"Prepared the previous start within {reset_error:.2f}° per joint", flush=True)
        waypoints = geometry.path(start, goal)
        if not waypoints:
            raise RuntimeError("No clearance-checked route for Open")
        simulated_state = angles_tensor(np.r_[start / D2R, np.zeros(6)])[None]
        simulated_tick = 0

        def sim_step(target):
            nonlocal simulated_state, simulated_tick
            stamp = simulated_tick * CONTROL_DT
            actual = simulated_state[0, :6].numpy() * D2R
            simulated_state = predictor(simulated_state, angles_tensor(target / D2R)[None])
            simulated_tick += 1
            return actual, np.zeros(6), stamp

        rows, status, adjusted = run_controller(
            start, waypoints, predictor, geometry, lo, hi, mapping, sim_step
        )
        sim_dir = output / "simulation"
        sim = save_run(sim_dir, rows, status, adjusted, start, goal,
                       dict(model_metadata, mode="simulation", plant="learned_model_rollout"))
        joint_plot(sim_dir / "joint_tracking.png", "Learned-model simulation | Open gesture",
                   [(sim[0], sim[1], "Simulated response", BLUE, "-"),
                    (sim[0], sim[2], "CEM-MPC command", GREEN, "--")], goal / D2R)
        if status != "complete" or sim[3][-1] >= 2:
            raise RuntimeError(f"Simulation did not pass. {status}; final error {sim[3][-1]:.2f}°")
        if args.simulation_only:
            return

        if np.max(np.abs(hand.read_p() - start)) / D2R > 1:
            raise RuntimeError("Physical start pose moved after the paired simulation")
        initial = hand.read_p() if hand.armed else hand.arm()
        hand.t_next = None
        real_plan = geometry.path(initial, goal)
        if not real_plan:
            raise RuntimeError("No clearance-checked physical route after arming")
        if np.max(np.abs(initial - start)) / D2R > 1:
            raise RuntimeError("Physical start pose moved while arming")

        rows, status, adjusted = run_controller(
            initial, real_plan, predictor, geometry, lo, hi, mapping, real_step, real=True
        )
        if status == "stopped: force threshold":
            hand.retreat()

    real_dir = output / "real_robot"
    real = save_run(real_dir, rows, status, adjusted, initial, goal, dict(model_metadata, mode="real_robot"))
    joint_plot(real_dir / "joint_tracking.png", "Physical Inspire right hand | Open gesture",
               [(real[0], real[1], "Measured response", ORANGE, "-"),
                (real[0], real[2], "CEM-MPC command", GREEN, "--")], goal / D2R)
    comparison = output / "comparison"
    joint_plot(comparison / "sim_vs_real_joint_angles.png", "Simulated vs physical hand | Joint angles",
               [(sim[0], sim[1], "Model simulation", BLUE, "-"),
                (real[0], real[1], "Physical right hand", ORANGE, "-")], goal / D2R)
    comparison_plot(comparison / "sim_vs_real_tracking_error.png", sim, real)
    # Compare a nominal model tick with the next measurement, whose timing can vary.
    velocities = np.vstack([np.zeros(6), np.diff(real[1], axis=0) / CONTROL_DT])
    predicted = predictor(angles_tensor(np.c_[real[1][:-1], velocities[:-1]]),
                          angles_tensor(real[2][:-1]))[:, :6].numpy()
    prediction_error = float(np.sqrt(np.mean((predicted - real[1][1:]) ** 2)))
    prediction_plot(comparison / "prediction_vs_real.png", real[0], real[1], predicted, goal / D2R)
    (comparison / "results.json").write_text(json.dumps(dict(
        gesture="open", simulation_final_rmse_deg=float(sim[3][-1]),
        real_final_rmse_deg=float(real[3][-1]), real_status=status,
        model_one_step_prediction_rmse_deg=prediction_error,
        model_prediction_step_s=CONTROL_DT,
        physical_median_sample_interval_s=float(np.median(np.diff(real[0]))),
        physical_p95_sample_interval_s=float(np.percentile(np.diff(real[0]), 95)),
    ), indent=2) + "\n")
    print(f"Nominal-step prediction vs. next physical sample RMSE: {prediction_error:.3f}°", flush=True)
    if status != "complete":
        raise RuntimeError(status)


if __name__ == "__main__":
    main()
