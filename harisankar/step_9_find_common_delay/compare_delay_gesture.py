"""Compare two CEM-MPC models on one matched Step 8 gesture."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from fit_delay_models import STEP, WEIGHTS

sys.path[:0] = [str(STEP.parent / part) for part in ("step_8", "step_7")]
from benchmark_gestures import choices
from compare_three_controllers import (
    D2R, FORCE_SETTING_G, FORCE_STOP_G, HW_OF_SERVO, SETTLE_S,
    Hardware, RealHand, Setup, Simulation, joint_plot, safe_command,
)
from compare_gesture import JOINTS
from inspire_dynamics import control_ext as cx, servo_model as sm, servo_model_ext as ext

DT = ext.DT
LABELS = {"without_delay": "Without delay", "with_delay": "With delay"}
COLORS = {"without_delay": "#b65427", "with_delay": "#17659b"}


class TimedHardware(Hardware):
    """Log host-side poll and write/ack intervals for the scored gesture."""

    def __init__(self, setup, hand, step_8_bench=False):
        super().__init__(setup, hand)
        self.step_8_bench = step_8_bench

    def ready(self, target=None):
        pose = super().ready(target)
        self.tick = 0
        self.force = np.zeros(6)
        return pose

    def sample(self):
        wait = self.time_next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        start = time.monotonic()
        pose = self.hand.read_p()
        self.read_interval = (start, time.monotonic())
        self.time_next = start + DT
        if self.step_8_bench or self.tick % 2 == 0:
            self.force = np.asarray(self.hand.hand.read("FORCE_ACT"))[HW_OF_SERVO] - self.hand.force_tare
        if self.step_8_bench or self.tick % 10 == 0:
            faults = self.hand.hand.read("ERROR")
            if any(faults):
                raise RuntimeError(f"Actuator fault bytes {faults}")
        self.tick += 1
        self.pose = pose
        return pose, self.force, sum(self.read_interval) / 2

    def send(self, proposed, force):
        command, scaled = safe_command(self.setup, self.pose, proposed, force)
        raw = self.setup.mapping.raw_hw_of_p(command)
        start = time.monotonic()
        self.hand.hand.write("ANGLE_SET", raw)
        self.write_interval = (start, time.monotonic())
        return command, scaled


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


def run_gesture(env, setup, model, start, goal, rows):
    control = cx.CEM(model, setup.lo / D2R, setup.hi / D2R, seed=0)
    previous = tensor(start / D2R)
    hist = [previous.clone() for _ in range(ext.KD)]
    initial = previous.numpy().copy()
    target = tensor(goal[None] / D2R)
    hold_start = None
    plan_index = 3
    for _ in range(200):
        pose, force, stamp = env.sample()
        measured = pose / D2R
        read = getattr(env, "read_interval", (np.nan, np.nan))
        peak_force = np.abs(force).max()
        if peak_force > FORCE_STOP_G or setup.guard.pen(pose) > 1e-7:
            rows.append((stamp, measured, previous.numpy(), force, read, (np.nan, np.nan)))
            if peak_force > FORCE_STOP_G:
                raise RuntimeError(f"Tared force {peak_force:.1f} g exceeded the {FORCE_STOP_G} g stop threshold")
            raise RuntimeError("Measured pose crossed the gesture clearance limit")
        if not rows and np.max(np.abs(initial - measured)) >= 2:
            raise RuntimeError("Gesture start is more than 2° from the prepared pose")
        if np.sqrt(np.mean((measured - target.numpy()[0]) ** 2)) < 2:
            if hold_start is None:
                hold_start = stamp
            proposed = goal
        else:
            if hold_start is not None:
                control.mean = None
                plan_index = 3
            hold_start = None
            if not rows or plan_index == 3:
                speed = np.zeros(6) if not rows else (measured - rows[-1][1]) / (stamp - rows[-1][0])
                state = torch.cat([tensor(measured), tensor(speed), *hist])[None]
                commands = control.plan(state, previous[None], target)[0]
                plan_index = 0
            proposed = commands[plan_index].numpy() * D2R
            plan_index += 1
        command, _ = env.send(proposed, force)
        previous = tensor(command / D2R)
        hist = [*hist[1:], previous]
        write = getattr(env, "write_interval", (np.nan, np.nan))
        rows.append((stamp, measured, command / D2R, force, read, write))
        if hold_start is not None and stamp - hold_start >= SETTLE_S:
            return float(hold_start - rows[0][0])
    raise RuntimeError("Gesture timed out")


@torch.no_grad()
def predict_windows(model, t, measured, commands, horizon_s=None):
    """Score on observed timestamps using the reference 120 Hz servo integrator."""
    starts = np.flatnonzero((t >= ext.KD * DT - 1e-8) & (np.arange(len(t)) < len(t) - 1))
    ends = starts + 1
    if horizon_s is not None:
        starts = starts[t[starts] + horizon_s <= t[-1] + 1e-8]
        ends = np.searchsorted(t, t[starts] + horizon_s + 1e-8, side="right") - 1
        starts, ends = starts[ends > starts], ends[ends > starts]
    final = np.full_like(measured, np.nan)
    if not len(starts):
        return {"windows": 0, "median_window_mae_deg": None, "rmse_deg": None}, final

    relative_ends = t[ends] - t[starts]
    substeps = int(np.ceil(relative_ends.max() / sm.H))
    right_edges = t[starts, None] + sm.H * np.arange(1, substeps + 1)
    # In Step 2 the command timestamp was approximated by the tick start. The
    # fitted delay already includes that convention, so do not shift it again.
    active_at = t + model.delay.item()
    blend = np.clip((right_edges[..., None] - active_at[1:]) / sm.H, 0, 1)
    targets = tensor((commands[0] + blend @ np.diff(commands, axis=0)) * D2R)
    targets = targets.clamp(model.lo, model.hi)
    pose = tensor(measured[starts] * D2R)[None]
    speed = tensor((measured[starts] - measured[starts - 1]) * D2R /
                   (t[starts] - t[starts - 1])[:, None])[None]
    states = [pose[0]]
    for command in targets.unbind(1):
        pose, speed = sm.substep(model.th[..., :7], pose, speed, command[None], model.lo, model.hi)
        states.append(pose[0])
    predicted = torch.stack(states, dim=1).numpy() / D2R
    errors = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        samples = np.arange(start + 1, end + 1)
        grid = sm.H * np.arange(substeps + 1)
        matched = np.column_stack([np.interp(t[samples] - t[start], grid, p) for p in predicted[i].T])
        errors.append(matched - measured[samples])
        final[end] = matched[-1]
    return {
        "windows": len(starts),
        "median_window_mae_deg": float(np.median([np.abs(error).mean() for error in errors])),
        "rmse_deg": float(np.sqrt(np.mean(np.concatenate(errors) ** 2))),
    }, final


def onset(measured, commands, read, write, goal):
    """Bracket the first detectable response of the largest-moving joint."""
    joint = int(np.argmax(np.abs(goal - measured[0])))
    direction = np.sign(goal[joint] - measured[0, joint])
    position = direction * (measured[:, joint] - measured[0, joint])
    changed = np.flatnonzero(direction * (commands[:, joint] - measured[0, joint]) > 0.1)
    moved = position >= 0.3
    detected = np.flatnonzero(moved[:-1] & moved[1:] & ~np.r_[False, moved[:-2]])
    if not len(changed) or not len(detected) or int(detected[0]) <= int(changed[0]):
        return None
    command, sample = int(changed[0]), int(detected[0])
    return {
        "joint_index": joint,
        "joint": JOINTS[joint],
        "command_sample": command,
        "first_detected_sample": sample,
        "detection_deg": 0.3,
        "earliest_ms": max(0.0, float(1000 * (read[sample - 1, 0] - write[command, 1]))),
        "latest_ms": float(1000 * (read[sample, 1] - write[command, 0])),
        "targets_written_before_detection": sample - command,
    }


def store_trial(folder, label, models, rows, goal, status, settle, gesture):
    out = {"status": status, "samples": len(rows)}
    if not rows:
        return out
    t, measured, commands, force, read, write = (np.asarray(v) for v in zip(*rows))
    clock_origin = t[0]
    t = t - clock_origin
    read = read - clock_origin
    write = write - clock_origin
    goal = goal / D2R
    error = np.sqrt(np.mean((measured - goal) ** 2, axis=1))
    tail = measured[t >= settle] if settle is not None else None
    settled_variation = None if tail is None else np.ptp(tail, axis=0)
    out.update(final_goal_rmse_deg=float(error[-1]), settle_s=settle,
               settled_peak_to_peak_deg=None if tail is None else float(settled_variation.max()),
               settled_peak_to_peak_per_joint_deg=None if tail is None else settled_variation.tolist(),
               period_median_ms=float(1000 * np.median(np.diff(t))) if len(t) > 1 else None,
               peak_tared_force_g=float(np.abs(force).max()),
               onset=onset(measured, commands, read, write, goal)
               if len(t) >= 3 and np.isfinite(write[:-1]).all() else None)
    preds, out["prediction"] = {}, {}
    for name, model in models.items():
        one, _ = predict_windows(model, t, measured, commands)
        horizon, preds[name] = predict_windows(model, t, measured, commands, 0.6)
        out["prediction"][name] = {"one_step": one, "horizon_0_6_s": horizon}
    np.savez_compressed(folder / f"{label}.npz", time_s=t, measured_deg=measured,
                        command_deg=commands, force_g=force, read_interval_s=read,
                        write_ack_interval_s=write, goal_deg=goal, **preds)
    traces = [(t, measured, "Measured", "#26282a", "-")] + [
        (t, preds[name], LABELS[name], COLORS[name], "--") for name in models
    ]
    joint_plot(folder / f"{label}_prediction.png",
               f"{gesture} | {LABELS[label]} controller | 0.6 s predictions", traces, goal)
    return out


def compare(env, setup, models, start, goal, folder, config):
    report = dict(config, trials={}, passed=False)
    actual_starts = []
    summary = folder / "summary.json"
    try:
        for label, model in models.items():
            prepared = env.ready(start)
            actual_starts.append(prepared)
            if np.ptp(actual_starts, axis=0).max() / D2R >= 2:
                raise RuntimeError("Prepared starts differed by 2° or more")
            rows, settle, status = [], None, "complete"
            print(f"{config['gesture']} | {LABELS[label]}", flush=True)
            try:
                settle = run_gesture(env, setup, model, prepared, goal, rows)
                if env.contacts:
                    raise RuntimeError(f"Rehearsal had {env.contacts} contact substeps")
            except (RuntimeError, OSError) as error:
                status = f"stopped: {error}"
                raise
            finally:
                report["trials"][label] = store_trial(folder, label, models, rows, goal, status, settle,
                                                      config["gesture"])
        traces = []
        for label in models:
            with np.load(folder / f"{label}.npz", allow_pickle=False) as trace:
                traces.append((trace["time_s"], trace["measured_deg"], LABELS[label], COLORS[label], "-"))
        joint_plot(folder / "measured_comparison.png", f"{config['gesture']} | Measured motion", traces, goal / D2R)
        report["passed"] = True
    except Exception as error:
        report["stop_reason"] = str(error)
        raise
    finally:
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Summary: {summary}", flush=True)


def replay(folder, models, path, config):
    with np.load(path, allow_pickle=False) as trace:
        t, pose, command, force, goal = (trace[key] for key in (
            "time_s", "joint_deg", "command_deg", "force_g", "goal_deg"))
    empty = np.full((len(t), 2), np.nan)
    rows = list(zip(t, pose, command, force, empty, empty))
    model_config = {k: v for k, v in config.items() if k not in {"start_raw", "target_raw"}}
    report = dict(model_config, mode="archived_physical", source=str(path.resolve()),
                  measured_start_deg=pose[0].tolist(), target_deg=goal.tolist(),
                  note="Both predictions use the same physical CEM-MPC command stream from Step 6, which used the Step 2 CL controller.")
    report["trial"] = store_trial(folder, "without_delay", models, rows, goal * D2R, "replayed", None, config["gesture"])
    summary = folder / "summary.json"
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Summary: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--port", type=Path)
    mode.add_argument("--replay", type=Path, help="Score both models on the same Step 6 physical Point trace")
    parser.add_argument("--gesture", default="point", choices=("point", "thumbs_up"))
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--step-8-bench", action="store_true", help="Use the Step 8 hardware bench protocol")
    parser.add_argument("--rehearsal", type=Path)
    args = parser.parse_args()
    if args.port and (not args.at_bench or args.rehearsal is None):
        parser.error("Physical mode requires --at-bench and a passing --rehearsal summary")
    if args.port and not args.port.exists():
        parser.error(f"Serial port absent: {args.port}")
    if args.replay and args.gesture != "point":
        parser.error("The Step 6 archive contains Open → Point; use --simulate or --port for Thumbs Up")
    torch.set_num_threads(1)
    fit = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    setup = Setup()
    if fit["sigma"] != setup.sigma:
        raise RuntimeError("Fitted speed setting differs from the controller speed")
    case = next(case for case in choices(setup) if case["name"] == args.gesture)
    start = setup.mapping.p_of_raw_hw(case["start_raw"])
    goal = setup.mapping.p_of_raw_hw(case["target_raw"])
    if setup.planner_geometry.line_pen(start, goal) > 1e-7:
        raise RuntimeError(f"{case['label']} failed the planned clearance check")
    models = {name: cx.ModelStepExt(fit["variants"][name]["theta"], fit["variants"][name]["delay"],
                                    setup.lo, setup.hi, fit["variants"][name]["switches"])
              for name in LABELS}
    config = {"gesture": f"Open → {case['label']}", "fit_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
              "calibration_sha256": hashlib.sha256(setup.calibration.read_bytes()).hexdigest(),
              "start_raw": case["start_raw"], "target_raw": case["target_raw"], "sigma": setup.sigma,
              "nominal_period_ms": 1000 * DT,
              "delays_ms": {name: model.delay.item() * 1000 for name, model in models.items()}}
    kind = "mujoco" if args.simulate else "archived_physical" if args.replay else "physical"
    folder = STEP / "runs" / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    if args.simulate:
        compare(Simulation(setup), setup, models, start, goal, folder, dict(config, mode=kind))
        return
    if args.replay:
        replay(folder, models, args.replay, config)
        return
    rehearsal = json.loads(args.rehearsal.read_text())
    if (rehearsal.get("mode") != "mujoco" or rehearsal.get("passed") is not True
            or any(rehearsal.get(key) != value for key, value in config.items())):
        raise RuntimeError("Physical run requires a passing rehearsal with matching models and targets")
    with RealHand(str(args.port), sigma=setup.sigma, force_set=FORCE_SETTING_G,
                  servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
        faults = hand.hand.read("ERROR")
        temperatures = None if args.step_8_bench else hand.hand.read("TEMP")
        start_clearance_ok = setup.guard.pen(hand.read_p()) <= 1e-7
        protocol = "Step 8" if args.step_8_bench else "Step 9"
        metadata = dict(config, mode=kind, bench_protocol=protocol, faults=faults,
                        preflight_temperature_bytes=temperatures, start_clearance_ok=start_clearance_ok)
        if (any(faults) or not start_clearance_ok
                or (temperatures is not None and any(not 0 <= value <= 100 for value in temperatures))):
            summary = folder / "summary.json"
            summary.write_text(json.dumps(dict(metadata, status="stopped before arming"),
                                          indent=2, allow_nan=False) + "\n")
            raise RuntimeError(f"Preflight stopped before arming. See {summary}")
        hand.arm()
        environment = TimedHardware(setup, hand, args.step_8_bench)
        if args.step_8_bench:
            environment.ready()
            hand.arm()
        compare(environment, setup, models, start, goal, folder, metadata)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
