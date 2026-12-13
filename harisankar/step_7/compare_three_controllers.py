"""Compare three controllers on the same RH56E2 sequence in MuJoCo and on hardware."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path[:0] = [str(STEP.parent), str(STEP.parent / "step_6")]
from compare_sequence import RUN, SEQUENCE, TRANSITIONS, prepare, targets_for
from compare_gesture import D2R, InspireKin, ModelStep, RealGestures, RealHand, ServoMap, joint_plot, plt, screen_cem_command
from inspire_dynamics.real_hand import HW_OF_SERVO
from rh56_mujoco_benchmark import CONTROL_DT, C, MuJoCoHand, PathFollower

CONTROLLERS = ("direct", "cem_mpc", "full")
NAMES = dict(direct="Direct control", cem_mpc="CEM-MPC", full="Full stack")
COLORS = dict(direct="#b65427", cem_mpc="#17659b", full="#267859")
HARD_MARGIN_M = 0.008
PLAN_MARGIN_M = 0.010
TARGET_MARGIN_M = 0.014
SETTLE_S = 0.5
FORCE_SETTING_G = 200
FORCE_STOP_G = 250
TRIALS = 3
FEEDBACK_POLICY = "reference_bounded"


def follow_reference(proposed, previous, reference):
    """Bound each nominal command between the previous command and the current reference."""
    return proposed.clamp(torch.minimum(previous, reference), torch.maximum(previous, reference))


class MarginGeometry:
    """Make the thumb margin part of the collision model used by RRT and CBF."""

    def __init__(self, geometry):
        self.kin = geometry.kin
        self.offset = geometry.thumb_pair.float() * geometry.tm

    def depth(self, angles):
        return self.kin.depth(angles) + self.offset

    def penetration(self, angles):
        value = torch.as_tensor(angles, dtype=torch.float32)
        return self.depth(value.reshape(-1, 6)).clamp_min(0).amax(1).reshape(value.shape[:-1]).numpy()


class TransitionPlan:
    def __init__(self, name, setup, start, target, events, cem, seed, cem_projection=follow_reference):
        self.name = name
        self.goal = torch.tensor(target[None] / D2R, dtype=torch.float32)
        self.events = events
        self.age = 0
        self.index = 0
        self.last_progress_error = float("inf")
        self.setup = setup
        self.cem = cem
        self.cem_projection = cem_projection
        if name == "full":
            geometry = MarginGeometry(setup.planner_geometry)
            lo, hi = setup.lo / D2R, setup.hi / D2R
            self.rrt = C.make_rrt(geometry, lo.numpy(), hi.numpy(), seed=seed)
            self.tracker = C.ILQR(setup.predictor, lo, hi)
            self.cbf = C.CBF(geometry, setup.predictor, lo, hi)
            path = self.route(start[None] / D2R, 0, "initial")
            self.follower = PathFollower([path], self.goal.numpy(), lookahead=20.0)
        else:
            path = setup.planner_geometry.path(start, target)
            if not path:
                raise RuntimeError("no clearance-checked staged route")
            self.waypoints = torch.tensor(np.asarray(path) / D2R, dtype=torch.float32)

    def route(self, pose, tick, reason):
        paths, info = self.rrt.plan(pose, self.goal.numpy())
        path = paths[0]
        self.events.append(dict(kind="rrt", reason=reason, tick=tick, solved=bool(info["solved"][0]),
                                straight=bool(info["straight"][0]), planning_s=float(info["seconds"])))
        if path is None:
            raise RuntimeError("RRT-Connect failed to find a route")
        for a, b in zip(path[:-1], path[1:]):
            points = np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a) / 0.25)) + 2)
            if self.setup.guard.pen(points * D2R) > 1e-7:
                raise RuntimeError("sampled RRT route missed the 8 mm guard")
        return path

    def command(self, tick, state, previous):
        if self.name == "full":
            return self.full_command(tick, state, previous)
        ref = self.waypoints[self.index:self.index + 1]
        if self.index + 1 < len(self.waypoints) and (state[:, :6] - ref).abs().max() < 2:
            self.index += 1
            self.age = 0
            ref = self.waypoints[self.index:self.index + 1]
        if self.name == "direct":
            return ref
        phase = self.age % 3
        if phase == 0:
            self.queue = self.cem.plan(state, previous, ref)
        self.age += 1
        return self.cem_projection(self.queue[:, phase], previous, ref)

    def full_command(self, tick, state, previous):
        fallback = self.cbf.last_fallback is not None and bool(self.cbf.last_fallback[0])
        stalled = False
        if tick and tick % 20 == 0:
            error = float((state[:, :6] - self.goal).square().mean().sqrt())
            stalled = self.last_progress_error - error < 0.5 and error > 2 and self.follower.progress()[0] < 0.98
            self.last_progress_error = error
        pose = state[:, :6].numpy()
        if fallback or stalled:
            path = self.route(pose, tick, "fallback" if fallback else "stall")
            self.follower.set_path(0, path, self.goal[0].numpy())
            self.age = 0
        reference = torch.tensor(self.follower.reference(pose), dtype=torch.float32)
        phase = self.age % 3
        if phase == 0:
            self.tracker.plan(state, previous, reference, shift=3 if self.age else 0)
        proposed = follow_reference(self.tracker.feedback(phase, state), previous, reference)
        command = self.cbf.filter(state, proposed, torch.tensor([0.0005]))
        if bool(self.cbf.last_fallback[0]):
            self.events.append(dict(kind="hold", tick=tick))
        self.age += 1
        return command


class Setup:
    def __init__(self):
        self.kin = InspireKin("cpu")
        self.calibration = RUN / "calibration_used.json"
        self.mapping = ServoMap(self.kin.hi.numpy(), self.calibration)
        low, high = self.mapping.p_limits()
        self.lo = self.kin.lo.maximum(torch.tensor(low, dtype=torch.float32))
        self.hi = self.kin.hi.minimum(torch.tensor(high, dtype=torch.float32))
        fit = torch.load(RUN / "fits.pt", map_location="cpu", weights_only=True)
        speed = json.loads(self.calibration.read_text())["measured_speed_raw_per_s_at_sigma"]
        self.sigma = fit["sigma"]
        if speed["sigma"] != self.sigma:
            raise RuntimeError("calibration and dynamics fit use different speed settings")
        self.speed = np.asarray(speed["speeds"]) * self.mapping.hi / np.abs(self.mapping.r_open - self.mapping.r_closed)
        self.predictor = ModelStep(fit["fits"]["CL"][-1]["theta"], self.lo, self.hi)
        self.planner_geometry = self.geometry(PLAN_MARGIN_M)
        self.guard = self.geometry(HARD_MARGIN_M)
        opened, targets = targets_for(self.geometry(TARGET_MARGIN_M))
        self.opened, *self.targets = [self.mapping.p_of_raw_hw(self.mapping.raw_hw_of_p(pose)) for pose in (opened, *targets)]

    def geometry(self, margin):
        return RealGestures(self.kin, self.lo.numpy(), self.hi.numpy(), thumb_margin=margin)

    def config(self):
        return dict(sequence=SEQUENCE, sigma=self.sigma, hard_margin_mm=HARD_MARGIN_M * 1000,
                    planning_margin_mm=PLAN_MARGIN_M * 1000, settle_s=SETTLE_S,
                    speed_limits_deg_s=(self.speed / D2R).tolist(), force_setting_g=FORCE_SETTING_G,
                    force_stop_g=FORCE_STOP_G, initial_deg=(self.opened / D2R).tolist(),
                    targets_deg=(np.asarray(self.targets) / D2R).tolist(), model=(RUN / "fits.pt").relative_to(STEP.parents[1]).as_posix())


class Simulation:
    def __init__(self, setup):
        self.plant = MuJoCoHand(1, rate_limit_targets=True)
        self.plant.speed = setup.speed
        self.setup = setup
        self.contacts = 0

    def ready(self, target=None):
        target = self.setup.opened if target is None else target
        self.plant.reset(torch.tensor(target[None], dtype=torch.float32))
        self.contacts = 0
        return target.copy()

    def sample(self):
        data = self.plant.envs[0]
        return self.plant.state()["qa"][0].numpy(), np.zeros(6), data.time

    def send(self, proposed, force):
        pose, _, _ = self.sample()
        command, scaled = safe_command(self.setup, pose, proposed, force)

        def log_contact(data):
            self.contacts += int(any(contact.dist < 0 for contact in data.contact))

        self.plant.advance(torch.tensor(command[None], dtype=torch.float32), observe=log_contact)
        return command, scaled


class Hardware:
    def __init__(self, setup, hand):
        self.setup = setup
        self.hand = hand
        self.time_next = 0
        self.contacts = None

    def ready(self, target=None):
        target = self.setup.opened if target is None else target
        pose = prepare(self.hand, target, self.setup.guard, self.setup.mapping)
        self.time_next = 0
        return pose

    def sample(self):
        wait = self.time_next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        stamp = time.monotonic()
        self.time_next = stamp + CONTROL_DT
        pose = self.hand.read_p()
        force = np.asarray(self.hand.hand.read("FORCE_ACT"), dtype=float)[HW_OF_SERVO] - self.hand.force_tare
        faults = self.hand.hand.read("ERROR")
        if any(faults):
            raise RuntimeError(f"actuator fault bytes {faults}")
        return pose, force, stamp

    def send(self, proposed, force):
        command, scaled = safe_command(self.setup, self.hand.read_p(), proposed, force)
        self.hand.hand.write("ANGLE_SET", self.setup.mapping.raw_hw_of_p(command))
        return command, scaled


def safe_command(setup, pose, proposed, force):
    if np.abs(force).max() > FORCE_STOP_G:
        raise RuntimeError("force stop threshold exceeded")
    if setup.guard.pen(pose) > 1e-7:
        raise RuntimeError("measured pose violated the 8 mm thumb or hull margin")
    return screen_cem_command(pose, proposed, setup.guard, setup.mapping, limit_m=1e-7)


def execute_sequence(setup, environment, name, initial, seed, *, tasks=None, settle_s=SETTLE_S,
                     cem_projection=follow_reference, command_rate_deg_s=None):
    events, rows, phases = [], [], []
    status = "complete"
    previous = initial.copy()
    last = None
    cem = C.CEM(setup.predictor, setup.lo / D2R, setup.hi / D2R, seed=seed) if name == "cem_mpc" else None
    tasks = tuple(zip(TRANSITIONS, setup.targets)) if tasks is None else tasks
    for index, (transition, target) in enumerate(tasks):
        phase = dict(name=transition, start_index=len(rows), goal_deg=(target / D2R).tolist(), status="stopped")
        phases.append(phase)
        phase_events = []
        hold_since, stable_since = None, None
        plan = None
        begin = None
        try:
            while True:
                pose, force, stamp = environment.sample()
                begin = stamp if begin is None else begin
                depth = setup.kin.depth(torch.tensor(pose[None], dtype=torch.float32))[0]
                margin = float(-depth[setup.guard.thumb_pair].max() * 1000)
                error = float(np.sqrt(np.mean(((pose - target) / D2R) ** 2)))
                rows.append((stamp, pose.copy() / D2R, previous.copy() / D2R, force.copy(), margin, error, index))
                if margin < HARD_MARGIN_M * 1000 or depth.max() > 0:
                    raise RuntimeError("measured pose violated the 8 mm thumb or hull margin")
                if np.abs(force).max() > FORCE_STOP_G:
                    raise RuntimeError("force stop threshold exceeded")
                if stamp - begin > 12:
                    raise RuntimeError("transition timed out")
                if hold_since is None and error < 2:
                    hold_since = stamp
                    phase["hold_start_index"] = len(rows) - 1
                if hold_since is not None:
                    stable_since = (stamp if stable_since is None else stable_since) if error < 2 else None
                    if stable_since is not None and stamp - stable_since >= settle_s:
                        if index + 1 < len(tasks):
                            previous, _ = environment.send(target, force)
                        phase["status"] = "complete"
                        break
                    if stamp - hold_since > settle_s + 1.5:
                        raise RuntimeError("joint RMSE did not remain below 2° during the hold")
                    proposed = target
                else:
                    if plan is None:
                        plan = TransitionPlan(name, setup, pose, target, phase_events, cem, seed + index, cem_projection)
                    velocity = np.zeros(6) if last is None else (pose - last[0]) / (stamp - last[1])
                    state = torch.tensor(np.r_[pose, velocity][None] / D2R, dtype=torch.float32)
                    prev = torch.tensor(previous[None] / D2R, dtype=torch.float32)
                    proposed = plan.command(len(rows) - phase["start_index"] - 1, state, prev)[0].numpy() * D2R
                if command_rate_deg_s is not None:
                    interval = CONTROL_DT if last is None else stamp - last[1]
                    step = command_rate_deg_s * D2R * interval
                    proposed = np.clip(proposed, previous - step, previous + step)
                previous, scaled = environment.send(proposed, force)
                if scaled:
                    phase_events.append(dict(kind="scaled_command", tick=len(rows) - phase["start_index"] - 1))
                last = pose, stamp
        except (RuntimeError, OSError) as error:
            status = f"stopped: {error}"
            phase["status"] = status
        finally:
            events.extend(dict(event, transition=index) for event in phase_events)
            phase["end_index"] = len(rows)
        if status != "complete":
            break
        last = None
    return status, rows, phases, events


def store_sequence(folder, label, name, trial, status, rows, phases, events, contacts):
    folder.mkdir(parents=True)
    result = dict(status=status, controller=name, trial=trial, mode=label, transitions=phases, events=events,
                  mujoco_contact_substeps=contacts,
                  global_replans=sum(e["kind"] == "rrt" and e["reason"] != "initial" for e in events),
                  fallback_holds=sum(e["kind"] == "hold" for e in events),
                  adjusted_commands=sum(e["kind"] == "scaled_command" for e in events))
    if rows:
        t, measured, command, force, clearance, error, phase_index = map(np.asarray, zip(*rows))
        t -= t[0]
        for phase in phases:
            begin, end = phase["start_index"], phase["end_index"]
            if begin == end:
                continue
            section = slice(begin, end)
            near = np.flatnonzero(error[section] < 2)
            hold_start = phase.get("hold_start_index")
            phase.update(final_rmse_deg=float(error[end - 1]), elapsed_s=float(t[end - 1] - t[begin]),
                         time_to_2_s=float(t[begin + near[0]] - t[begin]) if near.size else None,
                         min_clearance_mm=float(clearance[section].min()),
                         min_hold_clearance_mm=float(clearance[hold_start:end].min()) if hold_start is not None else None)
        result.update(time_s=float(t[-1]), final_rmse_deg=float(error[-1]), min_clearance_mm=float(clearance.min()),
                      min_hold_clearance_mm=min((p['min_hold_clearance_mm'] for p in phases
                                                 if p.get('min_hold_clearance_mm') is not None), default=None),
                      peak_force_g=float(np.abs(force).max()) if label == "physical" else None,
                      median_sample_interval_s=float(np.median(np.diff(t))) if len(t) > 1 else None)
        np.savez_compressed(folder / "trace.npz", time_s=t, measured_deg=measured, command_deg=command,
                            force_g=force, thumb_clearance_mm=clearance, rmse_deg=error,
                            phase_index=phase_index, phase_targets_deg=np.asarray([p["goal_deg"] for p in phases]))
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def plot_trials(output, summary, label):
    for trial in summary:
        folder = output / f"trial_{trial['trial']:02d}"
        keys = ["rmse_deg", "thumb_clearance_mm"] + (["force_g"] if label == "physical" else [])
        axis_labels = ["Joint RMSE (°)", "Modeled thumb clearance (mm)", "Peak tared force reading (g)"]
        thresholds = [2, HARD_MARGIN_M * 1000, FORCE_STOP_G]
        fig, axes = plt.subplots(len(keys), 1, figsize=(9, 2.5 * len(keys)), sharex=True, layout="constrained")
        plotted = False
        for name in trial["controllers"]:
            path = folder / name / "trace.npz"
            if not path.is_file():
                continue
            plotted = True
            with np.load(path, allow_pickle=False) as trace:
                t, indices = trace["time_s"], trace["phase_index"]
                goals = trace["phase_targets_deg"][indices]
                joint_plot(folder / name / "joint_tracking.png", f"{NAMES[name]} | {label.title()} trial {trial['trial']}",
                           [(t, trace["measured_deg"], "Measured", COLORS[name], "-"),
                            (t, trace["command_deg"], "Command", "#58633d", "--"),
                            (t, goals, "Goal", "#5c6573", ":")])
                for ax, key in zip(axes, keys):
                    y = np.abs(trace[key]).max(1) if key == "force_g" else trace[key]
                    for index in np.unique(indices):
                        own = indices == index
                        ax.plot(t[own], y[own], color=COLORS[name], label=NAMES[name] if index == 0 else "_nolegend_")
                        if index:
                            ax.axvline(t[own][0], color=COLORS[name], linestyle=":", alpha=0.3)
        if plotted:
            for ax, axis_label, threshold in zip(axes, axis_labels, thresholds):
                ax.axhline(threshold, color="#5c6573", linestyle="--", linewidth=1)
                ax.set_ylabel(axis_label)
                ax.grid(alpha=0.2)
            axes[0].legend(frameon=False)
            axes[-1].set_xlabel("Sequence time (s)")
            fig.suptitle(f"{SEQUENCE} | {label.title()} trial {trial['trial']}", fontweight="bold")
            fig.savefig(folder / "comparison.png", dpi=200, facecolor="white")
        plt.close(fig)


def benchmark(setup, environment, output, label):
    report = dict(config=setup.config(), feedback_policy=FEEDBACK_POLICY, mode=label, trials=[], passed=False)
    try:
        for index in range(TRIALS):
            order = CONTROLLERS[index:] + CONTROLLERS[:index]
            results = dict(trial=index + 1, controllers={}, order=order)
            report["trials"].append(results)
            starts = []
            for name in order:
                print(f"{label} trial {index + 1} | {NAMES[name]}", flush=True)
                start = environment.ready()
                gap = max((np.max(np.abs(start - p)) / D2R for p in starts), default=0)
                if gap > 2:
                    raise RuntimeError(f"paired starts differed by {gap:.2f}°")
                results["max_start_difference_deg"] = max(results.get("max_start_difference_deg", 0), float(gap))
                starts.append(start)
                data = execute_sequence(setup, environment, name, start, index)
                if data[0] != "complete" and label == "physical":
                    try:
                        environment.hand.hold()
                    except (RuntimeError, OSError) as error:
                        print(f"Physical hold failed: {error}", flush=True)
                result = store_sequence(output / f"trial_{index + 1:02d}" / name, label, name, index + 1,
                                        *data, environment.contacts)
                results["controllers"][name] = result
                print(f"{name}: {result['status']}; duration {result.get('time_s', 0):.2f} s", flush=True)
                if result["status"] != "complete" or environment.contacts:
                    raise RuntimeError(f"{label} trial {index + 1}, {name} missed a benchmark check")
                if label == "physical":
                    environment.hand.hold()
                    time.sleep(0.5)
                    final = environment.hand.read_p()
                    if setup.guard.pen(final) > 1e-7:
                        raise RuntimeError("post-sequence held pose missed the 8 mm thumb or hull margin")
                    result["post_sequence_hold_clearance_mm"] = setup.guard.thumb_clear(final) * 1000
                    (output / f"trial_{index + 1:02d}" / name / "results.json").write_text(
                        json.dumps(result, indent=2, allow_nan=False) + "\n")
        report["passed"] = True
    except (RuntimeError, OSError) as error:
        report["stop_reason"] = str(error)
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        plot_trials(output, report["trials"], label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--port")
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--rehearsal", type=Path, help="Passing MuJoCo summary.json for the same targets")
    args = parser.parse_args()
    if args.port and (not args.at_bench or args.rehearsal is None):
        parser.error("physical mode requires --at-bench and --rehearsal")
    torch.set_num_threads(1)
    setup = Setup()
    mode = "mujoco" if args.simulate else "physical"
    output = STEP / "runs" / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if args.port:
        rehearsal = json.loads(args.rehearsal.read_text())
        if (rehearsal["mode"] != "mujoco" or not rehearsal["passed"]
                or rehearsal["config"] != setup.config() or rehearsal.get("feedback_policy") != FEEDBACK_POLICY):
            raise RuntimeError("the rehearsal must pass with the same feedback policy, targets, calibration, and limits")
    output.mkdir(parents=True)
    print(f"Step 7 results: {output}", flush=True)
    if args.simulate:
        benchmark(setup, Simulation(setup), output, mode)
    else:
        with RealHand(args.port, sigma=setup.sigma, force_set=FORCE_SETTING_G,
                      servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
            if setup.guard.pen(hand.read_p()) > 1e-7:
                raise RuntimeError("initial physical pose did not clear the measured margin")
            hand.arm()
            hardware = Hardware(setup, hand)
            hardware.ready()
            hand.arm()  # Shared near-open force baseline.
            benchmark(setup, hardware, output, mode)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
