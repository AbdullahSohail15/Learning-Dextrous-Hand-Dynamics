"""Run the calibrated, supported RH56E2 ball hold with a physical bench operator."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
from threading import Event
import time

import mujoco
import numpy as np
import torch

from real_hold_preflight import ACTUATORS, RealHand, Setup
from rh56_ball_hold_gui import FORCE_SETTING_G, FORCE_STOP_G, HOLD_SECONDS, HW_OF_SERVO, HoldTactile
from verify_calibrated_cup import TactileCup, place

HERE = Path(__file__).resolve().parent
PLAN = HERE / "runs" / "calibrated_cup_hardware_preflight.json"
RING = ACTUATORS.index("Ring")
INDEX = ACTUATORS.index("Index")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
SPEED_SETTING = 45
STEP_TIMEOUT_S = 1.25
TRACKING_DEG = 0.43
CONTACT_APPROACH_LOAD_G = 100


class CupTrial:
    def __init__(self, hand, setup, stream, *, radius_m=.025, required_digits=DIGITS, fixed=None):
        self.hand = hand
        self.device = hand.hand
        self.setup = setup
        self.stream = stream
        self.tactile = HoldTactile(self.device, 150)
        self.last_force = np.zeros(6)
        self.radius_m = radius_m
        self.required_digits = required_digits
        self.fixed = fixed or {}

    def log(self, kind, **fields):
        self.stream.write(json.dumps(dict(t_s=time.monotonic(), kind=kind, **fields)) + "\n")

    def read(self, phase):
        state = self.device.read_state()
        if len(state.angle) != 6 or any(not 0 <= value <= 1000 for value in state.angle):
            raise RuntimeError(f"Invalid encoder feedback {state.angle}")
        pose = self.setup.mapping.p_of_raw_hw(state.angle)
        force = np.asarray(state.force)[HW_OF_SERVO] - self.hand.force_tare
        self.last_force = force
        margin = self.setup.guard.thumb_clear(pose)
        self.log("feedback", phase=phase, raw_angle_hw=state.angle, angle_deg=np.degrees(pose).tolist(),
                 force_g=force.tolist(), current_raw_hw=state.current, temperature_raw_hw=state.temperature,
                 fault_hw=state.error, clearance_mm=margin * 1000)
        if state.has_fault:
            raise RuntimeError(f"Actuator fault {state.faults}")
        if self.hand.armed and np.max(np.abs(force)) > FORCE_STOP_G:
            joint = int(np.argmax(np.abs(force)))
            raise RuntimeError(f"{ACTUATORS[joint]} load reached {abs(force[joint]):.1f} g tared")
        self.check_poses(pose[None])
        if any(abs(np.degrees(pose[joint] - angle)) > 1 for joint, angle in self.fixed.items()):
            raise RuntimeError("A stationary finger moved outside the tested approach range")
        return pose

    def arm(self):
        if not self.fixed:
            self.hand.arm()
            return
        # Keep existing angle setpoints on the stationary channels.
        self.read("stationary-finger pre-arm")
        limits = {"SPEED_SET": [SPEED_SETTING] * 6, "FORCE_SET": [FORCE_SETTING_G] * 6}
        for name, values in limits.items():
            self.device.write(name, values)
            if self.device.read(name) != values:
                raise RuntimeError(f"{name} read-back mismatch")
        samples = []
        for _ in range(8):
            self.read("stationary-finger tare")
            samples.append(self.last_force + self.hand.force_tare)
        self.hand.force_tare = np.median(samples, axis=0)
        self.hand.armed = True

    def check_poses(self, poses):
        if (not np.isfinite(poses).all()
                or np.any(poses < self.setup.lo.numpy() - 1e-6)
                or np.any(poses > self.setup.hi.numpy() + 1e-6)):
            raise RuntimeError("Pose outside the calibrated joint limits")
        if self.setup.guard.pen(poses) > 1e-7:
            raise RuntimeError("Pose or approach breached the modeled clearance requirement")

    def screen_segment(self, start, target):
        distance_deg = np.max(np.abs(np.degrees(target - start)))
        points = np.linspace(start, target, 1 + max(1, int(np.ceil(distance_deg / .25))))
        self.check_poses(points)

    def move(self, target, phase, *, step_deg, tracking_deg=TRACKING_DEG, joint=None):
        start = self.read(phase)
        active = [j for j in range(6) if j not in self.fixed and (joint is None or joint == j)]
        if not active:
            return start
        goal = start.copy()
        goal[active] = target[active]
        target = goal
        self.screen_segment(start, target)
        steps = max(1, int(np.ceil(np.max(np.abs(np.degrees(target - start))) / step_deg)))
        tracking = np.broadcast_to(tracking_deg, (6,))
        pose = start
        last_raw = self.setup.mapping.raw_hw_of_p(pose)
        for reference in np.linspace(start, target, steps + 1)[1:]:
            raw = self.setup.mapping.raw_hw_of_p(reference)
            quantized = self.setup.mapping.p_of_raw_hw(raw)
            command = pose.copy()
            command[active] = quantized[active]
            active_hw = {HW_OF_SERVO[j] for j in active}
            raw = [value if i in active_hw else -1 for i, value in enumerate(raw)]
            self.screen_segment(pose, command)
            if last_raw != raw:
                self.device.write("ANGLE_SET", raw)
                self.log("command", phase=phase, raw_angle_hw=raw, angle_deg=np.degrees(command).tolist())
                last_raw = raw
            deadline = time.monotonic() + STEP_TIMEOUT_S
            last_read = time.monotonic()
            # Allow encoder feedback to catch up before advancing the reference.
            while True:
                time.sleep(max(0, .055 - (time.monotonic() - last_read)))
                pose = self.read(phase)
                last_read = time.monotonic()
                error = np.abs(np.degrees(pose - command))
                lagging_joint = max(active, key=lambda j: error[j] / tracking[j])
                if error[lagging_joint] <= tracking[lagging_joint]:
                    break
                if last_read >= deadline:
                    actual = np.degrees(pose[lagging_joint])
                    requested = np.degrees(command[lagging_joint])
                    raise RuntimeError(
                        f"{ACTUATORS[lagging_joint]} failed to follow in {phase}: {actual:.2f}° measured, "
                        f"{requested:.2f}° commanded"
                    )
        return pose

    def probe_ring(self):
        phase = "unloaded ring check"
        start = self.read(phase)
        target = start.copy()
        target[RING] += np.deg2rad(1.5)
        position = self.move(target, phase, step_deg=.50, joint=RING)
        travel = float(np.degrees(position[RING] - start[RING]))
        if travel < .85:
            raise RuntimeError(f"Ring finger moved only {travel:.2f}° in unloaded check")
        self.move(start, "unloaded ring return", step_deg=.50, joint=RING)
        self.log("ring_probe_passed", travel_deg=travel)
        print(f"Unloaded ring check passed | {travel:.2f}° measured", flush=True)

    def check_loading(self, target, center):
        pose = self.read("loading pose")
        self.screen_segment(pose, target)
        cup = TactileCup(radius_m=self.radius_m)
        place(cup, pose, pose, center)
        gaps = {digit: 1000 * min(
            mujoco.mj_geomDistance(cup.model, cup.data, geom, cup.ball_geom, .12, None)
            for geom, label in cup.labels.items()
            if label == digit and "_collision_" in cup.model.geom(geom).name
        ) for digit in (*DIGITS, "Palm")}
        self.log("loading_check", ball_center_mm=(1000 * center).tolist(), gaps_mm=gaps)
        if min(gaps[digit] for digit in DIGITS) < 2 or gaps["Palm"] < 0:
            raise RuntimeError("Measured loading pose leaves insufficient room for the ball")

    def read_contacts(self, phase, *, announce=True):
        self.read(phase)
        patch_peaks = self.tactile.scan()
        pose = self.read(phase)
        # Nail-side patches remain in the log. Confirm grip on the tip or pad side.
        digit_peaks = {digit: max(value for label, value in patch_peaks.items()
                                 if label.startswith(digit + " ") and not label.endswith("Nail"))
                       for digit in DIGITS}
        self.log("tactile", phase=phase, digit_peak_counts=digit_peaks, patch_peak_counts=patch_peaks)
        if announce:
            print(" | ".join(f"{digit} {peak}" for digit, peak in digit_peaks.items()), flush=True)
        return digit_peaks, pose

    def close_to_contact(self, target):
        phase = "tactile closure"
        pose = self.read(phase)
        setpoint = self.device.read("ANGLE_SET")
        if len(setpoint) != 6 or any(not -1 <= value <= 1000 for value in setpoint):
            raise RuntimeError(f"Invalid angle target read-back {setpoint}")
        # A selective position write can leave -1 in ANGLE_SET for untouched
        # channels. Initialize those channels from the freshly measured pose.
        active_setpoint = np.asarray(setpoint)[HW_OF_SERVO] >= 0
        command = np.where(active_setpoint, self.setup.mapping.p_of_raw_hw(setpoint), pose)
        self.screen_segment(pose, target)
        step = np.deg2rad(.30)
        groups = ((0, 1), (2,), (3,), (4,), (5,))
        blocked = {}
        last_command = time.monotonic()
        travel_deg = float(np.max(np.maximum(np.degrees(target - pose), 0)))
        deadline = last_command + max(45, 10 + 1.7 * travel_deg)
        while time.monotonic() < deadline:
            peaks, pose = self.read_contacts(phase)
            if all(peaks[digit] for digit in self.required_digits):
                return
            proposed = pose.copy()
            active = []
            for digit, group in zip(DIGITS, groups):
                if digit not in self.required_digits or digit in blocked:
                    continue
                if peaks[digit]:
                    blocked[digit] = "tactile contact"
                    continue
                if max(abs(self.last_force[j]) for j in group) >= CONTACT_APPROACH_LOAD_G:
                    blocked[digit] = "load rose before tactile contact"
                    continue
                for joint in group:
                    limit = min(target[joint], max(command[joint], pose[joint]) + step,
                                pose[joint] + np.deg2rad(.75))
                    if limit > max(command[joint], pose[joint]) + np.deg2rad(.05):
                        proposed[joint] = limit
                        active.append(joint)
            raw = self.setup.mapping.raw_hw_of_p(proposed)
            quantized = self.setup.mapping.p_of_raw_hw(raw)
            active = [joint for joint in active if quantized[joint] > command[joint] + 1e-7]
            if not active:
                if time.monotonic() - last_command < STEP_TIMEOUT_S:
                    continue
                missing = [digit for digit in self.required_digits if not peaks[digit]]
                self.log("closure_stopped", missing_contacts=missing, stopped_digits=blocked)
                raise RuntimeError(f"Supported grasp could not confirm contact on {', '.join(missing)}")
            endpoint = pose.copy()
            endpoint[active] = quantized[active]
            self.screen_segment(pose, endpoint)
            active_hw = {HW_OF_SERVO[joint] for joint in active}
            packet = [value if i in active_hw else -1 for i, value in enumerate(raw)]
            self.device.write("ANGLE_SET", packet)
            last_command = time.monotonic()
            command[active] = quantized[active]
            self.log("command", phase=phase, raw_angle_hw=packet, angle_deg=np.degrees(command).tolist(),
                     stopped_digits=blocked)
        raise RuntimeError("Tactile closure reached its time limit")

    def verify_supported_hold(self, *, supported=True):
        phase = "supported hold" if supported else "unsupported hold"
        end_by = time.monotonic() + HOLD_SECONDS + 2
        streak_start = None
        while time.monotonic() < end_by:
            peaks, _ = self.read_contacts(phase)
            now = time.monotonic()
            if all(peaks[digit] for digit in self.required_digits):
                streak_start = now if streak_start is None else streak_start
                if now - streak_start >= HOLD_SECONDS:
                    self.log(f"{phase.replace(' ', '_')}_passed", seconds=now - streak_start)
                    return
            else:
                streak_start = None
        raise RuntimeError("Could not confirm five seconds of tactile contact on the required digits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--live", action="store_true", help="Show encoder and tactile feedback in MuJoCo")
    parser.add_argument("--force-baseline-from", type=Path, help="Use the pre-arm force readings from an earlier unloaded run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe-only", action="store_true")
    mode.add_argument("--resume-loading", type=Path, help="Reuse the unloaded force reference from a ring-checked run")
    args = parser.parse_args()

    torch.set_num_threads(1)
    setup = Setup()
    plan = json.loads(args.plan.read_text())
    if not plan["simulation_with_idealized_support"]["passed"]:
        parser.error("Supported approach did not pass the simulation check")
    radius_m = float(plan.get("ball_radius_m", .025))
    required_digits = tuple(plan.get("required_digits", DIGITS))
    fixed_digits = tuple(plan.get("fixed_digits", ()))
    if not np.isfinite(radius_m) or radius_m <= 0:
        parser.error("Ball radius must be positive")
    if "Thumb" not in required_digits or len(set(required_digits)) < 2 or not set(required_digits) <= set(DIGITS):
        parser.error("Supported grasp requires the thumb and at least one opposing digit")
    if not set(fixed_digits) <= set(DIGITS) - set(required_digits):
        parser.error("Stationary digits must be outside the grasp contact group")
    plan = plan["supported_ball_pose_plan"]
    loading = np.deg2rad(plan["loading_pose_deg"])
    target = np.deg2rad(plan["hold_pose_deg"])
    fixed = {ACTUATORS.index(digit): target[ACTUATORS.index(digit)] for digit in fixed_digits}
    center = np.asarray(plan["ball_center_mm"]) / 1000
    if args.plan.resolve() == PLAN.resolve():
        grasp = json.loads((HERE / "five_finger_cup_calibrated.json").read_text())
        if not np.allclose(target, grasp["targets"], rtol=0, atol=1e-8):
            parser.error("Supported approach and calibrated grasp target differ")
    reference = None
    baseline_path = args.resume_loading or args.force_baseline_from
    if baseline_path:
        old = [json.loads(line) for line in baseline_path.read_text().splitlines()]
        reference = next((event["force_g"] for event in old if event.get("phase") == "pre-arm"), None)
        if reference is None or np.shape(reference) != (6,) or not np.isfinite(reference).all():
            parser.error("The earlier run needs six finite unloaded pre-arm force readings")
        if args.resume_loading and "Ring" in required_digits and not any(event["kind"] == "ring_probe_passed" for event in old):
            parser.error("Resume requires a saved unloaded baseline and a passed ring check")
    path = HERE / "runs" / f"supported_hand_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    print(f"Run log {path}", flush=True)
    if input("With the powered hand empty and clear, type empty to prepare the trial: ").strip() != "empty":
        return 1

    with path.open("x", buffering=1) as stream, RealHand(
            args.port, sigma=SPEED_SETTING, force_set=FORCE_SETTING_G, servo_map=setup.calibration,
            hi=setup.kin.hi.numpy()) as hand:
        if args.live:
            mjpython = HERE.parents[1] / ".venv" / "bin" / "mjpython"
            subprocess.Popen([str(mjpython), str(HERE / "live_cup_twin.py"), "--mirror-log", str(path),
                              "--diameter-mm", str(2000 * radius_m), "--center-mm",
                              *(str(value * 1000) for value in center)],
                             stdin=subprocess.DEVNULL, start_new_session=True)
        trial = CupTrial(hand, setup, stream, radius_m=radius_m, required_digits=required_digits, fixed=fixed)
        trial.log("start", speed_setting=SPEED_SETTING, force_setting_g=FORCE_SETTING_G,
                  force_stop_g=FORCE_STOP_G, probe_only=args.probe_only,
                  resume_loading=str(args.resume_loading) if args.resume_loading else None,
                  force_baseline_from=str(baseline_path) if baseline_path else None,
                  ball_radius_m=radius_m, required_digits=required_digits, plan=str(args.plan))
        try:
            trial.read("pre-arm")
            trial.screen_segment(loading, target)
            trial.arm()
            if reference is not None:
                hand.force_tare = np.asarray(reference)
            if not args.resume_loading:
                if "Ring" in required_digits:
                    trial.probe_ring()
                if args.probe_only:
                    return 0
                pose = trial.read("plan empty approach")
                open_index = loading.copy()
                open_index[INDEX] = min(pose[INDEX], loading[INDEX])
                waypoints = setup.guard.path(pose, open_index)
                if not waypoints:
                    raise RuntimeError("No clearance-checked route to the loading pose")
                for waypoint in waypoints:
                    trial.move(waypoint, "empty approach", step_deg=2.0, tracking_deg=1.8)
                trial.move(loading, "empty index approach", step_deg=.65, tracking_deg=1.1, joint=INDEX)
            trial.check_loading(target, center)
            trial.tactile.tare(Event())
            offsets = [trial.read_contacts("empty baseline")[0] for _ in range(2)]
            if any(all(scan[digit] > 0 for scan in offsets) for digit in DIGITS):
                raise RuntimeError("Tactile baseline shows persistent contact while empty")
            diameter = radius_m * 2000
            if input(f"Place the {diameter:g} mm ball on its support. With your hands clear, type supported: ").strip() != "supported":
                return 1
            trial.log("ball_supported")
            trial.close_to_contact(target)
            trial.verify_supported_hold()
            print(f"Supported hold passed | {', '.join(required_digits)} sampled in contact for 5 seconds", flush=True)
            if input("With the ball still supported and hands clear, type open to reopen the grasp: ").strip() != "open":
                return 1
            trial.move(loading, "release to support", step_deg=.75, tracking_deg=1.8)
            trial.log("finished")
            return 0
        except (OSError, RuntimeError, ValueError, EOFError, KeyboardInterrupt) as exc:
            trial.log("stopped", reason=str(exc) or type(exc).__name__)
            print(f"Stopped | {exc or type(exc).__name__}", flush=True)
            print("The hand stays at its last command. Keep clear and use the power cutoff if it is loaded.", flush=True)
            return 1
        finally:
            # This hand's thumb settles past its command. Rewriting the measured
            # angle on exit could advance it farther, especially under load.
            hand.armed = False


if __name__ == "__main__":
    raise SystemExit(main())
