"""Play model-timed position targets through the right RH56E2's built-in servos."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "step_7"))
from compare_three_controllers import CONTROL_DT, D2R, HW_OF_SERVO, RealHand, Setup
from inspire_rh56e2_driver.protocol import unpack_u16
from rh56_tactile import GROUPS, TactileDisplay

GESTURES = {"index": ("pinch_index", 2), "middle": ("tripod", 3)}
NAMES = ("Thumb rotation", "Thumb bend", "Index", "Middle", "Ring", "Little")
COMMAND_GAP_M = .0025
MEASURED_GAP_M = .0016
FORCE_SETTING_G = 100
FORCE_STOP_G = 120
TOUCH_LOAD_CHANGE_G = 35
CONTACT_STEP_DEG = .30
DISTANT_STEP_DEG = 1.4


class ContactGeometry:
    def __init__(self, setup, gesture):
        self.setup = setup
        self.gesture = gesture
        self.library, self.joint = GESTURES[gesture]
        self.allowed = setup.kin.pairs.index(("thumb_distal", f"{gesture}_intermediate"))
        self.margins = setup.guard.thumb_pair.numpy().astype(float) * setup.guard.tm

    def depths(self, poses):
        return self.setup.kin.depth(torch.tensor(np.atleast_2d(poses), dtype=torch.float32)).numpy()

    def gap_mm(self, pose):
        return float(-1000 * self.depths(pose)[0, self.allowed])

    def check(self, poses, contact_gap=None):
        if np.any(poses < self.setup.lo.numpy() - 1e-6) or np.any(poses > self.setup.hi.numpy() + 1e-6):
            raise RuntimeError("Joint target or feedback outside the right-hand calibration")
        if not np.isfinite(poses).all():
            raise RuntimeError("Non-finite joint target or feedback")
        margins = self.margins.copy()
        if contact_gap is not None:
            margins[self.allowed] = contact_gap
        depths = self.depths(poses)
        violation = float((depths + margins).max())
        if violation > 1e-7:
            row, pair = np.unravel_index(np.argmax(depths + margins), depths.shape)
            a, b = self.setup.kin.pairs[pair]
            raise RuntimeError(f"{a} / {b} clearance {1000 * -depths[row, pair]:.2f} mm "
                               f"below {1000 * margins[pair]:.2f} mm")

    def segment(self, start, target, contact_gap=None):
        count = 1 + max(1, int(np.ceil(np.max(np.abs((target - start) / D2R)) / .25)))
        self.check(np.linspace(start, target, count), contact_gap)

    def pose_targets(self):
        nominal = self.setup.guard.sim[self.library]
        base = self.setup.opened.copy()
        base[1] = nominal[1]
        base[self.joint] = nominal[self.joint]
        candidates = np.repeat(base[None], 800, axis=0)
        candidates[:, 0] = np.linspace(self.setup.opened[0], self.setup.hi[0].item(), len(candidates))
        candidates = np.array([quantize(self.setup, pose) for pose in candidates])
        depths = self.depths(candidates)
        regular = np.flatnonzero((depths + self.margins).max(axis=1) <= 0)
        if not len(regular):
            raise RuntimeError("No checked pre-contact pose")
        ready = next((i for i in regular if -depths[i, self.allowed] <= .010), None)
        if ready is None:
            raise RuntimeError("No staged pre-contact pose within 10 mm")
        allowed = self.margins.copy()
        allowed[self.allowed] = COMMAND_GAP_M
        first_stop = np.flatnonzero((depths[ready:] + allowed).max(axis=1) > 0)
        end = ready + int(first_stop[0]) - 1 if len(first_stop) else len(candidates) - 1
        if end <= ready:
            raise RuntimeError("No continuous fingertip approach")
        pre_contact, goal = candidates[[ready, end]]
        self.segment(pre_contact, goal, COMMAND_GAP_M)
        return pre_contact, goal


def quantize(setup, pose):
    return setup.mapping.p_of_raw_hw(setup.mapping.raw_hw_of_p(pose))


def planned_steps(setup, geometry, start, goal, *, close=False):
    """Predict the response at 20 Hz and set a nominal dwell for each quantized command."""
    spacing = CONTACT_STEP_DEG if close else DISTANT_STEP_DEG
    count = max(1, int(np.ceil(np.max(np.abs((goal - start) / D2R)) / spacing)))
    state = torch.tensor(np.r_[start / D2R, np.zeros(6)][None], dtype=torch.float32)
    phases = []
    last = setup.mapping.raw_hw_of_p(start)
    gate = COMMAND_GAP_M if close else None
    geometry.segment(start, goal, gate)
    with torch.no_grad():
        for reference in np.linspace(start, goal, count + 1)[1:]:
            raw = setup.mapping.raw_hw_of_p(reference)
            if raw == last:
                continue
            last = raw
            pose = setup.mapping.p_of_raw_hw(raw)
            command = torch.tensor(pose[None] / D2R, dtype=torch.float32)
            predicted = []
            for tick in range(1, 13):
                state = setup.predictor(state, command)
                predicted.append(state[0, :6].numpy() * D2R)
                tracking = (state[:, :6] - command).abs()
                error = tracking[0, 0] if close else tracking.max()
                if tick >= (3 if close else 1) and float(error) <= (1.5 if close else 1.1):
                    break
            geometry.check(np.asarray(predicted), MEASURED_GAP_M if close else None)
            phases.append((pose, tick * CONTROL_DT, predicted[-1]))
    return phases


class GestureTrial:
    def __init__(self, hand, setup, geometry, stream):
        self.hand, self.setup, self.geometry, self.stream = hand, setup, geometry, stream
        self.groups = [group for group in GROUPS if group[0] in ("Thumb", geometry.gesture.title())]

        def read(address, size):
            return [value for offset in range(0, size, 240)
                    for value in unpack_u16(hand.hand.read_register(address + offset, min(240, size - offset)))]

        self.tactile = TactileDisplay(None, read, 150)

    def log(self, kind, **values):
        self.stream.write(json.dumps(dict(t_s=time.monotonic(), kind=kind, **values)) + "\n")

    def read(self, phase, *, close=False):
        state = self.hand.hand.read_state()
        if state.has_fault or any(not 0 <= raw <= 1000 for raw in state.angle):
            raise RuntimeError(f"Unexpected hardware state, faults {state.error}, encoders {state.angle}")
        pose = self.setup.mapping.p_of_raw_hw(state.angle)
        force = np.asarray(state.force)[HW_OF_SERVO] - self.hand.force_tare
        gap_mm = self.geometry.gap_mm(pose)
        self.log("feedback", phase=phase, pose_deg=np.degrees(pose).tolist(), force_g=force.tolist(),
                 raw_temperature_hw=state.temperature, gap_mm=gap_mm)
        self.geometry.check(pose, MEASURED_GAP_M if close else None)
        if self.hand.armed and float(np.abs(force).max()) >= FORCE_STOP_G:
            i = int(np.abs(force).argmax())
            raise RuntimeError(f"{NAMES[i]} load {abs(force[i]):.1f} g exceeded the stop limit")
        return pose, force

    def tactile_contact(self):
        contact = {}
        peaks = {}
        for group in self.groups:
            digit = group[0]
            self.tactile.update(group)
            for label, (_, grid, _) in self.tactile.patches.items():
                if not label.startswith(f"{digit} ") or label.endswith("Nail"):
                    continue
                active = grid >= 12
                clustered = np.any(active[:-1] & active[1:]) or np.any(active[:, :-1] & active[:, 1:])
                if clustered:
                    peaks[label] = int(grid.max())
            contact[digit] = any(label.startswith(f"{digit} ") for label in peaks)
        self.log("tactile", digit_contact=contact, clustered_patch_peaks=peaks)
        return contact

    def send(self, phase, measured, command, dwell, prediction, *, close=False):
        margin = COMMAND_GAP_M if close else None
        self.geometry.segment(measured, command, margin)
        raw = self.setup.mapping.raw_hw_of_p(command)
        if close:
            raw = [value if i == HW_OF_SERVO[0] else -1 for i, value in enumerate(raw)]
        self.hand.hand.write("ANGLE_SET", raw)
        self.log("command", phase=phase, raw_hw=raw, target_deg=np.degrees(command).tolist(),
                 model_prediction_deg=np.degrees(prediction).tolist(), model_dwell_s=dwell)
        deadline = time.monotonic() + dwell
        while True:
            time.sleep(max(0, min(.05, deadline - time.monotonic())))
            pose, force = self.read(phase, close=close)
            if time.monotonic() >= deadline:
                break
        return pose, force

    def follow(self, phase, targets):
        pose, force = self.read(phase)
        for target in targets:
            for command, dwell, prediction in planned_steps(self.setup, self.geometry, pose, target):
                pose, force = self.send(phase, pose, command, dwell, prediction)
            deadline = time.monotonic() + 1.5
            while np.max(np.abs((pose - target) / D2R)) > 2:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Built-in servo did not settle during {phase}")
                pose, force = self.read(phase)
        return pose, force

    def close(self, pre_contact, goal):
        pose, force_zero = self.read("before fingertip approach")
        for group in self.groups:
            self.tactile.update(group, baseline=True)
        hand_indices = [0, 1, self.geometry.joint]
        steps = planned_steps(self.setup, self.geometry, pre_contact, goal, close=True)
        result = "approach endpoint without tactile contact"
        for command, dwell, prediction in steps:
            # Actuate just thumb rotation during the final approach.
            actual_command = pose.copy()
            actual_command[0] = command[0]
            if min(self.geometry.gap_mm(pose), self.geometry.gap_mm(actual_command)) < COMMAND_GAP_M * 1000:
                result = "measured clearance reached the approach limit"
                break
            pose, force = self.send("fingertip approach", pose, actual_command, dwell, prediction, close=True)
            contact = self.tactile_contact()
            pose, force = self.read("contact check", close=True)
            if any(contact.values()) and not all(contact.values()):
                contact = self.tactile_contact()
                pose, force = self.read("contact confirmation", close=True)
            if all(contact.values()):
                result = "two-sided tactile contact"
                break
            if any(contact.values()):
                result = "one-sided tactile response"
                break
            if float(np.abs(force - force_zero)[hand_indices].max()) >= TOUCH_LOAD_CHANGE_G:
                result = "force change before tactile confirmation"
                break
            if (actual_command[0] - pose[0]) / D2R > 1.4:
                result = "thumb stopped following the approach target"
                break
        self.log("touch_result", result=result, gap_mm=self.geometry.gap_mm(pose))
        print(f"{self.geometry.gesture.title()} pinch | {result} | modeled gap {self.geometry.gap_mm(pose):.2f} mm", flush=True)
        if steps:
            release = pose.copy()
            release[0] = pre_contact[0]
            release_wait = max(1., sum(x[1] for x in steps))
            self.geometry.segment(pose, release, MEASURED_GAP_M)
            raw = [-1] * 6
            raw[HW_OF_SERVO[0]] = self.setup.mapping.raw_hw_of_p(release)[HW_OF_SERVO[0]]
            self.hand.hand.write("ANGLE_SET", raw)
            self.log("command", phase="release", raw_hw=raw, target_deg=np.degrees(release).tolist())
            until = time.monotonic() + release_wait
            while True:
                pose, _ = self.read("release", close=True)
                if self.geometry.gap_mm(pose) >= self.setup.guard.tm * 1000:
                    break
                if time.monotonic() >= until:
                    raise RuntimeError("Thumb did not reopen to the normal clearance region")
                time.sleep(.05)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gesture", choices=GESTURES, action="append", help="Repeat to run multiple pinches")
    parser.add_argument("--port", help="Physical RH56E2 serial port")
    parser.add_argument("--at-bench", action="store_true")
    args = parser.parse_args()
    if args.port and not args.at_bench:
        parser.error("Confirm that the powered hand is empty, hands clear, and at the bench")
    torch.set_num_threads(1)
    setup = Setup()
    plans = []
    for gesture in args.gesture or ["index"]:
        geometry = ContactGeometry(setup, gesture)
        ready, goal = geometry.pose_targets()
        route = setup.guard.path(setup.opened, ready)
        if not route:
            raise RuntimeError(f"No screened pre-contact approach for {gesture}")
        start = setup.opened
        for waypoint in route:
            planned_steps(setup, geometry, start, waypoint)
            start = waypoint
        steps = planned_steps(setup, geometry, ready, goal, close=True)
        print(f"{gesture.title()} checked | {len(steps)} closing commands | nominal gap "
              f"{geometry.gap_mm(goal):.2f} mm | {sum(x[1] for x in steps):.2f} s model dwell", flush=True)
        plans.append((geometry, ready, goal))
    if not args.port:
        return

    path = STEP / "results" / f"learned_builtin_touch_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    print(f"Physical log {path}", flush=True)
    with path.open("x", buffering=1) as stream, RealHand(
            args.port, sigma=setup.sigma, force_set=FORCE_SETTING_G, servo_map=setup.calibration,
            hi=setup.kin.hi.numpy()) as hand:
        try:
            for geometry, ready, goal in plans:
                trial = GestureTrial(hand, setup, geometry, stream)
                initial, _ = trial.read("empty hand preflight")
                trial.log("configuration", gesture=geometry.gesture, model=setup.config()["model"],
                          speed_setting=setup.sigma, force_setting_g=FORCE_SETTING_G,
                          force_stop_g=FORCE_STOP_G, intended_command_gap_mm=COMMAND_GAP_M * 1000,
                          intended_feedback_gap_mm=MEASURED_GAP_M * 1000)
                first = setup.guard.path(initial, setup.opened)
                if not first:
                    raise RuntimeError("No safe reset to the open pose")
                if not hand.armed:
                    hand.arm()
                trial.follow("near-open", first)
                pose, _ = trial.read("pre-approach")
                route = setup.guard.path(pose, ready)
                if not route:
                    raise RuntimeError("No safe path to the pre-contact pose")
                trial.follow("pre-contact approach", route)
                trial.close(ready, goal)
                pose, _ = trial.read("before return to open")
                route = setup.guard.path(pose, setup.opened)
                if not route:
                    raise RuntimeError("No safe return to the open pose")
                trial.follow("return to near-open", route)
                trial.log("finished", gesture=geometry.gesture)
        except (OSError, RuntimeError, ValueError) as exc:
            trial.log("stopped", reason=str(exc))
            raise
        finally:
            hand.armed = False


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        sys.exit(f"Stopped | {exc}")
