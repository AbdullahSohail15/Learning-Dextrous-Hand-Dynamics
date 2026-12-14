"""Run a guarded RH56E2 A–B–A fingertip task with a live encoder view."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from threading import Event, Thread
import time

import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "support"))
from live_cup_twin import LiveTrial, open_hand, show
from rh56_tactile import GROUPS
from run_calibrated_cup import ACTUATORS, FORCE_SETTING_G, HW_OF_SERVO, RealHand, SPEED_SETTING, Setup
from compare_smoothing import reversal_count

SEQUENCE = "ABA"
DIGIT = {"A": "Index", "B": "Middle"}
JOINT = {key: ACTUATORS.index(digit) for key, digit in DIGIT.items()}
TACTILE_GROUP = {group[0]: group for group in GROUPS}
APPROACH_LOAD_G = 70
INCREMENT_DEG = .45
TRACKING_DEG = 1.25
MAX_POST_CONTACT_DEG = 1.0
MODES = {ord("1"): "buttons", ord("2"): "foam", ord("3"): "dry"}


def ready_label(mode):
    names = {"buttons": "USB buttons", "foam": "secured foam pad", "dry": "empty hand"}
    return f"{names[mode]} selected | Press S with hands clear"


def external_keyboards():
    discovery = subprocess.run(
        ["hidutil", "list", "--ndjson", "--matching", '{"PrimaryUsagePage":1,"PrimaryUsage":6}'],
        capture_output=True, text=True, timeout=2, check=True,
    )
    devices = [json.loads(line) for line in discovery.stdout.splitlines() if line.strip()]
    return {
        record["IORegistryEntryID"]: record.get("Product", "External USB keyboard")
        for record in devices
        if record.get("type") == "device" and record.get("Transport") == "USB"
        and not record.get("Built-In", False)
    }


def wait_for_fixture(trial, shared, stop, switch_keys):
    detected = {}
    checked = set()
    next_scan = 0.
    previous_mode = None
    while not stop.is_set() and not shared["start"].wait(.15):
        trial.read("ready at open")
        mode = shared["mode"]
        if mode != previous_mode:
            checked.clear()
            next_scan = 0.
            previous_mode = mode
        if mode != "buttons":
            continue
        now = time.monotonic()
        if now >= next_scan:
            keyboards = external_keyboards()
            if keyboards != detected:
                detected = keyboards
                checked.clear()
            next_scan = now + .8
        while not stop.is_set():
            try:
                pressed = shared["fixture_keys"].get_nowait()
            except Empty:
                break
            if detected:
                checked.add(pressed)
        shared["fixture_ready"] = bool(detected and checked == {"A", "B"})
        a, b = switch_keys
        if not detected:
            shared["status"] = "Connect an external USB keyboard"
        elif not shared["fixture_ready"]:
            shared["status"] = f"On the external keyboard, tap {a} and {b} once to check input"
        else:
            shared["status"] = f"{a} for index, {b} for middle | Secure keyboard, clear hands, press S"
    return detected


class ButtonTask:
    def __init__(self, trial, mode, travel_deg, keyboard):
        self.trial = trial
        self.mode = mode
        self.travel_deg = travel_deg
        self.keyboard = keyboard

    def take_keys(self):
        keys = []
        while True:
            try:
                keys.append(self.keyboard.get_nowait())
            except Empty:
                return keys

    def pad(self, digit, phase):
        self.trial.tactile.update(TACTILE_GROUP[digit])
        peaks = {label: int(grid.max()) for label, (_, grid, _) in self.trial.tactile.patches.items()}
        self.trial.log("tactile", phase=phase, patch_peak_counts=peaks)
        return max(peaks[f"{digit} Tip"], peaks[f"{digit} Pad"])

    def press(self, key, rest, number):
        trial, joint, digit = self.trial, JOINT[key], DIGIT[key]
        phase = f"{number} · {key} / {digit}"
        if self.mode != "dry":
            deadline = time.monotonic() + 1.25
            while self.pad(digit, f"{phase} unloaded check"):
                trial.read(phase)
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{digit} tactile signal stayed active at rest")
        stamp = time.monotonic()
        self.take_keys()
        pose = trial.read(phase)
        end = rest.copy()
        end[joint] = rest[joint] + np.deg2rad(self.travel_deg)
        trial.screen_segment(pose, end)
        keyboard_events, angles = [], [np.degrees(pose)]
        tactile_peak = 0
        contact_angle = None
        peak_load = abs(float(trial.last_force[joint]))
        reason = "travel limit"
        step_count = int(np.ceil(self.travel_deg / INCREMENT_DEG))
        for command in np.linspace(rest[joint], end[joint], step_count + 1)[1:]:
            pose = trial.read(phase)
            peak_load = max(peak_load, abs(float(trial.last_force[joint])))
            keyboard_events.extend(self.take_keys())
            if keyboard_events:
                if self.mode == "buttons":
                    reason = "key event"
                    break
                keyboard_events.clear()
            if peak_load >= APPROACH_LOAD_G:
                reason = "approach load limit"
                break
            if self.mode != "dry":
                reading = self.pad(digit, phase)
                tactile_peak = max(tactile_peak, reading)
                if reading and contact_angle is None:
                    contact_angle = float(pose[joint])
                if self.mode == "foam" and contact_angle is not None:
                    reason = "tactile contact"
                    break
                if contact_angle is not None and command > contact_angle + np.deg2rad(MAX_POST_CONTACT_DEG):
                    reason = "post-contact travel limit"
                    break
                pose = trial.read(phase)
                peak_load = max(peak_load, abs(float(trial.last_force[joint])))
                if peak_load >= APPROACH_LOAD_G:
                    reason = "approach load limit"
                    break
                if self.mode == "buttons" and not self.keyboard.empty():
                    keyboard_events.extend(self.take_keys())
                    reason = "key event"
                    break
            goal = pose.copy()
            goal[joint] = command
            raw = trial.setup.mapping.raw_hw_of_p(goal)
            pose = self.step_joint(joint, raw, pose, phase)
            angles.append(np.degrees(pose))
        else:
            pose = trial.read(phase)
            peak_load = max(peak_load, abs(float(trial.last_force[joint])))
            if self.mode != "dry":
                reading = self.pad(digit, phase)
                tactile_peak = max(tactile_peak, reading)
                if reading and contact_angle is None:
                    contact_angle = float(pose[joint])
        trial.move(rest, f"{phase} release", step_deg=1.0, tracking_deg=1.8, joint=joint)
        trial.stop.wait(.12)
        if self.mode == "buttons":
            keyboard_events.extend(self.take_keys())
        key_values = [value for _, value in keyboard_events]
        if self.mode == "buttons":
            success = key_values == [key]
        elif self.mode == "foam":
            success = contact_angle is not None
        else:
            success = reason == "travel limit"
        success = success and reason != "approach load limit"
        row = dict(step=number, expected=key, digit=digit, mode=self.mode, passed=success,
                   reason=reason, electrical_presses=key_values, tactile_peak_counts=tactile_peak,
                   peak_tared_load_g=peak_load, press_reversals=sum(reversal_count(np.asarray(angles))),
                   seconds=time.monotonic()-stamp)
        if self.mode == "buttons":
            row["first_press_latency_s"] = next((t - stamp for t, value in keyboard_events if value == key), None)
            row["missed_press"] = key not in key_values
            row["extra_presses"] = len(key_values) - int(key in key_values)
        trial.log("tap_result", **row)
        print(f"{phase} | {'PASS' if success else 'MISS'} | {reason}", flush=True)
        return row

    def step_joint(self, joint, raw, pose, phase):
        trial = self.trial
        command = trial.setup.mapping.p_of_raw_hw(raw)
        endpoint = pose.copy()
        endpoint[joint] = command[joint]
        trial.screen_segment(pose, endpoint)
        channel = HW_OF_SERVO[joint]
        packet = [value if i == channel else -1 for i, value in enumerate(raw)]
        trial.device.write("ANGLE_SET", packet)
        trial.log("command", phase=phase, raw_angle_hw=packet, angle_deg=np.degrees(endpoint).tolist())
        deadline = time.monotonic() + 1.25
        while not trial.stop.wait(.055):
            pose = trial.read(phase)
            if (not self.keyboard.empty() or abs(trial.last_force[joint]) >= APPROACH_LOAD_G
                    or abs(np.degrees(pose[joint] - command[joint])) <= TRACKING_DEG):
                return pose
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{ACTUATORS[joint]} failed to follow the tap target")
        raise RuntimeError("Operator stopped the task")


def old_reference(path):
    if path is None:
        return None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("phase") == "pre-arm":
                force = np.asarray(row["force_g"], dtype=float)
                if force.shape == (6,) and np.isfinite(force).all():
                    return force
                break
    raise ValueError("The baseline file has no valid unloaded pre-arm readings")


def acquire(args, setup, path, shared, stop, reference):
    try:
        with path.open("x", buffering=1) as stream, RealHand(
                args.port, sigma=SPEED_SETTING, force_set=FORCE_SETTING_G,
                servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
            trial = LiveTrial(hand, setup, stream, shared, stop)
            try:
                shared["status"] = "Clear the hand and fixture | Press R to open"
                shared["stage"] = "needs_open"
                while not stop.is_set() and not shared["open"].wait(.2):
                    trial.read("awaiting empty-hand confirmation")
                if stop.is_set():
                    return
                shared["stage"] = "opening"
                shared["status"] = "Opening the empty hand"
                open_hand(trial, setup, reference)
                stop.wait(.35)
                rest = trial.read("tap starting pose")
                if np.max(np.abs(np.degrees(rest - setup.opened))) > 2:
                    raise RuntimeError("The hand did not reach the calibrated open pose")
                trial.fixed = {i: value for i, value in enumerate(rest) if i not in JOINT.values()}
                trial.arm()
                shared["status"] = "Taring the open hand"
                trial.tactile.tare(stop)
                shared["status"] = ready_label(shared["mode"])
                shared["stage"] = "select"
                print(shared["status"], flush=True)
                keyboards = wait_for_fixture(trial, shared, stop, args.switch_keys)
                if stop.is_set():
                    return
                shared["stage"] = "running"
                mode = shared["mode"]
                if mode == "buttons" and not keyboards.keys() & external_keyboards().keys():
                    raise RuntimeError("The tested USB keyboard disconnected")
                travel = args.travel_deg if args.travel_deg is not None else (4. if mode == "dry" else 10.)
                if mode != "dry":
                    baseline = [trial.pad(digit, "tap baseline") for digit in DIGIT.values()]
                    if any(baseline):
                        raise RuntimeError("A fingertip is already touching the fixture at rest")
                for joint in JOINT.values():
                    target = rest.copy()
                    target[joint] += np.deg2rad(travel)
                    trial.screen_segment(rest, target)
                trial.log("sequence_started", mode=mode, travel_deg=travel,
                          switch_keys=args.switch_keys if mode == "buttons" else None,
                          external_keyboards=list(keyboards.values()) if mode == "buttons" else [])
                task = ButtonTask(trial, mode, travel, shared["keyboard"])
                rows = []
                for number, key in enumerate(SEQUENCE, 1):
                    shared["status"] = f"{number}/3 | {key} with {DIGIT[key]}"
                    rows.append(task.press(key, rest, number))
                    if rows[-1]["reason"] == "approach load limit":
                        raise RuntimeError("Finger load reached the pilot limit")
                trial.log("sequence_result", mode=mode, planned=SEQUENCE,
                          passed=all(row["passed"] for row in rows), trials=rows)
                shared["status"] = f"Completed {mode} sequence | {sum(r['passed'] for r in rows)}/3"
                print(shared["status"], flush=True)
            except (OSError, RuntimeError, ValueError) as exc:
                trial.log("stopped", reason=str(exc))
                print(f"Stopped | {exc}", flush=True)
            finally:
                shared["stage"] = "done"
                hand.armed = False
            while not stop.wait(.20):
                trial.read("read-only monitoring")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        shared["status"] = str(exc)
        print(f"Monitoring ended | {exc}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("buttons", "foam", "dry"), default="dry")
    parser.add_argument("--port", required=True)
    parser.add_argument("--travel-deg", type=float)
    parser.add_argument("--switch-keys", default="JK", help="Two adjacent keyboard letters for A then B")
    parser.add_argument("--force-baseline-from", type=Path)
    args = parser.parse_args()
    args.switch_keys = args.switch_keys.upper()
    if (len(args.switch_keys) != 2 or len(set(args.switch_keys)) != 2
            or any(key not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" or key in "RSX" for key in args.switch_keys)):
        parser.error("Choose two different letters other than R, S, or X")
    if args.travel_deg is not None and not 0 < args.travel_deg <= 12:
        parser.error("Choose a travel between 0 and 12 degrees")
    torch.set_num_threads(1)
    setup = Setup()
    results = STEP / "results"
    path = results / f"physical_taps_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    reference = old_reference(args.force_baseline_from)
    stop = Event()
    shared = dict(open=Event(), start=Event(), keyboard=SimpleQueue(), fixture_keys=SimpleQueue(),
                  fixture_ready=False, mode=args.mode)
    switch_codes = dict(zip(map(ord, args.switch_keys), "AB"))
    # The shared viewer expects a ball geometry, which stays hidden in this task.
    args.diameter_mm, args.center_mm = 40, (40, 0, 105)

    def key_callback(key):
        if key in switch_codes:
            logical = switch_codes[key]
            if shared.get("stage") == "running" and shared["mode"] == "buttons":
                shared["keyboard"].put((time.monotonic(), logical))
            elif shared.get("stage") == "select" and shared["mode"] == "buttons":
                shared["fixture_keys"].put(logical)
            return True
        if key == ord("R"):
            if shared.get("stage") == "needs_open":
                shared["open"].set()
            return True
        if key in MODES:
            if shared.get("stage") == "select":
                shared["mode"] = MODES[key]
                shared["fixture_ready"] = False
                shared["status"] = ready_label(shared["mode"])
            return True
        if key == ord("S"):
            if shared.get("stage") == "select" and (shared["mode"] != "buttons" or shared["fixture_ready"]):
                shared["stage"] = "starting"
                shared["start"].set()
            return True
        return False

    print(f"Run log {path}", flush=True)
    worker = Thread(target=acquire, args=(args, setup, path, shared, stop, reference), daemon=True)
    show(args, shared, stop, worker, on_key=key_callback,
         controls=f"R opens empty hand | 1 USB keys {args.switch_keys[0]}/{args.switch_keys[1]} · 2 foam · 3 empty hand\nS starts A → B → A | X stops motion commands")


if __name__ == "__main__":
    main()
