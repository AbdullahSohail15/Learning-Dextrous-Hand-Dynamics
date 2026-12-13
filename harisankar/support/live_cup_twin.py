"""Show the actual RH56E2 encoder pose and tactile readings in an upright MuJoCo view."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from threading import Event, Thread
import time

import mujoco
from mujoco import viewer
import numpy as np
import torch

from run_calibrated_cup import ACTUATORS, DIGITS, CupTrial, FORCE_SETTING_G, RealHand, Setup, SPEED_SETTING
from sim_tactile_hold import LABELS, TactileCup
from verify_calibrated_cup import place

HERE = Path(__file__).resolve().parent


class LiveTrial(CupTrial):
    def __init__(self, hand, setup, stream, shared, stop, **kwargs):
        super().__init__(hand, setup, stream, **kwargs)
        self.shared = shared
        self.stop = stop

    def read(self, phase):
        if self.stop.is_set():
            raise RuntimeError("Viewer closed or stopped by operator")
        return super().read(phase)

    def log(self, kind, **fields):
        super().log(kind, **fields)
        receive(self.shared, dict(kind=kind, **fields))


def receive(shared, record):
    if record["kind"] == "feedback":
        shared["feedback"] = time.monotonic(), record
    elif record["kind"] == "tactile":
        shared["peaks"] = record["patch_peak_counts"]
    elif record["kind"] == "ball_supported":
        shared["ball_supported"] = True
    elif record["kind"] in ("stopped", "finished"):
        shared["status"] = record.get("reason", record["kind"])
        shared["ball_supported"] = False


def open_hand(trial, setup, reference):
    trial.read("open preflight")
    if reference is not None:
        trial.hand.force_tare = reference
        trial.hand.armed = True
        trial.read("unloaded force check")
        trial.hand.armed = False
    trial.arm()
    if reference is not None:
        trial.hand.force_tare = reference
    try:
        pose = trial.read("before opening")
        route = setup.guard.path(pose, setup.opened)
        if not route:
            raise RuntimeError("No clearance-checked route to the calibrated open pose")
        for waypoint in route:
            pose = trial.move(waypoint, "opening empty hand", step_deg=1.4, tracking_deg=1.8)
        error = float(np.max(np.abs(np.degrees(pose - setup.opened))))
        trial.log("open_verified", pose_deg=np.degrees(pose).tolist(), max_error_deg=error)
        trial.shared["status"] = f"Calibrated open | maximum error {error:.2f} degrees"
        print(trial.shared["status"], flush=True)
    finally:
        # Do not overwrite the last position command with an encoder sample on close.
        trial.hand.armed = False


def check_fixture_route(trial, start, route, center):
    cup = TactileCup(radius_m=trial.radius_m)
    fingers = [i for i, label in cup.labels.items()
               if label in DIGITS and "_collision_" in cup.model.geom(i).name]
    for end in route:
        trial.screen_segment(start, end)
        steps = max(1, int(np.ceil(np.max(np.abs(np.degrees(end - start))) / .5)))
        for pose in np.linspace(start, end, steps + 1):
            place(cup, pose, pose, center)
            if min(mujoco.mj_geomDistance(cup.model, cup.data, geom, cup.ball_geom, .12, None)
                   for geom in fingers) < .002:
                raise RuntimeError("The approach comes too close to the ball before the grasp")
        start = end


def wait_for_key(trial, keys, *, monitor_grip=False):
    missed = 0
    while not trial.stop.is_set():
        for key in keys:
            if trial.shared[key].is_set():
                trial.shared[key].clear()
                return key
        peaks, _ = trial.read_contacts("live monitoring", announce=False)
        if monitor_grip:
            missed = 0 if all(peaks[digit] for digit in trial.required_digits) else missed + 1
            if missed >= 2:
                raise RuntimeError("Grip contact was lost. Keep hands clear and leave the catch tray in place.")
    raise RuntimeError("Viewer closed or stopped by operator")


def keyed_grasp(trial, setup, plan, reference):
    shared = trial.shared
    shape = plan["supported_ball_pose_plan"]
    loading = np.deg2rad(shape["loading_pose_deg"])
    target = np.deg2rad(shape["hold_pose_deg"])
    center = np.asarray(shape["ball_center_mm"]) / 1000
    opened = trial.read("open grasp preflight")
    if np.max(np.abs(np.degrees(opened - setup.opened))) > 2:
        raise RuntimeError("The hand must be at its calibrated open pose before arming the S key")
    route = setup.guard.path(opened, loading)
    if not route:
        raise RuntimeError("No safe path from open to the loading pose")
    check_fixture_route(trial, opened, route, center)
    trial.screen_segment(loading, target)
    trial.arm()
    if reference is not None:
        trial.hand.force_tare = reference
    trial.read("unloaded grasp preflight")
    trial.tactile.tare(trial.stop)
    baseline, _ = trial.read_contacts("empty baseline", announce=False)
    if any(baseline[digit] for digit in trial.required_digits):
        raise RuntimeError("The grip pads show contact at the empty-hand baseline")
    shared["stage"] = "ready"
    shared["status"] = "Ready | Place the ball on its support, clear hands, press S"
    print(shared["status"], flush=True)
    wait_for_key(trial, ("start",))
    shared["stage"] = "moving"
    shared["status"] = "Moving from open to the loading pose"
    trial.log("ball_supported")
    start = trial.read("start key")
    check_fixture_route(trial, start, route, center)
    for waypoint in route:
        trial.move(waypoint, "supported approach", step_deg=1.25, tracking_deg=1.8)
    trial.check_loading(target, center)
    shared["status"] = "Closing with tactile feedback"
    trial.close_to_contact(target)
    trial.verify_supported_hold()
    shared["stage"] = "holding"
    shared["status"] = "Contact verified | Withdraw support clear of the fingers, then press V"
    print(shared["status"], flush=True)
    if wait_for_key(trial, ("verify", "release"), monitor_grip=True) == "verify":
        shared["stage"] = "moving"
        shared["status"] = "Verifying tactile contact with support removed"
        trial.verify_supported_hold(supported=False)
        shared["stage"] = "verified"
        shared["status"] = "Five-second hold verified | Press O to release into the catch tray"
        print(shared["status"], flush=True)
        wait_for_key(trial, ("release",), monitor_grip=True)
    shared["stage"] = "moving"
    shared["status"] = "Opening over the catch tray"
    current = trial.read("release preflight")
    route = setup.guard.path(current, opened)
    if not route:
        raise RuntimeError("No clearance-checked release path")
    for waypoint in route:
        trial.move(waypoint, "opening after grasp", step_deg=1.25, tracking_deg=1.8)
    trial.log("finished")
    shared["stage"] = "done"
    shared["status"] = "Returned to open | Read-only monitoring"


def acquire(args, setup, path, reference, shared, stop):
    try:
        with path.open("x", buffering=1) as stream, RealHand(
                args.port, sigma=SPEED_SETTING, force_set=FORCE_SETTING_G, servo_map=setup.calibration,
                hi=setup.kin.hi.numpy()) as hand:
            if args.grasp_plan:
                plan = args.grasp_plan
                target = np.deg2rad(plan["supported_ball_pose_plan"]["hold_pose_deg"])
                fixed = {ACTUATORS.index(name): target[ACTUATORS.index(name)] for name in plan["fixed_digits"]}
                trial = LiveTrial(hand, setup, stream, shared, stop, radius_m=plan["ball_radius_m"],
                                  required_digits=tuple(plan["required_digits"]), fixed=fixed)
                try:
                    if args.open:
                        open_hand(trial, setup, reference)
                    keyed_grasp(trial, setup, plan, reference)
                except (OSError, RuntimeError, ValueError) as exc:
                    shared["stage"] = "done"
                    trial.log("stopped", reason=str(exc))
                    print(f"Grasp stopped | {exc}", flush=True)
                finally:
                    hand.armed = False
            else:
                trial = LiveTrial(hand, setup, stream, shared, stop)
            if args.open and not args.grasp_plan:
                try:
                    open_hand(trial, setup, reference)
                except (OSError, RuntimeError, ValueError) as exc:
                    trial.log("stopped", reason=str(exc))
                    print(f"Opening stopped | {exc}", flush=True)
                finally:
                    hand.armed = False
            shared["status"] = shared.get("status", "Read-only live feedback")
            if stop.is_set():
                return
            if not args.grasp_plan:
                trial.tactile.tare(stop)
            while not stop.is_set():
                if trial.tactile.tared:
                    trial.read_contacts("live monitoring", announce=False)
                else:
                    trial.read("live monitoring")
                stop.wait(.06)
    except (OSError, RuntimeError, ValueError) as exc:
        shared["status"] = str(exc)
        print(f"Live monitoring ended | {exc}", flush=True)


def tail(path, shared, stop):
    while not path.exists() and not stop.wait(.05):
        pass
    if stop.is_set():
        return
    with path.open() as stream:
        while not stop.is_set():
            previous = stream.tell()
            line = stream.readline()
            if not line.endswith("\n"):
                stream.seek(previous)
                stop.wait(.03)
                continue
            receive(shared, json.loads(line))


def show(args, shared, stop, worker, *, on_key=None, controls=None):
    radius = args.diameter_mm / 2000
    cup = TactileCup(radius_m=radius)
    model, data = cup.model, cup.data
    center = np.asarray(args.center_mm) / 1000
    faded = center.copy()
    faded[2] = -1.0
    reference = Event()

    def callback(key):
        if on_key is not None and on_key(key):
            return
        if key == ord("B"):
            if reference.is_set():
                reference.clear()
            else:
                reference.set()
        elif key == ord("S") and shared.get("stage") == "ready":
            shared["start"].set()
        elif key == ord("V") and shared.get("stage") == "holding":
            shared["verify"].set()
        elif key == ord("O") and shared.get("stage") in ("holding", "verified"):
            shared["release"].set()
        elif key == ord("X"):
            stop.set()

    with viewer.launch_passive(model, data, key_callback=callback, show_left_ui=False, show_right_ui=False) as window:
        window.cam.lookat[:] = (.028, 0, .119)
        window.cam.distance = .40
        window.cam.azimuth = 180
        window.cam.elevation = -9
        window.opt.geomgroup[3] = 0
        worker.start()
        while window.is_running() and not stop.is_set():
            frame = shared.get("feedback")
            stale = frame is None or time.monotonic() - frame[0] > 2
            marker_on = reference.is_set() or shared.get("ball_supported", False) or shared.get("stage") == "ready"
            if frame:
                pose = np.deg2rad(frame[1]["angle_deg"])
                with window.lock():
                    place(cup, pose, pose, center if marker_on else faded)
            peaks = shared.get("peaks", {})
            rows = {name: max((v for key, v in peaks.items() if key.split()[0] == name), default=0)
                    for name in LABELS}
            title = "Stale encoder data" if stale else "Live encoder pose"
            text = shared.get("status")
            if not text:
                text = "Waiting for hardware feedback" if frame is None else frame[1]["phase"]
            scale = mujoco.mjtFontScale.mjFONTSCALE_100
            grid = mujoco.mjtGridPos
            window.set_texts([
                (scale, grid.mjGRID_TOPLEFT, "RH56E2 Right Hand", f"{title}\n{text}"),
                (scale, grid.mjGRID_TOPRIGHT, "\n".join(LABELS), "\n".join(str(v) for v in rows.values())),
                (scale, grid.mjGRID_BOTTOMLEFT, "Tactile peak counts",
                 controls or ("B toggles reference ball | X stops the session" if not marker_on
                              else "Ball marker shows fixture position | X stops the session")),
            ])
            window.sync()
            stop.wait(.025)
    stop.set()
    worker.join(timeout=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Serial port for hardware mode")
    parser.add_argument("--open", action="store_true", help="Command the calibrated open pose on an empty hand")
    parser.add_argument("--mirror-log", type=Path, help="Follow a grasp controller log without opening the serial port")
    parser.add_argument("--grasp-plan", type=Path, help="Enable the S key with a validated grasp plan")
    parser.add_argument("--force-baseline-from", type=Path)
    parser.add_argument("--diameter-mm", type=float, default=40)
    parser.add_argument("--center-mm", type=float, nargs=3, default=(40, 0, 105))
    args = parser.parse_args()
    if args.grasp_plan:
        if args.mirror_log:
            parser.error("A keyed grasp uses the open physical hand with direct encoder feedback")
        args.grasp_plan = json.loads(args.grasp_plan.read_text())
        plan = args.grasp_plan
        if not plan["simulation_with_idealized_support"]["passed"]:
            parser.error("The grasp plan must pass the supported-approach simulation")
        if not {"Thumb"} < set(plan["required_digits"]) <= set(DIGITS):
            parser.error("The plan needs the thumb and an opposing digit")
        if not set(plan["fixed_digits"]) <= set(DIGITS) - set(plan["required_digits"]):
            parser.error("Stationary digits must be outside the grasp contact group")
        args.diameter_mm = 2000 * plan["ball_radius_m"]
        args.center_mm = plan["supported_ball_pose_plan"]["ball_center_mm"]
    if args.mirror_log and args.open:
        parser.error("--open requires direct access to the physical hand")
    if not np.isfinite(args.diameter_mm) or args.diameter_mm <= 0:
        parser.error("Ball diameter must be positive")
    reference = None
    if args.force_baseline_from:
        with args.force_baseline_from.open() as source:
            for line in source:
                record = json.loads(line)
                if record.get("phase") == "pre-arm":
                    reference = np.asarray(record["force_g"])
                    break
        if reference is None or reference.shape != (6,) or not np.isfinite(reference).all():
            parser.error("The baseline log needs six finite unloaded pre-arm readings")
    stop = Event()
    shared = {key: Event() for key in ("start", "verify", "release")}
    if args.mirror_log:
        worker = Thread(target=tail, args=(args.mirror_log, shared, stop), daemon=True)
    else:
        torch.set_num_threads(1)
        setup = Setup()
        path = HERE / "runs" / f"live_open_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
        print(f"Live log {path}", flush=True)
        worker = Thread(target=acquire, args=(args, setup, path, reference, shared, stop), daemon=True)
    show(args, shared, stop, worker)


if __name__ == "__main__":
    main()
