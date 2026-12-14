"""Present the 12 Step 8 gestures with a live MuJoCo hand view."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from threading import Event
import time

import mujoco
from mujoco import viewer
import numpy as np
import torch

from benchmark_gestures import choices, staged_open_targets
from compare_three_controllers import (
    D2R, FEEDBACK_POLICY, FORCE_SETTING_G, HW_OF_SERVO, Hardware, RealHand,
    Setup, Simulation, execute_sequence,
)
from live_open_twin import build_scene, frame_hand
from rh56_twin import pose_mapper

STEP = Path(__file__).resolve().parent
REHEARSAL = STEP / "feedback_fix/mujoco_summary.json"
DISPLAY_HOLD_S = 1.2


class TwinDisplay:
    def __init__(self, window, apply_pose, mapping, source, stop):
        self.window = window
        self.apply_pose = apply_pose
        self.mapping = mapping
        self.hardware_order = np.argsort(HW_OF_SERVO)
        self.source = source
        self.stop = stop

    def running(self):
        return self.window.is_running() and not self.stop.is_set()

    def check_running(self):
        if not self.running():
            raise RuntimeError("the demonstration window closed")

    def caption(self, status):
        self.check_running()
        self.window.set_texts((None, None, self.source, status))

    def update(self, pose):
        self.check_running()
        # Preserve feedback outside the command limits when mapping the live pose.
        span = self.mapping.r_open - self.mapping.r_closed
        raw = self.mapping.r_open - pose * span / self.mapping.hi
        with self.window.lock():
            self.apply_pose(raw[self.hardware_order])
        self.window.sync()


class DemoHand(RealHand):
    def __init__(self, port, setup, display):
        super().__init__(port, sigma=setup.sigma, force_set=FORCE_SETTING_G,
                         servo_map=setup.calibration, hi=setup.kin.hi.numpy())
        self.display = display

    def advance(self, target):
        self.display.check_running()
        pose, force = super().advance(target)
        self.display.update(pose)
        return pose, force


class DemoHardware(Hardware):
    def sample(self):
        self.hand.display.check_running()
        pose, force, stamp = super().sample()
        self.hand.display.update(pose)
        return pose, force, stamp

    def send(self, proposed, force):
        self.hand.display.check_running()
        return super().send(proposed, force)


class DemoSimulation(Simulation):
    def __init__(self, setup, display):
        super().__init__(setup)
        self.display = display
        super().ready()
        self.wall_start = None

    def ready(self, target=None):
        target = self.setup.opened if target is None else target
        pose, _, _ = self.sample()
        run_motion(self.setup, self, "direct", pose, target, "Preparatory move", 0)
        return self.sample()[0]

    def send(self, proposed, force):
        if self.display:
            self.display.check_running()
            if self.wall_start is None:
                self.wall_start = time.monotonic() - self.sample()[2]
        applied = super().send(proposed, force)
        if self.contacts:
            raise RuntimeError("MuJoCo reported contact during the rehearsal")
        if self.display:
            pose, _, stamp = self.sample()
            remaining = self.wall_start + stamp - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            self.display.update(pose)
        return applied


def run_motion(setup, environment, controller, pose, target, label, seed, *, settle_s=0.5):
    status, rows, *_ = execute_sequence(setup, environment, controller, pose, seed,
                                        tasks=((label, target),), settle_s=settle_s)
    if status != "complete":
        raise RuntimeError(f"{label}: {status}")
    return rows[-1][5]


def reopen(setup, environment):
    pose, _, _ = environment.sample()
    for target in staged_open_targets(setup, pose):
        pose = environment.ready(target)
    return pose


def present(setup, environment, library, display, loop):
    passes = 0
    while True:
        for index, case in enumerate(library, start=1):
            label = f"{index}/{len(library)}  {case['label']}"
            if display:
                display.caption(label)
            print(label, flush=True)
            start = setup.mapping.p_of_raw_hw(case["start_raw"])
            pose, _, _ = environment.sample()
            if np.max(np.abs(pose - start)) >= 2 * D2R:
                pose = environment.ready(start)
            target = setup.mapping.p_of_raw_hw(case["target_raw"])
            error = run_motion(setup, environment, "full", pose, target, case["label"],
                               case["number"], settle_s=DISPLAY_HOLD_S)
            print(f"    Held target at {error:.2f} deg joint RMSE", flush=True)
            if display:
                display.caption(f"{label}  |  Returning near-open")
            pose = reopen(setup, environment)
        passes += 1
        print(f"Completed pass {passes}: all {len(library)} gestures", flush=True)
        if not loop:
            return pose


def verify_rehearsal(setup, library):
    rehearsal = json.loads(REHEARSAL.read_text())
    if (not rehearsal["passed"] or rehearsal["targets"] != library
            or rehearsal["config"] != setup.config()
            or rehearsal.get("feedback_policy") != FEEDBACK_POLICY
            or "full" not in rehearsal.get("controllers", [])):
        raise RuntimeError("The demonstration must match the passing Step 8 MuJoCo rehearsal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", type=Path, help="Physical USB-to-RS485 port for the live twin")
    mode.add_argument("--simulate", action="store_true", help="Rehearse in MuJoCo")
    parser.add_argument("--at-bench", action="store_true")
    parser.add_argument("--loop", action="store_true", help="Repeat the whole program until the window closes")
    parser.add_argument("--headless", action="store_true", help="Verify the simulated sequence without a window")
    args = parser.parse_args()
    if args.port and (not args.at_bench or not args.port.exists()):
        parser.error("Physical mode requires --at-bench and an available serial port")
    if args.headless and (not args.simulate or args.loop):
        parser.error("--headless is for a single simulated pass")

    torch.set_num_threads(1)
    setup = Setup()
    library = choices(setup)
    if args.port:
        verify_rehearsal(setup, library)
    begin, stop = Event(), Event()

    def on_key(key):
        if key == ord(" "):
            begin.set()
        elif key == ord("Q"):
            stop.set()

    with ExitStack() as window_stack:
        display = None
        if args.headless:
            begin.set()
        else:
            model = build_scene()
            data = mujoco.MjData(model)
            apply_pose = pose_mapper(model, data)
            window = window_stack.enter_context(viewer.launch_passive(
                model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False))
            with window.lock():
                frame_hand(window.cam)
            source = "Live RH56E2 feedback" if args.port else "MuJoCo rehearsal"
            display = TwinDisplay(window, apply_pose, setup.mapping, source, stop)
            display.caption("Full stack  |  Space to start  |  Q to stop")
            print("Click the MuJoCo window and press Space once. Press Q or close the window to stop.", flush=True)

        try:
            with ExitStack() as session:
                if args.port:
                    hand = session.enter_context(DemoHand(str(args.port), setup, display))
                    environment = DemoHardware(setup, hand)
                else:
                    environment = DemoSimulation(setup, display)

                while not begin.is_set():
                    pose = hand.read_p() if args.port else environment.sample()[0]
                    display.update(pose)
                    time.sleep(0.06)

                if args.port:
                    display.check_running()
                    if setup.guard.pen(hand.read_p()) > 1e-7:
                        raise RuntimeError("Initial pose missed the Step 8 clearance margin")
                    hand.arm()
                    display.caption("Preparing the right hand")
                    reopen(setup, environment)
                    hand.arm()  # Match the Step 8 force tare in the near-open pose.
                pose = present(setup, environment, library, display, args.loop)
            if display:
                display.caption("Complete  |  12 gestures")
                display.update(pose)
                while display.running():
                    time.sleep(0.05)
        except RuntimeError:
            if display is None or display.running():
                raise
            print("Demonstration stopped", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
