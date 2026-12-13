"""Single-window tactile grasp and squeeze check for the right RH56E2."""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk
import torch

from rh56_tactile import BASELINE_SAMPLES, GROUPS, TactileDisplay

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "step_7"))
from compare_three_controllers import HW_OF_SERVO, RealHand, Setup
from inspire_rh56e2_driver.protocol import unpack_u16

SPEED_SETTING = 90
FORCE_SETTING_G = 150
FORCE_STOP_G = 180
SQUEEZE_DEG = 0.35
HOLD_SECONDS = 5
ACTUATORS = ("Thumb rotation", "Thumb bend", "Index", "Middle", "Ring", "Little")
SQUEEZE_JOINTS = [1, 5]


class HoldTactile(TactileDisplay):
    """Keep the unloaded baseline fixed throughout pressing and holding."""

    def __init__(self, device, scale):
        def read(address, size):
            return [v for offset in range(0, size, 240)
                    for v in unpack_u16(device.read_register(address + offset, min(240, size - offset)))]

        super().__init__(None, read, scale)
        self.tared = False
        self.display_note = "Raw taxel counts • unloaded baseline pending"
        for name, _, prefix, specs in GROUPS:
            self.baselines[name] = np.zeros(sum(rows * cols for _, rows, cols, _ in specs), dtype=np.int32)
            self.noise_limits[name] = np.zeros_like(self.baselines[name])
            for suffix, rows, cols, _ in specs:
                self.patches[f"{name} {suffix}".strip()] = (prefix, np.zeros((rows, cols), dtype=np.int32), deque())

    def filter_patch(self, label, grid, group, region, raw, now):
        if not self.tared:
            return grid
        positive = (raw > self.baselines[group][region]).reshape(grid.shape)
        active = (grid >= 12) & positive
        adjacent = np.zeros_like(active)
        adjacent[:-1] |= active[1:]
        adjacent[1:] |= active[:-1]
        adjacent[:, :-1] |= active[:, 1:]
        adjacent[:, 1:] |= active[:, :-1]
        return np.where(active & adjacent, grid, 0)

    def tare(self, stop):
        self.tared = False
        for group in GROUPS:
            if stop.is_set():
                return False
            self.update(group, baseline=True)
        self.tared = True
        self.display_note = "Tared taxel counts • noise and isolated spikes filtered"
        return True

    def scan(self):
        for group in GROUPS:
            self.update(group)
        return {label: int(grid.max()) for label, (_, grid, _) in self.patches.items()}


class HoldSession:
    def __init__(self, hand, setup, stream, args):
        self.hand, self.setup, self.stream = hand, setup, stream
        self.device = hand.hand
        self.tactile = HoldTactile(self.device, args.scale)
        self.motion_enabled = args.enable_squeeze
        self.force_zero = None
        self.command = None
        self.started = None
        self.requires_contact = False
        self.verified = False
        self.status = "Live raw readings. Tare with the hand empty."

    def event(self, **fields):
        self.stream.write(json.dumps(dict(t_s=time.monotonic(), **fields)) + "\n")
        self.stream.flush()

    def read_state(self):
        raw = np.asarray(self.device.read("ANGLE_ACT"), dtype=int)
        if raw.shape != (6,) or np.any((raw < 0) | (raw > 1000)):
            raise RuntimeError(f"Invalid encoder feedback {raw.tolist()}")
        pose = self.setup.mapping.p_of_raw_hw(raw)
        absolute = np.asarray(self.device.read("FORCE_ACT"), dtype=float)[HW_OF_SERVO]
        force = absolute if self.force_zero is None else absolute - self.force_zero
        return pose, force, self.device.read("ERROR")

    def hold(self):
        if self.hand.armed:
            self.hand.hold()
            self.hand.armed = False
        self.command = None

    def guard(self, pose, force, faults):
        if any(faults):
            raise RuntimeError(f"Actuator fault bytes {faults}")
        if self.force_zero is not None and np.max(np.abs(force)) > FORCE_STOP_G:
            joint = ACTUATORS[int(np.argmax(np.abs(force)))]
            raise RuntimeError(f"{joint} reached {np.max(np.abs(force)):.1f} g tared load")
        if self.setup.guard.pen(pose) > 1e-7:
            raise RuntimeError("Measured hand pose exceeded the clearance limit")

    @staticmethod
    def contacts(peaks):
        return [any(value > 0 for patch, value in peaks.items() if patch.startswith(digit))
                for digit in ("Thumb ", "Little ")]

    def supports_ball(self, peaks):
        return all(self.contacts(peaks))

    def perform(self, action, stop):
        if action == "tare":
            self.hold()
            self.started, self.requires_contact, self.verified = None, False, False
            self.force_zero = None
            forces = [np.asarray(self.device.read("FORCE_ACT"), dtype=float)[HW_OF_SERVO]
                      for _ in range(BASELINE_SAMPLES)]
            if self.tactile.tare(stop):
                self.force_zero = np.median(forces, axis=0)
                self.status = "Tared. Place the ball on its support and clear your hands."
                self.event(status="unloaded tare", force_zero_g=self.force_zero.tolist())
            return
        if action == "stop":
            self.hold()
            self.started = None
            self.status = "Squeeze disabled. Hand holding its last measured pose."
            return

        pose, force, faults = self.read_state()
        self.guard(pose, force, faults)
        if self.force_zero is None:
            self.status = "Tare with the hand empty first."
            return
        if action == "arm":
            if not self.motion_enabled:
                self.status = "Read-only mode. Squeeze controls are disabled."
                return
            self.command = self.hand.arm()
            self.started, self.requires_contact, self.verified = None, False, False
            self.status = "Squeeze enabled. Down closes thumb bend and little finger one step."
            self.event(status="squeeze enabled", angle_deg=np.degrees(self.command).tolist())
            return

        peaks = self.tactile.scan()
        pose, force, faults = self.read_state()
        self.guard(pose, force, faults)
        supported = self.supports_ball(peaks)
        if action == "verify":
            if not supported:
                self.status = "Hold check needs steady thumb and little-finger contact."
                return
            self.started = time.monotonic()
            self.requires_contact = True
            self.verified = False
            self.event(status="unsupported hold check started", support_clear_operator_confirmed=True)
            self.status = "Checking the unsupported hold…"
            return
        if action != "squeeze" or self.command is None:
            return
        if self.started is not None:
            self.status = "Wait for the five-second hold check to finish before squeezing."
            return
        if self.requires_contact and not supported:
            raise RuntimeError("Required thumb or little-finger contact was lost")
        tracking_error = np.abs(np.degrees((self.command - pose)[SQUEEZE_JOINTS]))
        worst = int(np.argmax(tracking_error))
        if tracking_error[worst] > 1.5:
            joint = SQUEEZE_JOINTS[worst]
            measured = np.degrees(pose[joint])
            target = np.degrees(self.command[joint])
            raise RuntimeError(f"{ACTUATORS[joint]} stalled at {measured:.2f}° with a {target:.2f}° target")
        proposed = self.command.copy()
        joints = SQUEEZE_JOINTS if supported else [joint for joint, touch in zip(SQUEEZE_JOINTS, self.contacts(peaks)) if not touch]
        proposed[joints] += np.deg2rad(SQUEEZE_DEG)
        if np.any(proposed > self.setup.hi.numpy() + 1e-7):
            self.status = "Calibrated closure limit reached."
            return
        scale = self.setup.mapping
        raw = scale.raw_hw_of_p(proposed)
        target = scale.p_of_raw_hw(raw)
        if (np.any(target < self.setup.lo.numpy() - 1e-7) or np.any(target > self.setup.hi.numpy() + 1e-7)
                or self.setup.guard.line_pen(pose, target) > 1e-7):
            raise RuntimeError("Joint limits or modeled clearance rejected the squeeze")
        self.device.write("ANGLE_SET", raw)
        self.command, self.verified = target, False
        self.status = f"Squeeze requested +{SQUEEZE_DEG:g}° on " + " and ".join(ACTUATORS[joint].lower() for joint in joints)
        self.event(status="squeeze commanded", target_deg=np.degrees(target).tolist())

    def scan(self):
        peaks = self.tactile.scan()
        pose, force, faults = self.read_state()
        now = time.monotonic()
        error = None
        if self.hand.armed or self.started is not None:
            try:
                self.guard(pose, force, faults)
                if self.requires_contact and not self.supports_ball(peaks):
                    raise RuntimeError("Thumb or little-finger contact was lost")
            except RuntimeError as exc:
                error = str(exc)
        if error:
            self.stop_after_error(error)
        elif self.started is not None:
            duration = now - self.started
            self.status = f"Checking unsupported hold {min(duration, HOLD_SECONDS):.1f}/{HOLD_SECONDS} s"
            if duration >= HOLD_SECONDS:
                self.started = None
                self.verified = True
                self.status = "PASS • Five seconds of continuous sampled tactile contact."
                self.event(status="five-second hold passed", duration_s=duration, angle_deg=np.degrees(pose).tolist())

        self.event(angle_deg=np.degrees(pose).tolist(), force_g=force.tolist(), faults=faults,
                   force_tared=self.force_zero is not None, patch_peak_counts=peaks)
        return self.tactile.render(), force, self.force_zero is not None, self.status, self.command is not None

    def stop_after_error(self, reason):
        self.started, self.verified = None, False
        self.status = f"STOP • {reason}"
        self.event(status="stopped", reason=reason)
        self.hold()


def hardware_worker(args, actions, updates, stop, path):
    def post(value):
        try:
            updates.get_nowait()
        except Empty:
            pass
        updates.put_nowait(value)

    try:
        torch.set_num_threads(1)
        setup = Setup()
        with path.open("w", buffering=1) as stream, RealHand(
                args.port, sigma=SPEED_SETTING, force_set=FORCE_SETTING_G,
                servo_map=setup.calibration, hi=setup.kin.hi.numpy()) as hand:
            session = HoldSession(hand, setup, stream, args)
            print(f"Live RH56E2 tactile GUI | {path}", flush=True)
            while not stop.is_set():
                try:
                    action = actions.get_nowait()
                except Empty:
                    action = None
                if action:
                    try:
                        session.perform(action, stop)
                    except RuntimeError as exc:
                        session.stop_after_error(str(exc))
                if not stop.is_set():
                    post(session.scan())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"RH56E2 stopped: {exc}", flush=True)
        post((None, None, False, f"STOP • {exc}", False))


def show(args, path):
    root = tk.Tk()
    root.title("RH56E2 · Ball Hold")
    root.configure(bg="#0d1624")
    app = ttk.Frame(root, padding=14)
    app.pack(fill="both", expand=True)
    canvas = tk.Label(app, bg="#0d1624", borderwidth=0)
    canvas.image = ImageTk.PhotoImage(Image.new("RGB", (520, 720), "#0d1624"))
    canvas.configure(image=canvas.image)
    canvas.grid(row=0, column=0, sticky="n")
    controls = ttk.Frame(app, padding=(14, 5))
    controls.grid(row=0, column=1, sticky="ns")
    ttk.Label(controls, text="Ball hold", font=("Helvetica", 22, "bold")).pack(anchor="w")
    status = tk.StringVar(value="Connecting to the hand…")
    ttk.Label(controls, textvariable=status, wraplength=280).pack(anchor="w", pady=(8, 18))
    title = tk.StringVar(value="Actuator force readings (g)")
    ttk.Label(controls, textvariable=title, font=("Helvetica", 14, "bold")).pack(anchor="w")
    values = {}
    for name in ACTUATORS:
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=name).pack(side="left")
        values[name] = tk.StringVar(value="—")
        ttk.Label(row, width=9, anchor="e", textvariable=values[name]).pack(side="right")
    ttk.Separator(controls).pack(fill="x", pady=18)
    ttk.Label(controls, text="Pressure maps show taxel counts.", wraplength=280).pack(anchor="w", pady=(0, 10))

    actions, updates, stopping = Queue(maxsize=1), Queue(maxsize=1), Event()
    enabled = False
    down = False
    release_callback = None

    def submit(action):
        if action == "stop":
            try:
                actions.get_nowait()
            except Empty:
                pass
        try:
            actions.put_nowait(action)
        except Full:
            root.bell()

    def confirm(title, message, action):
        if messagebox.askokcancel(title, message, parent=root):
            submit(action)
        root.focus_set()

    ttk.Button(controls, text="Tare empty hand", command=lambda: confirm(
        "Confirm unloaded hand", "Confirm the ball and support are clear of all fingers.", "tare")).pack(fill="x", pady=3)
    arm = ttk.Button(controls, text="Enable squeeze", command=lambda: confirm(
        "Confirm supervised grasp",
        "Confirm the ball is on its removable support, your hands are clear, and the cutoff is within reach.", "arm"))
    arm.pack(fill="x", pady=3)
    if not args.enable_squeeze:
        arm.state(["disabled"])
    ttk.Button(controls, text="Verify 5-second hold", command=lambda: confirm(
        "Confirm unsupported ball",
        "With a catch tray below, confirm the support and your hands are clear and the ball remains centered.", "verify")).pack(fill="x", pady=3)
    ttk.Button(controls, text="Stop squeeze", command=lambda: submit("stop")).pack(fill="x", pady=3)
    ttk.Label(controls, text="↓  One squeeze increment per press", wraplength=280).pack(anchor="w", pady=10)

    def press(event):
        nonlocal down, release_callback
        if release_callback is not None:
            root.after_cancel(release_callback)
            release_callback = None
        if enabled and not down:
            submit("squeeze")
        down = True
        return "break"

    def release(event):
        nonlocal release_callback
        def reset():
            nonlocal down, release_callback
            down, release_callback = False, None
        release_callback = root.after(80, reset)
        return "break"

    def redraw():
        nonlocal enabled
        try:
            frame, force, tared, message, enabled = updates.get_nowait()
        except Empty:
            pass
        else:
            if frame is not None:
                canvas.image = ImageTk.PhotoImage(frame)
                canvas.config(image=canvas.image)
            if force is not None:
                for name, reading in zip(ACTUATORS, force):
                    values[name].set(f"{reading:+.1f}")
            title.set("Tared actuator load (g)" if tared else "Raw actuator force (g)")
            status.set(message)
        root.after(50, redraw)

    def close():
        stopping.set()
        root.destroy()

    root.bind_all("<KeyPress-Down>", press)
    root.bind_all("<KeyRelease-Down>", release)
    root.protocol("WM_DELETE_WINDOW", close)
    worker = Thread(target=hardware_worker, args=(args, actions, updates, stopping, path))
    worker.start()
    root.after(50, redraw)
    try:
        root.mainloop()
    finally:
        stopping.set()
        worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/cu.usbserial-ADAPTER")
    parser.add_argument("--enable-squeeze", action="store_true", help="Allow supervised down-arrow motion after empty tare")
    parser.add_argument("--scale", type=int, default=150, help="Full scale of the color maps in taxel counts")
    args = parser.parse_args()
    if args.scale < 1:
        parser.error("--scale must be positive")
    directory = ROOT / "inspire_right_hand" / "ball_hold" / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"hold_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    show(args, path)


if __name__ == "__main__":
    main()
