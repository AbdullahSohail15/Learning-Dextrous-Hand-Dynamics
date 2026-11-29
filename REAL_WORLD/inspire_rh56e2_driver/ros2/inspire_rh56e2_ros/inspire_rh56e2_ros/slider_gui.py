"""Live slider control for the RH56E2 (talks to hand_node; never opens the serial port).

- 6 sliders in "% closed" (0 = open, 100 = fully closed), capped by --max-closure (default 70 %).
- Sliders track the measured pose while DISARMED. Pressing ARM snaps them to the actual pose,
  then streams /rh56e2/joint_command at 15 Hz. The hand_node still applies SPEED_SET, FORCE_SET,
  clipping and rate limiting.
- OPEN moves all sliders to 0. HOLD stops at the current pose. DISARM holds and disarms.
  Closing the window disarms. Any fault or feedback loss in hand_node disarms it, and the
  panel follows.
"""
from __future__ import annotations

import argparse
import threading
import time
import tkinter as tk
from tkinter import ttk

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool, Trigger

from inspire_rh56e2_driver import DriverConfig, JointMap, JOINT_NAMES

LABELS = {
    "thumb_joint1": "Thumb rotation",
    "thumb_joint2": "Thumb bend",
    "index_joint": "Index",
    "middle_joint": "Middle",
    "ring_joint": "Ring",
    "pinky_joint": "Little",
}
import os as _os
from pathlib import Path as _P
DEFAULT_CONFIG = str(_P(_os.environ["LDHD_ROOT"]) / "REAL_WORLD/inspire_rh56e2_driver/config/rh56e2_driver.json") if "LDHD_ROOT" in _os.environ \
    else str(_P(_os.path.realpath(__file__)).parents[3] / "config/rh56e2_driver.json")


class Bridge(Node):
    def __init__(self):
        super().__init__("rh56e2_slider_gui")
        self.q = None
        self.effort = None
        self.diag = None
        self.armed_msg = (False, 0.0)
        self.create_subscription(Bool, "/rh56e2/armed", lambda m: setattr(self, "armed_msg", (m.data, time.monotonic())), 10)
        self.create_subscription(JointState, "/joint_states", self._js, 10)
        self.create_subscription(DiagnosticArray, "/diagnostics", self._dg, 10)
        self.pub = self.create_publisher(JointState, "/rh56e2/joint_command", 10)
        self.arm_cli = self.create_client(SetBool, "/rh56e2/arm")
        self.hold_cli = self.create_client(Trigger, "/rh56e2/hold")

    def _js(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINT_NAMES):
            self.q = [d[j] for j in JOINT_NAMES]
            e = dict(zip(m.name, m.effort)) if m.effort else {}
            self.effort = [e.get(j, 0.0) for j in JOINT_NAMES]

    def _dg(self, m):
        for s in m.status:
            if s.name == "rh56e2":
                self.diag = s

    def node_armed(self):
        armed, t = self.armed_msg
        return armed and time.monotonic() - t < 0.5

    def publish(self, q_rad):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = list(JOINT_NAMES)
        m.position = [float(v) for v in q_rad]
        self.pub.publish(m)


class App:
    def __init__(self, root, bridge: Bridge, jmap: JointMap, max_closure: float, rate_hz: float):
        self.root, self.b, self.jmap = root, bridge, jmap
        self.max_pct = max_closure * 100.0
        self.period_ms = int(1000 / rate_hz)
        self.armed = False
        self.armed_at = 0.0
        self.busy = False
        root.title("RH56E2 live control")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        frm = ttk.Frame(root, padding=12)
        frm.grid(sticky="nsew")

        self.status = tk.StringVar(value="waiting for /joint_states …")
        self.status_lbl = tk.Label(frm, textvariable=self.status, anchor="w", font=("Sans", 11, "bold"),
                                   fg="white", bg="#555", padx=8, pady=6)
        self.status_lbl.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 10))

        ttk.Label(frm, text="joint").grid(row=1, column=0, sticky="w")
        ttk.Label(frm, text=f"command (% closed, max {self.max_pct:.0f})").grid(row=1, column=1)
        ttk.Label(frm, text="actual").grid(row=1, column=2)
        ttk.Label(frm, text="force g").grid(row=1, column=3)
        self.vars, self.scales, self.actual, self.force = [], [], [], []
        for i, j in enumerate(JOINT_NAMES):
            r = i + 2
            ttk.Label(frm, text=LABELS[j], width=15).grid(row=r, column=0, sticky="w")
            v = tk.DoubleVar(value=0.0)
            s = tk.Scale(frm, from_=0, to=self.max_pct, orient="horizontal", length=380, resolution=1,
                         variable=v, showvalue=True, state="disabled")
            s.grid(row=r, column=1, padx=6)
            a = tk.StringVar(value="—")
            f = tk.StringVar(value="—")
            ttk.Label(frm, textvariable=a, width=8).grid(row=r, column=2)
            ttk.Label(frm, textvariable=f, width=8).grid(row=r, column=3)
            self.vars.append(v); self.scales.append(s); self.actual.append(a); self.force.append(f)

        btns = ttk.Frame(frm)
        btns.grid(row=9, column=0, columnspan=4, pady=(12, 0), sticky="ew")
        self.arm_btn = tk.Button(btns, text="ARM", width=10, bg="#2e7d32", fg="white", command=self.on_arm)
        self.disarm_btn = tk.Button(btns, text="DISARM", width=10, bg="#c62828", fg="white", command=self.on_disarm)
        self.open_btn = tk.Button(btns, text="OPEN", width=10, command=self.on_open, state="disabled")
        self.hold_btn = tk.Button(btns, text="HOLD here", width=10, command=self.on_hold, state="disabled")
        for k, w in enumerate((self.arm_btn, self.disarm_btn, self.open_btn, self.hold_btn)):
            w.grid(row=0, column=k, padx=4)
        ttk.Label(frm, foreground="#666",
                  text="Physical E-stop is the primary stop. Limits: hand SPEED/FORCE_SET + driver clip & rate limit."
                  ).grid(row=10, column=0, columnspan=4, pady=(10, 0), sticky="w")
        root.bind("<Escape>", lambda e: self.on_disarm())
        self.tick()

    # ---- conversions
    def pct_from_q(self, q):
        return [100.0 * (q[k] - self.jmap.lower[k]) / (self.jmap.upper[k] - self.jmap.lower[k]) for k in range(6)]

    def q_from_pct(self, pct):
        return [self.jmap.lower[k] + min(max(p, 0.0), self.max_pct) / 100.0 * (self.jmap.upper[k] - self.jmap.lower[k])
                for k, p in enumerate(pct)]

    # ---- UI state
    def set_armed_ui(self, armed):
        self.armed = armed
        st = "normal" if armed else "disabled"
        for s in self.scales:
            s.configure(state=st)
        self.open_btn.configure(state=st)
        self.hold_btn.configure(state=st)

    def sync_sliders_to_actual(self):
        if self.b.q is not None:
            for v, p in zip(self.vars, self.pct_from_q(self.b.q)):
                v.set(round(min(max(p, 0.0), self.max_pct)))

    def tick(self):
        b = self.b
        if b.q is not None:
            pct = self.pct_from_q(b.q)
            for k in range(6):
                self.actual[k].set(f"{pct[k]:5.1f} %")
                self.force[k].set(f"{(b.effort[k] / 9.81e-3) if b.effort else 0:5.0f}")
            if not self.armed:
                self.sync_sliders_to_actual()
        node_armed = b.node_armed()
        grace = time.monotonic() - self.armed_at < 0.6
        if self.armed and not node_armed and not self.busy and not grace:
            self.set_armed_ui(False)
            self.show("DISARMED by hand_node (fault, feedback loss or other client)", "#c62828")
        elif self.armed:
            b.publish(self.q_from_pct([v.get() for v in self.vars]))
            self.show("ARMED — sliders drive the hand", "#2e7d32")
        elif not self.busy:
            msg = b.diag.message if b.diag else "no /diagnostics yet"
            self.show(f"DISARMED — sliders follow the hand ({msg})", "#555")
        self.root.after(self.period_ms, self.tick)

    def show(self, text, color):
        self.status.set(text)
        self.status_lbl.configure(bg=color)

    # ---- services (async; results handled on Tk thread)
    def _call(self, client, req, done):
        if not client.service_is_ready():
            self.show(f"service {client.srv_name} not available — is hand_node running?", "#c62828")
            return
        self.busy = True
        fut = client.call_async(req)
        fut.add_done_callback(lambda f: self.root.after(0, lambda: (setattr(self, "busy", False), done(f.result()))))

    def on_arm(self):
        def done(res):
            if res and res.success:
                self.sync_sliders_to_actual()
                self.armed_at = time.monotonic()
                self.set_armed_ui(True)
            else:
                self.show(f"ARM refused: {res.message if res else 'no response'}", "#c62828")
        self.sync_sliders_to_actual()
        self._call(self.b.arm_cli, SetBool.Request(data=True), done)

    def on_disarm(self):
        self.set_armed_ui(False)
        self._call(self.b.arm_cli, SetBool.Request(data=False), lambda r: self.show("DISARMED (holding)", "#555"))

    def on_open(self):
        for v in self.vars:
            v.set(0)

    def on_hold(self):
        self.sync_sliders_to_actual()

    def on_close(self):
        if self.armed:
            self.set_armed_ui(False)
            if self.b.arm_cli.service_is_ready():
                fut = self.b.arm_cli.call_async(SetBool.Request(data=False))
                fut.add_done_callback(lambda f: self.root.after(0, self.root.destroy))
                self.root.after(2000, self.root.destroy)
                return
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--max-closure", type=float, default=0.7, help="slider cap, fraction of full closure")
    ap.add_argument("--rate-hz", type=float, default=15.0)
    args, _ = ap.parse_known_args(argv)
    if not 0.0 < args.max_closure <= 1.0:
        raise SystemExit("--max-closure must be in (0, 1]")

    rclpy.init()
    bridge = Bridge()
    ex = SingleThreadedExecutor()
    ex.add_node(bridge)
    threading.Thread(target=ex.spin, daemon=True).start()
    root = tk.Tk()
    App(root, bridge, JointMap(DriverConfig.load(args.config)), args.max_closure, args.rate_hz)
    try:
        root.mainloop()
    finally:
        ex.shutdown()
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
