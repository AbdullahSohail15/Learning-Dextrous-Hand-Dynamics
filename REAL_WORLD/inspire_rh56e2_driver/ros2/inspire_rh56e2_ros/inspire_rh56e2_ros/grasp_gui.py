"""Panel for the tactile grasp mode (talks to grasp_node only)."""
from __future__ import annotations

import json
import threading
import time
import tkinter as tk

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

ROWS = [("palm", "Palm (trigger)"), ("little", "Little"), ("ring", "Ring"), ("middle", "Middle"),
        ("index", "Index"), ("thumb_bend", "Thumb")]
STATE_COLORS = {"DISARMED": "#555", "OPENING": "#1565c0", "READY": "#2e7d32", "ROTATING_THUMB": "#ef6c00", "CLOSING": "#ef6c00",
                "HOLDING": "#6a1b9a", "RELEASING": "#1565c0"}
STATE_TEXT = {
    "DISARMED": "DISARMED — press ARM",
    "OPENING": "Opening to ready pose, then zeroing tactile — don't touch the hand",
    "READY": "READY — touch the palm with an object to grasp",
    "ROTATING_THUMB": "Palm touched — rotating thumb to 70°, fingers wait",
    "CLOSING": "CLOSING — each finger stops at its own touch",
    "HOLDING": "HOLDING — press RELEASE to open",
    "RELEASING": "RELEASING — remove the object from the palm",
}
HW = ("little", "ring", "middle", "index", "thumb_bend", "thumb_rotation")


class Bridge(Node):
    def __init__(self):
        super().__init__("rh56e2_grasp_gui")
        self.status = None
        self.t = 0.0
        self.create_subscription(String, "/rh56e2/grasp/status", self._st, 10)
        self.arm = self.create_client(SetBool, "/rh56e2/arm")
        self.release = self.create_client(Trigger, "/rh56e2/grasp/release")
        self.tare = self.create_client(Trigger, "/rh56e2/grasp/tare")

    def _st(self, m):
        self.status = json.loads(m.data)
        self.t = time.monotonic()


class App:
    def __init__(self, root, b: Bridge):
        self.root, self.b = root, b
        root.title("RH56E2 grasp mode")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Escape>", lambda e: self.call(self.b.arm, SetBool.Request(data=False)))
        f = tk.Frame(root, padx=12, pady=12)
        f.grid(sticky="nsew")
        self.banner = tk.Label(f, text="waiting for grasp_node …", font=("Sans", 12, "bold"), fg="white",
                               bg="#555", padx=8, pady=8, anchor="w", width=62)
        self.banner.grid(row=0, column=0, columnspan=5, sticky="ew", pady=(0, 10))
        for c, h in enumerate(("sensor", "touch", "pressed taxels / max Δ", "finger", "angle / force g")):
            tk.Label(f, text=h, fg="#444").grid(row=1, column=c, sticky="w", padx=4)
        self.cells = {}
        for r, (key, label) in enumerate(ROWS, start=2):
            tk.Label(f, text=label, width=14, anchor="w").grid(row=r, column=0, sticky="w")
            dot = tk.Label(f, text="  ", bg="#ccc", width=3)
            dot.grid(row=r, column=1, padx=4, pady=3)
            met = tk.Label(f, text="—", width=22, anchor="w")
            met.grid(row=r, column=2, sticky="w")
            lock = tk.Label(f, text="", width=18, anchor="w")
            lock.grid(row=r, column=3, sticky="w")
            ang = tk.Label(f, text="", width=16, anchor="w")
            ang.grid(row=r, column=4, sticky="w")
            self.cells[key] = (dot, met, lock, ang)
        bf = tk.Frame(f)
        bf.grid(row=9, column=0, columnspan=5, pady=(12, 0), sticky="w")
        mk = lambda t, c, cmd: tk.Button(bf, text=t, width=11, bg=c, fg="white" if c else None, command=cmd)
        mk("ARM", "#2e7d32", lambda: self.call(self.b.arm, SetBool.Request(data=True))).grid(row=0, column=0, padx=3)
        mk("DISARM", "#c62828", lambda: self.call(self.b.arm, SetBool.Request(data=False))).grid(row=0, column=1, padx=3)
        mk("RELEASE", "#1565c0", lambda: self.call(self.b.release, Trigger.Request())).grid(row=0, column=2, padx=3)
        tk.Button(bf, text="Re-zero tactile", width=13,
                  command=lambda: self.call(self.b.tare, Trigger.Request())).grid(row=0, column=3, padx=3)
        self.msg = tk.Label(f, text="Physical E-stop is the primary stop. Esc = DISARM.", fg="#666", anchor="w")
        self.msg.grid(row=10, column=0, columnspan=5, sticky="w", pady=(8, 0))
        self.tick()

    def call(self, client, req):
        if not client.service_is_ready():
            self.msg.configure(text=f"{client.srv_name} not available — is grasp_node running?", fg="#c62828")
            return
        fut = client.call_async(req)
        fut.add_done_callback(lambda fu: self.root.after(0, lambda: self.msg.configure(
            text=(fu.result().message if fu.result() else "no response"),
            fg="#2e7d32" if fu.result() and fu.result().success else "#c62828")))

    def tick(self):
        s = self.b.status
        if s is None or time.monotonic() - self.b.t > 1.0:
            self.banner.configure(text="no status from grasp_node", bg="#c62828")
        else:
            state = s["state"]
            self.banner.configure(text=f"{STATE_TEXT.get(state, state)}   ({s['cycle_ms']} ms/cycle)",
                                  bg=STATE_COLORS.get(state, "#555"))
            for key, _ in ROWS:
                dot, met, lock, ang = self.cells[key]
                d = s["palm"] if key == "palm" else s["fingers"][key]
                touch = d.get("contact") if key == "palm" else (d["locked"] and d["reason"] == "contact")
                dot.configure(bg="#2e7d32" if touch else "#ccc")
                met.configure(text=f"{d['pressed']:>3} / {d['max_delta']:>5}")
                if key != "palm":
                    relief = f" +{d['reliefs']} relief" if d.get("reliefs") else ""
                    lock.configure(text=(f"LOCKED ({d['reason']}){relief}" if d["locked"] else
                                         ("closing…" if state == "CLOSING" else "")),
                                   fg="#6a1b9a" if d["locked"] else "#ef6c00")
                    if s["angle"]:
                        i = HW.index(key)
                        ang.configure(text=f"{s['angle'][i]:>4} / {s['force'][i]:>5}")
        self.root.after(100, self.tick)

    def on_close(self):
        if self.b.arm.service_is_ready():
            fut = self.b.arm.call_async(SetBool.Request(data=False))
            fut.add_done_callback(lambda f: self.root.after(0, self.root.destroy))
            self.root.after(2000, self.root.destroy)
        else:
            self.root.destroy()


def main(argv=None):
    rclpy.init()
    b = Bridge()
    ex = SingleThreadedExecutor()
    ex.add_node(b)
    threading.Thread(target=ex.spin, daemon=True).start()
    root = tk.Tk()
    App(root, b)
    try:
        root.mainloop()
    finally:
        ex.shutdown()
        b.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
