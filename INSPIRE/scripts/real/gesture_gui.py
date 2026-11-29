"""Experiment 05: gesture GUI for the real Inspire hand, CEM-MPC on the learned (R1) delay-aware servo model, mirrored in RViz.

Click a gesture -> the target is shown in the panel and as a translucent ghost in RViz; the hand moves there through collision-checked
waypoints (inspire_dynamics.gestures_real, 8 mm real-hand thumb margin), each tracked by CEM on the delay model (control_ext). The
measured pose is published on /joint_states (URDF names) and the target on /target/joint_states, both at 20 Hz.
Safety: starts DISARMED (ARM button); STOP holds where the hand is; a tared force above --abort-g retreats to the last force-free pose;
closing the window holds and releases the port. Run through REAL_WORLD/host_setup/start_gesture_gui.sh (RViz + state publishers).
"""
import argparse, json, queue, sys, threading, time, tkinter as tk
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import control as C, control_ext as CX, servo_model_ext as se
from inspire_dynamics.real_hand import RealHand, HandFaultError, ServoMap, DEFAULT_MAP, CONTROL_DT
from inspire_dynamics.gestures_real import RealGestures

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"))
ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--sigma", type=int, default=300); ap.add_argument("--force-set", type=int, default=500)
ap.add_argument("--abort-g", type=float, default=350.0); ap.add_argument("--thumb-margin-mm", type=float, default=8.0)
ap.add_argument("--demo", default="", help="test: arm, then click these gestures in turn (comma list, 6 s apart)")
args = ap.parse_args()
torch.set_num_threads(4)

kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
lo = torch.maximum(kin.lo, torch.tensor(plo, dtype=torch.float32)); hi = torch.minimum(kin.hi, torch.tensor(phi, dtype=torch.float32))
lod, hid = lo / C.D2R, hi / C.D2R
G = RealGestures(kin, lo.numpy(), hi.numpy(), args.thumb_margin_mm / 1000)
FX = torch.load(Path(args.run) / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]
URDF_NAMES = G.order
THUMBS = ROOT / "assets/inspire_hand/gesture_thumbs"

# ------------------------------------------------------------------------------------------------ ROS publishing
import rclpy
from sensor_msgs.msg import JointState
rclpy.init(); node = rclpy.create_node("rh56e2_gesture_gui")
pub_act = node.create_publisher(JointState, "/joint_states", 10)
pub_tgt = node.create_publisher(JointState, "/target/joint_states", 10)


def publish(pub, p):
    m = JointState(); m.header.stamp = node.get_clock().now().to_msg(); m.name = list(URDF_NAMES); m.position = [float(x) for x in p]; pub.publish(m)


# ------------------------------------------------------------------------------------------------ hand worker
shared = dict(p=None, f=None, status="DISARMED — press ARM", target=None, target_name=None, armed=False, rmse=None, busy=False,
              controller="cem", log=[])
lock = threading.Lock(); cmds = queue.Queue()


def say(msg):
    with lock:
        shared["status"] = msg; shared["log"] = (shared["log"] + [time.strftime("%H:%M:%S ") + msg])[-6:]


def worker():
    fake = None; port = args.port
    if args.fake:
        from inspire_rh56e2_driver.fake_hand import FakeHand
        fake = FakeHand(1).start(); port = fake.port
    try:
        H = RealHand(port, sigma=args.sigma, force_set=args.force_set, servo_map=str(DEFAULT_MAP), hi=kin.hi.numpy(), log=say)
    except Exception as e:
        say(f"cannot open {port}: {e} — is the serial bridge running?"); return
    hold = None; plan = None; ctl = None; hist = None; x = None; prev = None; k = 0; wp_t0 = 0.0; queue_u = None
    say("DISARMED — press ARM (the hand is shown live in RViz)")
    try:
        while True:
            try:
                c = cmds.get_nowait()
            except queue.Empty:
                c = None
            if c == ("quit",):
                break
            if c == ("arm",) and not H.armed:
                try:
                    p = H.arm(); hold = p.copy()
                    with lock: shared.update(armed=True, p=p)
                    say("ARMED — click a gesture")
                except Exception as e:
                    say(f"arm failed: {e}")
            elif c == ("disarm",) and H.armed:
                try: H.hold()
                except Exception: pass
                H.armed = False; plan = None
                with lock: shared.update(armed=False, busy=False)
                say("DISARMED (holding)")
            elif c == ("stop",) and H.armed:
                plan = None; hold = H.p.copy()
                with lock: shared["busy"] = False
                say("STOPPED — holding here")
            elif c and c[0] == "goto":
                if not H.armed:
                    say("press ARM first")
                else:
                    name = c[1]; tgt = G.goal[name]; wps = G.path(H.p, tgt)
                    with lock: shared.update(target=tgt, target_name=name)
                    if wps is None:
                        say(f"{name}: no collision-free path from here (thumb margin) — try 'open' first")
                    else:
                        plan = list(wps); k = 0; wp_t0 = time.monotonic()
                        with lock: ctl_name = shared["controller"]; shared["busy"] = True
                        if ctl_name == "cem":
                            f_model = CX.ModelStepExt(FX["theta"], FX["delay"], lo, hi, FX["switches"]); ctl = CX.CEM(f_model, lod, hid, seed=0)
                        else:
                            ctl = None
                        pd = torch.tensor(H.p / C.D2R, dtype=torch.float32)
                        hist = [pd.clone() for _ in range(se.KD)]; prev = pd[None].clone()
                        x = torch.cat([pd, torch.zeros(6)] + hist)[None]
                        say(f"{name}: moving ({len(wps)} waypoint{'s' if len(wps) > 1 else ''}, {'CEM on learned model' if ctl else 'direct'})")
            if not H.armed:                                   # disarmed: read only, 10 Hz, so RViz shows the real hand
                try:
                    p = H.read_p()
                except Exception as e:
                    say(f"read failed: {e}"); time.sleep(0.5); continue
                publish(pub_act, p)
                with lock:
                    shared["p"] = p; tgt = shared["target"]
                publish(pub_tgt, tgt if tgt is not None else p)
                time.sleep(0.1); continue
            if plan:
                ref = plan[0]; goal = torch.tensor(ref / C.D2R, dtype=torch.float32)[None]
                if ctl is not None:
                    if k % 3 == 0:
                        queue_u = ctl.plan(x, prev, goal)
                    cmd = queue_u[:, k % 3]
                else:
                    cmd = goal
                a = (cmd[0] * C.D2R).numpy(); k += 1
            else:
                a = hold; cmd = None
            try:
                p, f = H.advance(a)
            except HandFaultError as e:
                say(f"FAULT: {e}"); plan = None; H.armed = False
                with lock: shared.update(armed=False, busy=False)
                continue
            publish(pub_act, p)
            with lock:
                tgt = shared["target"]; shared.update(p=p, f=f)
                shared["rmse"] = float(np.degrees(np.sqrt(((p - tgt) ** 2).mean()))) if tgt is not None else None
            publish(pub_tgt, tgt if tgt is not None else p)
            if np.abs(f).max() > args.abort_g:
                say(f"CONTACT {np.abs(f).max():.0f} g — retreating"); plan = None
                p, _ = H.retreat(); hold = p.copy()
                with lock: shared["busy"] = False
                continue
            if cmd is not None:
                pd = torch.tensor(p / C.D2R, dtype=torch.float32)
                hist.append(cmd[0].clone()); x = torch.cat([pd, (pd - x[0, :6]) / CONTROL_DT] + hist[-se.KD:])[None]; prev = cmd
            if plan:
                err = float(np.degrees(np.abs(p - plan[0]).max())); final = len(plan) == 1
                if err < (2.0 if final else 4.0) or time.monotonic() - wp_t0 > (5.0 if final else 3.0):
                    reached = plan.pop(0); wp_t0 = time.monotonic()
                    if not plan:
                        hold = reached.copy()
                        with lock: name = shared["target_name"]; shared["busy"] = False; r = shared["rmse"]
                        say(f"{name}: reached (RMSE {r:.2f}°)" if err < 2.0 else f"{name}: stopped {err:.1f}° short (timeout)")
    finally:
        H.close()
        if fake:
            fake.stop()


threading.Thread(target=worker, daemon=True).start()

# ------------------------------------------------------------------------------------------------ GUI
root = tk.Tk(); root.title("Inspire RH56E2 — gestures (learned model)"); root.geometry("1060x800")
root.configure(bg="#f4f5f7")
imgs = {g: tk.PhotoImage(file=str(THUMBS / f"{g}.png")) for g in G.names}
small = {g: imgs[g].subsample(2, 2) for g in G.names}

top = tk.Frame(root, bg="#f4f5f7"); top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 4))
status = tk.Label(top, text="", font=("Sans", 12, "bold"), fg="white", bg="#555", anchor="w", padx=10, pady=8, width=44, wraplength=560, justify="left")
status.pack(side="left", fill="x", expand=True)
for txt, colr, cmd_ in (("DISARM", "#c62828", "disarm"), ("STOP", "#ef6c00", "stop"), ("ARM", "#2e7d32", "arm")):
    tk.Button(top, text=txt, width=9, bg=colr, fg="white", activebackground=colr, font=("Sans", 11, "bold"),
              command=lambda c_=cmd_: cmds.put((c_,))).pack(side="right", padx=3)

grid = tk.LabelFrame(root, text=" Gestures — click to reach ", bg="#f4f5f7", font=("Sans", 10, "bold"), padx=6, pady=6)
grid.grid(row=1, column=0, padx=10, pady=6, sticky="n")
buttons = {}
for i, g in enumerate(G.names):
    label = g.replace("_", " ") + (" *" if g in G.scaled else "")
    b = tk.Button(grid, image=small[g], text=label, compound="top", width=108, height=132, bg="white", relief="groove",
                  command=lambda g=g: cmds.put(("goto", g)))
    b.grid(row=i // 4, column=i % 4, padx=3, pady=3); buttons[g] = b
tk.Label(grid, text="* thumb pulled back for the real hand (8 mm margin)", bg="#f4f5f7", fg="#666").grid(row=3, column=0, columnspan=4, sticky="w")

side = tk.Frame(root, bg="#f4f5f7"); side.grid(row=1, column=1, padx=10, pady=6, sticky="n")
tk.Label(side, text="Target", font=("Sans", 11, "bold"), bg="#f4f5f7").pack(anchor="w")
blank = tk.PhotoImage(width=200, height=220)
tgt_img = tk.Label(side, image=blank, bg="white", relief="groove"); tgt_img.pack()
tgt_name = tk.Label(side, text="—", font=("Sans", 14, "bold"), bg="#f4f5f7"); tgt_name.pack(pady=(4, 6))
table = tk.Label(side, text="", font=("Mono", 10), justify="left", bg="#f4f5f7"); table.pack(anchor="w")

ctl_var = tk.StringVar(value="cem")
cf = tk.LabelFrame(side, text=" Controller ", bg="#f4f5f7", padx=6, pady=4); cf.pack(fill="x", pady=6)
tk.Radiobutton(cf, text="CEM-MPC on learned model (87 ms delay)", variable=ctl_var, value="cem", bg="#f4f5f7",
               command=lambda: shared.__setitem__("controller", "cem")).pack(anchor="w")
tk.Radiobutton(cf, text="Direct servo command", variable=ctl_var, value="direct", bg="#f4f5f7",
               command=lambda: shared.__setitem__("controller", "direct")).pack(anchor="w")
logl = tk.Label(side, text="", font=("Mono", 9), justify="left", fg="#444", bg="#f4f5f7"); logl.pack(anchor="w", pady=(6, 0))
SERVOS = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]


def refresh():
    with lock: s = dict(shared)
    col = "#2e7d32" if "reached" in s["status"] else ("#ef6c00" if s["busy"] else ("#c62828" if any(w in s["status"] for w in ("FAULT", "CONTACT", "failed", "no collision")) else ("#1565c0" if s["armed"] else "#555")))
    status.configure(text=s["status"], bg=col)
    if s["target_name"]:
        tgt_img.configure(image=imgs[s["target_name"]]); tgt_name.configure(text=s["target_name"].replace("_", " "))
        for g, b in buttons.items(): b.configure(bg="#dbe9ff" if g == s["target_name"] else "white")
    rows = [f"{'servo':<12}{'target':>8}{'actual':>8}"]
    for i, n in enumerate(SERVOS):
        t = f"{np.degrees(s['target'][i]):7.1f}°" if s["target"] is not None else "      —"
        a = f"{np.degrees(s['p'][i]):7.1f}°" if s["p"] is not None else "      —"
        rows.append(f"{n:<12}{t:>8}{a:>8}")
    if s["rmse"] is not None: rows.append(f"{'RMSE':<12}{s['rmse']:15.2f}°")
    table.configure(text="\n".join(rows)); logl.configure(text="\n".join(s["log"]))
    root.after(100, refresh)


def on_close():
    cmds.put(("quit",)); root.after(800, root.destroy)


root.protocol("WM_DELETE_WINDOW", on_close); root.bind("<Escape>", lambda e: cmds.put(("stop",)))
if args.demo:
    root.after(1500, lambda: cmds.put(("arm",)))
    for i, g in enumerate(args.demo.split(",")):
        root.after(3500 + 6000 * i, lambda g=g: cmds.put(("goto", g)))
refresh(); root.mainloop()
node.destroy_node(); rclpy.shutdown()
