"""Experiment 05 stage R3: grasp panel for the real hand — learned model + tactile grasp of objects of any size (inspire_dynamics.grasp_model).

ARM opens the hand and zeroes tactile/force; touching the palm with an object starts a grasp. In Auto the four fingers first probe the
object with the thumb held open, then the hand chooses: wrap (fingers only), power (fingers + thumb), tripod (thumb + index + middle) or
pinch (thumb + index). A grasp type can also be forced from the panel. Each joint's stop reason (model / force / tactile / limit), stop angle, peak force and peak lag behind the model
prediction is shown live. RViz: the solid hand is measured, the translucent one is the learned model's one-cycle-ahead prediction.
Every grasp is logged to artifacts/exp05/r3_grasp/<session>/grasps.jsonl (+ trace_<n>.json); label each one with HELD / SLIPPED and an
object name for the R3 metrics. Run through REAL_WORLD/host_setup/start_grasp_model.sh.
"""
import argparse, json, queue, sys, threading, time, tkinter as tk
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics.real_hand import RealHand, HandFaultError, ServoMap, DEFAULT_MAP
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics.grasp_model import ModelGrasp, NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"))
ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--sigma", type=int, default=300); ap.add_argument("--force-set", type=int, default=400)
ap.add_argument("--abort-g", type=float, default=450.0)
args = ap.parse_args(); torch.set_num_threads(4)

kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
G = RealGestures(kin, np.maximum(kin.lo.numpy(), plo), np.minimum(kin.hi.numpy(), phi))
FX = torch.load(Path(args.run) / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]
session = ROOT / "artifacts/exp05/r3_grasp" / time.strftime("%Y%m%d_%H%M%S"); session.mkdir(parents=True, exist_ok=True)

import rclpy
from sensor_msgs.msg import JointState
rclpy.init(); node = rclpy.create_node("rh56e2_model_grasp")
pub_act = node.create_publisher(JointState, "/joint_states", 10); pub_pred = node.create_publisher(JointState, "/target/joint_states", 10)


def publish(pub, p):
    m = JointState(); m.header.stamp = node.get_clock().now().to_msg(); m.name = list(G.order); m.position = [float(x) for x in p]; pub.publish(m)


shared = dict(status=None, msg="starting…", armed=False); lock = threading.Lock(); cmds = queue.Queue(); n_saved = [0]


def save(g):
    rec = g.grasp_log[-1]; n_saved[0] += 1; rec["n"] = n_saved[0]
    with open(session / "grasps.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
    tr = getattr(g, "finished", None)
    if tr: json.dump(tr, open(session / f"trace_{n_saved[0]:03d}.json", "w"))


def worker():
    fake = None; port = args.port
    if args.fake:
        from inspire_rh56e2_driver.fake_hand import FakeHand
        fake = FakeHand(1).start(); port = fake.port
        fake.object = None
    try:
        H = RealHand(port, sigma=args.sigma, force_set=args.force_set, servo_map=str(DEFAULT_MAP), hi=kin.hi.numpy(), log=lambda m: None)
    except Exception as e:
        with lock: shared["msg"] = f"cannot open {port}: {e}"
        return
    g = ModelGrasp(H, G, kin, FX, log=lambda m: None); label_next = None
    with lock: shared["msg"] = "DISARMED — press ARM (hand shown live in RViz)"
    try:
        while True:
            try: c = cmds.get_nowait()
            except queue.Empty: c = None
            if c == ("quit",): break
            try:
                if c == ("arm",) and not H.armed:
                    g.arm()
                elif c == ("release",) and H.armed:
                    g.release(); save(g)
                elif c == ("stop",) and H.armed:
                    g.stop()
                elif c == ("disarm",) and H.armed:
                    if g.cur is not None: g._finish_log("disarmed"); save(g)
                    H.hold(); H.armed = False; g.state = "DISARMED"
                elif c and c[0] == "label" and g.grasp_log:
                    with open(session / "labels.jsonl", "a") as fh: fh.write(json.dumps(dict(n=n_saved[0], label=c[1], object=c[2], t=time.time())) + "\n")
                    g._say(f"grasp {n_saved[0]} labelled {c[1]} ({c[2] or 'no name'})")
                elif c and c[0] == "request":
                    g.request = c[1]; g._say(f"grasp type: {c[1]}")
                elif c and c[0] == "fake_object" and fake is not None:
                    fake.object = c[1]
                if not H.armed:
                    p = H.read_p(); H.p = p; publish(pub_act, p); publish(pub_pred, p)
                    with lock: shared.update(status=g.status(), armed=False)
                    time.sleep(0.1); continue
                p = g.step()
                publish(pub_act, p); publish(pub_pred, g.pred if g.pred is not None else p)
                with lock: shared.update(status=g.status(), armed=True, msg=g.state)
                if g.H.last_force is not None and np.abs(g.H.last_force).max() > args.abort_g:
                    g._say(f"force {np.abs(g.H.last_force).max():.0f} g > {args.abort_g:.0f} g — retreat"); H.retreat(); g.stop()
            except HandFaultError as e:
                H.armed = False; g.state = "DISARMED"
                with lock: shared["msg"] = f"FAULT: {e}"
    finally:
        H.close()
        if fake: fake.stop()


threading.Thread(target=worker, daemon=True).start()

# ------------------------------------------------------------------------------------------------ panel
STATE_TEXT = {"DISARMED": "DISARMED — press ARM", "OPENING": "Opening and zeroing — don't touch the hand",
              "READY_WAIT": "READY — touch the palm with the object", "PROBE": "Probing — fingers feel the object, thumb stays open",
              "THUMB": "Thumb moving into position", "CLOSING": "Power grasp — thumb closing onto the object",
              "PINCHING": "Precision grasp — thumb and finger(s) closing", "HOLDING": "HOLDING — label the grasp, then RELEASE",
              "RELEASING": "Releasing — take the object off the palm"}
COLORS = {"DISARMED": "#555", "OPENING": "#1565c0", "READY_WAIT": "#2e7d32", "PROBE": "#ef6c00", "THUMB": "#ef6c00", "CLOSING": "#ef6c00",
          "PINCHING": "#8e24aa", "HOLDING": "#4527a0", "RELEASING": "#1565c0"}
REASON_COL = {"model": "#1565c0", "force": "#c62828", "tactile": "#2e7d32", "limit": "#777"}

root = tk.Tk(); root.title("Inspire RH56E2 — model + tactile grasp (R3)"); root.geometry("1200x780"); root.configure(bg="#f4f5f7")
top = tk.Frame(root, bg="#f4f5f7"); top.pack(fill="x", padx=10, pady=(10, 4))
banner = tk.Label(top, text="", font=("Sans", 12, "bold"), fg="white", bg="#555", anchor="w", padx=10, pady=8, width=50, wraplength=600, justify="left")
banner.pack(side="left", fill="x", expand=True)
for txt, colr, cmd_ in (("DISARM", "#c62828", "disarm"), ("STOP", "#ef6c00", "stop"), ("RELEASE", "#1565c0", "release"), ("ARM", "#2e7d32", "arm")):
    tk.Button(top, text=txt, width=8, bg=colr, fg="white", activebackground=colr, font=("Sans", 11, "bold"), command=lambda c_=cmd_: cmds.put((c_,))).pack(side="right", padx=2)

mid = tk.Frame(root, bg="#f4f5f7"); mid.pack(fill="both", expand=True, padx=10)
tbl = tk.LabelFrame(mid, text=" Joints ", bg="#f4f5f7", font=("Sans", 10, "bold"), padx=8, pady=6); tbl.pack(side="left", fill="y")
hdr = ["joint", "angle", "pred", "lag", "force g", "stopped by", "at"]
for c_, h in enumerate(hdr): tk.Label(tbl, text=h, bg="#f4f5f7", fg="#555", font=("Sans", 10, "bold")).grid(row=0, column=c_, padx=6, sticky="w")
cells = []
for r_, n in enumerate(NAMES, start=1):
    row = [tk.Label(tbl, text=n, bg="#f4f5f7", font=("Sans", 11), anchor="w", width=11)] + \
          [tk.Label(tbl, text="—", bg="#f4f5f7", font=("Mono", 11), anchor="e", width=w) for w in (7, 7, 6, 7)] + \
          [tk.Label(tbl, text="", bg="#f4f5f7", font=("Sans", 11, "bold"), anchor="w", width=9), tk.Label(tbl, text="", bg="#f4f5f7", font=("Mono", 11), anchor="e", width=7)]
    for c_, w in enumerate(row): w.grid(row=r_, column=c_, padx=6, pady=2, sticky="w")
    cells.append(row)
info = tk.Label(tbl, text="", bg="#f4f5f7", font=("Sans", 11), justify="left", anchor="w"); info.grid(row=8, column=0, columnspan=7, sticky="w", pady=(10, 0))

right = tk.Frame(mid, bg="#f4f5f7"); right.pack(side="left", fill="both", expand=True, padx=(12, 0))
gt = tk.LabelFrame(right, text=" Grasp type ", bg="#f4f5f7", font=("Sans", 10, "bold"), padx=8, pady=4); gt.pack(fill="x", pady=(0, 6))
req = tk.StringVar(value="auto")
for i_, (v_, t_) in enumerate((("auto", "Auto (probe, then choose)"), ("wrap", "Wrap — fingers only"), ("power", "Power — fingers + thumb"),
                               ("tripod", "Tripod — thumb + index + middle"), ("pinch", "Pinch — thumb + index"))):
    tk.Radiobutton(gt, text=t_, variable=req, value=v_, bg="#f4f5f7", command=lambda v_=v_: cmds.put(("request", v_))).grid(row=i_ // 2, column=i_ % 2, sticky="w", padx=4)
decision = tk.Label(right, text="", bg="#f4f5f7", font=("Sans", 11, "bold"), fg="#4527a0", justify="left", anchor="w", wraplength=520)
decision.pack(fill="x", pady=(0, 6))
lf = tk.LabelFrame(right, text=" Label the last grasp ", bg="#f4f5f7", font=("Sans", 10, "bold"), padx=8, pady=6); lf.pack(fill="x")
tk.Label(lf, text="object", bg="#f4f5f7").grid(row=0, column=0, sticky="w")
obj = tk.Entry(lf, width=22); obj.grid(row=0, column=1, padx=4)
tk.Button(lf, text="HELD", bg="#2e7d32", fg="white", width=8, command=lambda: cmds.put(("label", "held", obj.get()))).grid(row=0, column=2, padx=2)
tk.Button(lf, text="SLIPPED", bg="#c62828", fg="white", width=8, command=lambda: cmds.put(("label", "slipped", obj.get()))).grid(row=0, column=3, padx=2)
tk.Label(lf, text="After HOLDING: give the object a gentle shake/pull, then label it.", bg="#f4f5f7", fg="#666").grid(row=1, column=0, columnspan=4, sticky="w")
legend = tk.Label(right, bg="#f4f5f7", justify="left", anchor="w", font=("Sans", 10),
                  text="stopped by:  model = finger lagged the learned model's prediction (blocked)\n"
                       "             force = tared fingertip force > 180 g\n"
                       "             tactile = pad sensor pressed      limit = reached its safe depth, nothing found\n"
                       "RViz: solid = measured hand, translucent = model prediction")
legend.pack(fill="x", pady=8)
evl = tk.Label(right, text="", bg="#f4f5f7", font=("Mono", 9), justify="left", anchor="nw", fg="#333"); evl.pack(fill="both", expand=True)
tk.Label(root, text=f"log: {session}", bg="#f4f5f7", fg="#777", font=("Sans", 9)).pack(anchor="w", padx=10, pady=(0, 6))


def refresh():
    with lock: s = shared.get("status"); msg = shared["msg"]
    if s is None:
        banner.configure(text=msg, bg="#555")
    else:
        st = s["state"]; banner.configure(text=STATE_TEXT.get(st, st) + (f"   [{s['mode']}]" if s["mode"] else ""), bg=COLORS.get(st, "#555"))
        if msg.startswith("FAULT"): banner.configure(text=msg, bg="#c62828")
        for r_, n in enumerate(NAMES):
            J = s["joints"][n]; row = cells[r_]
            row[1].configure(text=f"{s['p_deg'][r_]:.1f}°" if s["p_deg"] else "—")
            row[2].configure(text=f"{s['pred_deg'][r_]:.1f}°" if s["pred_deg"] else "—")
            row[3].configure(text=f"{J['res_deg']:+.1f}°", fg="#c62828" if J["res_deg"] > 2.0 else "#333")
            row[4].configure(text=f"{J.get('peak_g', 0):.0f}" if J.get("peak_g") else "—")
            row[5].configure(text=J.get("reason", "") or "", fg=REASON_COL.get(J.get("reason"), "#333"))
            row[6].configure(text=f"{J['lock_deg']:.1f}°" if J.get("lock_deg") is not None else "")
        L = s.get("last")
        palm = s["palm"]
        info.configure(text=f"palm: {'TOUCH' if palm['contact'] else 'clear'} ({palm['pressed']} taxels, max Δ {palm['max_delta']})"
                            + (f"\nlast grasp: {L.get('mode')}, gap thumb–finger ≈ {L.get('aperture_mm')} mm, ended {L.get('end')}" if L else ""))
        evl.configure(text="\n".join(s["events"]))
        d_ = s.get("decision")
        decision.configure(text=(f"Decision: {d_['kind'].upper()} — {d_['why']}" if d_ else (f"Grasp type: {s['request']}" if s.get("request") else "")))
    root.after(100, refresh)


root.protocol("WM_DELETE_WINDOW", lambda: (cmds.put(("quit",)), root.after(800, root.destroy)))
root.bind("<Escape>", lambda e: cmds.put(("stop",)))
if args.fake:   # demo: a medium object appears on the palm 6 s after arming
    root.after(1500, lambda: cmds.put(("arm",)))
    root.after(9000, lambda: cmds.put(("fake_object", {"palm": True, "contact": [406, 406, 406, 406, None, None]})))   # a cylinder across the palm
refresh(); root.mainloop()
node.destroy_node(); rclpy.shutdown()
