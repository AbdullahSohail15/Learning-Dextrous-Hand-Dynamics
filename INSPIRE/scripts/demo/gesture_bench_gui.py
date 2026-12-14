"""Demo: gesture benchmark GUI — click a gesture, run it with Stack 1 (CEM-MPC), Stack 2 (RRT + iLQR + CBF), or all three
(paired, same start), on the real hand or on the simulated hand (--sim: the learned real-hand model). Live plots and a comparison table.
The measured hand and the target are published to RViz (/joint_states, /target/joint_states).

Safety (real hand): starts DISARMED; STOP (or Esc) halts and holds; a tared force above --abort-g retreats; paths keep 8 mm thumb margin.
Run through REAL_WORLD/host_setup/start_gesture_bench.sh [--sim] (starts RViz and the state publishers too).
"""
import argparse, csv, json, os, queue, sys, threading, time, tkinter as tk
from tkinter import ttk
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import control_ext as CX
from inspire_dynamics.real_hand import RealHand, HandFaultError, ServoMap, DEFAULT_MAP
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics.stacks import make_controllers
from inspire_dynamics.gesture_runner import run_to
from inspire_dynamics.sim_hand import SimHand

import matplotlib
matplotlib.use("TkAgg")
import customtkinter as ctk
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ap = argparse.ArgumentParser()
ap.add_argument("--sim", action="store_true", help="simulated hand (learned model), no hardware")
ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"))
ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--sigma", type=int, default=300)
ap.add_argument("--abort-g", type=float, default=350.0); ap.add_argument("--no-ros", action="store_true")
ap.add_argument("--demo", default="", help="test: arm, then run these gestures with all stacks")
ap.add_argument("--auto-explore", action="store_true", help="test (with --sim): open the self-exploration window and start a quick session")
args = ap.parse_args()
torch.set_num_threads(4)

kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
lo = torch.maximum(kin.lo, torch.tensor(plo, dtype=torch.float32)); hi = torch.minimum(kin.hi, torch.tensor(phi, dtype=torch.float32))
G = RealGestures(kin, lo.numpy(), hi.numpy(), 0.008)
FX = torch.load(Path(args.run) / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]
model = CX.ModelStepExt(FX["theta"], FX["delay"], lo, hi, FX["switches"])
CTL = make_controllers(G, model, lo, hi, kin)
ORDER = ["cem", "full", "lab"]; COMPARE = ["cem", "full"]                      # CTL["direct"] stays internal: it only returns the hand to the start pose
COLOR = {"cem": "#fb923c", "full": "#60a5fa", "lab": "#c084fc", "direct": "#94a3b8"}
SHORT = {"cem": "Stack 1 · CEM-MPC", "full": "Stack 2 · RRT+iLQR+CBF", "lab": "CEM · Model Lab model", "direct": "Direct"}
SERVOS = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
SERVO_COL = ["#f87171", "#fbbf24", "#34d399", "#60a5fa", "#a78bfa", "#cbd5e1"]
MODE = "SIMULATION (learned model)" if args.sim else "REAL HAND"
OUT = ROOT / "artifacts/demo/gesture_bench"; OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / f"gui_{time.strftime('%Y%m%d_%H%M%S')}_{'sim' if args.sim else 'real'}.csv"

pub = None
if not args.no_ros:
    try:
        import rclpy
        from sensor_msgs.msg import JointState
        rclpy.init(); node = rclpy.create_node("rh56e2_gesture_bench")
        pa = node.create_publisher(JointState, "/joint_states", 10); pt = node.create_publisher(JointState, "/target/joint_states", 10)

        def pub(p, tgt):
            for P_, q in ((pa, p), (pt, tgt)):
                m = JointState(); m.header.stamp = node.get_clock().now().to_msg(); m.name = list(G.order); m.position = [float(x) for x in q]; P_.publish(m)
    except Exception as e:
        print("ROS publishing off:", e)

# ------------------------------------------------------------------------------------------------ shared state
lock = threading.Lock(); jobs = queue.Queue(); stop_flag = threading.Event()
S = dict(status="DISARMED — press ARM", armed=False, busy=False, released=False, p=np.zeros(6), target=None, target_name=None, running=None,
         log=[], results=[], new_results=0)
BUF = dict(t=[], p=[], tgt=[], rmse=[], plan=[])                 # live plot buffers (last 12 s)
RUNS = []                                                        # rmse curves of completed runs (controller, t, rmse)
CUR = dict(t=[], rmse=[], ctl=None)
T0 = time.monotonic()


def say(msg):
    with lock:
        S["status"] = msg; S["log"] = (S["log"] + [time.strftime("%H:%M:%S ") + msg])[-5:]


def record(p, tgt, rmse=None, plan=None):
    t = time.monotonic() - T0
    with lock:
        BUF["t"].append(t); BUF["p"].append(np.degrees(p)); BUF["tgt"].append(np.degrees(tgt) if tgt is not None else np.full(6, np.nan))
        BUF["rmse"].append(np.nan if rmse is None else rmse); BUF["plan"].append(np.nan if plan is None else plan)
        while BUF["t"] and BUF["t"][0] < t - 12:
            for k in BUF: BUF[k].pop(0)
        S["p"] = p


def open_hand():
    return SimHand(FX, kin, lo, hi, log=say) if args.sim else RealHand(args.port, sigma=args.sigma, force_set=500, servo_map=str(DEFAULT_MAP), hi=kin.hi.numpy(), log=say)


def worker():
    try:
        H = open_hand()
    except Exception as e:
        say(f"cannot open {args.port}: {e} — is the serial bridge running? (./demo.sh bridge)"); return
    hold = None
    say(f"DISARMED — press ARM  [{MODE}]")
    try:
        while True:
            try: job = jobs.get(timeout=0.0 if H.armed else 0.1)
            except queue.Empty: job = None
            if job == "quit": break
            if job == "release":                               # self-exploration takes the serial port
                try:
                    if H.armed: H.hold()
                except Exception: pass
                H.close(); H.armed = False
                with lock: S.update(armed=False, released=True)
                say("hand handed over to SELF-EXPLORATION (gesture controls paused)")
                while True:                                    # wait for the session to give it back
                    j = jobs.get()
                    if j in ("reacquire", "quit"): break
                if j == "quit": return
                for _ in range(10):
                    try: H = open_hand(); break
                    except Exception as e: say(f"re-opening the hand: {e}"); time.sleep(1.0)
                with lock: S["released"] = False
                hold = None; say("hand back — DISARMED, press ARM"); continue
            if isinstance(job, tuple) and job[0] == "wiggle":
                if not H.armed: say("press ARM first, then Demo motion"); continue
                with lock: S["busy"] = True
                stop_flag.clear(); hold = demo_motion(H, job[1]); hold = H.p.copy() if hold is None else hold
                with lock: S["busy"] = False
                continue
            if job == "arm" and not H.armed:
                try:
                    hold = H.arm(); H.p = hold
                    with lock: S["armed"] = True
                    say("ARMED — click a gesture")
                except Exception as e: say(f"arm failed: {e}")
                continue
            if job == "disarm" and H.armed:
                try: H.hold()
                except Exception: pass
                H.armed = False
                with lock: S["armed"] = False
                say("DISARMED (holding)"); continue
            if isinstance(job, tuple) and job[0] == "goto":
                if not H.armed: say("press ARM first"); continue
                _, name, which = job; goal = G.goal[name]
                ctls = COMPARE if which == "all" else [which]
                with lock: S.update(busy=True, target=goal, target_name=name)
                stop_flag.clear(); start = G.goal["open"].copy() if which == "all" else H.p.copy()
                for i, c in enumerate(ctls):
                    if stop_flag.is_set(): break
                    if which == "all":                                # paired: every stack starts from the open hand
                        say(f"{name}: returning to the start pose for {SHORT[c]}")
                        _, hold = run_to(H, CTL["direct"], G, start, abort_g=args.abort_g, should_stop=stop_flag.is_set,
                                         on_step=lambda d: (record(d["p"], start), pub and pub(d["p"], start)))
                        for _ in range(6): p_, _f = H.advance(start); record(p_, start)
                    with lock: S["running"] = c; CUR.update(t=[], rmse=[], ctl=c)
                    say(f"{name}: running {SHORT[c]}")
                    t_run = time.monotonic()

                    def on_step(d, t_run=t_run):
                        record(d["p"], d["goal"], d["rmse"], d["plan_ms"] or None)
                        with lock: CUR["t"].append(time.monotonic() - t_run); CUR["rmse"].append(d["rmse"])
                        if pub: pub(d["p"], d["goal"])
                    try:
                        r, hold = run_to(H, CTL[c], G, goal, max_s=15.0, abort_g=args.abort_g, on_step=on_step, should_stop=stop_flag.is_set, name=name)
                    except HandFaultError as e:
                        say(f"FAULT: {e}"); H.armed = False
                        with lock: S.update(armed=False, busy=False)
                        break
                    with lock:
                        RUNS.append((c, list(CUR["t"]), list(CUR["rmse"]))); del RUNS[:-6]
                        S["results"].append(r); S["new_results"] += 1; S["running"] = None
                    _append_csv(r)
                    msg = ("CONTACT — retreated" if r.get("contact") else ("stopped" if r.get("stopped") else
                           (f"reached (RMSE {r['final_rmse_deg']:.2f}°, {r['time_to_2deg_s']:.2f} s)" if r["success"] and r.get("time_to_2deg_s") else
                            f"not reached ({r.get('error', '')}{r.get('final_rmse_deg', 0):.2f}°)")))
                    say(f"{name} — {SHORT[c]}: {msg}")
                with lock: S["busy"] = False
                hold = H.p.copy(); continue
            if H.armed:
                try:
                    p, f = H.advance(hold if hold is not None else H.p)
                except HandFaultError as e:
                    say(f"FAULT: {e}"); H.armed = False
                    with lock: S["armed"] = False
                    continue
                with lock: tgt = S["target"]
                record(p, tgt); pub and pub(p, tgt if tgt is not None else p)
            else:
                try:
                    p = H.read_p(); record(p, None); pub and pub(p, p)
                except Exception as e:
                    say(f"read failed: {e}"); time.sleep(0.5)
    finally:
        H.close()


WIG = []                                                         # (t, p_deg, cmd_deg, force_g) of the demo motion, read by the window


def demo_motion(H, seconds=8.0, rate_deg_s=70.0, seed=None):
    """A short exploration-like motion: random safe targets (thumb pulled back to the 8 mm margin), each reached along G.path
    waypoints with rate-limited commands. Holds on STOP or on a force above --abort-g. Returns the hold pose."""
    rng = np.random.default_rng(seed); dt = 0.05; step = np.radians(rate_deg_s) * dt; del WIG[:]
    cmd = H.p.copy(); t = 0.0; say(f"demo motion: {seconds:.0f} s of exploration-like moves")
    while t < seconds and not stop_flag.is_set():
        tgt, _ = G.real_safe(G.lo + (G.hi - G.lo) * rng.uniform(0.1, 0.9, 6))
        wps = G.path(cmd, tgt)
        if not wps: continue
        for wp in wps:
            while np.abs(wp - cmd).max() > 1e-3 and t < seconds and not stop_flag.is_set():
                cmd = cmd + np.clip(wp - cmd, -step, step)
                p, f = H.advance(cmd); t += dt; fm = float(np.abs(f).max())
                record(p, cmd); pub and pub(p, cmd); WIG.append((t, np.degrees(p), np.degrees(cmd), fm))
                if fm > args.abort_g: say(f"demo motion: force {fm:.0f} g — holding"); stop_flag.set()
    for _ in range(4): p, _f = H.advance(H.p)
    say("demo motion done (holding)" if not stop_flag.is_set() else "demo motion stopped (holding)"); return H.p.copy()


FIELDS = ["time", "gesture", "controller", "success", "final_rmse_deg", "time_to_2deg_s", "path_deg", "min_thumb_clear_mm", "peak_force_g",
          "plan_ms_median", "plan_ms_max", "rrt_ms", "rrt_wps", "cbf_ms_median", "cbf_modified", "cbf_fallback", "waypoints", "contact"]


def _append_csv(r):
    new = not CSV.exists()
    with open(CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        if new: w.writeheader()
        w.writerow(dict(r, time=time.strftime("%H:%M:%S")))


threading.Thread(target=worker, daemon=True).start()

# ------------------------------------------------------------------------------------------------ GUI (CustomTkinter, dark dashboard)
BG, CARD, CARD2, INK, MUTED, LINE = "#0b1120", "#111827", "#1f2937", "#e5e7eb", "#9ca3af", "#273244"
GOOD, BAD, WARN, ACCENT = "#22c55e", "#ef4444", "#f59e0b", "#38bdf8"
FONT = "Ubuntu"
UI = float(__import__("os").environ.get("RH56_UI_SCALE", "1.5"))     # the VM screen is 3840x2400: draw everything 1.5x larger
ctk.set_widget_scaling(UI); ctk.set_window_scaling(UI)
ctk.set_appearance_mode("dark")
root = ctk.CTk(fg_color=BG); root.title(f"Inspire RH56E2 — gesture benchmark [{MODE}]"); root.geometry("1800x1290+0+0")
F = lambda size, w="normal": ctk.CTkFont(family=FONT, size=size, weight=w)
THUMBS = ROOT / "assets/inspire_hand/gesture_thumbs"


def _thumb(g, size):
    """Gesture render with its white background made transparent, so the hand sits on the dark card."""
    im = Image.open(THUMBS / f"{g}.png").convert("RGBA"); a = np.asarray(im).copy()
    white = (a[..., :3].min(-1) > 235); a[white, 3] = 0
    im = Image.fromarray(a); bb = im.getbbox(); im = im.crop(bb) if bb else im
    im.thumbnail((size, size)); return ctk.CTkImage(light_image=im, dark_image=im, size=im.size)


thumb_s = {g: _thumb(g, 74) for g in G.names}; thumb_l = {g: _thumb(g, 150) for g in G.names}


def card(parent, title=None, **grid):
    f = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
    if title: ctk.CTkLabel(f, text=title.upper(), font=F(11, "bold"), text_color=MUTED).pack(anchor="w", padx=16, pady=(12, 6))
    return f


def stop_all():
    """STOP: halt the running motion AND drop every queued gesture, so one press is enough."""
    stop_flag.set()
    dropped = 0
    while True:
        try:
            j = jobs.get_nowait()
        except queue.Empty:
            break
        if isinstance(j, tuple) and j[0] == "goto": dropped += 1
        else: jobs.put(j); break                       # keep arm/disarm/quit
    say("STOPPED — holding here" + (f" ({dropped} queued click{'s' if dropped > 1 else ''} dropped)" if dropped else ""))


def click_gesture(g):
    """One click = one run. Clicks while the hand is moving are ignored (they used to queue up and replay)."""
    with lock: busy = S["busy"]; rel = S["released"]
    if rel: say("self-exploration is using the hand — wait for it to finish"); return
    if busy or any(isinstance(j, tuple) for j in list(jobs.queue)):
        say("busy — wait for the current gesture to finish, or press STOP"); return
    jobs.put(("goto", g, ctl_var.get()))


# ---- header
hdr = ctk.CTkFrame(root, fg_color=BG, corner_radius=0); hdr.pack(fill="x", padx=18, pady=(14, 6))
ttl = ctk.CTkFrame(hdr, fg_color="transparent"); ttl.pack(side="left")
ctk.CTkLabel(ttl, text="Inspire RH56E2", font=F(24, "bold"), text_color=INK).pack(anchor="w")
ctk.CTkLabel(ttl, text="Gesture benchmark  ·  learned servo model (87 ms delay)  ·  two controller stacks", font=F(13), text_color=MUTED).pack(anchor="w")
ctk.CTkLabel(hdr, text=f"  ●  {MODE}  ", font=F(12, "bold"), text_color="white", fg_color="#15803d" if args.sim else "#b91c1c",
             corner_radius=12, height=30).pack(side="left", padx=20)
btns = ctk.CTkFrame(hdr, fg_color="transparent"); btns.pack(side="right")
ctk.CTkButton(btns, text="SELF-EXPLORATION", width=170, height=42, corner_radius=12, font=F(14, "bold"), fg_color="#7c3aed",
              hover_color="#6d28d9", command=lambda: open_self_explore()).pack(side="left", padx=(5, 18))
for txt, col, hov, j in (("ARM", "#16a34a", "#15803d", "arm"), ("STOP", "#ea580c", "#c2410c", "stop"), ("DISARM", "#334155", "#1e293b", "disarm")):
    ctk.CTkButton(btns, text=txt, width=92, height=42, corner_radius=12, font=F(15, "bold"), fg_color=col, hover_color=hov,
                  command=stop_all if j == "stop" else (lambda j=j: jobs.put(j))).pack(side="left", padx=5)
stat = ctk.CTkFrame(root, fg_color=CARD, corner_radius=12, border_width=1, border_color=LINE); stat.pack(fill="x", padx=18, pady=(4, 10))
dot = ctk.CTkLabel(stat, text="●", font=F(20), text_color=MUTED); dot.pack(side="left", padx=(14, 6), pady=6)
status = ctk.CTkLabel(stat, text="", font=F(15, "bold"), text_color=INK, anchor="w"); status.pack(side="left", fill="x", expand=True)
logl = ctk.CTkLabel(stat, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=11), text_color=MUTED, anchor="e"); logl.pack(side="right", padx=14)

body = ctk.CTkFrame(root, fg_color=BG); body.pack(fill="both", expand=True, padx=18, pady=(0, 14))
body.grid_columnconfigure(1, weight=1); body.grid_rowconfigure(0, weight=1)
left = ctk.CTkFrame(body, fg_color=BG, width=470); left.grid(row=0, column=0, sticky="ns", padx=(0, 14))

# ---- controller choice
cf = card(left, "Controller for the next click"); cf.pack(fill="x")
ctl_var = tk.StringVar(value="cem")
OPTS = [("all", "Compare both stacks (runs 2 times)", "Stack 1, then Stack 2, each from the open hand", INK),
        ("cem", "Stack 1 · CEM-MPC", "learned model + delay · sampling MPC", COLOR["cem"]),
        ("full", "Stack 2 · RRT + iLQR + CBF", "global planner · iLQR-MPC · safety filter", COLOR["full"]),
        ("lab", "CEM-MPC · Model Lab model", "model saved in the Model Lab (+ thumb-margin guard)", COLOR["lab"])]
opt_btn = {}


def lab_subtitle():
    from inspire_dynamics import model_tweak as mt
    d = mt.load()
    if not d: return "no model saved yet: open the Model Lab and press 'Use this model…'"
    return mt.describe(d["state"], float(FX["delay"][0]) * 1000) + f"  (saved {d['saved'][11:16]})"


def pick(v):
    ctl_var.set(v)
    if v == "lab": opt_btn["lab"].configure(text=f"CEM-MPC · Model Lab model\n{lab_subtitle()}")
    for k, b in opt_btn.items():
        c = dict((o[0], o[3]) for o in OPTS)[k]
        b.configure(fg_color=CARD2 if k == v else CARD, border_color=(c if k != "all" else ACCENT) if k == v else LINE)


for v, t1, t2, c in OPTS:
    b = ctk.CTkButton(cf, text=f"{t1}\n{t2}", font=F(13, "bold"), text_color=c if v != "all" else INK, anchor="w", height=50, corner_radius=12,
                      fg_color=CARD, hover_color=CARD2, border_width=2, border_color=LINE, command=lambda v=v: pick(v))
    b.pack(fill="x", padx=12, pady=3); opt_btn[v] = b
ctk.CTkFrame(cf, height=8, fg_color="transparent").pack()
pick("cem")

# ---- gestures
gc = card(left, "Gestures — click to run"); gc.pack(fill="x", pady=(12, 0))
gg = ctk.CTkFrame(gc, fg_color="transparent"); gg.pack(padx=10, pady=(0, 10))
buttons = {}
for i, g in enumerate(G.names):
    b = ctk.CTkButton(gg, image=thumb_s[g], text=g.replace("_", " ") + (" *" if g in G.scaled else ""), compound="top", width=104, height=112,
                      corner_radius=14, font=F(12), text_color=INK, fg_color=CARD2, hover_color="#334155", border_width=2, border_color=CARD2,
                      command=lambda g=g: click_gesture(g))
    b.grid(row=i // 4, column=i % 4, padx=4, pady=4); buttons[g] = b
ctk.CTkLabel(gc, text="* thumb pulled back for the real hand (8 mm safety margin)", font=F(11), text_color=MUTED).pack(anchor="w", padx=16, pady=(0, 10))

# ---- target vs hand
tc = card(left, "Target vs hand"); tc.pack(fill="both", expand=True, pady=(12, 0))
trow = ctk.CTkFrame(tc, fg_color="transparent"); trow.pack(fill="x", padx=12, pady=(0, 12))
tgt_img = ctk.CTkLabel(trow, text="", image=None, width=150, height=150, fg_color=CARD2, corner_radius=14); tgt_img.pack(side="left")
tinfo = ctk.CTkFrame(trow, fg_color="transparent"); tinfo.pack(side="left", fill="both", expand=True, padx=(14, 0))
tgt_name = ctk.CTkLabel(tinfo, text="—", font=F(20, "bold"), text_color=INK, anchor="w"); tgt_name.pack(anchor="w")
servo_rows = []
for i, n in enumerate(SERVOS):
    r = ctk.CTkFrame(tinfo, fg_color="transparent"); r.pack(fill="x", pady=1)
    ctk.CTkLabel(r, text=n, font=F(11), text_color=MUTED, width=74, anchor="w").pack(side="left")
    pb = ctk.CTkProgressBar(r, height=8, corner_radius=4, progress_color=SERVO_COL[i], fg_color=CARD2, width=90); pb.set(0); pb.pack(side="left", padx=4)
    lv = ctk.CTkLabel(r, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=11), text_color=INK, anchor="e"); lv.pack(side="left", padx=4)
    servo_rows.append((pb, lv))

# ---- right: plots + comparison
right = ctk.CTkFrame(body, fg_color=BG); right.grid(row=0, column=1, sticky="nsew")
pc = card(right); pc.pack(fill="x")
import matplotlib as mpl
mpl.rcParams.update({"font.family": "Ubuntu", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#334155",
                     "axes.facecolor": CARD, "figure.facecolor": CARD, "axes.labelcolor": MUTED, "xtick.color": "#64748b", "ytick.color": "#64748b",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": INK, "grid.color": "#1e293b",
                     "legend.frameon": False, "legend.labelcolor": INK, "text.color": INK})
fig = Figure(figsize=(10.6, 5.2), dpi=int(100 * UI)); fig.subplots_adjust(left=0.06, right=0.985, top=0.91, bottom=0.1, hspace=0.55, wspace=0.18)
ax_p = fig.add_subplot(2, 2, (1, 2)); ax_e = fig.add_subplot(2, 2, 3); ax_m = fig.add_subplot(2, 2, 4)
canvas = FigureCanvasTkAgg(fig, master=pc); canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0); canvas.get_tk_widget().pack(fill="x", padx=10, pady=10)
lines_p = [ax_p.plot([], [], color=c, lw=2.4, label=n, solid_capstyle="round")[0] for c, n in zip(SERVO_COL, SERVOS)]
lines_t = [ax_p.plot([], [], color=c, lw=1.2, ls=(0, (4, 3)), alpha=0.7)[0] for c in SERVO_COL]
ax_p.set_title("Servo angles  —  solid: hand,  dashed: target"); ax_p.set_ylabel("angle (°)"); ax_p.grid(True)
ax_p.legend(ncol=6, fontsize=9, loc="upper left"); ax_p.set_ylim(-5, 100)
ax_e.set_title("Error to the goal, per run"); ax_e.set_xlabel("time since start of run (s)"); ax_e.set_ylabel("RMSE (°)"); ax_e.grid(True)
ax_m.set_title("Planning time per solve"); ax_m.set_xlabel("time (s)"); ax_m.set_ylabel("ms"); ax_m.grid(True)
line_m = ax_m.plot([], [], "o", ms=4, color=COLOR["cem"])[0]

kp = ctk.CTkFrame(right, fg_color=BG); kp.pack(fill="x", pady=(12, 0))
kpi = {}
for j, c in enumerate(ORDER):
    t = card(kp); t.grid(row=0, column=j, sticky="nsew", padx=(0 if j == 0 else 6, 0)); kp.grid_columnconfigure(j, weight=1)
    bar = ctk.CTkFrame(t, height=4, fg_color=COLOR[c], corner_radius=2); bar.pack(fill="x", padx=14, pady=(12, 6))
    ctk.CTkLabel(t, text=SHORT[c], font=F(13, "bold"), text_color=COLOR[c]).pack(anchor="w", padx=14)
    big = ctk.CTkLabel(t, text="—", font=F(30, "bold"), text_color=INK); big.pack(anchor="w", padx=14)
    sub = ctk.CTkLabel(t, text="success  ·  no runs yet", font=F(11), text_color=MUTED, justify="left", anchor="w"); sub.pack(anchor="w", padx=14, pady=(0, 12))
    kpi[c] = (big, sub)

tf = card(right, "Every run  (saved to artifacts/demo/gesture_bench)"); tf.pack(fill="both", expand=True, pady=(12, 0))
COLS = [("gesture", 100), ("controller", 180), ("result", 90), ("RMSE °", 70), ("t to 2° s", 80), ("path °", 70), ("min clear mm", 100),
        ("plan ms med/max", 120), ("force g", 70), ("RRT ms/wp", 90), ("CBF corr.", 80)]
st = ttk.Style(); st.theme_use("clam")
st.configure("Treeview", rowheight=int(26 * UI), font=(FONT, int(11 * UI)), background=CARD, fieldbackground=CARD, foreground=INK, borderwidth=0)
st.configure("Treeview.Heading", font=(FONT, int(10 * UI), "bold"), background=CARD2, foreground=MUTED, relief="flat", borderwidth=0)
st.map("Treeview", background=[("selected", "#1e3a5f")]); st.map("Treeview.Heading", background=[("active", CARD2)])
tree = ttk.Treeview(tf, columns=[c for c, _ in COLS], show="headings", height=6)
for c, w in COLS: tree.heading(c, text=c); tree.column(c, width=int(w * UI), anchor="center")
tree.pack(fill="both", expand=True, padx=12, pady=(0, 12))
for c in ORDER: tree.tag_configure(c, foreground=COLOR[c])


def fmt(v, f="{:.2f}"):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


_last_plot = [0.0]


def refresh():
    with lock:
        s = dict(S); t = np.array(BUF["t"]); P = np.array(BUF["p"]); T = np.array(BUF["tgt"]); M = np.array(BUF["plan"])
        runs = list(RUNS); cur = (CUR["ctl"], list(CUR["t"]), list(CUR["rmse"])); new = S["new_results"]; S["new_results"] = 0; res = list(S["results"])
    bad = any(w in s["status"] for w in ("FAULT", "CONTACT", "failed", "cannot", "not reached"))
    col = GOOD if "reached" in s["status"] and not bad else (BAD if bad else (COLOR.get(s["running"], WARN) if s["busy"] else (ACCENT if s["armed"] else MUTED)))
    status.configure(text=s["status"]); dot.configure(text_color=col); logl.configure(text="   ".join(x[9:] for x in s["log"][-1:]))
    if s["target_name"]:
        tgt_img.configure(image=thumb_l[s["target_name"]]); tgt_name.configure(text=s["target_name"].replace("_", " "))
        for g, b in buttons.items(): b.configure(border_color=ACCENT if g == s["target_name"] else CARD2)
    for i, (pb, lv) in enumerate(servo_rows):
        hd = np.degrees(s["p"][i]); pb.set(float(np.clip(hd / 90.0, 0, 1)))
        tg = f"{np.degrees(s['target'][i]):5.1f}°" if s["target"] is not None else "  —  "
        lv.configure(text=f"{hd:5.1f}° → {tg}")
    plot_now = time.monotonic() - _last_plot[0] > (1.0 if s["busy"] else 0.3)
    if plot_now:
        _last_plot[0] = time.monotonic()
        if len(t) > 1:
            for i in range(6): lines_p[i].set_data(t, P[:, i]); lines_t[i].set_data(t, T[:, i])
            ax_p.set_xlim(t[-1] - 12, t[-1] + 0.2)
            ok = ~np.isnan(M); line_m.set_data(t[ok], M[ok]); ax_m.set_xlim(t[-1] - 12, t[-1] + 0.2)
            if ok.any(): ax_m.set_ylim(0, max(60, np.nanmax(M) * 1.15)); line_m.set_color(COLOR.get(s["running"] or "cem", COLOR["cem"]))
        for ln in list(ax_e.lines): ln.remove()
        xm, ym = 1.0, 1.0
        for c, tt, rr in runs + ([cur] if cur[0] and s["running"] else []):
            if tt: ax_e.plot(tt, rr, color=COLOR[c], lw=2.6, label=SHORT[c], solid_capstyle="round"); xm = max(xm, max(tt)); ym = max(ym, max(rr))
        ax_e.axhline(2.0, color="#475569", lw=1, ls=":")
        h, l = ax_e.get_legend_handles_labels(); seen = {}
        for hh, ll in zip(h, l): seen.setdefault(ll, hh)
        if seen: ax_e.legend(seen.values(), seen.keys(), fontsize=9)
        ax_e.set_xlim(0, xm * 1.05); ax_e.set_ylim(0, ym * 1.08)
        canvas.draw_idle()
    if new:
        for r in res[-new:]:
            c = r["controller"]
            tree.insert("", 0, values=(r["gesture"].replace("_", " "), SHORT[c], "✔ reached" if r["success"] else "✘ missed", fmt(r.get("final_rmse_deg")),
                                       fmt(r.get("time_to_2deg_s")), fmt(r.get("path_deg"), "{:.0f}"), fmt(r.get("min_thumb_clear_mm"), "{:.1f}"),
                                       f"{fmt(r.get('plan_ms_median'), '{:.0f}')} / {fmt(r.get('plan_ms_max'), '{:.0f}')}" if c != "direct" else "—",
                                       fmt(r.get("peak_force_g"), "{:.0f}"), f"{r['rrt_ms']:.0f}/{r['rrt_wps']}" if "rrt_ms" in r else "—",
                                       str(r.get("cbf_modified", r.get("guard_holds", "—")))), tags=(c,))
        for c in ORDER:
            R = [r for r in res if r["controller"] == c]
            if not R: continue
            tt = [r["time_to_2deg_s"] for r in R if r.get("time_to_2deg_s")]
            big, sub = kpi[c]
            big.configure(text=f"{np.mean([r['success'] for r in R]) * 100:.0f}%")
            sub.configure(text=f"success of {len(R)} run{'s' if len(R) > 1 else ''}\n"
                               f"RMSE {fmt(float(np.nanmean([r.get('final_rmse_deg', np.nan) for r in R])))}°  ·  t→2° {fmt(float(np.median(tt)) if tt else None)} s\n"
                               f"path {np.mean([r.get('path_deg', 0) for r in R]):.0f}°  ·  plan {np.median([r.get('plan_ms_median', 0) for r in R]):.0f} ms"
                               f"  ·  clear {np.min([r.get('min_thumb_clear_mm', 99) for r in R]):.1f} mm")
    root.after(150, refresh)


# ------------------------------------------------------------------------------------------------ self-exploration window
import json as _json, re as _re, subprocess as _sp, signal as _signal
from tkinter import messagebox

SE_STAGES = [("demo", "Demo motion", "8 s of exploration-like moves (no fitting)"),
             ("exploration", "Self-explore", "≈ 2.5 min: 60 s of D-optimal rounds + fits"),
             ("calibration", "Calibrate", "≈ 3 min: loop timing, range and speed per servo"),
             ("model", "View model", "parameter table, equations, curves (JPEG)")]


SE_NAMES = dict(demo="demo motion", exploration="self-exploration", calibration="calibration", model="model view")


class SelfExploreWindow:
    def __init__(self):
        self.wig = False; self.wig_n = 0; self.kind = None; self.proc = None; self.lines = queue.Queue(); self.session = None; self.live_pos = 0
        self.buf = dict(t=[], p=[], a=[], f=[]); self.vmax = []; self.err = {}; self.stage_state = {}; self.t_off = 0.0
        w = self.w = ctk.CTkToplevel(root, fg_color=BG); w.title("Inspire RH56E2 — self-exploration and calibration"); w.geometry("1500x1100+120+80")
        top = ctk.CTkFrame(w, fg_color=BG); top.pack(fill="x", padx=18, pady=(14, 6))
        ctk.CTkLabel(top, text="Self-exploration", font=F(22, "bold"), text_color=INK).pack(side="left")
        ctk.CTkLabel(top, text="   the hand learns its own servo model from motions it chooses", font=F(13), text_color=MUTED).pack(side="left")
        self.stop_b = ctk.CTkButton(top, text="STOP", width=100, height=40, corner_radius=12, font=F(14, "bold"), fg_color="#ea580c",
                                    hover_color="#c2410c", command=self.stop); self.stop_b.pack(side="right", padx=4)
        self.btn = {}
        for k, txt, col, hov in (("model", "View model (JPEG)", "#0e7490", "#155e75"), ("calibration", "Calibrate", "#334155", "#475569"),
                                 ("exploration", "Self-explore", "#7c3aed", "#6d28d9"), ("demo", "Demo motion (8 s)", "#16a34a", "#15803d")):
            b_ = ctk.CTkButton(top, text=txt, height=40, corner_radius=12, font=F(14, "bold"), fg_color=col, hover_color=hov,
                               command=lambda k=k: self.start(k)); b_.pack(side="right", padx=4); self.btn[k] = b_
        ctk.CTkLabel(w, text="Each button is independent.  Demo motion: the gesture GUI moves the hand for 8 s (press ARM there first).  "
                     "Self-explore ≈ 2.5 min and Calibrate ≈ 3 min run on their own and save to a session folder (the shared servo map is not changed).  "
                     "View model needs no hand.", font=F(11), text_color=MUTED).pack(anchor="w", padx=20)
        body = ctk.CTkFrame(w, fg_color=BG); body.pack(fill="both", expand=True, padx=18, pady=10)
        left = ctk.CTkFrame(body, fg_color=BG, width=380); left.pack(side="left", fill="y", padx=(0, 12))
        sc = card(left, "Stages"); sc.pack(fill="x")
        self.stage_w = {}
        for k, t1, t2 in SE_STAGES:
            r = ctk.CTkFrame(sc, fg_color="transparent"); r.pack(fill="x", padx=12, pady=3)
            d = ctk.CTkLabel(r, text="○", font=F(18), text_color=MUTED, width=24); d.pack(side="left")
            box = ctk.CTkFrame(r, fg_color="transparent"); box.pack(side="left", fill="x")
            ctk.CTkLabel(box, text=t1, font=F(13, "bold"), text_color=INK, anchor="w").pack(anchor="w")
            sub = ctk.CTkLabel(box, text=t2, font=F(11), text_color=MUTED, anchor="w"); sub.pack(anchor="w")
            self.stage_w[k] = (d, sub, t2)
        ctk.CTkFrame(sc, height=8, fg_color="transparent").pack()
        kc = card(left, "Live statistics"); kc.pack(fill="x", pady=(12, 0))
        self.kpi = ctk.CTkLabel(kc, text="—", font=ctk.CTkFont(family="Ubuntu Mono", size=12), text_color=INK, justify="left", anchor="w")
        self.kpi.pack(fill="x", padx=14, pady=(0, 12))
        lc = card(left, "Log"); lc.pack(fill="both", expand=True, pady=(12, 0))
        self.log = ctk.CTkTextbox(lc, font=ctk.CTkFont(family="Ubuntu Mono", size=10), fg_color=CARD2, text_color=INK, wrap="none")
        self.log.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        right = ctk.CTkFrame(body, fg_color=BG); right.pack(side="left", fill="both", expand=True)
        self.tabs = ctk.CTkTabview(right, fg_color=CARD, segmented_button_selected_color="#7c3aed", corner_radius=16)
        self.tabs.pack(fill="both", expand=True)
        pc = self.tabs.add("Live exploration"); mt = self.tabs.add("Learned model")
        self.build_model_tab(mt); self.show_model(Path(args.run), stored=True)
        self.fig = Figure(figsize=(10.4, 8.3), dpi=int(100 * UI)); self.fig.subplots_adjust(left=0.07, right=0.985, top=0.95, bottom=0.06, hspace=0.55, wspace=0.22)
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1.3, 0.8, 1.0])
        self.ax_p = self.fig.add_subplot(gs[0, :]); self.ax_f = self.fig.add_subplot(gs[1, :]); self.ax_v = self.fig.add_subplot(gs[2, :])
        self.cv = FigureCanvasTkAgg(self.fig, master=pc); self.cv.get_tk_widget().configure(bg=CARD, highlightthickness=0); self.cv.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        self.lp = [self.ax_p.plot([], [], color=c, lw=2.2, label=n)[0] for c, n in zip(SERVO_COL, SERVOS)]
        self.la = [self.ax_p.plot([], [], color=c, lw=1.1, ls=(0, (4, 3)), alpha=0.7)[0] for c in SERVO_COL]
        self.ax_p.set_title("Commands (dashed) and measured servo angles (solid)"); self.ax_p.set_ylabel("angle (°)"); self.ax_p.grid(True)
        self.ax_p.legend(ncol=6, fontsize=9, loc="upper left"); self.ax_p.set_ylim(-5, 100)
        self.lf = self.ax_f.plot([], [], color="#f87171", lw=1.6)[0]; self.ax_f.axhline(args.abort_g, color="#ef4444", ls=":", lw=1)
        self.ax_f.set_title("Largest tared servo force (contact check; dotted = abort)"); self.ax_f.set_ylabel("g"); self.ax_f.grid(True)
        self.ax_v.set_title("Speed limits learned per round"); self.ax_v.set_xlabel("exploration data (s)"); self.ax_v.set_ylabel("°/s"); self.ax_v.grid(True)
        w.protocol("WM_DELETE_WINDOW", self.close); self.tick()

    # ---------------------------------------------------------------- learned-model tab
    def build_model_tab(self, mt):
        self.model_title = ctk.CTkLabel(mt, text="", font=F(15, "bold"), text_color=INK, anchor="w"); self.model_title.pack(fill="x", padx=10, pady=(4, 0))
        self.model_where = ctk.CTkLabel(mt, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=10), text_color=MUTED, anchor="w", justify="left")
        self.model_where.pack(fill="x", padx=10)
        self.mscroll = ctk.CTkScrollableFrame(mt, fg_color=CARD); self.mscroll.pack(fill="both", expand=True, padx=4, pady=4)
        self.img_par = ctk.CTkLabel(self.mscroll, text=""); self.img_par.pack(pady=4)
        ef = Figure(figsize=(10.2, 3.3), dpi=int(100 * UI), facecolor=CARD); ax = ef.add_axes([0, 0, 1, 1]); ax.axis("off")
        eqs = [r"$\mathbf{Servo\ model}$  (each of the 6 servos, 6 substeps of $h=8.3$ ms per 50 ms command, Eqs. of Sec. IV-C):",
               r"$\tilde v=\dfrac{m\,v+h\,[K(u_d-q)-g(q)]}{m+hD+h^2K},\quad g(q)=g_1\cos q+g_2\sin q$   (implicit spring-damper toward the command)",
               r"$\tau=\dfrac{m}{h}(\tilde v-v)+g,\ \ |\tau|\leq u_{\max};\qquad v^+=\mathrm{clip}(v,\pm v_{\max}),\qquad q^+=\mathrm{clip}(q+h\,v^+,\,q_{\min},q_{\max})$",
               r"$\mathbf{Command\ delay:}\ u_d(t)=u(t-T_d)$, one lumped $T_d$ for the hand (serial link + servo controller), fitted with the rest",
               r"$\mathbf{Fit:}\ \min_\theta\ \sum_{\mathrm{windows}}\sum_{t=1}^{12}\rho_{0.5^\circ}\!\left(\hat q_t(\theta)-q_t\right)+\lambda\,\Vert\theta-\theta_{\mathrm{spec}}\Vert^2_{\Sigma}$   (0.6 s open-loop windows, Huber loss)"]
        for i, e in enumerate(eqs): ax.text(0.01, 0.95 - i * 0.185, e, fontsize=12 if i else 13, color=INK, va="top")
        cv = FigureCanvasTkAgg(ef, master=self.mscroll); cv.get_tk_widget().configure(bg=CARD, highlightthickness=0); cv.get_tk_widget().pack(fill="x", pady=(0, 6)); cv.draw()
        self.img_eq = ctk.CTkLabel(self.mscroll, text=""); self.img_eq.pack(pady=4)
        self.img_cur = ctk.CTkLabel(self.mscroll, text=""); self.img_cur.pack(pady=4)

    def show_model(self, run, stored):
        rep_d = run / "report"
        if not (rep_d / "model_parameters.jpg").exists():
            self.model_title.configure(text=f"no report for {run.name} yet"); return
        self.model_title.configure(text=("Stored learned model (used by the controllers)" if stored else "Model learned in this session") + f" — run {run.name}")
        self.model_where.configure(text=f"stored in  {rep_d}/model_equations.jpg · model_parameters.jpg · model_curves.jpg · model_report.jpg\n"
                                        f"parameters {run}/ext_fit/fits_ext.pt (+delay) and fits.pt · equations: INSPIRE/inspire_dynamics/servo_model(_ext).py, report Sec. IV-C")
        W = 980                                                   # CTkImage sizes are scaled by the widget scaling already
        for lbl, f in ((self.img_eq, "model_equations.jpg"), (self.img_par, "model_parameters.jpg"), (self.img_cur, "model_curves.jpg")):
            if not (rep_d / f).exists(): lbl.configure(image=None, text=f"({f} not generated for this run)"); continue
            im = Image.open(rep_d / f); im = im.resize((W, int(im.height * W / im.width)))
            lbl.configure(image=ctk.CTkImage(light_image=im, dark_image=im, size=im.size))

    # ---------------------------------------------------------------- control
    def start(self, kind):
        if kind == "model":
            self.show_model(Path(args.run), stored=True); self.tabs.set("Learned model"); self.set_stage("model", "done"); return
        if self.proc is not None or self.wig: self.say("busy — press STOP first"); return
        with lock: busy, armed = S["busy"], S["armed"]
        if busy: self.say("the gesture GUI is moving the hand — press STOP there first"); return
        self.reset_plots(); self.tabs.set("Live exploration")
        if kind == "demo":
            if not armed: self.say("press ARM in the gesture GUI first"); return
            self.wig = True; self.wig_n = 0; self.set_stage("demo", "run"); self.last_phase = "demo motion"; jobs.put(("wiggle", 8.0))
            self.say("demo motion: 8 s"); return
        secs = "about 2.5 minutes" if kind == "exploration" else "about 3 minutes"
        if not args.sim and not messagebox.askyesno("Self-exploration", f"The real hand will move on its own for {secs}.\n\n"
                                                    "Is an operator at the E-stop, with nothing in or near the hand?", parent=self.w):
            return
        jobs.put("release")
        for _ in range(50):
            with lock:
                if S.get("released"): break
            time.sleep(0.1)
        cmd = [sys.executable, "-W", "ignore", "-u", str(ROOT / "scripts/demo/self_explore_session.py"), "--mode", "explore" if kind == "exploration" else "calibrate"]
        cmd += ["--fake", "--at-bench"] if args.sim else ["--at-bench", "--port", args.port]
        self.proc = _sp.Popen(cmd, stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True, bufsize=1, cwd=ROOT.parent, start_new_session=True)
        threading.Thread(target=self._reader, daemon=True).start()
        self.kind = kind; self.set_stage(kind, "run")
        self.say(f"started {SE_NAMES[kind]} on {'the SIMULATED RS485 hand' if args.sim else 'the REAL hand'}")

    def stop(self):
        if self.wig: stop_flag.set(); self.say("stopping the demo motion — the hand holds")
        if self.proc and self.proc.poll() is None:
            self.say("stopping — the hand holds, then the session writes what it has")
            try: os.killpg(self.proc.pid, _signal.SIGINT)
            except Exception: self.proc.send_signal(_signal.SIGINT)

    def close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("Self-exploration", "A session is running. Stop it and close?", parent=self.w): return
            self.stop()
        self.w.destroy()

    def _reader(self):
        for line in self.proc.stdout: self.lines.put(line.rstrip())
        self.proc.wait(); self.lines.put("@@EXIT")

    # ---------------------------------------------------------------- display
    def say(self, m):
        self.log.insert("end", m + "\n"); self.log.see("end")

    def set_stage(self, k, state, detail=None):
        d, sub, t2 = self.stage_w[k]; self.stage_state[k] = state
        sym, col = dict(wait=("○", MUTED), run=("●", WARN), done=("✔", GOOD), fail=("✘", BAD), skip=("–", MUTED))[state]
        d.configure(text=sym, text_color=col); sub.configure(text=detail or t2)

    def reset_plots(self):
        self.buf = dict(t=[], p=[], a=[], f=[]); self.vmax = []; self.err = {}; self.live_pos = 0; self.t_off = 0.0; self.last_phase = None
        self.log.delete("1.0", "end")

    def tick(self):
        if not self.w.winfo_exists(): return
        n = 0
        while not self.lines.empty() and n < 400:
            n += 1; ln = self.lines.get()
            if ln.startswith("@@SESSION"): self.session = Path(ln.split(None, 1)[1]); self.say(f"session folder: {self.session}"); continue
            if ln.startswith("@@STAGE"):
                parts = ln.split(None, 3); k, st = parts[1], parts[2]
                if k not in self.stage_w: continue
                self.set_stage(k, {"start": "run", "done": "done", "fail": "fail"}[st], "running…" if st == "start" else (parts[3] if len(parts) > 3 and st == "fail" else None))
                if k == "model" and st == "done" and len(parts) > 3:
                    mp = Path(parts[3]); mp = mp if mp.is_absolute() else ROOT.parent / mp
                    self.show_model(mp, stored=False); self.tabs.set("Learned model")
                continue
            if ln.startswith("@@SUMMARY"): self.finish(Path(ln.split(None, 1)[1])); continue
            if ln == "@@EXIT": self.done(); continue
            m = _re.match(r"round (\d+): (\d+) s explored, contact ([\d.]+)%, (\d+) windows.*v_max REG \[([^\]]+)\]", ln)
            if m: self.vmax.append((float(m.group(2)), [float(x) for x in m.group(5).replace(",", " ").split()]))
            m = _re.match(r"held-out 0.6 s window error: N0 ([\d.]+) deg \| CL .* \| REG (.*)", ln)
            if m: self.err["N0 (spec)"] = float(m.group(1)); self.err["learned"] = float(m.group(2).split()[-1].split(":")[-1])
            m = _re.match(r"\+delay\s+held-out ([\d.]+) deg\s+delay ([\d.]+) ms", ln)
            if m: self.err[f"learned + delay ({float(m.group(2)):.0f} ms)"] = float(m.group(1))
            if not ln.startswith("  designed") or n % 5 == 0: self.say(ln)
        self.read_live(); self.draw()
        self.w.after(400, self.tick)

    def read_live(self):
        if self.wig:
            new = WIG[self.wig_n:]; self.wig_n += len(new)
            for t, p, a, f in new:
                self.buf["t"].append(t); self.buf["p"].append(list(p)); self.buf["a"].append(list(a)); self.buf["f"].append(f)
            with lock: busy = S["busy"]
            if not busy and self.wig_n > 0:
                self.wig = False; self.set_stage("demo", "done", f"done: {self.wig_n * 0.05:.0f} s of motion"); self.say("demo motion done")
            return
        if not self.session or not (self.session / "live.jsonl").exists(): return
        with open(self.session / "live.jsonl") as fh:
            fh.seek(self.live_pos); chunk = fh.read(); self.live_pos = fh.tell()
        for row in chunk.splitlines():
            try: d = _json.loads(row)
            except Exception: continue
            if d["phase"] != getattr(self, "last_phase", None):
                self.t_off = (self.buf["t"][-1] + 0.05) if self.buf["t"] else 0.0; self.last_phase = d["phase"]; self.t_base = d["t"]
            self.buf["t"].append(self.t_off + d["t"] - self.t_base); self.buf["p"].append(d["p"]); self.buf["a"].append(d["a"]); self.buf["f"].append(max(abs(x) for x in d["f"]))
        for k in self.buf:
            if len(self.buf[k]) > 6000: self.buf[k] = self.buf[k][-4000:]

    def draw(self):
        b = self.buf
        if len(b["t"]) > 1:
            t = np.array(b["t"]); P = np.array(b["p"]); A = np.array(b["a"]); sel = t > t[-1] - 15
            for i in range(6): self.lp[i].set_data(t[sel], P[sel, i]); self.la[i].set_data(t[sel], A[sel, i])
            self.ax_p.set_xlim(t[-1] - 15, t[-1] + 0.2)
            self.lf.set_data(t[sel], np.array(b["f"])[sel]); self.ax_f.set_xlim(t[-1] - 15, t[-1] + 0.2)
            self.ax_f.set_ylim(0, max(args.abort_g * 1.15, float(np.max(np.array(b["f"])[sel])) * 1.1))
            steps = len(t); fmax = float(np.max(b["f"]))
            st = [f"phase      {self.last_phase}", f"steps      {steps}  ({steps * 0.05:.0f} s of motion)", f"max force  {fmax:.0f} g"]
            if self.vmax: st.append(f"rounds     {len(self.vmax)} done, {self.vmax[-1][0]:.0f} s explored")
            self.kpi.configure(text="\n".join(st))
        if self.vmax:
            self.ax_v.cla(); self.ax_v.set_title("Speed limits learned per round"); self.ax_v.set_xlabel("exploration data (s)"); self.ax_v.set_ylabel("°/s"); self.ax_v.grid(True)
            xs = [x for x, _ in self.vmax]; V = np.array([v for _, v in self.vmax])
            for i in range(6): self.ax_v.plot(xs, V[:, i], "o-", color=SERVO_COL[i], lw=2, ms=5)
        self.cv.draw_idle()

    def finish(self, path):
        self.say(""); self.say(f"SUMMARY saved: {path}")
        txt = path.with_suffix(".txt")
        if txt.exists(): self.say(txt.read_text())
        try:
            s = _json.load(open(path)); rep = s.get("outputs", {}).get("report_jpg")
            if rep and Path(rep).exists():
                ctk.CTkButton(self.w, text="Open model report (JPEG)", font=F(13, "bold"), height=36, corner_radius=12,
                              command=lambda: _sp.Popen(["xdg-open", rep])).pack(pady=(0, 10))
        except Exception: pass

    def done(self):
        self.proc = None
        jobs.put("reacquire"); self.say("session finished — hand given back to the gesture GUI (DISARMED)")


_se = [None]


def open_self_explore():
    with lock: busy = S["busy"]
    if busy: say("busy — wait for the gesture to finish or press STOP, then open self-exploration"); return
    if _se[0] is not None and _se[0].w.winfo_exists(): _se[0].w.lift(); return
    _se[0] = SelfExploreWindow()


def on_close():
    stop_flag.set(); jobs.put("quit"); root.after(900, root.destroy)


root.protocol("WM_DELETE_WINDOW", on_close); root.bind("<Escape>", lambda e: stop_all())
if args.demo:
    root.after(1500, lambda: jobs.put("arm"))
    for g in args.demo.split(","): root.after(3000, lambda g=g: jobs.put(("goto", g, "all")))
if args.auto_explore and args.sim:
    root.after(1500, lambda: jobs.put("arm")); root.after(2500, open_self_explore); root.after(4500, lambda: _se[0] and _se[0].start("demo"))
refresh(); root.mainloop()
