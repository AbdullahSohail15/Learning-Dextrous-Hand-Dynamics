"""Demo: live teleoperation of the Inspire RH56E2 from the asMagic iPhone app (hand tracking), with the real-hand safety layer.

Stream: asMagic `HandPoseDataSubscriber` (TCP 8101 on the phone; the PC connects). Each frame carries 21 hand keypoints per hand in
normalised 2D image coordinates (0..1, y down): wrist, thumb cmc/mp/ip/tip, index/middle/ring/little mcp/pip/dip/tip. No 3D, no angles.

Mapping 2D keypoints -> 6 servo targets (scale-invariant, so the distance of the hand to the camera does not matter):
  scale  = |wrist - middle_mcp|                                   (palm length in the image)
  finger = |tip - wrist| / scale        (index, middle, ring, little: ~2.0 open, ~0.9 fist)
  bend   = |thumb_tip - index_mcp| / scale                          (thumb pitch: small when the thumb folds across the palm)
  yaw    = |thumb_tip - little_mcp| / scale                         (thumb yaw: small when the thumb rotates under the palm)
  each feature is normalised between its OPEN and FIST calibration values (buttons; defaults are typical values) -> closure c in [0, 1]
  servo target = c * servo range; exponential smoothing (--alpha).
Safety (same layer as the gesture GUI): the target's thumb is pulled back until the 8 mm thumb-finger hull margin holds
(gestures_real.real_safe), the hand moves along the collision-checked staged path (gestures_real.path; first waypoint each step),
a tared force above --abort-g retreats, ARM / STOP / DISARM, starts DISARMED. The servos' own speed limit (sigma) bounds the motion.

Usage (VM, via REAL_WORLD/host_setup/start_teleop.sh):  --ip <phone IP>  [--sim] [--fake-stream] [--hand right|left]
"""
import argparse, math, queue, sys, threading, time, tkinter as tk
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics.real_hand import RealHand, HandFaultError, ServoMap, DEFAULT_MAP, CONTROL_DT
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics.sim_hand import SimHand
import customtkinter as ctk

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="10.127.125.253", help="phone IP (asMagic: Stream > Send settings > IP address)")
ap.add_argument("--port", type=int, default=8101); ap.add_argument("--hand", default="any", choices=["right", "left", "any"], help="any: whichever hand is visible (the tracker swaps left/right labels)")
ap.add_argument("--sim", action="store_true", help="simulated hand (learned model) instead of the real one")
ap.add_argument("--fake-stream", action="store_true", help="test without the phone: a synthetic hand opens and closes")
ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"))
ap.add_argument("--port-serial", default="/dev/ttyUSB0"); ap.add_argument("--sigma", type=int, default=300)
ap.add_argument("--abort-g", type=float, default=350.0)
ap.add_argument("--smooth", type=float, default=0.6, help="0 = raw, 1 = very smooth (One-Euro cutoff; also a slider in the window)")
ap.add_argument("--max-rate", type=float, default=70.0, help="largest command change, deg/s")
ap.add_argument("--deadband", type=float, default=1.5, help="ignore target changes smaller than this, deg")
ap.add_argument("--no-ros", action="store_true"); ap.add_argument("--auto-arm", action="store_true", help="test (with --sim): arm after 3 s")
args = ap.parse_args()
torch.set_num_threads(2)

kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
lo = np.maximum(kin.lo.numpy(), plo); hi = np.minimum(kin.hi.numpy(), phi)
G = RealGestures(kin, lo, hi, 0.008)
SERVOS = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
FEATS = ["yaw", "bend", "index", "middle", "ring", "little"]                 # same order as the servos
DEFAULT_CAL = dict(open=np.array([1.9, 1.15, 2.0, 2.1, 2.0, 1.8]), fist=np.array([1.0, 0.45, 0.95, 0.95, 0.95, 0.9]))
MODE = "SIMULATION (learned model)" if args.sim else "REAL HAND"

# ------------------------------------------------------------------------------------------------ hand stream
S = dict(smooth=args.smooth, points=None, conf=0.0, rate=0.0, last=0.0, feat=None, closure=np.zeros(6), target=np.zeros(6), p=np.zeros(6), status="",
         armed=False, cal=dict(open=DEFAULT_CAL["open"].copy(), fist=DEFAULT_CAL["fist"].copy()), stream_ok=False, err="")
lock = threading.Lock(); stop_flag = threading.Event(); jobs = queue.Queue()


def features(P):
    """P (21, 2) keypoints -> (6,) features in servo order (yaw, bend, index, middle, ring, little)."""
    d = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
    sc = max(d(0, 9), 1e-6)
    return np.array([d(4, 17) / sc, d(4, 5) / sc, d(8, 0) / sc, d(12, 0) / sc, d(16, 0) / sc, d(20, 0) / sc])


def synth(t):
    """Synthetic right hand for --fake-stream: fingers and thumb open and close in a wave."""
    c = 0.5 - 0.5 * np.cos(2 * np.pi * (t / 6.0 + np.array([0.0, 0.05, 0.1, 0.15, 0.2])))
    P = np.zeros((21, 2)); w = np.array([0.5, 0.85]); P[0] = w
    base = [(-0.07, -0.18), (-0.03, -0.2), (0.0, -0.2), (0.03, -0.19), (0.06, -0.17)]
    for f in range(1, 5):
        mcp = w + np.array(base[f]); P[1 + 4 * f] = mcp
        L = 0.18 * (1 - 0.65 * c[f])
        for j in range(1, 4): P[1 + 4 * f + j] = mcp + np.array([0, -L * j / 3])
    cmc = w + np.array([0.08, -0.05]); P[1] = cmc
    tip = cmc + (1 - c[0]) * np.array([0.14, -0.06]) + c[0] * np.array([-0.06, -0.12])
    P[2], P[3], P[4] = cmc + (tip - cmc) / 3, cmc + 2 * (tip - cmc) / 3, tip
    return P


def receiver():
    t0 = time.monotonic(); n = 0; tl = time.monotonic()
    if args.fake_stream:
        while not stop_flag.is_set():
            P = synth(time.monotonic() - t0)
            with lock: S.update(points=P, conf=1.0, last=time.monotonic(), stream_ok=True)
            n += 1; time.sleep(1 / 30)
            if time.monotonic() - tl > 1: S["rate"] = n / (time.monotonic() - tl); n = 0; tl = time.monotonic()
        return
    from asMagic import HandPoseDataSubscriber
    last_wrist = None; hist = []
    while not stop_flag.is_set():
        try:
            sub = HandPoseDataSubscriber(args.ip, args.port)
        except Exception as e:
            with lock: S.update(stream_ok=False, err=f"cannot connect to {args.ip}:{args.port}: {e}")
            time.sleep(1.0); continue
        try:
            while not stop_flag.is_set():
                fr = sub.receive(timeout=200)
                if fr is None:
                    with lock:
                        if time.monotonic() - S["last"] > 1.0: S.update(stream_ok=False, err="no frames — is asMagic streaming hand tracking?")
                    continue
                if args.hand == "right": hand = fr.right
                elif args.hand == "left": hand = fr.left
                else:                                             # the tracker swaps labels: keep the hand nearest the last wrist
                    cands = [h for h in (fr.hands or [x for x in (fr.right, fr.left) if x is not None]) if h is not None]
                    if len(cands) > 1 and last_wrist is not None:
                        cands.sort(key=lambda h: np.linalg.norm(np.asarray(h.wrist.xy if h.wrist is not None else (9, 9)) - last_wrist))
                    hand = cands[0] if cands else None
                n += 1
                if time.monotonic() - tl > 1: S["rate"] = n / (time.monotonic() - tl); n = 0; tl = time.monotonic()
                if hand is None:
                    with lock: S.update(stream_ok=True, err=f"stream OK, no {args.hand} hand in view")
                    continue
                arr = hand.as_arrays()
                if not np.all(arr.valid if hasattr(arr, "valid") else arr["valid"]):
                    with lock: S.update(stream_ok=True, err="hand partly out of view")
                    continue
                P = np.asarray(arr.points if hasattr(arr, "points") else arr["points"], float)
                last_wrist = P[0].copy(); hist.append(P); del hist[:-5]
                P = np.median(np.stack(hist), 0)                  # median of the last 5 frames: drops single-frame glitches
                with lock: S.update(points=P, conf=float(hand.confidence or 0), last=time.monotonic(), stream_ok=True, err="")
        except StopIteration:
            pass
        except Exception as e:
            with lock: S.update(stream_ok=False, err=f"stream error: {e}")
            time.sleep(0.5)
        finally:
            try: sub.close()
            except Exception: pass


# ------------------------------------------------------------------------------------------------ ROS
pub = None
if not args.no_ros:
    try:
        import rclpy
        from sensor_msgs.msg import JointState
        rclpy.init(); node = rclpy.create_node("rh56e2_teleop")
        _pub_act = node.create_publisher(JointState, "/joint_states", 10); _pub_tgt = node.create_publisher(JointState, "/target/joint_states", 10)

        def pub(p, tgt):
            for P_, q in ((_pub_act, p), (_pub_tgt, tgt)):
                m = JointState(); m.header.stamp = node.get_clock().now().to_msg(); m.name = list(G.order); m.position = [float(x) for x in q]; P_.publish(m)
    except Exception as e:
        print("ROS publishing off:", e)


# ------------------------------------------------------------------------------------------------ control loop (20 Hz)
def say(m):
    with lock: S["status"] = m


class OneEuro:
    """One-Euro filter (Casiez et al., CHI 2012), vectorised: smooths strongly when the signal moves slowly, follows fast moves."""

    def __init__(self, beta=0.6, dcut=1.0):
        self.beta, self.dcut, self.x, self.dx = beta, dcut, None, None

    @staticmethod
    def _a(cut, dt): r = 2 * math.pi * cut * dt; return r / (r + 1)

    def __call__(self, x, dt, min_cut):
        if self.x is None: self.x, self.dx = x.copy(), np.zeros_like(x); return self.x
        dx = (x - self.x) / dt; self.dx = self.dx + self._a(self.dcut, dt) * (dx - self.dx)
        cut = min_cut + self.beta * np.abs(self.dx)
        self.x = self.x + self._a(cut, dt) * (x - self.x); return self.x


def controller():
    while not stop_flag.is_set():
        try:
            _controller()
            return
        except Exception as e:                                         # never leave the GUI without a control thread
            say(f"control error: {e} — restarting (hand DISARMED)"); time.sleep(1.0)


def _controller():
    try:
        if args.sim:
            FX = torch.load(Path(args.run) / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]
            H = SimHand(FX, kin, torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32), log=say)
        else:
            H = RealHand(args.port_serial, sigma=args.sigma, force_set=500, servo_map=str(DEFAULT_MAP), hi=kin.hi.numpy(), log=say)
    except Exception as e:
        say(f"cannot open the hand: {e} — is the serial bridge running? (./demo.sh bridge)"); return
    say(f"DISARMED — press ARM  [{MODE}]"); filt = None; hold = None; euro = None; last_cmd = None
    try:
        while not stop_flag.is_set() or jobs.qsize():
            try: j = jobs.get_nowait()
            except queue.Empty: j = None
            if j == "quit": break
            if j == "arm" and not H.armed:
                try:
                    hold = H.arm(); H.p = hold; filt = None; euro = None; last_cmd = None
                    with lock: S["armed"] = True
                    say("ARMED — the hand follows your hand")
                except Exception as e: say(f"arm failed: {e}")
            elif j == "disarm" and H.armed:
                try: H.hold()
                except Exception: pass
                H.armed = False
                with lock: S["armed"] = False
                say("DISARMED (holding)")
            elif j == "stop" and H.armed:
                try: H.hold()
                except Exception: pass
                H.armed = False
                with lock: S["armed"] = False
                say("STOPPED — holding here (press ARM to follow again)")
            with lock:
                P = S["points"]; fresh = time.monotonic() - S["last"] < 0.5; cal = {k: v.copy() for k, v in S["cal"].items()}
            if P is not None:
                f = features(P); c = np.clip((cal["open"] - f) / np.maximum(cal["open"] - cal["fist"], 1e-3), 0, 1)
                raw = lo + c * (hi - lo)
                with lock: sm = S["smooth"]
                euro = euro or OneEuro()
                f1 = euro(raw, CONTROL_DT, min_cut=0.3 + 4.0 * (1 - sm) ** 2)         # smooth 1 -> 0.3 Hz cutoff, 0 -> 4.3 Hz
                if filt is None: filt = f1.copy()
                moved = np.abs(f1 - filt) > math.radians(args.deadband)
                filt = np.where(moved, f1, filt)                                  # deadband: hold still while the hand is still
                goal, _ = G.real_safe(filt)                                   # thumb pulled back to keep the 8 mm margin
                with lock: S.update(feat=f, closure=c, target=goal)
            if not H.armed:
                try: p = H.read_p()
                except Exception as e: say(f"read failed: {e}"); time.sleep(0.5); continue
                with lock: S["p"] = p
                pub and pub(p, filt if filt is not None else p); time.sleep(0.05); continue
            if filt is not None and fresh:
                wps = G.path(H.p, goal)
                cmd = wps[0] if wps else H.p                                  # first collision-checked waypoint, or hold
                base = last_cmd if last_cmd is not None else H.p
                step = math.radians(args.max_rate) * CONTROL_DT
                cmd = base + np.clip(cmd - base, -step, step)                 # rate limit: no jumps in the command
            else:
                cmd = hold if hold is not None else H.p                       # stream stale: hold
            last_cmd = np.asarray(cmd, float).copy()
            try:
                p, frc = H.advance(cmd)
            except HandFaultError as e:
                say(f"FAULT: {e}"); H.armed = False
                with lock: S["armed"] = False
                continue
            hold = p.copy() if not fresh else hold
            with lock: S["p"] = p
            pub and pub(p, S["target"])
            if np.abs(frc).max() > args.abort_g:
                say(f"CONTACT {np.abs(frc).max():.0f} g — retreating; press ARM to continue"); H.retreat()
                H.armed = False
                with lock: S["armed"] = False
    finally:
        H.close()


threading.Thread(target=receiver, daemon=True).start()
threading.Thread(target=controller, daemon=True).start()

# ------------------------------------------------------------------------------------------------ GUI
BG, CARD, CARD2, INK, MUTED, LINE = "#0b1120", "#111827", "#1f2937", "#e5e7eb", "#9ca3af", "#273244"
GOOD, BAD, WARN, ACCENT = "#22c55e", "#ef4444", "#f59e0b", "#38bdf8"
SERVO_COL = ["#f87171", "#fbbf24", "#34d399", "#60a5fa", "#a78bfa", "#cbd5e1"]
ctk.set_appearance_mode("dark")
root = ctk.CTk(fg_color=BG); root.title(f"Inspire RH56E2 — asMagic teleoperation [{MODE}]"); root.geometry("1500x980+0+0")
F = lambda s, w="normal": ctk.CTkFont(family="Ubuntu", size=s, weight=w)
hdr = ctk.CTkFrame(root, fg_color=BG); hdr.pack(fill="x", padx=18, pady=(14, 6))
ttl = ctk.CTkFrame(hdr, fg_color="transparent"); ttl.pack(side="left")
ctk.CTkLabel(ttl, text="Inspire RH56E2 · Teleoperation", font=F(24, "bold"), text_color=INK).pack(anchor="w")
ctk.CTkLabel(ttl, text=f"asMagic hand tracking ({'synthetic test stream' if args.fake_stream else args.ip + ':' + str(args.port)}) → 6 servos, 8 mm thumb margin, collision-checked path",
             font=F(13), text_color=MUTED).pack(anchor="w")
ctk.CTkLabel(hdr, text=f"  ●  {MODE}  ", font=F(12, "bold"), text_color="white", fg_color="#15803d" if args.sim else "#b91c1c", corner_radius=12, height=30).pack(side="left", padx=20)
bb = ctk.CTkFrame(hdr, fg_color="transparent"); bb.pack(side="right")
for txt, col, hov, j in (("ARM", "#16a34a", "#15803d", "arm"), ("STOP", "#ea580c", "#c2410c", "stop"), ("DISARM", "#334155", "#1e293b", "disarm")):
    ctk.CTkButton(bb, text=txt, width=96, height=42, corner_radius=12, font=F(14, "bold"), fg_color=col, hover_color=hov,
                  command=lambda j=j: jobs.put(j)).pack(side="left", padx=4)
stat = ctk.CTkFrame(root, fg_color=CARD, corner_radius=12, border_width=1, border_color=LINE); stat.pack(fill="x", padx=18, pady=(4, 10))
dot = ctk.CTkLabel(stat, text="●", font=F(20), text_color=MUTED); dot.pack(side="left", padx=(14, 6), pady=6)
status = ctk.CTkLabel(stat, text="", font=F(15, "bold"), text_color=INK, anchor="w"); status.pack(side="left", fill="x", expand=True)
streaml = ctk.CTkLabel(stat, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=12), text_color=MUTED); streaml.pack(side="right", padx=14)
body = ctk.CTkFrame(root, fg_color=BG); body.pack(fill="both", expand=True, padx=18, pady=(0, 14))
lc = ctk.CTkFrame(body, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE); lc.pack(side="left", fill="both", expand=True, padx=(0, 12))
ctk.CTkLabel(lc, text="YOUR HAND (asMagic keypoints)", font=F(11, "bold"), text_color=MUTED).pack(anchor="w", padx=16, pady=(12, 4))
cv = tk.Canvas(lc, bg=CARD2, highlightthickness=0, width=640, height=640); cv.pack(padx=14, pady=(0, 10), fill="both", expand=True)
calb = ctk.CTkFrame(lc, fg_color="transparent"); calb.pack(fill="x", padx=14, pady=(0, 12))


def calib(which):
    with lock:
        f = S["feat"]
        if f is None: S["status"] = "no hand in view — cannot calibrate"; return
        S["cal"][which] = f.copy()
    say(f"calibrated {which.upper()} hand: {np.round(f, 2)}")


ctk.CTkButton(calb, text="CALIBRATE OPEN HAND", height=38, corner_radius=12, font=F(13, "bold"), fg_color="#0e7490", hover_color="#155e75",
              command=lambda: calib("open")).pack(side="left", padx=(0, 8))
ctk.CTkButton(calb, text="CALIBRATE FIST", height=38, corner_radius=12, font=F(13, "bold"), fg_color="#7c3aed", hover_color="#6d28d9",
              command=lambda: calib("fist")).pack(side="left")
ctk.CTkLabel(calb, text="open hand → press, fist → press", font=F(11), text_color=MUTED).pack(side="left", padx=12)
ctk.CTkLabel(calb, text="Smoothing", font=F(12, "bold"), text_color=INK).pack(side="left", padx=(14, 6))
smooth_lbl = ctk.CTkLabel(calb, text="", font=F(12), text_color=MUTED, width=40)


def _set_smooth(v):
    with lock: S["smooth"] = float(v)
    smooth_lbl.configure(text=f"{float(v):.2f}")


sl = ctk.CTkSlider(calb, from_=0, to=1, number_of_steps=20, width=180, command=_set_smooth, progress_color="#7c3aed", button_color="#a78bfa")
sl.set(args.smooth); sl.pack(side="left"); smooth_lbl.pack(side="left", padx=6); _set_smooth(args.smooth)
rc = ctk.CTkFrame(body, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE, width=560); rc.pack(side="left", fill="y")
ctk.CTkLabel(rc, text="SERVOS — your hand (target) vs robot hand", font=F(11, "bold"), text_color=MUTED).pack(anchor="w", padx=16, pady=(12, 8))
rows = []
for i, n in enumerate(SERVOS):
    r = ctk.CTkFrame(rc, fg_color="transparent"); r.pack(fill="x", padx=16, pady=6)
    ctk.CTkLabel(r, text=n, font=F(14, "bold"), text_color=SERVO_COL[i], width=110, anchor="w").pack(side="left")
    col = ctk.CTkFrame(r, fg_color="transparent"); col.pack(side="left", fill="x", expand=True)
    pt = ctk.CTkProgressBar(col, height=10, corner_radius=5, progress_color="#64748b", fg_color=CARD2); pt.pack(fill="x", pady=(2, 2)); pt.set(0)
    ph = ctk.CTkProgressBar(col, height=10, corner_radius=5, progress_color=SERVO_COL[i], fg_color=CARD2); ph.pack(fill="x"); ph.set(0)
    lv = ctk.CTkLabel(r, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=12), text_color=INK, width=150); lv.pack(side="left", padx=6)
    rows.append((pt, ph, lv))
ctk.CTkLabel(rc, text="grey bar: target from your hand (after the 8 mm thumb-margin projection) · coloured bar: robot hand",
             font=F(11), text_color=MUTED, wraplength=520, justify="left").pack(anchor="w", padx=16, pady=(8, 4))
info = ctk.CTkLabel(rc, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=12), text_color=INK, justify="left", anchor="w")
info.pack(anchor="w", padx=16, pady=8)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
         (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
BCOL = {1: SERVO_COL[1], 5: SERVO_COL[2], 9: SERVO_COL[3], 13: SERVO_COL[4], 17: SERVO_COL[5]}


def refresh():
    with lock: s = dict(S); s["cal"] = {k: v.copy() for k, v in S["cal"].items()}
    bad = any(w in s["status"] for w in ("FAULT", "CONTACT", "cannot", "failed"))
    dot.configure(text_color=BAD if bad else (GOOD if s["armed"] else MUTED)); status.configure(text=s["status"])
    age = time.monotonic() - s["last"] if s["last"] else 99
    streaml.configure(text=(f"stream {s['rate']:4.1f} Hz · {age * 1000:4.0f} ms old" if s["stream_ok"] else "stream: —") + (f" · {s['err']}" if s["err"] else ""),
                      text_color=GOOD if (s["stream_ok"] and age < 0.5) else WARN)
    cv.delete("all"); W, Hh = max(cv.winfo_width(), 10), max(cv.winfo_height(), 10)
    if s["points"] is not None:
        P = np.asarray(s["points"]); c = P.mean(0); span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 0.05)
        Q = (P - c) / span * min(W, Hh) * 0.75 + np.array([W / 2, Hh / 2])
        for a, b in BONES:
            grp = max(k for k in BCOL if k <= max(a, b)) if max(a, b) >= 1 else 1
            cv.create_line(*Q[a], *Q[b], fill=BCOL.get(grp if b != 0 else 1, INK) if (a, b) not in ((5, 9), (9, 13), (13, 17)) else "#475569", width=5, capstyle="round")
        for k, q in enumerate(Q):
            r_ = 7 if k in (4, 8, 12, 16, 20) else 5
            cv.create_oval(q[0] - r_, q[1] - r_, q[0] + r_, q[1] + r_, fill=INK if k else ACCENT, outline="")
        if age > 0.5: cv.create_text(W / 2, 30, text="STREAM STALE — robot holds", fill=WARN, font=("Ubuntu", 16, "bold"))
    else:
        cv.create_text(W / 2, Hh / 2, text="waiting for hand tracking from asMagic…\n\nasMagic → Stream → Send settings → enable hand tracking\n(or Face and Hand Tracking → Network broadcast)",
                       fill=MUTED, font=("Ubuntu", 14), justify="center")
    span_ = hi - lo
    for i, (pt, ph, lv) in enumerate(rows):
        pt.set(float(np.clip((s["target"][i] - lo[i]) / span_[i], 0, 1))); ph.set(float(np.clip((s["p"][i] - lo[i]) / span_[i], 0, 1)))
        lv.configure(text=f"{math.degrees(s['target'][i]):5.1f}° → {math.degrees(s['p'][i]):5.1f}°")
    f = s["feat"]
    info.configure(text=("features  " + " ".join(f"{x:4.2f}" for x in f) + "\nclosure   " + " ".join(f"{x:4.2f}" for x in s["closure"])
                         + "\ncal open  " + " ".join(f"{x:4.2f}" for x in s["cal"]["open"]) + "\ncal fist  " + " ".join(f"{x:4.2f}" for x in s["cal"]["fist"]))
                   if f is not None else "")
    root.after(60, refresh)


def on_close():
    jobs.put("quit"); stop_flag.set(); root.after(800, root.destroy)


root.protocol("WM_DELETE_WINDOW", on_close); root.bind("<Escape>", lambda e: jobs.put("stop"))
if args.auto_arm and args.sim: root.after(3000, lambda: jobs.put("arm"))
refresh(); root.mainloop()
