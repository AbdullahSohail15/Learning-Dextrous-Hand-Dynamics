"""Demo: Model Lab — tweak the learned Inspire servo model with sliders and buttons and see how wrong it becomes.

Model: the learned real-hand model (servo_model_ext '+delay', R1 run). The tweak scales the selected servo(s)' stiffness K, damping D,
inertia m, speed limit v_max and torque cap u_max, sets the command delay T_d and adds a position offset (bias).
Three live views of the consequence:
  1. prediction vs reality — the real hand's held-out program (never used for fitting): measured angles, the learned model's open-loop
     prediction and the tweaked model's, plus the held-out 0.6 s window error of each (the metric used throughout the project);
  2. step response — one servo commanded from 0 to 60 deg: learned vs tweaked (rise time, overshoot, final value);
  3. consequence for control — CEM-MPC plans a gesture with the tweaked model while the 'hand' is the learned model (simulation only,
     the real hand never moves): RMSE to the goal over time for the learned-model planner and the tweaked-model planner.

Usage (VM): python INSPIRE/scripts/demo/model_lab_gui.py   (or ./run_guis.sh model on the Mac)
"""
import argparse, math, sys, threading, time, tkinter as tk
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import servo_model as sm, servo_model_ext as se, control_ext as CX, control as C
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics import model_tweak as mt
import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ap = argparse.ArgumentParser(); ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"))
ap.add_argument("--no-gui-test", action="store_true", help="test: compute everything once and exit")
args = ap.parse_args(); torch.set_num_threads(4)
run = Path(args.run)
SERV = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
D2R = math.pi / 180

# ------------------------------------------------------------------------------------------------ model and data
FX = torch.load(run / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]
TH0, DL0 = FX["theta"].clone(), FX["delay"].clone()
SW = mt.switches(FX["switches"])
z = np.load(run / "explore.npz"); LO, HI = torch.tensor(z["lo"]), torch.tensor(z["hi"])
zt = np.load(sorted(run.glob("test_*/test.npz"))[-1])
kin = InspireKin("cpu")


def test_windows():
    P, A, Fz, bad, T = zt["P"], zt["A"], zt["F"], zt["bad"], int(zt["t_end"])
    p = torch.tensor(P[:T + 1]); a = torch.tensor(A[:T]); a = torch.cat([a, a[-1:]])
    v = ~((kin.penetration(p) > 5e-4) | (np.abs(Fz[:T + 1]).max(1) > 200) | bad[:T + 1]); v[0] = False
    w = se.gather_ext(p, a, sm.windows(p, a, torch.tensor(v)))
    sel = torch.linspace(0, w[0].shape[0] - 1, min(400, w[0].shape[0])).long()   # 400 evenly spread windows: fast and stable
    return tuple(x[sel] for x in w)


WIN = test_windows()
SEG0, SEGT = 200, 120                                                   # 6 s of the held-out program shown in panel 1
Pseg = torch.tensor(zt["P"][SEG0:SEG0 + SEGT + 1]); Aseg = torch.tensor(zt["A"][SEG0:SEG0 + SEGT]); Hseg = torch.tensor(zt["A"][SEG0 - se.KD:SEG0])
V0seg = (Pseg[0] - torch.tensor(zt["P"][SEG0 - 1])) / 0.05
G = RealGestures(kin, LO.numpy(), HI.numpy(), 0.008)
PARAMS = mt.PARAMS


def tweaked(state):
    return mt.tweak(TH0, state)


def held_out_error(th, dl):
    return se.window_error(th, dl, [WIN], LO, HI, **SW)[0][0]


def predict_segment(th, dl):
    Pp = se.rollout(th, dl, Pseg[0][None, None], V0seg[None, None], Hseg[None, None], Aseg[None, None], LO, HI, **SW)
    return np.degrees(Pp[0, 0].numpy())


def step_response(th, dl, servo, target_deg=60.0, T=50):
    A = torch.zeros(1, 1, T, 6); A[..., servo] = math.radians(target_deg)
    P = se.rollout(th, dl, torch.zeros(1, 1, 6), torch.zeros(1, 1, 6), torch.zeros(1, 1, se.KD, 6), A, LO, HI, **SW)
    return np.degrees(P[0, 0, :, servo].numpy())


def step_stats(y, target=60.0, dt=0.05):
    t = np.arange(len(y)) * dt; r = np.where(y >= 0.9 * target)[0]
    return dict(rise=(t[r[0]] if len(r) else float("nan")), overshoot=max(0.0, y.max() - target), final=y[-1])


def closed_loop(th_ctl, dl_ctl, goal_name, seconds=5.0):
    """CEM-MPC planning on (th_ctl, dl_ctl) while the 'hand' is the learned model. Returns time, RMSE (deg) and the final pose."""
    lod, hid = LO / D2R, HI / D2R
    plant = CX.ModelStepExt(TH0, DL0, LO, HI, FX["switches"]); model = CX.ModelStepExt(th_ctl, dl_ctl, LO, HI, SW)
    ctl = CX.CEM(model, lod, hid, seed=0)
    goal = torch.tensor(G.goal[goal_name] / D2R, dtype=torch.float32)[None]
    start = torch.tensor(G.goal["open"] / D2R, dtype=torch.float32)
    x = torch.cat([start, torch.zeros(6)] + [start] * se.KD)[None]; prev = start[None].clone(); q = None; ts, rm = [], []
    for k in range(int(seconds / 0.05)):
        if k % 3 == 0: q = ctl.plan(x, prev, goal)
        u = q[:, k % 3]; x = plant(x, u); prev = u
        ts.append((k + 1) * 0.05); rm.append(float((x[0, :6] - goal[0]).square().mean().sqrt()))
    return np.array(ts), np.array(rm), x[0, :6].numpy()


def live_pair(th_ctl, dl_ctl, goal_name, seconds=5.0):
    """Both planners run side by side on their own copy of the simulated hand (= the learned model), from the open hand.
    Yields one dict per 50 ms step: time, hand pose and current target (deg) of each planner."""
    lod, hid = LO / D2R, HI / D2R; goal = torch.tensor(G.goal[goal_name] / D2R, dtype=torch.float32)[None]
    start = torch.tensor(G.goal["open"] / D2R, dtype=torch.float32); sims = {}
    for key, (th, dl, sw) in (("learned", (TH0, DL0, FX["switches"])), ("yours", (th_ctl, dl_ctl, SW))):
        sims[key] = dict(plant=CX.ModelStepExt(TH0, DL0, LO, HI, FX["switches"]), ctl=CX.CEM(CX.ModelStepExt(th, dl, LO, HI, sw), lod, hid, seed=0),
                         x=torch.cat([start, torch.zeros(6)] + [start] * se.KD)[None], prev=start[None].clone(), q=None)
    for k in range(int(seconds / 0.05)):
        out = dict(t=(k + 1) * 0.05)
        for key, d in sims.items():
            if k % 3 == 0: d["q"] = d["ctl"].plan(d["x"], d["prev"], goal)
            u = d["q"][:, k % 3]; d["x"] = d["plant"](d["x"], u); d["prev"] = u
            out[key] = (d["x"][0, :6].numpy().copy(), u[0].numpy().copy())
        yield out


BASE_ERR = held_out_error(TH0, DL0); BASE_PRED = predict_segment(TH0, DL0)
if args.no_gui_test:
    st = dict(servo=-1, mult={k: 1.0 for k, _, _ in PARAMS}, delay_ms=0.0, offset_deg=0.0)
    th, dl = tweaked(st); print(f"learned {BASE_ERR:.3f} deg | no delay {held_out_error(th, dl):.3f} deg")
    st["delay_ms"] = DL0.item() * 1000; st["offset_deg"] = 10; th, dl = tweaked(st); print(f"offset +10: {held_out_error(th, dl):.3f} deg")
    t, r, _ = closed_loop(TH0, DL0, "fist"); t2, r2, _ = closed_loop(th, dl, "fist")
    print(f"fist: learned planner final {r[-1]:.2f} deg, offset planner final {r2[-1]:.2f} deg"); sys.exit(0)

# ------------------------------------------------------------------------------------------------ GUI
BG, CARD, CARD2, INK, MUTED, LINE = "#0b1120", "#111827", "#1f2937", "#e5e7eb", "#9ca3af", "#273244"
GOOD, WARN, BAD, LRN, TWK = "#22c55e", "#f59e0b", "#ef4444", "#fb923c", "#c084fc"
UI = float(__import__("os").environ.get("RH56_UI_SCALE", "1.5"))     # the VM screen is 3840x2400: draw everything 1.5x larger
ctk.set_widget_scaling(UI); ctk.set_window_scaling(UI)
ctk.set_appearance_mode("dark")
root = ctk.CTk(fg_color=BG); root.title("Inspire RH56E2 — Model Lab"); root.geometry("1800x1260+0+0")
F = lambda s, w="normal": ctk.CTkFont(family="Ubuntu", size=s, weight=w)
import matplotlib as mpl
mpl.rcParams.update({"font.family": "Ubuntu", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#334155", "axes.facecolor": CARD,
                     "figure.facecolor": CARD, "axes.labelcolor": MUTED, "xtick.color": "#64748b", "ytick.color": "#64748b", "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": INK, "grid.color": "#1e293b", "legend.frameon": False,
                     "legend.labelcolor": INK, "text.color": INK})


def card(parent, title=None):
    f = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
    if title: ctk.CTkLabel(f, text=title.upper(), font=F(11, "bold"), text_color=MUTED).pack(anchor="w", padx=16, pady=(12, 6))
    return f


hdr = ctk.CTkFrame(root, fg_color=BG); hdr.pack(fill="x", padx=18, pady=(14, 6))
tt = ctk.CTkFrame(hdr, fg_color="transparent"); tt.pack(side="left")
ctk.CTkLabel(tt, text="Model Lab", font=F(24, "bold"), text_color=INK).pack(anchor="w")
ctk.CTkLabel(tt, text=f"Tweak the learned Inspire servo model and see how wrong it becomes  ·  learned on run {run.name}  ·  simulation only, the hand does not move",
             font=F(13), text_color=MUTED).pack(anchor="w")
badge = ctk.CTkLabel(hdr, text="", font=F(15, "bold"), text_color="white", fg_color=GOOD, corner_radius=12, height=40, width=330); badge.pack(side="right")

body = ctk.CTkFrame(root, fg_color=BG); body.pack(fill="both", expand=True, padx=18, pady=(0, 14))
left = ctk.CTkFrame(body, fg_color=BG, width=430); left.pack(side="left", fill="y", padx=(0, 14))
S = dict(servo=-1, mult={k: 1.0 for k, _, _ in PARAMS}, delay_ms=round(DL0.item() * 1000, 1), offset_deg=0.0)

sc = card(left, "Which servo"); sc.pack(fill="x")
servo_var = tk.StringVar(value="all six")
ctk.CTkSegmentedButton(sc, values=["all six"] + SERV, variable=servo_var, font=F(11), command=lambda v: set_servo(v),
                       dynamic_resizing=True).pack(fill="x", padx=12, pady=(0, 12))

pc = card(left, "Parameters  (× learned value)"); pc.pack(fill="x", pady=(12, 0))
sliders = {}


def mk_slider(parent, key, label, lo, hi, init, fmt, on):
    r = ctk.CTkFrame(parent, fg_color="transparent"); r.pack(fill="x", padx=14, pady=4)
    ctk.CTkLabel(r, text=label, font=F(13, "bold"), text_color=INK, width=150, anchor="w").pack(side="left")
    val = ctk.CTkLabel(r, text="", font=ctk.CTkFont(family="Ubuntu Mono", size=13), text_color=TWK, width=80, anchor="e"); val.pack(side="right")
    s = ctk.CTkSlider(r, from_=lo, to=hi, number_of_steps=200, command=lambda v, k=key: on(k, v, val, fmt), progress_color=TWK, button_color=TWK)
    s.pack(side="left", fill="x", expand=True, padx=8); s.set(init); val.configure(text=fmt(init)); sliders[key] = (s, val, fmt)


def on_mult(k, v, lbl, fmt):
    S["mult"][k] = float(2 ** v); lbl.configure(text=fmt(v)); schedule()


def on_delay(k, v, lbl, fmt):
    S["delay_ms"] = float(v); lbl.configure(text=fmt(v)); schedule()


def on_off(k, v, lbl, fmt):
    S["offset_deg"] = float(v); lbl.configure(text=fmt(v)); schedule()


for key, label, _ in PARAMS:                                            # log2 scale: -2 .. +2  ->  x0.25 .. x4
    mk_slider(pc, key, label, -2, 2, 0, lambda v: f"×{2 ** v:.2f}", on_mult)
mk_slider(pc, "delay", "command delay", 0, 150, S["delay_ms"], lambda v: f"{v:.0f} ms", on_delay)
mk_slider(pc, "offset", "position offset", -20, 20, 0, lambda v: f"{v:+.1f}°", on_off)
ctk.CTkFrame(pc, height=8, fg_color="transparent").pack()

pr = card(left, "Presets"); pr.pack(fill="x", pady=(12, 0))
PRESETS = [("Learned (reset)", dict()), ("Wrong everything", dict(v=1.0, K=-2.0, delay=0.0, offset=10.0)), ("No delay", dict(delay=0.0)),
           ("Too fast ×2", dict(v=1.0)), ("Too slow ×0.5", dict(v=-1.0)), ("Too soft K×0.25", dict(K=-2.0)),
           ("Heavy m×4", dict(m=2.0)), ("Offset +10°", dict(offset=10.0)), ("Weak u_max×0.25", dict(u=-2.0))]
gp = ctk.CTkFrame(pr, fg_color="transparent"); gp.pack(fill="x", padx=12, pady=(0, 12))


def apply_preset(d):
    for key, _, _ in PARAMS: sliders[key][0].set(d.get(key, 0.0)); S["mult"][key] = 2 ** d.get(key, 0.0); sliders[key][1].configure(text=sliders[key][2](d.get(key, 0.0)))
    dly = d.get("delay", DL0.item() * 1000); sliders["delay"][0].set(dly); S["delay_ms"] = dly; sliders["delay"][1].configure(text=f"{dly:.0f} ms")
    off = d.get("offset", 0.0); sliders["offset"][0].set(off); S["offset_deg"] = off; sliders["offset"][1].configure(text=f"{off:+.1f}°")
    schedule()


for i, (name, d) in enumerate(PRESETS):
    ctk.CTkButton(gp, text=name, height=34, corner_radius=10, font=F(12, "bold"), fg_color=CARD2, hover_color="#334155", border_width=1,
                  border_color=LINE, command=lambda d=d: apply_preset(d)).grid(row=i // 3, column=i % 3, padx=3, pady=3, sticky="ew")
for c in range(3): gp.grid_columnconfigure(c, weight=1)
note = ctk.CTkLabel(left, text="reference on the same real data: spec model 2.06°, learned without delay 1.29°, with delay 0.69°",
                    font=F(11), text_color=MUTED, justify="left"); note.pack(anchor="w", pady=(4, 0))

from PIL import Image
THUMBS = ROOT / "assets/inspire_hand/gesture_thumbs"


def _thumb(g, size):
    im = Image.open(THUMBS / f"{g}.png").convert("RGBA"); a_ = np.asarray(im).copy(); a_[a_[..., :3].min(-1) > 235, 3] = 0
    im = Image.fromarray(a_); bb = im.getbbox(); im = im.crop(bb) if bb else im
    im.thumbnail((size, size)); return ctk.CTkImage(light_image=im, dark_image=im, size=im.size)


thumb_s = {g: _thumb(g, 52) for g in G.names}; thumb_l = {g: _thumb(g, 120) for g in G.names}
cc = card(left, "Gestures: click to test your model"); cc.pack(fill="x", pady=(12, 0))
gg = ctk.CTkFrame(cc, fg_color="transparent"); gg.pack(fill="x", padx=10)
gbtn = {}
for i, g in enumerate([g for g in G.names if g != "open"]):
    b_ = ctk.CTkButton(gg, image=thumb_s[g], text=g.replace("_", " "), compound="top", height=84, corner_radius=12, font=F(11),
                       fg_color=CARD2, hover_color="#334155", border_width=2, border_color=CARD2, command=lambda g=g: start_gesture(g))
    b_.grid(row=i // 4, column=i % 4, padx=3, pady=3, sticky="ew"); gbtn[g] = b_
for c in range(4): gg.grid_columnconfigure(c, weight=1)
cl_lbl = ctk.CTkLabel(cc, text="both planners start from the open hand · the hand is the simulated (learned-model) hand", font=F(11),
                      text_color=MUTED, wraplength=390, justify="left"); cl_lbl.pack(padx=14, pady=(4, 10), anchor="w")

lk = card(left, "Use it on the real hand"); lk.pack(fill="x", pady=(12, 0))
ctk.CTkButton(lk, text="Use this model in the gesture GUI", height=40, corner_radius=12, font=F(13, "bold"), fg_color="#0e7490",
              hover_color="#155e75", command=lambda: send_to_gesture_gui()).pack(fill="x", padx=14)
lk_lbl = ctk.CTkLabel(lk, text="then in the gesture GUI pick 'CEM-MPC · Model Lab model' and click a gesture", font=F(11), text_color=MUTED,
                      wraplength=380, justify="left"); lk_lbl.pack(padx=14, pady=(6, 12), anchor="w")


def send_to_gesture_gui():
    th, dl = tweaked(S); err = held_out_error(th, dl)
    snap = {k: (dict(v) if isinstance(v, dict) else v) for k, v in S.items()}; path = mt.save(snap, err)
    lk_lbl.configure(text=f"saved {time.strftime('%H:%M:%S')}: {mt.describe(snap, DL0.item() * 1000)} (held-out {err:.2f}°)\n"
                          f"→ gesture GUI: 'CEM-MPC · Model Lab model'", text_color="#22d3ee")

rightc = card(body); rightc.pack(side="left", fill="both", expand=True)
tabs = ctk.CTkTabview(rightc, fg_color=CARD, segmented_button_fg_color=CARD2, segmented_button_selected_color="#7c3aed",
                      segmented_button_selected_hover_color="#6d28d9", text_color=INK); tabs.pack(fill="both", expand=True, padx=6, pady=(0, 6))
tabs._segmented_button.configure(font=F(15, "bold"), height=36)
T_G = tabs.add("Gesture response"); right = tabs.add("Prediction vs real data")
kpi = ctk.CTkFrame(right, fg_color="transparent"); kpi.pack(fill="x", padx=14, pady=(12, 0))
K_ERR = ctk.CTkLabel(kpi, text="", font=F(15, "bold"), text_color=INK, justify="left", anchor="w"); K_ERR.pack(side="left")
fig = Figure(figsize=(12.6, 9.0), dpi=int(100 * UI)); fig.subplots_adjust(left=0.06, right=0.985, top=0.95, bottom=0.06, hspace=0.42, wspace=0.18)
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.25])
ax_s = [fig.add_subplot(gs[r_, c_ * 2:c_ * 2 + 2]) for r_ in range(2) for c_ in range(3)]
ax_step = fig.add_subplot(gs[2, 0:3]); ax_cl = fig.add_subplot(gs[2, 3:6])
canvas = FigureCanvasTkAgg(fig, master=right); canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0); canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
tgrid = np.arange(SEGT) * 0.05; MEAS = np.degrees(Pseg[1:].numpy())
CL = dict(learned=None, tweaked=None, goal=None)


def set_servo(v):
    S["servo"] = -1 if v == "all six" else SERV.index(v); schedule()


_pending = [None]


def schedule():
    if _pending[0]: root.after_cancel(_pending[0])
    _pending[0] = root.after(120, update)


def update():
    _pending[0] = None
    th, dl = tweaked(S); err = held_out_error(th, dl); pred = predict_segment(th, dl)
    ratio = err / BASE_ERR
    state, col = ("model OK", GOOD) if ratio < 1.15 else (("model a bit off", WARN) if ratio < 2.0 else ("model WRONG", BAD))
    badge.configure(text=f"{state}   ·   {err:.2f}° vs {BASE_ERR:.2f}° learned", fg_color=col)
    K_ERR.configure(text=f"held-out 0.6 s prediction error on the real hand:   learned {BASE_ERR:.2f}°   →   your model {err:.2f}°   (×{ratio:.2f})")
    for i, ax in enumerate(ax_s):
        ax.cla(); hl = S["servo"] in (-1, i)
        ax.plot(tgrid, MEAS[:, i], color="#e5e7eb", lw=2.2, label="real hand (measured)")
        ax.plot(tgrid, BASE_PRED[:, i], color=LRN, lw=1.6, label="learned model")
        ax.plot(tgrid, pred[:, i], color=TWK, lw=1.8, ls="--", label="your model")
        e1 = np.abs(BASE_PRED[:, i] - MEAS[:, i]).mean(); e2 = np.abs(pred[:, i] - MEAS[:, i]).mean()
        ax.set_title(f"{SERV[i]}   learned {e1:.2f}°  vs  yours {e2:.2f}°", color=INK if hl else MUTED); ax.grid(True)
        if i == 0: ax.legend(fontsize=8.5, loc="upper left")
        if i >= 3: ax.set_xlabel("time (s), real held-out program")
    sv = 2 if S["servo"] < 0 else S["servo"]
    y0 = step_response(TH0, DL0, sv); y1 = step_response(th, dl, sv); t = np.arange(len(y0)) * 0.05
    a, b = step_stats(y0), step_stats(y1)
    ax_step.cla(); ax_step.axhline(60, color="#475569", ls=":", lw=1)
    ax_step.plot(t, y0, color=LRN, lw=2.2, label=f"learned: 90% at {a['rise']:.2f} s, final {a['final']:.1f}°")
    ax_step.plot(t, y1, color=TWK, lw=2.2, ls="--", label=f"yours: 90% at {b['rise']:.2f} s, overshoot {b['overshoot']:.1f}°, final {b['final']:.1f}°")
    ax_step.set_title(f"Step response of the {SERV[sv]} servo to a 60° command"); ax_step.set_xlabel("time (s)"); ax_step.set_ylabel("angle (°)")
    ax_step.legend(fontsize=9, loc="lower right"); ax_step.grid(True)
    draw_cl(); canvas.draw_idle()


def draw_cl():
    ax_cl.cla(); ax_cl.axhline(2, color="#475569", ls=":", lw=1); ax_cl.grid(True)
    ax_cl.set_title("Consequence: CEM-MPC on a gesture (hand = learned model)"); ax_cl.set_xlabel("time (s)"); ax_cl.set_ylabel("RMSE to the goal (°)")
    if CL["learned"] is None:
        ax_cl.text(0.5, 0.5, "click a gesture on the left", transform=ax_cl.transAxes, ha="center", color=MUTED); return
    for key, col, lab in (("learned", LRN, "learned model"), ("tweaked", TWK, "your model")):
        t, r, _ = CL[key]; ax_cl.plot(t, r, color=col, lw=2.2, ls="-" if key == "learned" else "--", label=f"{lab}: final {r[-1]:.2f}°")
    ax_cl.legend(fontsize=9, loc="upper right")


# ------------------------------------------------------------------------------------------------ gesture response tab
SCOL = ["#f87171", "#facc15", "#34d399", "#60a5fa", "#a78bfa", "#e5e7eb"]
top_ = ctk.CTkFrame(T_G, fg_color="transparent"); top_.pack(fill="x", padx=6, pady=(2, 0))
tgt_img = ctk.CTkLabel(top_, text="", image=thumb_l["fist"], width=130); tgt_img.pack(side="left")
tcol = ctk.CTkFrame(top_, fg_color="transparent"); tcol.pack(side="left", padx=10)
tgt_name = ctk.CTkLabel(tcol, text="click a gesture on the left", font=F(22, "bold"), text_color=INK, anchor="w"); tgt_name.pack(anchor="w")
tgt_sub = ctk.CTkLabel(tcol, text="", font=F(12), text_color=MUTED, anchor="w", justify="left"); tgt_sub.pack(anchor="w")
chips = {}
for key, col, ttl in (("yours", TWK, "YOUR MODEL"), ("learned", LRN, "LEARNED MODEL")):
    f_ = ctk.CTkFrame(top_, fg_color=CARD2, corner_radius=14, border_width=2, border_color=col); f_.pack(side="right", padx=6)
    ctk.CTkLabel(f_, text=ttl, font=F(11, "bold"), text_color=col).pack(anchor="w", padx=14, pady=(8, 0))
    v_ = ctk.CTkLabel(f_, text="—", font=F(24, "bold"), text_color=INK, width=230, anchor="w"); v_.pack(anchor="w", padx=14)
    d_ = ctk.CTkLabel(f_, text="", font=F(11), text_color=MUTED, anchor="w"); d_.pack(anchor="w", padx=14, pady=(0, 8)); chips[key] = (f_, v_, d_)
gfig = Figure(figsize=(12.6, 6.4), dpi=int(100 * UI)); gfig.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.09, hspace=0.45, wspace=0.16)
gax_l, gax_y = gfig.add_subplot(2, 2, 1), gfig.add_subplot(2, 2, 2); gax_r, gax_b = gfig.add_subplot(2, 2, 3), gfig.add_subplot(2, 2, 4)
gcanvas = FigureCanvasTkAgg(gfig, master=T_G); gcanvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
gcanvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
from tkinter import ttk
st_ = ttk.Style(); st_.theme_use("default")
st_.configure("L.Treeview", rowheight=int(24 * UI), font=("Ubuntu", int(11 * UI)), background=CARD, fieldbackground=CARD, foreground=INK, borderwidth=0)
st_.configure("L.Treeview.Heading", font=("Ubuntu", int(10 * UI), "bold"), background=CARD2, foreground=MUTED, relief="flat")
COLS_ = [("gesture", 110), ("your model", 330), ("yours: result", 120), ("yours RMSE °", 100), ("yours t→2° s", 100), ("learned RMSE °", 110), ("learned t→2° s", 110)]
tree = ttk.Treeview(T_G, columns=[c for c, _ in COLS_], show="headings", height=5, style="L.Treeview")
for c, w in COLS_: tree.heading(c, text=c); tree.column(c, width=int(w * UI), anchor="center")
tree.tag_configure("ok", foreground=GOOD); tree.tag_configure("bad", foreground=BAD); tree.pack(fill="x", padx=8, pady=(0, 8))
LIVE = dict(run=False, data=[], goal=None, done=False)


def t2(ts, r):
    i = np.where(r < 2.0)[0]; return ts[i[0]] if len(i) else float("nan")


def draw_live():
    D = list(LIVE["data"]); g = LIVE["goal"]
    for ax in (gax_l, gax_y, gax_r, gax_b): ax.cla(); ax.grid(True)
    gax_l.set_title("Planner with the LEARNED model: hand (solid), target (dashed)"); gax_y.set_title("Planner with YOUR model: hand (solid), target (dashed)")
    gax_r.set_title("Error to the gesture"); gax_r.set_xlabel("time (s)"); gax_r.set_ylabel("RMSE (°)"); gax_r.axhline(2, color="#475569", ls=":", lw=1)
    gax_b.set_title("Error per servo now (°)")
    for ax in (gax_l, gax_y): ax.set_xlim(0, 5); ax.set_ylim(-5, 95); ax.set_ylabel("angle (°)")
    gax_r.set_xlim(0, 5)
    if not D: canvas_msg(); gcanvas.draw_idle(); return
    ts = np.array([d["t"] for d in D]); goal = G.goal[g] / D2R
    for ax, key in ((gax_l, "learned"), (gax_y, "yours")):
        P = np.array([d[key][0] for d in D]); U = np.array([d[key][1] for d in D])
        for j in range(6):
            ax.plot(ts, P[:, j], color=SCOL[j], lw=2, label=SERV[j]); ax.plot(ts, U[:, j], color=SCOL[j], lw=1, ls="--", alpha=0.7)
            ax.plot([5], [goal[j]], marker="<", color=SCOL[j], ms=7)
    gax_l.legend(fontsize=8, ncol=3, loc="upper right")
    res = {}
    for key, col, lab in (("learned", LRN, "learned model"), ("yours", TWK, "your model")):
        P = np.array([d[key][0] for d in D]); r = np.sqrt(((P - goal) ** 2).mean(1)); res[key] = (r, P[-1])
        gax_r.plot(ts, r, color=col, lw=2.4, ls="-" if key == "learned" else "--", label=f"{lab}: {r[-1]:.2f}°")
    gax_r.legend(fontsize=9, loc="upper right")
    x_ = np.arange(6); e_l = np.abs(res["learned"][1] - goal); e_y = np.abs(res["yours"][1] - goal)
    gax_b.bar(x_ - 0.2, e_l, 0.38, color=LRN, label="learned model"); gax_b.bar(x_ + 0.2, e_y, 0.38, color=TWK, label="your model")
    gax_b.set_xticks(x_); gax_b.set_xticklabels(SERV, fontsize=9); gax_b.axhline(2, color="#475569", ls=":", lw=1); gax_b.legend(fontsize=9)
    for key in ("learned", "yours"):
        r = res[key][0]; ok = r[-1] < 2.0; f_, v_, d_ = chips[key]
        if LIVE["done"]:
            v_.configure(text=("✔ reached" if ok else "✘ missed"), text_color=GOOD if ok else BAD)
            d_.configure(text=f"final {r[-1]:.2f}°  ·  2° at {t2(ts, r):.2f} s" if ok else f"final {r[-1]:.2f}° (needs < 2°)")
        else:
            v_.configure(text=f"{r[-1]:.1f}°", text_color=INK); d_.configure(text=f"t = {ts[-1]:.2f} s  ·  running …")
    gcanvas.draw_idle()


def canvas_msg():
    gax_r.text(0.5, 0.5, "click a gesture on the left", transform=gax_r.transAxes, ha="center", color=MUTED)


def tick_live():
    if LIVE["run"] or LIVE["done"]: draw_live()
    if LIVE["done"]:
        LIVE["done"] = False; finish_run()
    root.after(100, tick_live)


def start_gesture(g):
    if LIVE["run"]: return
    tabs.set("Gesture response"); snap = {k: (dict(v) if isinstance(v, dict) else v) for k, v in S.items()}
    LIVE.update(run=True, data=[], goal=g, snap=snap, done=False)
    for k_, b_ in gbtn.items(): b_.configure(border_color=TWK if k_ == g else CARD2)
    tgt_img.configure(image=thumb_l[g]); tgt_name.configure(text=g.replace("_", " "))
    tgt_sub.configure(text=f"your model: {mt.describe(snap, DL0.item() * 1000)}\nboth planners: CEM-MPC, 5 s from the open hand, on the simulated hand")
    cl_lbl.configure(text=f"running {g} …", text_color=MUTED)

    def work():
        th, dl = tweaked(snap); t0 = time.time()
        for k, d in enumerate(live_pair(th, dl, g)):
            LIVE["data"].append(d); time.sleep(max(0.0, t0 + d["t"] - time.time()))   # play at real speed
        LIVE["run"] = False; LIVE["done"] = True
    threading.Thread(target=work, daemon=True).start()


def nz(v):
    return "—" if not np.isfinite(v) else f"{v:.2f}"


def finish_run():
    D = LIVE["data"]; g = LIVE["goal"]; goal = G.goal[g] / D2R; ts = np.array([d["t"] for d in D]); out = {}
    for key in ("learned", "yours"):
        P = np.array([d[key][0] for d in D]); r = np.sqrt(((P - goal) ** 2).mean(1)); out[key] = (r[-1], t2(ts, r))
    ok = out["yours"][0] < 2.0
    tree.insert("", 0, values=(g.replace("_", " "), mt.describe(LIVE["snap"], DL0.item() * 1000), "✔ reached" if ok else "✘ missed",
                               f"{out['yours'][0]:.2f}", nz(out['yours'][1]), f"{out['learned'][0]:.2f}", nz(out['learned'][1])), tags=("ok" if ok else "bad",))
    CL.update(learned=(ts, np.sqrt(((np.array([d["learned"][0] for d in D]) - goal) ** 2).mean(1)), None),
              tweaked=(ts, np.sqrt(((np.array([d["yours"][0] for d in D]) - goal) ** 2).mean(1)), None), goal=g)
    cl_lbl.configure(text=f"{g}: your model {'✔ reaches it' if ok else '✘ misses it'} ({out['yours'][0]:.2f}° vs {out['learned'][0]:.2f}° learned)",
                     text_color=GOOD if ok else BAD)
    draw_cl(); canvas.draw_idle()


draw_live(); root.after(100, tick_live)
update(); root.mainloop()
