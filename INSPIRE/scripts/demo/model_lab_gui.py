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
root = ctk.CTk(fg_color=BG); root.title("Inspire RH56E2 — Model Lab"); root.geometry("1800x1150+0+0")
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
note = ctk.CTkLabel(left, text="For reference: the datasheet (spec) model scores 2.06° on the same real data,\n"
                    "the learned model without the delay 1.29°, with the delay 0.69°.", font=F(10), text_color=MUTED, justify="left"); note.pack(anchor="w", pady=(6, 0))

cc = card(left, "Consequence for control"); cc.pack(fill="x", pady=(12, 0))
gest_var = tk.StringVar(value="fist")
ctk.CTkOptionMenu(cc, values=[g for g in G.names if g != "open"], variable=gest_var, font=F(12), fg_color=CARD2, button_color="#334155").pack(fill="x", padx=14)
run_b = ctk.CTkButton(cc, text="Run CEM-MPC with this model  (open → gesture)", height=40, corner_radius=12, font=F(13, "bold"),
                      fg_color="#7c3aed", hover_color="#6d28d9", command=lambda: start_closed_loop()); run_b.pack(fill="x", padx=14, pady=10)
cl_lbl = ctk.CTkLabel(cc, text="planner uses your model · the 'hand' is the learned model", font=F(11), text_color=MUTED); cl_lbl.pack(pady=(0, 10))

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

right = card(body); right.pack(side="left", fill="both", expand=True)
kpi = ctk.CTkFrame(right, fg_color="transparent"); kpi.pack(fill="x", padx=14, pady=(12, 0))
K_ERR = ctk.CTkLabel(kpi, text="", font=F(15, "bold"), text_color=INK, justify="left", anchor="w"); K_ERR.pack(side="left")
fig = Figure(figsize=(12.6, 9.4), dpi=int(100 * UI)); fig.subplots_adjust(left=0.06, right=0.985, top=0.95, bottom=0.06, hspace=0.42, wspace=0.18)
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
        ax_cl.text(0.5, 0.5, "press 'Run CEM-MPC with this model'", transform=ax_cl.transAxes, ha="center", color=MUTED); return
    for key, col, lab in (("learned", LRN, "learned model"), ("tweaked", TWK, "your model")):
        t, r, _ = CL[key]; ax_cl.plot(t, r, color=col, lw=2.2, ls="-" if key == "learned" else "--", label=f"{lab}: final {r[-1]:.2f}°")
    ax_cl.legend(fontsize=9, loc="upper right")


def start_closed_loop():
    run_b.configure(state="disabled", text="running …"); snap = {k: (dict(v) if isinstance(v, dict) else v) for k, v in S.items()}; g = gest_var.get()

    def work():
        th, dl = tweaked(snap)
        if CL["goal"] != g or CL["learned"] is None: CL["learned"] = closed_loop(TH0, DL0, g)
        CL["tweaked"] = closed_loop(th, dl, g); CL["goal"] = g
        r0, r1 = CL["learned"][1][-1], CL["tweaked"][1][-1]
        msg = f"{g}: learned planner {r0:.2f}° · your planner {r1:.2f}° " + ("✔ still reaches it" if r1 < 2 else "✘ misses the gesture")
        root.after(0, lambda: (cl_lbl.configure(text=msg, text_color=GOOD if r1 < 2 else BAD), run_b.configure(state="normal", text="Run CEM-MPC with this model  (open → gesture)"),
                               draw_cl(), canvas.draw_idle()))
    threading.Thread(target=work, daemon=True).start()


update(); root.mainloop()
