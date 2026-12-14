"""Model report for one R1 run (self-exploration on the real hand): curves + full learned-parameter table, saved as JPEG.

Outputs (in <run>/report/ by default):
  model_curves.jpg      held-out trace per servo (command, measured, learned model, learned model + delay), error vs exploration
                        time, per-servo held-out error
  model_parameters.jpg  every learned parameter per servo (+delay fit used by the controllers, no-delay fit, N0 prior)
  model_report.jpg      both stacked (one file to show)
  model_equations.jpg   the learned model as closed-form equations with its numbers (model_equations.py): M, D, K matrices, exact
                        20 Hz state-space update, saturations, linkage matrix, joint rotation matrices, fingertip position

Usage: python INSPIRE/scripts/demo/make_model_report.py [--run INSPIRE/artifacts/exp05/r1_explore/<run>] [--out DIR]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics import servo_model as sm, servo_model_ext as se

SERVOS = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
C_CMD, C_MEAS, C_BASE, C_DELAY, C_N0 = "#9aa0a6", "#202124", "#1a73e8", "#e8710a", "#a142f4"


def latest_run():
    runs = sorted((ROOT / "artifacts/exp05/r1_explore").glob("2*"))
    runs = [r for r in runs if (r / "fits.pt").exists()]
    return runs[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--t0", type=int, default=200, help="start step of the 6 s held-out segment shown")
    args = ap.parse_args()
    run = Path(args.run) if args.run else latest_run(); out = Path(args.out) if args.out else run / "report"; out.mkdir(parents=True, exist_ok=True)
    F = torch.load(run / "fits.pt", weights_only=False); z = np.load(run / "explore.npz"); lo, hi = torch.tensor(z["lo"]), torch.tensor(z["hi"])
    tests = sorted(run.glob("test_*/test.npz")); FX = torch.load(run / "ext_fit/fits_ext.pt", weights_only=False) if (run / "ext_fit/fits_ext.pt").exists() else None
    rep = json.load(open(tests[-1].parent / "report.json")) if tests else None
    ext = json.load(open(run / "ext_fit/report.json")) if (run / "ext_fit/report.json").exists() else None
    th_reg = F["fits"]["REG"][-1]["theta"]; th_n0 = F["th_N0"][None]
    print(f"run {run}  held-out test: {'yes' if tests else 'no'}  delay fit: {'yes' if FX else 'no'}", flush=True)

    # ------------------------------------------------------------------ curves
    fig = plt.figure(figsize=(18, 11.5), dpi=110); fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.15], hspace=0.55, wspace=0.45)
    src = np.load(tests[-1]) if tests else z
    P, A = src["P"], src["A"]; T = 120; t0 = min(args.t0, len(A) - T - 1); t0 = max(t0, se.KD + 1)
    Pt = torch.tensor(P[t0:t0 + T + 1]); At = torch.tensor(A[t0:t0 + T])
    p0 = Pt[0][None, None]; v0 = ((Pt[0] - torch.tensor(P[t0 - 1])) / 0.05)[None, None]
    pb, _ = sm.rollout(th_reg, p0, v0, At[None, None], lo, hi); pn, _ = sm.rollout(th_n0, p0, v0, At[None, None], lo, hi)
    pdl = None
    if FX:
        X = FX["+delay"]; pdl = se.rollout(X["theta"], X["delay"], p0, v0, torch.tensor(A[t0 - se.KD:t0])[None, None], At[None, None], lo, hi, **X["switches"])
        pdl = pdl[0] if isinstance(pdl, tuple) else pdl
    t = np.arange(T) * 0.05
    for i, s in enumerate(SERVOS):
        ax = fig.add_subplot(gs[i // 3, (i % 3) * 2:(i % 3) * 2 + 2])
        meas = np.degrees(P[t0 + 1:t0 + T + 1, i])
        ax.plot(t, np.degrees(A[t0:t0 + T, i]), color=C_CMD, lw=1.4, ls="--", label="command")
        ax.plot(t, np.degrees(pn[0, 0, :, i].numpy()), color=C_N0, lw=1.2, alpha=0.8, label="N0 (spec)")
        ax.plot(t, np.degrees(pb[0, 0, :, i].numpy()), color=C_BASE, lw=1.8, label="learned")
        if pdl is not None: ax.plot(t, np.degrees(pdl[0, 0, :, i].numpy()), color=C_DELAY, lw=1.8, label="learned + delay")
        ax.plot(t, meas, color=C_MEAS, lw=2.2, label="measured (real hand)")
        mae = lambda pr: float(np.abs(np.degrees(pr[0, 0, :, i].numpy()) - meas).mean())
        sub = f"open-loop MAE: N0 {mae(pn):.2f}°, learned {mae(pb):.2f}°" + (f", +delay {mae(pdl):.2f}°" if pdl is not None else "")
        ax.set_title(f"{s}\n{sub}", fontsize=10); ax.set_xlabel("time (s)", fontsize=9); ax.set_ylabel("angle (°)", fontsize=9)
        ax.grid(alpha=0.25); ax.tick_params(labelsize=8)
        if i == 0: ax.legend(fontsize=8, loc="best", framealpha=0.9)
    fig.text(0.5, 0.975, "Learned servo model of the Inspire RH56E2 — held-out program on the real hand (6 s, models see only the commands)",
             ha="center", fontsize=14, weight="bold")
    # error vs exploration time
    ax = fig.add_subplot(gs[2, 0:3])
    if rep:
        secs = [r["seconds"] for r in rep["REG"]]; errs = [r["err_deg"] for r in rep["REG"]]
        ax.plot(secs, errs, "o-", color=C_BASE, lw=2, ms=7, label="learned (MAP fit) after each round")
        ax.axhline(rep["N0"]["err_deg"], color=C_N0, ls="--", lw=1.6, label=f"N0 spec model {rep['N0']['err_deg']:.2f}°")
        if ext and "+delay" in ext["variants"]:
            e = ext["variants"]["+delay"]["err_deg"]; ax.plot([secs[-1]], [e], "D", color=C_DELAY, ms=10, label=f"learned + {ext['variants']['+delay']['delay_ms']:.0f} ms delay {e:.2f}°")
        for x_, y_ in zip(secs, errs): ax.annotate(f"{y_:.2f}°", (x_, y_), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_ylim(0, max(rep["N0"]["err_deg"] * 1.15, 0.5))
    ax.set_xlabel("self-exploration data used (s)"); ax.set_ylabel("held-out 0.6 s prediction error (°)")
    ax.set_title("Prediction error vs exploration time", fontsize=11); ax.grid(alpha=0.25); ax.legend(fontsize=9)
    # per-servo error
    ax = fig.add_subplot(gs[2, 3:6]); x = np.arange(6); w = 0.27
    if rep:
        bars = [("N0", rep["N0"]["per_servo_final_deg"], C_N0), ("learned", rep["REG"][-1]["per_servo_final_deg"], C_BASE)]
        if ext and "+delay" in ext["variants"]: bars.append(("learned + delay", ext["variants"]["+delay"]["per_servo_final_deg"], C_DELAY))
        for j, (n, v, c) in enumerate(bars):
            b = ax.bar(x + (j - (len(bars) - 1) / 2) * w, v, w, color=c, label=n)
            ax.bar_label(b, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, SERVOS, fontsize=9); ax.set_ylabel("held-out error (°)"); ax.set_title("Per-servo held-out error", fontsize=11)
    ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=9, ncol=3, loc="upper center"); ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    fig.savefig(out / "model_curves.jpg", dpi=110, pil_kwargs=dict(quality=92)); plt.close(fig)

    # ------------------------------------------------------------------ parameter table
    def rows(u, ext_=False):
        r = dict(K=u["K"][0].numpy(), D=u["D"][0].numpy(), m=u["m"][0].numpy() * 1e7, umax=u["umax"][0].numpy(),
                 g1=u["g1"][0].numpy() * 1e3, g2=u["g2"][0].numpy() * 1e3, vmax=np.degrees((u["vclose"] if ext_ else u["vmax"])[0].numpy()))
        return r
    fits = []
    if FX: fits.append(("learned + delay (used by CEM-MPC)", rows(se.unpack(FX["+delay"]["theta"]), True), float(FX["+delay"]["delay"][0]) * 1000))
    fits.append(("learned, no delay", rows(sm.unpack(th_reg)), None))
    n0 = rows(sm.unpack(th_n0)); n0["g1"][:] = 0; n0["g2"][:] = 0; fits.append(("N0 prior (spec sheet)", n0, None))
    PAR = [("K", "stiffness", "N·m/rad", "{:.3f}"), ("D", "damping", "N·m·s/rad", "{:.4f}"), ("m", "inertia", "g·cm²", "{:.0f}"),
           ("umax", "torque cap", "N·m", "{:.3f}"), ("g1", "gravity cos", "1e-3 N·m", "{:.2f}"), ("g2", "gravity sin", "1e-3 N·m", "{:.2f}"),
           ("vmax", "speed limit", "°/s", "{:.1f}")]
    cell, colors = [], []
    for title, r, dl in fits:
        cell.append([title, "", ""] + [""] * 6)
        colors.append(["#e8f0fe"] * 9)
        if dl is not None:
            cell.append(["", "command delay", "ms", f"{dl:.1f}", f"{dl:.1f}", f"{dl:.1f}", f"{dl:.1f}", f"{dl:.1f}", f"{dl:.1f}"]); colors.append(["white"] * 9)
        for k, name, unit, fmt in PAR:
            cell.append(["", name, unit] + [fmt.format(v) for v in r[k]]); colors.append(["white"] * 9)
    fig2 = plt.figure(figsize=(18, 0.30 * (len(cell) + 5)), dpi=110)
    ax = fig2.add_axes([0.01, 0.0, 0.98, 0.88]); ax.axis("off")
    tb = ax.table(cellText=cell, colLabels=["model", "parameter", "unit"] + SERVOS, cellColours=colors, loc="upper center",
                  colWidths=[0.27, 0.11, 0.09] + [0.085] * 6, cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10.5); tb.scale(1, 1.45)
    for (r_, c_), cl in tb.get_celld().items():
        cl.set_edgecolor("#dadce0")
        if r_ == 0: cl.set_facecolor("#202124"); cl.get_text().set_color("white"); cl.get_text().set_weight("bold")
        elif colors[r_ - 1][0] != "white" and c_ == 0: cl.get_text().set_weight("bold"); cl.get_text().set_ha("left")
    # keep the model title readable across the merged-looking row
    for r_ in range(1, len(cell) + 1):
        if colors[r_ - 1][0] != "white":
            tb[r_, 0].get_text().set_text(cell[r_ - 1][0]); tb[r_, 0]._loc = "left"
    held = ""
    if rep: held = f"held-out error: N0 {rep['N0']['err_deg']:.2f}°, learned {rep['REG'][-1]['err_deg']:.2f}°"
    if ext and "+delay" in ext["variants"]: held += f", learned + delay {ext['variants']['+delay']['err_deg']:.2f}°"
    secs = F.get("sigma", "")
    fig2.text(0.5, 0.95, "Learned servo-model parameters — Inspire RH56E2 (left), self-exploration on the real hand", ha="center", fontsize=14, weight="bold")
    fig2.text(0.5, 0.915, f"run {run.name}   ·   speed setting σ={secs}   ·   {held}", ha="center", fontsize=10.5, color="#5f6368")
    fig2.savefig(out / "model_parameters.jpg", dpi=110, pil_kwargs=dict(quality=92)); plt.close(fig2)

    from PIL import Image
    a, b = Image.open(out / "model_curves.jpg"), Image.open(out / "model_parameters.jpg")
    W = max(a.width, b.width); comb = Image.new("RGB", (W, a.height + b.height), "white"); comb.paste(a, (0, 0)); comb.paste(b, (0, a.height))
    comb.save(out / "model_report.jpg", quality=92)
    for f in ("model_curves.jpg", "model_parameters.jpg", "model_report.jpg"): print("saved", out / f)
    import importlib.util                                           # closed-form equations page (model_equations.jpg)
    spec = importlib.util.spec_from_file_location("model_equations", Path(__file__).with_name("model_equations.py"))
    me = importlib.util.module_from_spec(spec); spec.loader.exec_module(me); me.figure(run, out)


if __name__ == "__main__":
    main()
