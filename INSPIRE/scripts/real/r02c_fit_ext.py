"""Experiment 05 R1 (offline, no hand time): refit the real-hand exploration data with the extended servo model and ablate its parts.

Variants (servo_model_ext switches): base (none: must reproduce servo_model), +delay, +bias, +asym, +delay+asym, all three.
Each: MAP fit (N0 prior as exp 04b; bias and v_open priors: 0 rad / v_close) from the final REG fit of the run, same windows
(exploration rounds, contact + missed-step masked), scored on the held-out program of <run>/test_*/ (0.6 s open-loop window error).
Output: <run>/ext_fit/{report.json, fits_ext.pt}.

Usage (VM): python scripts/real/r02c_fit_ext.py --run artifacts/exp05/r1_explore/<run> [--iters 600]
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import servo_model as sm, servo_model_ext as se

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--iters", type=int, default=600)
ap.add_argument("--contact-g", type=float, default=200.0); ap.add_argument("--prior-weight", type=float, default=1e-3)
ap.add_argument("--variants", default="base,+delay,all", help="which variants to fit (demo quick mode: +delay)")
args = ap.parse_args(); torch.set_num_threads(6)
run = Path(args.run); out = run / "ext_fit"; out.mkdir(exist_ok=True)
kin = InspireKin("cpu"); z = np.load(run / "explore.npz"); F = torch.load(run / "fits.pt", weights_only=False)
lo, hi = torch.tensor(z["lo"]), torch.tensor(z["hi"])
tests = sorted(run.glob("test_*/test.npz"))
if not tests: sys.exit("no held-out test in this run (run r02b_test_real.py first)")
zt = np.load(tests[-1])


def windows(P, A, Fz, extra_bad, T):
    p = torch.tensor(P[:T + 1]); a = torch.tensor(A[:T]); a = torch.cat([a, a[-1:]])
    v = ~((kin.penetration(p) > 5e-4) | (np.abs(Fz[:T + 1]).max(1) > args.contact_g) | extra_bad[:T + 1]); v[0] = False
    s = sm.windows(p, a, torch.tensor(v)); return se.gather_ext(p, a, s)


# exploration data = every step that was run (A non-zero rows up to the last executed step)
T_exp = int(np.nonzero(np.abs(z["A"]).sum(1))[0].max())
train = windows(z["P"], z["A"], z["F"], z["pause"], T_exp)
test = windows(zt["P"], zt["A"], zt["F"], zt["bad"], int(zt["t_end"]))
print(f"train windows {train[0].shape[0]}, test windows {test[0].shape[0]}", flush=True)

th_reg = F["fits"]["REG"][-1]["theta"]; th_n0 = F["th_N0"][None]
prior, _ = se.from_base(th_n0); sig = torch.tensor([math.log(1.5)] * 3 + [math.log(3.0), math.log(1.5), 5.0, 5.0, 3.0, math.log(3.0)])
base_err = sm.window_error(th_reg, [(test[0], test[1], test[3], test[4])], lo, hi)[0][0]  # same windows (s >= KD)
print(f"servo_model REG on held-out: {base_err:.3f} deg", flush=True)
VARIANTS = {"base": {}, "+delay": dict(use_delay=True), "all": dict(use_delay=True, use_bias=True, use_asym=True)}
VARIANTS = {k: v for k, v in VARIANTS.items() if k in args.variants.split(",")}
rep = dict(run=str(run), test=str(tests[-1]), train_windows=int(train[0].shape[0]), test_windows=int(test[0].shape[0]),
           servo_model_REG_err_deg=base_err, variants={})
fits = {}
for name, on in VARIANTS.items():
    sw = dict(use_delay=on.get("use_delay", False), use_bias=on.get("use_bias", False), use_asym=on.get("use_asym", False))
    th0, d0 = se.from_base(th_reg, 0.05 if sw["use_delay"] else 0.0)
    th, dl, loss = se.fit(th0, d0, [train], lo, hi, iters=args.iters, prior=prior, prior_sigma=sig, prior_weight=args.prior_weight, **sw)
    err, per = se.window_error(th, dl, [test], lo, hi, **sw); u = se.unpack(th)
    r = dict(err_deg=err[0], per_servo_final_deg=np.round(per[0], 3).tolist(), train_loss=float(loss[0]),
             delay_ms=float(dl[0]) * 1000 if sw["use_delay"] else 0.0,
             bias_deg=np.degrees(u["bias"][0].numpy()).round(2).tolist() if sw["use_bias"] else None,
             vclose_deg_s=np.degrees(u["vclose"][0].numpy()).round(1).tolist(),
             vopen_deg_s=np.degrees(u["vopen"][0].numpy()).round(1).tolist() if sw["use_asym"] else None)
    rep["variants"][name] = r; fits[name] = dict(theta=th, delay=dl, switches=sw)
    print(f"{name:12s} held-out {r['err_deg']:.3f} deg  delay {r['delay_ms']:.1f} ms  v_close {r['vclose_deg_s']}  v_open {r['vopen_deg_s']}  bias {r['bias_deg']}", flush=True)
json.dump(rep, open(out / "report.json", "w"), indent=1); torch.save(fits, out / "fits_ext.pt")
print("EXTFIT_COMPLETE", out)
