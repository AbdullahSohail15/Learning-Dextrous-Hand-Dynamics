"""Gesture benchmark without the GUI: every gesture from 'open' with each controller (paired), on the simulated or the real hand.
Prints a comparison table and writes <output>/<time>_{sim|real}.json.

Usage (VM):  python INSPIRE/scripts/demo/gesture_bench_headless.py --sim                  # learned-model hand, no hardware
             python INSPIRE/scripts/demo/gesture_bench_headless.py --at-bench             # real hand (operator at the E-stop)
             ... --gestures fist,pinch_index --controllers cem,full,direct
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import control_ext as CX
from inspire_dynamics.real_hand import RealHand, ServoMap, DEFAULT_MAP
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics.stacks import make_controllers
from inspire_dynamics.gesture_runner import run_to
from inspire_dynamics.sim_hand import SimHand

ap = argparse.ArgumentParser()
ap.add_argument("--sim", action="store_true"); ap.add_argument("--at-bench", action="store_true"); ap.add_argument("--port", default="/dev/ttyUSB0")
ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"))
ap.add_argument("--gestures", default=""); ap.add_argument("--controllers", default="cem,full,direct")
ap.add_argument("--sigma", type=int, default=300); ap.add_argument("--abort-g", type=float, default=350.0)
ap.add_argument("--output", default=str(ROOT / "artifacts/demo/gesture_bench"))
args = ap.parse_args()
if not args.sim and not args.at_bench: sys.exit("use --sim, or --at-bench for the real hand (operator at the E-stop)")
torch.set_num_threads(4)
kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
lo = torch.maximum(kin.lo, torch.tensor(plo, dtype=torch.float32)); hi = torch.minimum(kin.hi, torch.tensor(phi, dtype=torch.float32))
G = RealGestures(kin, lo.numpy(), hi.numpy(), 0.008)
FX = torch.load(Path(args.run) / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]
model = CX.ModelStepExt(FX["theta"], FX["delay"], lo, hi, FX["switches"])
CTL = make_controllers(G, model, lo, hi, kin)
names = [g for g in (args.gestures.split(",") if args.gestures else G.names) if g != "open"]
ctls = args.controllers.split(",")
H = SimHand(FX, kin, lo, hi) if args.sim else RealHand(args.port, sigma=args.sigma, force_set=500, servo_map=str(DEFAULT_MAP), hi=kin.hi.numpy())
out = Path(args.output); out.mkdir(parents=True, exist_ok=True); fn = out / f"{time.strftime('%Y%m%d_%H%M%S')}_{'sim' if args.sim else 'real'}.json"
rows = []
try:
    H.arm()
    for g in names:
        for c in ctls:
            _, p = run_to(H, CTL["direct"], G, G.goal["open"], name="open")          # common start: open hand
            r, p = run_to(H, CTL[c], G, G.goal[g], abort_g=args.abort_g, name=g)
            rows.append(r)
            print(f"{g:12s} {c:7s} {'OK  ' if r['success'] else 'FAIL'} rmse {r.get('final_rmse_deg', float('nan')):5.2f}°  "
                  f"t2° {r.get('time_to_2deg_s') or float('nan'):5.2f} s  path {r.get('path_deg', 0):6.1f}°  clear {r.get('min_thumb_clear_mm', 0):5.1f} mm  "
                  f"plan {r.get('plan_ms_median', 0):5.1f}/{r.get('plan_ms_max', 0):5.1f} ms  force {r.get('peak_force_g', 0):4.0f} g"
                  + (f"  rrt {r['rrt_ms']:.0f} ms/{r['rrt_wps']} wp  cbf {r.get('cbf_ms_median', 0):.1f} ms, {r.get('cbf_modified', 0)} corrections" if c == "full" else ""), flush=True)
            json.dump(dict(args=vars(args), runs=rows), open(fn, "w"), indent=1)
finally:
    H.close()
print("\nSUMMARY (paired, start = open hand)")
print(f"{'controller':10s} {'success':>8s} {'RMSE °':>8s} {'t to 2° s':>10s} {'path °':>8s} {'min clear mm':>13s} {'plan ms med/max':>16s}")
summ = {}
for c in ctls:
    R = [r for r in rows if r["controller"] == c]
    if not R: continue
    t = [r["time_to_2deg_s"] for r in R if r.get("time_to_2deg_s")]
    s = dict(n=len(R), success=float(np.mean([r["success"] for r in R])), rmse=float(np.mean([r.get("final_rmse_deg", np.nan) for r in R])),
             t2=float(np.median(t)) if t else None, path=float(np.mean([r.get("path_deg", 0) for r in R])),
             clear=float(np.min([r.get("min_thumb_clear_mm", 99) for r in R])), plan=float(np.median([r.get("plan_ms_median", 0) for r in R])),
             plan_max=float(np.max([r.get("plan_ms_max", 0) for r in R])))
    summ[c] = s
    print(f"{c:10s} {s['success'] * 100:7.0f}% {s['rmse']:8.2f} {s['t2'] or float('nan'):10.2f} {s['path']:8.1f} {s['clear']:13.1f} {s['plan']:8.1f}/{s['plan_max']:.0f}")
json.dump(dict(args=vars(args), runs=rows, summary=summ), open(fn, "w"), indent=1); print("saved", fn)
