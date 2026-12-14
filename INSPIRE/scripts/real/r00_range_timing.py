"""Experiment 05 stage R0: 20 Hz loop timing, then the reachable raw range and unloaded speed of each servo, one at a time.

Motion: sigma = 300, FORCE_SET = 300 g. Each servo goes to its open end (raw 1000), back, to its closed end (raw 0), back, with the other
servos held. A target pose whose hull penetration > 0.5 mm (inspire_dynamics.torch_kin) is skipped. A move ends when the servo has not
moved > 3 raw units for 0.5 s, or after 6 s, or when its tared force > 250 g (blocked). Writes assets/inspire_hand/servo_map_real.json
(reachable range, measured speeds) and artifacts/exp05/r00/<run>/{r00.json, trace.npz}.

Usage (VM): python scripts/real/r00_range_timing.py --at-bench [--port /dev/ttyUSB0] [--fake]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics.real_hand import RealHand, HW_OF_SERVO, ACTUATED, DEFAULT_MAP
from inspire_dynamics.live_log import LiveLog

ap = argparse.ArgumentParser()
ap.add_argument("--at-bench", action="store_true", help="required: an operator is at the E-stop")
ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--sigma", type=int, default=300); ap.add_argument("--force-set", type=int, default=300)
ap.add_argument("--output", default=str(ROOT / "artifacts/exp05/r00")); ap.add_argument("--write-map", default=str(DEFAULT_MAP))
ap.add_argument("--live-log", default=None, help="append one JSON line per step here (demo GUI live curves)")
args = ap.parse_args()
if not args.at_bench:
    sys.exit("refusing to move the hand without --at-bench (operator at the E-stop)")

kin = InspireKin("cpu"); hi = kin.hi.numpy()
fake = None
if args.fake:
    from inspire_rh56e2_driver.fake_hand import FakeHand
    fake = FakeHand(1).start(); args.port = fake.port
    args.write_map = str(Path(args.output) / "servo_map_fake.json")
out = Path(args.output) / time.strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=False)
trace = dict(t=[], p=[], a=[], f=[])
rep = dict(args=vars(args), servos={}); live = LiveLog(args.live_log, "calibration (R0)")

with RealHand(args.port, sigma=args.sigma, force_set=args.force_set, servo_map="/nonexistent", hi=hi, log=print) as H:
    p = H.arm()
    home = p.copy()

    def step(a):
        pm, f = H.advance(a)
        trace["t"].append(time.monotonic()); trace["p"].append(pm); trace["a"].append(np.asarray(a, float)); trace["f"].append(f); live(pm, a, f)
        return pm, f

    # --- timing: hold still for 10 s
    for _ in range(200):
        step(home)
    rep["timing_hold"] = H.timing_report(); print("timing (hold):", rep["timing_hold"], flush=True)

    def move(i, raw_target, base):
        """Servo i (model order) to raw_target with the others at base. Returns dict."""
        a = base.copy(); a[i] = hi[i] * (1000.0 - raw_target) / 1000.0      # default linear map (raw 1000 = 0 rad)
        pen = float(kin.penetration(torch.tensor(a, dtype=torch.float32)[None])[0])
        if pen > 5e-4:
            return dict(skipped=f"target pose penetrates {pen * 1000:.1f} mm (hull model)")
        t0 = time.monotonic(); hist = []; still = 0; blocked = False
        while True:
            pm, f = step(a)
            raw_i = 1000.0 - pm[i] / hi[i] * 1000.0; hist.append((time.monotonic() - t0, raw_i))
            if len(hist) > 1 and abs(hist[-1][1] - hist[-2][1]) <= 3: still += 1
            else: still = 0
            if f[i] > 250: blocked = True; break
            if still >= 10 or time.monotonic() - t0 > 6.0: break
        H.hold(); time.sleep(0.2)
        pm = H.read_p(); raw_end = 1000.0 - pm[i] / hi[i] * 1000.0
        h = np.array(hist); r0, r1 = h[0, 1], raw_end; speed = None
        if abs(r1 - r0) > 100:                                     # speed over the 20-80 % part of the travel
            lo_, hi_ = r0 + 0.2 * (r1 - r0), r0 + 0.8 * (r1 - r0)
            inside = lambda x: min(lo_, hi_) <= x <= max(lo_, hi_)
            seg = h[[inside(x) for x in h[:, 1]]]
            if len(seg) >= 3: speed = float(abs(np.polyfit(seg[:, 0], seg[:, 1], 1)[0]))
        return dict(raw_target=raw_target, raw_reached=round(raw_end, 1), blocked=blocked, seconds=round(hist[-1][0], 2),
                    speed_raw_per_s=speed, max_force_g=float(max(abs(x) for x in np.array(trace["f"])[-len(hist):, i])))

    order = [2, 3, 4, 5, 1, 0]          # fingers first, then thumb pitch, then thumb yaw
    for i in order:
        name = ACTUATED[i]; res = {}
        for label, raw_t in (("open", 1000), ("closed", 0)):
            print(f"{name}: -> {label} (raw {raw_t})", flush=True)
            res[label] = move(i, raw_t, home); print("   ", res[label], flush=True)
            res[f"back_from_{label}"] = move(i, 1000.0 - home[i] / hi[i] * 1000.0, home)
        rep["servos"][name] = res
    rep["timing_moves"] = H.timing_report()

np.savez(out / "trace.npz", **{k: np.array(v) for k, v in trace.items()})
# reachable range (model order); unreached ends fall back to the commanded raw limit only if the move was skipped
rmin, rmax, speeds = [], [], []
for i, name in enumerate(ACTUATED):
    s = rep["servos"][name]
    hi_end = s["open"].get("raw_reached", 1000.0) if "skipped" not in s["open"] else 1000.0 - home[i] / hi[i] * 1000.0
    lo_end = s["closed"].get("raw_reached", 0.0) if "skipped" not in s["closed"] else 1000.0 - home[i] / hi[i] * 1000.0
    rmax.append(float(min(1000, hi_end))); rmin.append(float(max(0, lo_end)))
    sp = [s[k].get("speed_raw_per_s") for k in ("open", "closed") if "skipped" not in s[k] and s[k].get("speed_raw_per_s")]
    speeds.append(float(np.mean(sp)) if sp else None)
smap = dict(note="experiment 05 R0: linear servo map, raw 1000 = URDF lower limit (open), raw 0 = upper limit (closed); model order "
                 + ",".join(ACTUATED), raw_open=[1000.0] * 6, raw_closed=[0.0] * 6,
            raw_reach_min=[round(x + 5, 1) for x in rmin], raw_reach_max=[round(x - 5, 1) for x in rmax],
            measured_speed_raw_per_s_at_sigma=dict(sigma=args.sigma, speeds=speeds), r00_run=str(out))
rep["servo_map"] = smap
json.dump(rep, open(out / "r00.json", "w"), indent=1)
json.dump(smap, open(args.write_map, "w"), indent=1)
print(json.dumps(smap, indent=1)); print("R00_COMPLETE", out)
if fake:
    fake.stop()
