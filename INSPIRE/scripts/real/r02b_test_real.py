"""Experiment 05 stage R1 (evaluation): run a held-out random program on the real hand and score the fits of an R1 run.

Loads <run>/fits.pt, builds a contact-free random program (--chunks x 3 s; every chunk screened under the final REG fit with 2 mm on all
pairs and --thumb-margin-mm on thumb-finger pairs; 'hold' if no candidate passes), runs it at the R1 sigma, and reports the exp-02 metric
(0.6 s open-loop window error, median over windows) for N0 and for the CL and REG fits after every round. A contact (force > --abort-g)
retreats and ends the program; evaluation uses the part before it. Output: <run>/test_<time>/{test.npz, report.json}.

Usage (VM): python scripts/real/r02b_test_real.py --at-bench --run artifacts/exp05/r1_explore/<run>
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import servo_model as sm, explore as ex
from inspire_dynamics.real_hand import RealHand, HandFaultError, DEFAULT_MAP
from inspire_dynamics.live_log import LiveLog

ap = argparse.ArgumentParser()
ap.add_argument("--at-bench", action="store_true"); ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--run", required=True); ap.add_argument("--chunks", type=int, default=20); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--thumb-margin-mm", type=float, default=8.0); ap.add_argument("--abort-g", type=float, default=350.0)
ap.add_argument("--contact-g", type=float, default=200.0); ap.add_argument("--force-set", type=int, default=500)
ap.add_argument("--servo-map", default=None, help="servo map (default: the shared assets/inspire_hand/servo_map_real.json)")
ap.add_argument("--live-log", default=None, help="append one JSON line per step here (demo GUI live curves)")
args = ap.parse_args()
if not args.at_bench:
    sys.exit("refusing to move the hand without --at-bench (operator at the E-stop)")
torch.set_num_threads(4)
run = Path(args.run); out = run / ("test_" + time.strftime("%Y%m%d_%H%M%S")); out.mkdir(parents=True, exist_ok=False)
z = np.load(run / "explore.npz"); F = torch.load(run / "fits.pt", weights_only=False)
lo, hi = torch.tensor(z["lo"]), torch.tensor(z["hi"]); sigma = int(F["sigma"])
fake = None
if args.fake:
    from inspire_rh56e2_driver.fake_hand import FakeHand
    fake = FakeHand(1).start(); args.port = fake.port

kin = InspireKin("cpu")
FINGER_LINKS = {l for f in ("index", "middle", "ring", "pinky") for l in (f"{f}_proximal", f"{f}_intermediate")}
THUMB_PAIR = torch.tensor([a.startswith("thumb") and b in FINGER_LINKS for a, b in kin.pairs]).float()


class MarginKin:
    def depth(self, a, rows=2048): return kin.depth(a, rows) + THUMB_PAIR * (args.thumb_margin_mm / 1000 - 0.002)
    def penetration(self, a): return kin.penetration(a)


th_reg = F["fits"]["REG"][-1]["theta"]; rng = np.random.default_rng(args.seed)
T = args.chunks * ex.CHUNK
P = np.zeros((T + 1, 6), np.float32); A = np.zeros((T, 6), np.float32); Fz = np.zeros((T + 1, 6), np.float32); bad = np.zeros(T + 1, bool)
live = LiveLog(args.live_log, "held-out test")
status = "complete"; t_end = T; contact = None
try:
    with RealHand(args.port, sigma=sigma, force_set=args.force_set, servo_map=args.servo_map or str(DEFAULT_MAP), hi=kin.hi.numpy(), log=print) as H:
        P[0] = H.arm(); p_c = torch.tensor(P[0]); start = P[0]; prog = []
        for _ in range(args.chunks):
            c = torch.tensor(ex.gen_chunks(rng, lo.numpy(), hi.numpy(), 32, start), dtype=torch.float32)
            ok, _ = ex.screen(MarginKin(), th_reg, p_c.expand(32, 6), torch.zeros(32, 6), c, lo, hi, 0.002)
            if ok.any():
                b = int(ok.float().argmax()); prog.append(c[b].numpy()); start = c[b, -1].numpy()
                Pp, _ = sm.rollout(th_reg, p_c[None, None], torch.zeros(1, 1, 6), c[b][None, None], lo, hi); p_c = Pp[0, 0, -1]
            else:
                prog.append(np.repeat(p_c.numpy()[None], ex.CHUNK, 0))
        prog = np.concatenate(prog); print(f"held-out program: {len(prog) * 0.05:.0f} s", flush=True)
        for t, a in enumerate(prog):
            p, f = H.advance(a); P[t], A[t], Fz[t] = p, a, f; live(p, a, f)
            if not H.last_step_ok: bad[t] = bad[t + 1] = True
            if np.abs(f).max() > args.abort_g:
                contact = dict(step=t, force_g=f.round(1).tolist(), pose_deg=np.degrees(p).round(2).tolist())
                print("CONTACT:", contact, flush=True); H.retreat(); t_end = max(0, t - 12); break
        else:
            P[T] = H.read_p()
        timing = H.timing_report()
except HandFaultError as exc:
    status = f"stopped: {exc}"; timing = {}; print("STOPPED:", exc, flush=True)
    t_end = int(np.argmax(np.all(A == 0, 1))) - 1 if np.all(A == 0, 1).any() else T
finally:
    if fake: fake.stop()

np.savez(out / "test.npz", P=P, A=A, F=Fz, bad=bad, t_end=t_end)
rep = dict(args=vars(args), status=status, contact=contact, timing=timing, sigma=sigma, test_steps=int(t_end))
if t_end >= 30:
    p = torch.tensor(P[:t_end + 1]); a = torch.tensor(A[:t_end]); a = torch.cat([a, a[-1:]])
    v = ~((kin.penetration(p) > 5e-4) | (np.abs(Fz[:t_end + 1]).max(1) > args.contact_g) | bad[:t_end + 1]); v[0] = False
    s = sm.windows(p, a, torch.tensor(v)); test = [sm.gather(p, a, s)]; rep["test_windows"] = int(len(s))
    if len(s):
        e = lambda th: sm.window_error(th, test, lo, hi)
        rep["N0"] = dict(err_deg=e(F["th_N0"][None])[0][0], per_servo_final_deg=e(F["th_N0"][None])[1][0])
        for arm in ("CL", "REG"):
            rep[arm] = [dict(seconds=f["seconds"], err_deg=e(f["theta"])[0][0], per_servo_final_deg=e(f["theta"])[1][0]) for f in F["fits"][arm]]
        print(f"held-out 0.6 s window error: N0 {rep['N0']['err_deg']:.3f} deg | CL " + " ".join(f"{x['seconds']:.0f}s:{x['err_deg']:.3f}" for x in rep["CL"])
              + " | REG " + " ".join(f"{x['seconds']:.0f}s:{x['err_deg']:.3f}" for x in rep["REG"]), flush=True)
        print("per-servo final-step error REG (deg, yaw pitch idx mid ring pinky):", np.round(rep["REG"][-1]["per_servo_final_deg"], 3).tolist())
json.dump(rep, open(out / "report.json", "w"), indent=1)
print("R1TEST_COMPLETE" if status == "complete" else "R1TEST_STOPPED", out)
