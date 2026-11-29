"""Feasibility: model, collision screen, designer, fitter and controllers on the VM CPU (real-time budget check)."""
import sys, time, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
torch.set_num_threads(4)
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import servo_model as sm, explore as ex, control as C

ROOT = Path(__file__).resolve().parents[2]
kin = InspireKin("cpu"); lo, hi = kin.lo, kin.hi
print("limits lo", [round(float(x), 3) for x in lo], "hi", [round(float(x), 3) for x in hi])
F = torch.load(ROOT / "artifacts/exp02/explore/fits.pt", weights_only=False)
th = F["fits"]["CL"][-1]["theta"][0:1]; u = sm.unpack(th)
print("sim-identified vmax deg/s", [round(float(v) * 57.3, 1) for v in u["vmax"][0]])
p0 = torch.zeros(6); v0 = torch.zeros(6); rng = np.random.default_rng(0)
t = time.time(); A, st = ex.design_round(kin, th, p0, v0, torch.zeros(6, 7, 7), 1, rng, lo, hi)
print(f"design 1 chunk (48 cand): {time.time() - t:.2f} s, rejected {st['rejected']}/48")
P = torch.tensor(np.concatenate([ex.gen_chunks(rng, lo.numpy(), hi.numpy(), 1, None)[0] for _ in range(20)]), dtype=torch.float32)
p = torch.cat([torch.zeros(1, 6), P])[:-1]
s = sm.windows(p, P, torch.ones(len(p), dtype=torch.bool)); d = sm.gather(p, P, s)
t = time.time(); sm.fit(th.clone(), [d], lo, hi, iters=50); print(f"fit 50 iters on {len(s)} windows: {time.time() - t:.1f} s")
f = C.ModelStep(th, lo, hi); x = torch.zeros(1, 12)
g = torch.tensor(json.load(open(ROOT / "assets/inspire_hand/gesture_library.json"))["gestures"]["fist"]["a"])[None] / C.D2R
il = C.ILQR(f, lo / C.D2R, hi / C.D2R); il.plan(x, x[:, :6], g)
def tm(fn, n=5):
    ts = []
    for _ in range(n): t = time.time(); fn(); ts.append(time.time() - t)
    return np.median(ts) * 1000
print(f"iLQR warm: {tm(lambda: il.plan(x, x[:, :6], g, shift=3)):.0f} ms")
cb = C.CBF(kin, f, lo / C.D2R, hi / C.D2R); print(f"CBF: {tm(lambda: cb.filter(x, g, torch.full((1,), 5e-4))):.0f} ms")
ce = C.CEM(f, lo / C.D2R, hi / C.D2R); print(f"CEM: {tm(lambda: ce.plan(x, x[:, :6], g)):.0f} ms")
print(f"penetration check 1 pose: {tm(lambda: kin.penetration(torch.zeros(1, 6)), 20):.1f} ms")
