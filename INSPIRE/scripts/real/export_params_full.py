"""All learned servo-model parameters of the real hand (R1): +delay fit (used by the controllers), no-delay REG fit, and the N0 prior."""
import json, sys, math
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics import servo_model as sm, servo_model_ext as se
run = ROOT / "artifacts/exp05/r1_explore/20261128_155252"
F = torch.load(run / "fits.pt", weights_only=False); FX = torch.load(run / "ext_fit/fits_ext.pt", weights_only=False)
def rows(u, ext=False):
    out = {}
    for k, scale, unit in (("K", 1, "N·m/rad"), ("D", 1, "N·m·s/rad"), ("m", 1e6, "g·cm² (1e-7 kg·m²)"), ("umax", 1, "N·m"), ("g1", 1e3, "1e-3 N·m"), ("g2", 1e3, "1e-3 N·m")):
        out[k] = (u[k][0].numpy() * (scale if k != "m" else 1e7 / 1e6 * 1e6 / 1e6 * 1e7 / 1e7)).tolist()
    out["m"] = (u["m"][0].numpy() * 1e7).tolist()            # kg m^2 -> g cm^2
    out["vmax"] = np.degrees((u["vclose"] if ext else u["vmax"])[0].numpy()).tolist()
    if ext:
        out["vopen"] = np.degrees(u["vopen"][0].numpy()).tolist(); out["bias"] = np.degrees(u["bias"][0].numpy()).tolist()
    return out
ux = se.unpack(FX["+delay"]["theta"]); ur = sm.unpack(F["fits"]["REG"][-1]["theta"]); un = sm.unpack(F["th_N0"][None])
d = dict(servos=["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"],
         delay_ms=float(FX["+delay"]["delay"][0]) * 1000,
         fits={"delay": rows(ux, ext=True), "nodelay": rows(ur), "prior": rows(un)},
         switches=FX["+delay"]["switches"], sigma=int(F["sigma"]))
d["fits"]["prior"]["g1"] = [0.0] * 6; d["fits"]["prior"]["g2"] = [0.0] * 6
json.dump(d, open(ROOT / "artifacts/exp05/model_params_full.json", "w"), indent=1)
for name, f in d["fits"].items():
    print(name); [print(f"  {k:6s}", np.round(v, 4).tolist()) for k, v in f.items()]
print("delay_ms", d["delay_ms"], d["switches"])
