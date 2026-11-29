"""Export data for the model explainer page: identified parameters (R1), held-out errors, and a real trace with model predictions."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics import servo_model as sm, servo_model_ext as se
run = ROOT / "artifacts/exp05/r1_explore/20261128_155252"
F = torch.load(run / "fits.pt", weights_only=False); FX = torch.load(run / "ext_fit/fits_ext.pt", weights_only=False)
rep = json.load(open(run / "test_20261128_155903/report.json")); ext = json.load(open(run / "ext_fit/report.json"))
z = np.load(run / "explore.npz"); zt = np.load(run / "test_20261128_155903/test.npz"); lo, hi = torch.tensor(z["lo"]), torch.tensor(z["hi"])
u_reg = sm.unpack(F["fits"]["REG"][-1]["theta"]); u_n0 = sm.unpack(F["th_N0"][None]); ux = se.unpack(FX["+delay"]["theta"])
deg = lambda t: np.degrees(t[0].numpy()).round(2).tolist()
params = dict(servos=["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"],
              vmax_N0=deg(u_n0["vmax"]), vmax_fit=deg(u_reg["vmax"]), vmax_delay=deg(ux["vclose"]),
              K=u_reg["K"][0].numpy().round(3).tolist(), D=u_reg["D"][0].numpy().round(4).tolist(), m=(u_reg["m"][0].numpy() * 1e6).round(1).tolist(),
              umax=u_reg["umax"][0].numpy().round(3).tolist(), delay_ms=round(float(FX["+delay"]["delay"][0]) * 1000, 1))
errors = dict(N0=rep["N0"]["err_deg"], fits={f"{int(x['seconds'])} s": x["err_deg"] for x in rep["REG"]},
              ext={k: v["err_deg"] for k, v in ext["variants"].items()}, sim_fit=0.033, sim_N0=0.74)
# open-loop predictions over a 6 s segment of the held-out program (models see only the commands)
P, A = zt["P"], zt["A"]; t0, T = 200, 120
Pt = torch.tensor(P[t0:t0 + T + 1]); At = torch.tensor(A[t0:t0 + T])
p0 = Pt[0][None, None]; v0 = ((Pt[0] - torch.tensor(P[t0 - 1])) / 0.05)[None, None]
pred_base, _ = sm.rollout(F["fits"]["REG"][-1]["theta"], p0, v0, At[None, None], lo, hi)
hist0 = torch.tensor(A[t0 - se.KD:t0])[None, None]
pred_delay = se.rollout(FX["+delay"]["theta"], FX["+delay"]["delay"], p0, v0, hist0, At[None, None], lo, hi, **FX["+delay"]["switches"])
trace = dict(dt=0.05, t=list(np.round(np.arange(T) * 0.05, 2)),
             servos={s: dict(command=np.degrees(A[t0:t0 + T, i]).round(2).tolist(), measured=np.degrees(P[t0 + 1:t0 + T + 1, i]).round(2).tolist(),
                             model=np.degrees(pred_base[0, 0, :, i].numpy()).round(2).tolist(), model_delay=np.degrees(pred_delay[0, 0, :, i].numpy()).round(2).tolist())
                     for i, s in enumerate(params["servos"])})
json.dump(dict(params=params, errors=errors, trace=trace), open(ROOT / "artifacts/exp05/model_viz_data.json", "w"))
print(json.dumps(dict(params=params, errors=errors), indent=1)[:2500])
for s in params["servos"]:
    d = trace["servos"][s]; m = np.array(d["measured"])
    print(s, "open-loop MAE base", round(float(np.abs(np.array(d["model"]) - m).mean()), 2), "delay", round(float(np.abs(np.array(d["model_delay"]) - m).mean()), 2), "range", round(float(m.max() - m.min()), 1))
