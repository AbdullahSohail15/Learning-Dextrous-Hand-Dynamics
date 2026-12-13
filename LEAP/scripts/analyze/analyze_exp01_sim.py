"""Score LEAP experiment 01, stage 1 (``exp01_explore_sim.py`` output) against the simulated hands' truths.

Per hand x arm x round:
  * the fitted parameters' median relative error over the 16 joints, per parameter;
  * the lag (fitted vs true).
On each hand's held-out set (screened free chunks + squeezes, the same program for every arm), at the last round:
  * the open-loop joint error (RMS, mrad) of the model's law over 0.5 s windows of free motion and 50 ms windows of
    squeezes (contact forces teacher-forced), for each arm's fit, the TRUE model, the N0 prior and gear_2026_10.
Then the pre-registered checks H1 and H2 (plan ``LEAP/experiments/01_*.md``). Deviation, recorded in the results file: the
plan's H2 "pad-force prediction error" is scored as the 50 ms squeeze open-loop joint error, since the model predicts
joint motion with the pad forces teacher-forced.

  .venv/bin/python ../scripts/analyze/analyze_exp01_sim.py --explore ../artifacts/exp01/sim/explore \\
      --output ../artifacts/exp01/sim/analysis
"""
import argparse
import json
import sys
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

import numpy as np  # noqa: E402

from leap_cube.servo_model import ServoModel, from_gear, prior_model  # noqa: E402
from leap_cube.sysid import fit  # noqa: E402

PARAMS = ("current_gain", "current_damping", "current_limit", *fit.THETA)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--explore", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
ex, out = Path(a.explore), Path(a.output)
out.mkdir(parents=True, exist_ok=False)
mjb = ex / "model.mjb"
rounds = sorted((d for d in (ex / "fits").iterdir()), key=lambda d: int(d.name[:-1]))
names = sorted(f.stem for f in rounds[-1].glob("*.json"))
truths = {f.stem: ServoModel.load(f) for f in (ex / "truth").glob("*.json")}


def rel_err(m, t):
    return {k: float(np.median(np.abs(m.value(k) - t.value(k)) / np.maximum(np.abs(t.value(k)), 1e-9))) for k in PARAMS}


res = {"params": {}, "heldout": {}}
for name in names:
    hand, arm = name.rsplit("_", 1)
    t = truths[hand]
    res["params"][name] = {}
    for rd in rounds:
        m = ServoModel.load(rd / f"{name}.json")
        res["params"][name][rd.name] = {"rel_err": rel_err(m, t), "lag": m.lag[0], "true_lag": t.lag[0]}

# held-out open-loop error (each hand's held-out logs are the same program for all its arms: use the first arm's)
for hand, t in sorted(truths.items()):
    arms = [n for n in names if n.startswith(hand + "_")]
    seq = dict(np.load(ex / "heldout" / f"{arms[0]}.npz"))
    terms = fit.prepare([seq], mjb)
    models = {"TRUE": t, "N0": prior_model(), "GEAR": from_gear()}
    models.update({n.rsplit("_", 1)[1]: ServoModel.load(rounds[-1] / f"{n}.json") for n in arms})
    row = {}
    for label, m in models.items():
        ph = fit.phase_for(m, seq)
        fr = fit.openloop_error(m, [seq], terms, [ph], window_s=0.5, stride_s=0.25, kinds=(0,))
        sq = fit.openloop_error(m, [seq], terms, [ph], window_s=0.05, stride_s=0.025, kinds=(1,))
        row[label] = {"free_0.5s_mrad": 1000 * fr["rms_rad"] if fr else None,
                      "squeeze_50ms_mrad": 1000 * sq["rms_rad"] if sq else None}
    res["heldout"][hand] = row
    print(f"[analyze] {hand} held-out: " + "; ".join(
        f"{k} free {v['free_0.5s_mrad']:.2f} / squeeze {v['squeeze_50ms_mrad']:.3f} mrad" for k, v in row.items()), flush=True)

# hypotheses
last = rounds[-1].name
r60 = next((rd.name for rd in rounds if rd.name == "60s"), None)
checks = {}
if r60:
    h1 = []
    for n in names:
        e = res["params"][n][r60]
        h1.append(max(e["rel_err"]["current_gain"], e["rel_err"]["current_damping"], e["rel_err"]["current_limit"]) <= 0.05
                  and e["rel_err"]["armature"] <= 0.25 and abs(e["lag"] - e["true_lag"]) <= 1)
    free = []
    for hand, row in res["heldout"].items():
        for arm, v in row.items():
            if arm in ("CL", "CLP", "R"):
                free.append(v["free_0.5s_mrad"] <= 1.5 * row["TRUE"]["free_0.5s_mrad"])
    checks["H1"] = {"param_part_60s_all_envs": bool(all(h1)), "per_env": dict(zip(names, map(bool, h1))),
                    "heldout_free_le_1.5x_TRUE_last_round": bool(all(free))}
h2 = {}
for hand in truths:
    e = {arm: res["params"].get(f"{hand}_{arm}", {}).get(last, {}).get("rel_err") for arm in ("CL", "CLP", "R")}
    if not all(e.values()):
        continue
    sq = res["heldout"][hand]
    h2[hand] = {"CLP_mu_Kt_within_15pct": e["CLP"]["gear_friction"] <= 0.15 and e["CLP"]["torque_constant"] <= 0.15,
                "CL_mu_off_gt_30pct": e["CL"]["gear_friction"] > 0.30, "R_mu_off_gt_30pct": e["R"]["gear_friction"] > 0.30,
                "CLP_squeeze_le_0.5x_CL": sq["CLP"]["squeeze_50ms_mrad"] <= 0.5 * sq["CL"]["squeeze_50ms_mrad"]}
checks["H2"] = h2
res["checks"] = checks
res["deviation"] = "H2's pad-force prediction error is scored as the 50 ms squeeze open-loop joint error"
(out / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(checks, indent=1))
for n in names:
    e = res["params"][n][last]["rel_err"]
    print(f"[analyze] {n} @ {last}: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in e.items())
          + f"; lag {res['params'][n][last]['lag']}/{res['params'][n][last]['true_lag']}")
