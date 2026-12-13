"""LEAP experiment 01, gate G0a: the identification's equations match the simulator (truth known; nothing is fitted
against the truth, it is only compared).

On ``--hands`` simulated unknown hands (``servo_model.unknown_hand``), collects ``--seconds`` of screened free chunks with
every third chunk a squeeze, then reports:
  1. the regression residual at the true parameters, relative to the signal (the equation of fit.py vs MuJoCo);
  2. the open-loop 0.5 s joint error of the torch law (law.rollout) with the true parameters (the checker vs MuJoCo);
     plan target: median < 0.2 mrad in free motion;
  3. the fit (fit.identify) on the same data against the truth, per parameter (median relative error over joints).

  MUJOCO_GL=egl uv run --frozen python ../scripts/identify/gate01.py --output ../artifacts/exp01/gate
"""
import argparse
import json
import sys
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

import numpy as np  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--output", required=True)
p.add_argument("--hands", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--seconds", type=float, default=30.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda:0")
args = p.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)

from in_hand_rotation_mjlab import PACKAGE_PATH  # noqa: E402
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOLD_POOL  # noqa: E402
from leap_cube.servo_model import unknown_hand  # noqa: E402
from leap_cube.sysid import fit  # noqa: E402
from leap_cube.sysid.programs import CHUNK_S, DT, Screen, free_chunk, joint_ranges, make_squeeze  # noqa: E402
from leap_cube.sysid.sim_hand import SimHand  # noqa: E402

truths = [unknown_hand(h) for h in args.hands]
sim = SimHand(truths, device=args.device, seed=args.seed)
static = sim.static_fields()
mjb = out / "model.mjb"
sim.save_model(mjb)
screen = Screen(mjb, static["qpos_index"])
screen_sq = Screen(mjb, static["qpos_index"], 0.001)
lo, hi = joint_ranges()
pool = np.load(PACKAGE_PATH / HOLD_POOL)["joint_target"]
op = sim.open_pose.cpu().numpy().astype(float)
rng = np.random.default_rng(args.seed)
T_CH = int(round(CHUNK_S / DT))
E = len(truths)
starts = [op.copy() for _ in range(E)]
logs = []
for k in range(int(round(args.seconds / CHUNK_S))):
    C, K, EV = np.zeros((T_CH, E, 16)), np.zeros((T_CH, E), np.int8), []
    for e in range(E):
        sq = make_squeeze(rng, op, pool, screen_sq, starts[e]) if k % 3 == 2 else None
        if sq:
            c, kd, ev = sq
        else:
            for _ in range(500):
                c = free_chunk(rng, starts[e], lo, hi)
                if screen.ok(c, starts[e]):
                    break
            kd, ev = np.zeros(T_CH, np.int8), []
        C[:, e], K[:, e] = c, kd
        EV.append(ev)
        starts[e] = c[-1].copy()
    logs.append(sim.run(C, K, EV, rng))
sim.close()

report = {"hands": [t.name for t in truths], "seconds": args.seconds}
for e, truth in enumerate(truths):
    seq = {k: np.concatenate([lg[k][:, e] for lg in logs]) for k in ("cmd", "q", "qd", "cur", "pad_F", "pad_P", "kind")}
    seq.update(static)
    np.savez_compressed(out / f"{truth.name}.npz", **seq)
    terms = fit.prepare([seq], mjb)[0]
    th = np.stack([truth.value(k) for k in fit.THETA], 1)
    res = {}
    for name, kinds in (("free", (0,)), ("squeeze", (1,))):
        r_all, y_all = [], []
        for j, (A, y, m) in enumerate(fit.regressors(seq, terms, truth.stiction_speed)):
            m = m & np.isin(seq["kind"], kinds)
            r_all.append(A[m] @ th[j] - y[m])
            y_all.append(y[m])
        r, y = np.concatenate(r_all), np.concatenate(y_all)
        res[name] = {"samples": int(len(r)), "resid_rms_Nm": float(np.sqrt((r ** 2).mean())) if len(r) else None,
                     "resid_median_abs_Nm": float(np.median(np.abs(r))) if len(r) else None,
                     "signal_rms_Nm": float(np.sqrt((y ** 2).mean())) if len(y) else None}
    ph = fit.phase_for(truth, seq)
    ol = {kind: fit.openloop_error(truth, [seq], [terms], [ph], kinds=(kv,)) for kind, kv in (("free", 0), ("squeeze", 1))}
    model = fit.identify([seq], mjb, name=f"gate_{truth.name}", n_boot=0, terms=[terms], log=lambda *a: None)
    rel = {k: float(np.median(np.abs(model.value(k) - truth.value(k)) / np.maximum(np.abs(truth.value(k)), 1e-9)))
           for k in ("current_gain", "current_damping", *fit.THETA)}
    report[truth.name] = {"regression_at_truth": res, "phase_s": ph, "truth_lag": truth.lag[0],
                          "fitted_lag": model.lag[0], "openloop_truth": ol, "fit_median_rel_error": rel}
    model.save(out / f"fit_{truth.name}.json")
    print(f"[gate] {truth.name}: regression at truth (free) rms {res['free']['resid_rms_Nm']:.4f} vs signal "
          f"{res['free']['signal_rms_Nm']:.4f} N m; open-loop TRUE free "
          f"{1000 * ol['free']['rms_rad']:.3f} mrad (median joint {1000 * np.median(ol['free']['per_joint_rms_rad']):.3f})"
          + (f", squeeze {1000 * ol['squeeze']['rms_rad']:.3f} mrad" if ol['squeeze'] else "")
          + f"; lag fit {model.lag[0]} / truth {truth.lag[0]}; fit rel. errors "
          + ", ".join(f"{k} {100 * v:.0f}%" for k, v in rel.items()), flush=True)
(out / "gate.json").write_text(json.dumps(report, indent=1))
