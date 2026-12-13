"""LEAP experiment 02, hypothesis E1: score the proprioceptive estimator (``leap_cube/control/estimator.py``) against
the simulator's truth, on a rollout of ``collect_policy_sim.py``. Truth is read here only, for scoring.

The estimator gets q, qd, I (and the sample time) at every ``--every``-th physics step: 1 = 200 Hz, 4 = 50 Hz.
``--quantize`` rounds them to the XC330's register units (position 2 pi / 4096 rad, velocity 0.229 rpm, current
1 mA). ``--model`` is the servo model the estimator uses: the hand's exp 01 fit, its truth (upper bound), or
``gear_2026_10`` / the N0 prior (ablations).

Metrics (written to ``<output>/results.json``):
  torque    per joint: RMS of (estimated - true contact torque) over samples away from limits, vs the true RMS
  contact   per pad: precision / recall / F1 of the contact flag; truth positive |F| > 0.5 N, negative < 0.1 N
            (between: not scored)
  cube      once the tracker is initialised: median centre error (xy, mm); yaw over 2 s windows inside an episode:
            sum |dyaw_est - dyaw_true| / sum |dyaw_true| (E1: <= 0.20), the correlation, and the median absolute
            yaw error modulo 90 deg

  .venv/bin/python ../scripts/evaluate/eval_estimator_sim.py --rollout ../artifacts/exp02/rollouts/simhand0 \\
      --model ../artifacts/exp01/sim/explore/fits/180s/simhand0_CLP.json --output ../artifacts/exp02/estimator/simhand0_id
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

import numpy as np  # noqa: E402

from leap_cube.control.estimator import Estimator, HandDynamics  # noqa: E402
from leap_cube.servo_model import ServoModel  # noqa: E402

POS_Q, VEL_Q, CUR_Q = 2 * math.pi / 4096, 0.229 * 2 * math.pi / 60, 0.001
WINDOW_S = 2.0


def quantize(x, step):
    return np.round(x / step) * step


def run_env(job):
    rollout, model_path, e, every, quant, limit_s = job
    R = np.load(Path(rollout) / "rollout.npz")
    st = np.load(Path(rollout) / "static.npz")
    dt = float(st["dt"])
    dyn = HandDynamics(Path(rollout) / "model.mjb", st["qpos_index"], st["dof_index"], st["pad_body"])
    est = Estimator(ServoModel.load(model_path), dyn)
    q, qd, cur, ep = R["q"][:, e], R["qd"][:, e], R["cur"][:, e], R["episode"][:, e]
    if quant:
        q, qd, cur = quantize(q, POS_Q), quantize(qd, VEL_Q), quantize(cur, CUR_Q)
    rows = np.arange(0, len(q) if limit_s is None else min(len(q), int(limit_s / dt)), every)
    out = {k: [] for k in ("row", "tau", "hw", "contact", "fn", "xy", "yaw", "ok")}
    last_ep = None
    for t in rows:
        if ep[t] != last_ep:
            est.reset()
            last_ep = ep[t]
        s = est.update(t * dt, q[t], qd[t], cur[t])
        if s is None:
            continue
        out["row"].append(t)
        out["tau"].append(s["tau"])
        out["hw"].append(s["hw"])
        out["contact"].append(s["contact"])
        out["fn"].append(s["fn"])
        out["xy"].append(s["cube_xy"])
        out["yaw"].append(s["yaw"])
        out["ok"].append(s["cube_ok"])
    return e, {k: np.asarray(v) for k, v in out.items()}


def score(R, res, dt):
    tau_err, tau_sig, conf, xy_err, yaw_abs, w_est, w_true = [], [], np.zeros((4, 3)), [], [], [], []
    for e, o in res.items():
        r = o["row"]
        if not len(r):
            continue
        tt = R["tau_contact"][r, e]
        ok_t = np.isfinite(o["hw"]) & ~R["at_limit"][r, e]
        tau_err.append(np.where(ok_t, o["tau"] - tt, np.nan))
        tau_sig.append(np.where(ok_t, tt, np.nan))
        Fm = np.linalg.norm(R["pad_F"][r, e], axis=-1)  # (n, 4)
        pos, neg = Fm > 0.5, Fm < 0.1
        c = o["contact"].astype(bool)
        conf[:, 0] += (c & pos).sum(0)  # TP
        conf[:, 1] += (c & neg).sum(0)  # FP
        conf[:, 2] += (~c & pos).sum(0)  # FN
        ok = o["ok"].astype(bool)
        cp = R["cube_pos"][r, e]
        qt = R["cube_quat"][r, e]
        yaw_t = 2 * np.arctan2(qt[:, 3], qt[:, 0])
        xy_err.append(np.linalg.norm(o["xy"][ok] - cp[ok, :2], axis=1))
        d = (o["yaw"][ok] - yaw_t[ok] + math.pi / 4) % (math.pi / 2) - math.pi / 4
        yaw_abs.append(np.abs(d))
        # 2 s windows inside an episode, tracker initialised throughout
        ep = R["episode"][r, e]
        W = int(round(WINDOW_S / (dt * max(1, int(np.median(np.diff(r))) if len(r) > 1 else 1))))
        yt = np.unwrap(yaw_t)
        for a in range(0, len(r) - W, W):
            b = a + W
            if ep[a] != ep[b] or not ok[a:b + 1].all():
                continue
            w_est.append(o["yaw"][b] - o["yaw"][a])
            w_true.append(yt[b] - yt[a])
    te, ts = np.concatenate(tau_err), np.concatenate(tau_sig)
    tp, fp, fn = conf[:, 0], conf[:, 1], conf[:, 2]
    prec, rec = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    w_est, w_true = np.asarray(w_est), np.asarray(w_true)
    xy = np.concatenate(xy_err) if xy_err else np.zeros(0)
    ya = np.concatenate(yaw_abs) if yaw_abs else np.zeros(0)
    return {
        "torque": {"rms_err_Nm": np.sqrt(np.nanmean(te ** 2, 0)).tolist(), "rms_true_Nm": np.sqrt(np.nanmean(ts ** 2, 0)).tolist(),
                   "rel_err_all": float(np.sqrt(np.nanmean(te ** 2)) / np.sqrt(np.nanmean(ts ** 2)))},
        "contact": {"precision": prec.tolist(), "recall": rec.tolist(),
                    "f1": (2 * prec * rec / np.maximum(prec + rec, 1e-9)).tolist(), "tp_fp_fn": conf.tolist()},
        "cube": {"tracked_share": float(np.mean(np.concatenate([o["ok"] for o in res.values() if len(o["ok"])]))),
                 "centre_err_median_mm": float(1000 * np.median(xy)) if len(xy) else None,
                 "yaw_err_mod90_median_deg": float(np.degrees(np.median(ya))) if len(ya) else None,
                 "windows": int(len(w_true)),
                 "yaw_window_rel_err": float(np.abs(w_est - w_true).sum() / max(np.abs(w_true).sum(), 1e-9)) if len(w_true) else None,
                 "yaw_window_corr": float(np.corrcoef(w_est, w_true)[0, 1]) if len(w_true) > 2 else None,
                 "yaw_true_mean_rate": float(w_true.mean() / WINDOW_S) if len(w_true) else None,
                 "yaw_est_mean_rate": float(w_est.mean() / WINDOW_S) if len(w_true) else None},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollout", required=True)
    p.add_argument("--model", required=True, help="the estimator's ServoModel JSON")
    p.add_argument("--every", type=int, default=1, help="use every k-th physics step (1 = 200 Hz)")
    p.add_argument("--quantize", action="store_true", help="XC330 register units")
    p.add_argument("--envs", type=int, nargs="*", default=None)
    p.add_argument("--seconds", type=float, default=None, help="score only the first seconds of each env")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    R = dict(np.load(Path(a.rollout) / "rollout.npz"))
    dt = float(np.load(Path(a.rollout) / "static.npz")["dt"])
    envs = a.envs if a.envs else list(range(R["q"].shape[1]))
    jobs = [(a.rollout, a.model, e, a.every, a.quantize, a.seconds) for e in envs]
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(run_env, jobs))
    s = score(R, res, dt * 1)
    s["args"] = vars(a)
    (out / "results.json").write_text(json.dumps(s, indent=1))
    c, k = s["cube"], s["contact"]
    print(f"[E1] torque rel err {s['torque']['rel_err_all']:.2f}; contact F1 {np.round(k['f1'], 2).tolist()}; cube tracked "
          f"{100 * c['tracked_share']:.0f}%, centre {c['centre_err_median_mm']} mm, yaw mod 90 {c['yaw_err_mod90_median_deg']} deg, "
          f"2 s windows {c['windows']}: rel err {c['yaw_window_rel_err']}, corr {c['yaw_window_corr']}, "
          f"rate true {c['yaw_true_mean_rate']} est {c['yaw_est_mean_rate']} rad/s")


if __name__ == "__main__":
    main()
