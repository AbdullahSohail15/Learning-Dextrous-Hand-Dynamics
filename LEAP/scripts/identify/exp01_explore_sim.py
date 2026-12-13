"""LEAP experiment 01, stage 1: self-exploration and identification of simulated "unknown hands" (truth known).

Arms (per hand, run in parallel in one scene; ``leap_cube/sysid``):
  CL   closed loop: each 3 s chunk is chosen by D-optimal score under the model fitted so far, among screened candidates
  CLP  CL, with every ``--squeeze-every``-th chunk a squeeze of the cube at HOME (thumb + 1-3 fingers; Tac3D force)
  R    random free chunks, no screen
Rounds end at ``--rounds`` seconds of data (cumulative); after each round every env is refitted on all its data
(``fit.identify``; the bootstrap only after the last round). Then a held-out set (``--heldout-s``; screened random free
chunks and squeezes, the same program for every arm of a hand) is collected for scoring.

Run from LEAP/in-hand-rotation-mjlab:

  MUJOCO_GL=egl uv run --frozen python ../scripts/identify/exp01_explore_sim.py --output ../artifacts/exp01/sim/explore

Outputs (``--output``, created fresh): truth/simhand<k>.json (scoring only), model.mjb + static.npz, data/<env>.npz (all
of an env's exploration, the fit format), heldout/<env>.npz, fits/<round>s/<env>.json, report.json. Score with
``scripts/analyze/analyze_exp01_sim.py``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

import numpy as np  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--output", required=True)
p.add_argument("--hands", type=int, nargs="+", default=[0, 1, 2], help="unknown-hand seeds")
p.add_argument("--arms", nargs="+", default=["CL", "CLP", "R"], choices=["CL", "CLP", "R"])
p.add_argument("--rounds", type=float, nargs="+", default=[15, 30, 60, 120, 180], help="cumulative seconds")
p.add_argument("--candidates", type=int, default=24)
p.add_argument("--squeeze-every", type=int, default=3)
p.add_argument("--heldout-s", type=float, default=60.0)
p.add_argument("--boot", type=int, default=20)
p.add_argument("--margin", type=float, default=0.003, help="self-collision screen of free chunks, m")
p.add_argument("--squeeze-margin", type=float, default=0.001, help="finger-to-finger screen of squeeze chunks, m")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda:0")
args = p.parse_args()

out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)
(out / "truth").mkdir()
(out / "data").mkdir()
(out / "heldout").mkdir()
(out / "fits").mkdir()
(out / "args.json").write_text(json.dumps(vars(args), indent=1))

from leap_cube.servo_model import prior_model, unknown_hand  # noqa: E402
from leap_cube.sysid import fit, programs  # noqa: E402
from leap_cube.sysid.programs import CHUNK_S, DT, Designer, Screen, free_chunk, joint_ranges, make_squeeze  # noqa: E402
from leap_cube.sysid.sim_hand import SimHand  # noqa: E402

truths = {h: unknown_hand(h) for h in args.hands}
for h, m in truths.items():
    m.save(out / "truth" / f"simhand{h}.json")
envs = [(h, a) for h in args.hands for a in args.arms]
names = [f"simhand{h}_{a}" for h, a in envs]
print(f"[explore] {len(envs)} envs: {names}", flush=True)

sim = SimHand([truths[h] for h, _ in envs], device=args.device, seed=args.seed)
static = sim.static_fields()
np.savez(out / "static.npz", **static)
sim.save_model(out / "model.mjb")
mjb = out / "model.mjb"
screen = Screen(mjb, static["qpos_index"], args.margin)
screen_sq = Screen(mjb, static["qpos_index"], args.squeeze_margin)
designer = Designer(mjb, static["qpos_index"], static["dof_index"], (static["lo"], static["hi"]))
lo, hi = joint_ranges()
from in_hand_rotation_mjlab import PACKAGE_PATH  # noqa: E402
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOLD_POOL  # noqa: E402

pool = np.load(PACKAGE_PATH / HOLD_POOL)["joint_target"]  # recorded holds of the 6 cm cube at HOME (squeeze poses)
open_pose = sim.open_pose.cpu().numpy().astype(float)
rngs = [np.random.default_rng(args.seed * 1000 + 17 * k + 1) for k in range(len(envs))]
models = [prior_model() for _ in envs]
start = [open_pose.copy() for _ in envs]
logs = [[] for _ in envs]  # per env: list of chunk-batch logs (dicts of (T, ...) arrays)
seqs_terms = [[] for _ in envs]  # per env: list of (seq, terms) per batch, for the information matrix and the fit
T_CH = int(round(CHUNK_S / DT))


def as_seq(log, e):
    s = {k: v[:, e] for k, v in log.items() if k in ("cmd", "q", "qd", "cur", "pad_F", "pad_P", "kind")}
    s.update(static)
    return s


def pick_free(e, rng, F):
    """The chunk for env e: random (R) or D-optimal among screened candidates (CL, CLP)."""
    arm = envs[e][1]
    if arm == "R":
        return free_chunk(rng, start[e], lo, hi), 0
    cands = []
    for _ in range(args.candidates * 3):
        c = free_chunk(rng, start[e], lo, hi)
        if screen.ok(c, start[e]):
            cands.append(c)
        if len(cands) >= args.candidates:
            break
    if not cands:  # nothing passed: hold still for a chunk
        return np.repeat(start[e][None], T_CH, 0), 0
    rows, _ = designer.predict_rows(models[e], cands, start[e])
    scores = [Designer.score(F, r) for r in rows]
    k = int(np.argmax(scores))
    for j in range(16):
        F[j] = F[j] + rows[k][j].T @ rows[k][j]
    return cands[k], len(cands)


report = {"envs": names, "rounds": []}
t_done, chunk_idx = 0.0, 0
for r_end in args.rounds:
    n = int(round((r_end - t_done) / CHUNK_S))
    t0 = time.time()
    Fs = [programs.info_from_data([s for s, _ in seqs_terms[e]], [t for _, t in seqs_terms[e]])
          if seqs_terms[e] else [np.zeros((6, 6)) for _ in range(16)] for e in range(len(envs))]
    cmds, kinds, events, n_pass = [], [], [], []
    for k in range(n):
        C, K, EV = np.zeros((T_CH, len(envs), 16)), np.zeros((T_CH, len(envs)), np.int8), []
        for e, (h, arm) in enumerate(envs):
            rng = rngs[e]
            if arm == "CLP" and (chunk_idx + k) % args.squeeze_every == args.squeeze_every - 1:
                sq = make_squeeze(rng, open_pose, pool, screen_sq, start[e])
                c, kd, ev = sq if sq else (np.repeat(start[e][None], T_CH, 0), np.zeros(T_CH, np.int8), [])
                EV.append(ev)
            else:
                c, npass = pick_free(e, rng, Fs[e])
                kd = np.zeros(T_CH, np.int8)
                EV.append([])
                n_pass.append(npass)
            C[:, e], K[:, e] = c, kd
            start[e] = c[-1].copy()
        log = sim.run(C, K, EV, rngs[0])
        for e in range(len(envs)):
            s = as_seq(log, e)
            terms = fit.prepare([s], mjb)[0]
            seqs_terms[e].append((s, terms))
    chunk_idx += n
    t_sim = time.time() - t0
    # refit every env on all its data
    rd = out / "fits" / f"{int(r_end)}s"
    rd.mkdir()
    last = r_end == args.rounds[-1]
    row = {"seconds": r_end, "sim_and_design_s": t_sim, "screen_pass_mean": float(np.mean(n_pass)) if n_pass else None,
           "fits": {}}
    for e, name in enumerate(names):
        cat = {k: np.concatenate([s[k] for s, _ in seqs_terms[e]]) for k in seqs_terms[e][0][0]
               if np.ndim(seqs_terms[e][0][0][k]) >= 1 and len(seqs_terms[e][0][0][k]) == T_CH}
        cat.update(static)
        terms = {k: np.concatenate([t[k] for _, t in seqs_terms[e]]) for k in seqs_terms[e][0][1]}
        # chunk boundaries break the derivative: recompute qdd on the whole sequence
        cat["qdd"] = fit.accel(cat["qd"], DT)
        t1 = time.time()
        m = fit.identify([cat], mjb, name=f"{name}_{int(r_end)}s", n_boot=args.boot if last else 0, terms=[terms],
                         log=lambda *a: None)
        models[e] = m
        m.save(rd / f"{name}.json")
        row["fits"][name] = {"fit_s": time.time() - t1, "lag": m.lag[0],
                             "current_rms_mA": 1000 * float(np.mean(m.meta["fit"]["current"]["rms_A"]))}
        if last:
            np.savez_compressed(out / "data" / f"{name}.npz", **{k: v for k, v in cat.items()})
    report["rounds"].append(row)
    print(f"[explore] round to {r_end:.0f} s: sim + design {t_sim:.0f} s, fits "
          f"{sum(v['fit_s'] for v in row['fits'].values()):.0f} s", flush=True)
    t_done = r_end

# held-out: the same program for every arm of a hand
print("[explore] held-out collection", flush=True)
n = int(round(args.heldout_s / CHUNK_S))
hrng = {h: np.random.default_rng(10_000 + h) for h in args.hands}
hstart = {h: open_pose.copy() for h in args.hands}
sim.goto(sim.open_pose.expand(sim.E, -1), steps=200)
H = []
for k in range(n):
    C, K, EV = np.zeros((T_CH, len(envs), 16)), np.zeros((T_CH, len(envs)), np.int8), [[] for _ in envs]
    per_hand = {}
    for h in args.hands:
        rng = hrng[h]
        sq = make_squeeze(rng, open_pose, pool, screen_sq, hstart[h]) if k % 3 == 2 else None
        if sq:
            per_hand[h] = sq
        else:
            for _ in range(200):
                c = free_chunk(rng, hstart[h], lo, hi)
                if screen.ok(c, hstart[h]):
                    break
            per_hand[h] = (c, np.zeros(T_CH, np.int8), [])
        hstart[h] = per_hand[h][0][-1].copy()
    for e, (h, _) in enumerate(envs):
        C[:, e], K[:, e], EV[e] = per_hand[h]
    H.append(sim.run(C, K, EV, hrng[args.hands[0]]))
for e, name in enumerate(names):
    cat = {k: np.concatenate([lg[k][:, e] for lg in H]) for k in ("cmd", "q", "qd", "cur", "pad_F", "pad_P", "kind")}
    cat.update(static)
    np.savez_compressed(out / "heldout" / f"{name}.npz", **cat)
(out / "report.json").write_text(json.dumps(report, indent=1))
sim.close()
print(f"[explore] done: {out}", flush=True)
