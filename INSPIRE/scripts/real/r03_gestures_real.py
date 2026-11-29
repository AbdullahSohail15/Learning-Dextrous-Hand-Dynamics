"""Experiment 05 stage R2: gesture benchmark (exp 03) on the real Inspire hand, CEM-MPC on the identified model vs direct commands.

Tasks (one at a time on the hand, 4 s each at 20 Hz):
  standard: 12 library goals x 3 starts (2 other library gestures + 1 random contact-free pose)            -> 36 tasks
  crossing: library pairs whose straight servo-space line penetrates > 0.5 mm + random contact-free starts
            whose straight line to a library goal penetrates > 2 mm, 12 in total                          -> 12 tasks
Controllers (--runs), same tasks for every controller (paired):
  direct        servo command = goal
  cem           CEM-MPC (exp 03: 64 x 3, 0.6 s horizon, re-solved every 3 steps) on the delay-aware model (R1 ext fit, '+delay':
                ~87 ms command delay; the in-flight commands are part of the state, inspire_dynamics/control_ext.py)
  cem_nodelay   the same CEM on the exp-02 model fitted to the same data (REG, no delay)
Reset before each task: the hand moves to the start pose stage by stage (open thumb pitch + fingers, then thumb yaw, then thumb pitch,
then fingers, or another order), choosing the first order whose sampled straight segments are hull-free.
Metrics (as exp 03, measured on the hand): success = final 6-servo RMSE < 2 deg; time to 2 deg; contact = fraction of steps whose
measured pose penetrates the hulls; peak tared force; planning ms; loop period.
Output: <output>/<run>/{results.json, traces.npz}.

Usage (VM): python scripts/real/r03_gestures_real.py --at-bench --run artifacts/exp05/r1_explore/<run> [--task-set standard]
"""
import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import control as C, control_ext as CX, servo_model_ext as se
from inspire_dynamics.real_hand import RealHand, HandFaultError, ServoMap, DEFAULT_MAP, CONTROL_DT

ap = argparse.ArgumentParser()
ap.add_argument("--at-bench", action="store_true"); ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--run", required=True, help="R1 run dir (fits.pt and ext_fit/fits_ext.pt)")
ap.add_argument("--runs", default="cem,cem_nodelay,direct"); ap.add_argument("--task-set", default="standard", choices=["standard", "crossing"])
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--seconds", type=float, default=4.0); ap.add_argument("--replan", type=int, default=3)
ap.add_argument("--sigma", type=int, default=500); ap.add_argument("--force-set", type=int, default=500); ap.add_argument("--abort-g", type=float, default=450.0)
ap.add_argument("--joint-tol", type=float, default=2.0); ap.add_argument("--max-tasks", type=int, default=0)
ap.add_argument("--thumb-margin-mm", type=float, default=8.0, help="real thumb reaches >= 4.2 mm past the hulls (R1, 28 Nov)")
ap.add_argument("--max-contacts", type=int, default=4)
ap.add_argument("--servo-map", default=str(DEFAULT_MAP)); ap.add_argument("--output", default=str(ROOT / "artifacts/exp05/r2_gestures"))
args = ap.parse_args()
if not args.at_bench:
    sys.exit("refusing to move the hand without --at-bench (operator at the E-stop)")
torch.set_num_threads(4)
out = Path(args.output) / (time.strftime("%Y%m%d_%H%M%S") + f"_{args.task_set}"); out.mkdir(parents=True, exist_ok=False)
fake = None
if args.fake:
    from inspire_rh56e2_driver.fake_hand import FakeHand
    fake = FakeHand(1).start(); args.port = fake.port

kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), args.servo_map); plo, phi = smap.p_limits()
lo = torch.maximum(kin.lo, torch.tensor(plo, dtype=torch.float32)); hi = torch.minimum(kin.hi, torch.tensor(phi, dtype=torch.float32))
lod, hid = lo / C.D2R, hi / C.D2R
F = torch.load(Path(args.run) / "fits.pt", weights_only=False); FX = torch.load(Path(args.run) / "ext_fit/fits_ext.pt", weights_only=False)
TH_REG = F["fits"]["REG"][-1]["theta"]; XD = FX["+delay"]
print(f"models: REG (no delay) and +delay (delay {float(XD['delay'][0]) * 1000:.0f} ms)", flush=True)
LIB = json.load(open(ROOT / "assets/inspire_hand/gesture_library.json"))["gestures"]; GN = list(LIB)
FINGER_LINKS = {l for f in ("index", "middle", "ring", "pinky") for l in (f"{f}_proximal", f"{f}_intermediate")}
THUMB_PAIR = torch.tensor([a.startswith("thumb") and b in FINGER_LINKS for a, b in kin.pairs])
TM = args.thumb_margin_mm / 1000


def pen(a):
    """Penetration with the real-hand thumb margin: thumb-finger pairs count as penetrating below TM clearance."""
    d = kin.depth(torch.tensor(np.atleast_2d(a), dtype=torch.float32)) + THUMB_PAIR.float() * TM
    return float(d.clamp_min(0).max())


def thumb_clear(a):
    return float(-kin.depth(torch.tensor(np.atleast_2d(a), dtype=torch.float32))[:, THUMB_PAIR].max())


def real_safe(a):
    """Scale the thumb (yaw, pitch) back toward open until the thumb-finger hull clearance is >= TM (fingers unchanged)."""
    a = np.clip(np.asarray(a, float), lo.numpy(), hi.numpy())
    for sc in np.linspace(1.0, 0.0, 41):
        b = a.copy(); b[:2] = a[:2] * sc
        if thumb_clear(b) >= TM: return b, float(sc)
    return a, None


goal_of, adapted = {}, {}
for g in GN:
    goal_of[g], sc = real_safe(LIB[g]["a"])
    if sc is not None and sc < 1.0: adapted[g] = round(sc, 3)
print(f"real-hand gesture set: thumb scaled back for {adapted} (thumb margin {args.thumb_margin_mm:.0f} mm)", flush=True)


def line_pen(a, b, n=None, margin=True):
    n = n or int(max(2, np.abs(b - a).max() / np.radians(1.0)))
    L = a + np.linspace(0, 1, n)[:, None] * (b - a)
    return pen(L) if margin else float(kin.penetration(torch.tensor(L, dtype=torch.float32)).max())


rng = np.random.default_rng(700 + args.seed)


def random_free():
    while True:
        a = rng.uniform(lo.numpy(), hi.numpy())
        if -float(kin.depth(torch.tensor(a, dtype=torch.float32)[None]).amax()) >= 0.002 and thumb_clear(a) >= TM:
            return a


tasks = []
if args.task_set == "standard":
    for g in GN:
        for o in rng.choice([o for o in GN if o != g], 2, replace=False):
            tasks.append(dict(goal=g, start=str(o), s=goal_of[str(o)], g=goal_of[g]))
        tasks.append(dict(goal=g, start="random", s=random_free(), g=goal_of[g]))
else:
    for a_, b_ in itertools.permutations(GN, 2):
        if line_pen(goal_of[a_], goal_of[b_], margin=False) > 5e-4:
            tasks.append(dict(goal=b_, start=a_, s=goal_of[a_], g=goal_of[b_]))
    while len(tasks) < 12:
        s = random_free(); g = GN[int(rng.integers(len(GN)))]
        if line_pen(s, goal_of[g], margin=False) > 2e-3:
            tasks.append(dict(goal=g, start="random_crossing", s=s, g=goal_of[g]))
if args.max_tasks:
    tasks = tasks[:args.max_tasks]
print(f"{len(tasks)} tasks ({args.task_set}); controllers {args.runs}", flush=True)

STAGES = [("pitch_fingers_open", [1, 2, 3, 4, 5], "zero"), ("yaw", [0], "target"), ("pitch", [1], "target"), ("fingers", [2, 3, 4, 5], "target")]


def reset_plan(cur, tgt):
    """Waypoints from cur to tgt through stages; tries stage orders until every straight segment is hull-free."""
    orders = [[0, 1, 2, 3], [0, 3, 1, 2], [0, 1, 3, 2], [0, 2, 3, 1]]
    for order in orders:
        wps = [cur.copy()]; ok = True
        for si in order:
            _, idx, mode = STAGES[si]; w = wps[-1].copy()
            w[idx] = np.minimum(w[idx], 0.0) if mode == "zero" else tgt[idx]
            w[idx] = np.maximum(w[idx], lo.numpy()[idx])
            if line_pen(wps[-1], w) > 5e-4: ok = False; break
            wps.append(w)
        if ok:
            return wps[1:]
    return None


class ContactStop(Exception):
    def __init__(self, force, p): super().__init__(f"{force:.0f} g"); self.force, self.p = force, p


def run_direct_to(H, target, max_s=4.0, tol_deg=1.5):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_s:
        p, f = H.advance(target)
        if np.abs(f).max() > args.abort_g:
            fm = float(np.abs(f).max()); p, _ = H.retreat(); raise ContactStop(fm, p)
        if np.degrees(np.abs(p - target)).max() < tol_deg:
            return p
    return p


results = {}; traces = {}; status = "complete"
try:
    with RealHand(args.port, sigma=args.sigma, force_set=args.force_set, servo_map=args.servo_map, hi=kin.hi.numpy(), log=print) as H:
        p = H.arm()
        n_contacts = 0
        for ti, task in enumerate(tasks):
            for name in args.runs.split(","):
                wps = reset_plan(p, task["s"])
                if wps is None:
                    print(f"task {ti}: no margin-free reset path to the start, skipped", flush=True); break
                try:
                    for w in wps: p = run_direct_to(H, w)
                except ContactStop as c:
                    n_contacts += 1; p = c.p
                    results.setdefault(name, []).append(dict(task=ti, goal=task["goal"], start=task["start"], success=False, final_rmse=None,
                                                             contact_abort="reset", force_g=c.force))
                    print(f"task {ti:2d} {name}: CONTACT during reset ({c.force:.0f} g) -> retreated, task failed", flush=True)
                    if n_contacts >= args.max_contacts: raise HandFaultError(f"{n_contacts} contacts")
                    continue
                for _ in range(6): p, _ = H.advance(task["s"])          # settle 0.3 s at the start
                delay_model = name == "cem"
                if name == "cem":
                    f_model = CX.ModelStepExt(XD["theta"], XD["delay"], lo, hi, XD["switches"]); ctl = CX.CEM(f_model, lod, hid, seed=args.seed + ti)
                elif name == "cem_nodelay":
                    f_model = C.ModelStep(TH_REG, lo, hi); ctl = C.CEM(f_model, lod, hid, seed=args.seed + ti)
                else:
                    ctl = None
                goal = torch.tensor(task["g"] / C.D2R, dtype=torch.float32)[None]
                pd = torch.tensor(p / C.D2R, dtype=torch.float32)
                hist = [pd.clone() for _ in range(se.KD)]                       # commands in flight: the hand was holding p
                state = lambda pd, vd: torch.cat([pd, vd] + (hist[-se.KD:] if delay_model else []))[None]
                x = state(pd, torch.zeros(6)); prev = pd[None].clone()
                Pm, Fm, U, plan_ms = [], [], [], []; queue = None; steps = int(args.seconds / CONTROL_DT); cmd = goal; aborted = None
                for k in range(steps):
                    if ctl is not None:
                        if k % args.replan == 0:
                            t0 = time.perf_counter(); queue = ctl.plan(x, prev, goal); plan_ms.append((time.perf_counter() - t0) * 1000)
                        cmd = queue[:, k % args.replan]
                    a = (cmd[0] * C.D2R).numpy()
                    pm, f = H.advance(a)
                    pn = torch.tensor(pm / C.D2R, dtype=torch.float32)
                    hist.append(cmd[0].clone()); x = state(pn, (pn - x[0, :6]) / CONTROL_DT); prev = cmd
                    Pm.append(pm); Fm.append(f); U.append(a)
                    if np.abs(f).max() > args.abort_g:
                        aborted = float(np.abs(f).max()); break
                if aborted is not None:
                    p, _ = H.retreat(); n_contacts += 1
                    results.setdefault(name, []).append(dict(task=ti, goal=task["goal"], start=task["start"], success=False, final_rmse=None,
                                                             contact_abort="episode", force_g=aborted, steps=len(Pm)))
                    print(f"task {ti:2d} {task['start']:>16s} -> {task['goal']:<12s} {name:7s}: CONTACT ({aborted:.0f} g) -> retreated, failed", flush=True)
                    if n_contacts >= args.max_contacts: raise HandFaultError(f"{n_contacts} contacts")
                    continue
                Pm.append(H.read_p()); Pm = np.array(Pm); p = Pm[-1]
                err = np.degrees(np.sqrt(((Pm - task["g"]) ** 2).mean(1)))
                ok = err < args.joint_tol
                contact = kin.penetration(torch.tensor(Pm, dtype=torch.float32))
                r = dict(task=ti, goal=task["goal"], start=task["start"], final_rmse=float(err[-1]), success=bool(err[-1] < args.joint_tol),
                         time_to_tol=float(np.argmax(ok) * CONTROL_DT) if ok.any() else None, contact_frac=float((contact > 0).mean()),
                         max_pen_mm=float(contact.max() * 1000), peak_force_g=float(np.abs(np.array(Fm)).max()),
                         plan_ms_median=float(np.median(plan_ms)) if plan_ms else 0.0, plan_ms_max=float(np.max(plan_ms)) if plan_ms else 0.0)
                results.setdefault(name, []).append(r); traces[f"{name}__{ti}"] = np.concatenate([Pm[:-1], np.array(U)], 1)
                print(f"task {ti:2d} {task['start']:>16s} -> {task['goal']:<12s} {name:7s}: rmse {r['final_rmse']:5.2f} deg "
                      f"{'OK ' if r['success'] else 'FAIL'} t={r['time_to_tol']} contact {r['contact_frac']*100:4.1f}% "
                      f"force {r['peak_force_g']:4.0f} g plan {r['plan_ms_median']:.0f} ms", flush=True)
                json.dump(dict(args=vars(args), results=results), open(out / "results.json", "w"), indent=1)
        timing = H.timing_report()
except HandFaultError as exc:
    status = f"stopped: {exc}"; timing = {}; print("STOPPED:", exc, flush=True)
finally:
    if fake: fake.stop()

summary = {}
for name, rs in results.items():
    ok = [r for r in rs if r.get("contact_abort") is None]
    t = [r["time_to_tol"] for r in ok if r["time_to_tol"] is not None]
    summary[name] = dict(tasks=len(rs), success=float(np.mean([r["success"] for r in rs])), contact_aborts=len(rs) - len(ok),
                         rmse_mean=float(np.mean([r["final_rmse"] for r in ok])) if ok else None,
                         contact_frac=float(np.mean([r["contact_frac"] for r in ok])) if ok else None,
                         peak_force_g_median=float(np.median([r["peak_force_g"] for r in ok])) if ok else None,
                         time_to_tol_median=float(np.median(t)) if t else None,
                         plan_ms_median=float(np.median([r["plan_ms_median"] for r in ok])) if ok else None)
json.dump(dict(args=vars(args), status=status, adapted_gestures=adapted, summary=summary, timing=timing, results=results), open(out / "results.json", "w"), indent=1)
np.savez_compressed(out / "traces.npz", **traces)
print(json.dumps(summary, indent=1)); print("R2_COMPLETE" if status == "complete" else "R2_STOPPED", out)
