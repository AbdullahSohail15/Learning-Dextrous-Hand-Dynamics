# Based on INSPIRE/scripts/real/r02_explore_real.py in this repository.
# The right-hand workflow adds the optional clearance-checked opening recovery.
"""Experiment 05 stage R1: closed-loop self-exploration and servo-model fit on the real Inspire hand (exp 02 arm CL, on hardware).

Rounds of 3 s chunks (default 5, 5, 10, 20, 20 chunks = 15, 15, 30, 60, 60 s). Each round is designed with the model fitted so far
(inspire_dynamics.explore.design_round: greedy D-optimal over 48 candidates per chunk, screened so every checked link pair stays >= 2 mm
apart along the predicted trajectory), run on the hand at 20 Hz, then both fits are refreshed on all data so far:
  CL   plain fit, warm start (exp 02)            REG  MAP fit with the N0 prior (exp 04b), warm start
The hand holds its last target while the next round is designed; windows spanning that pause are masked. Contact windows are masked:
hull penetration of the measured pose > 0.5 mm OR any tared servo force > --contact-g. A force above --abort-g holds the hand and stops.
After the rounds: a held-out random program (--test-chunks x 3 s, screened under the current REG fit). Evaluation: 0.6 s open-loop window
error (exp 02 metric) on the held-out program for N0, CL and REG after each round.
N0 for the real hand: spec K, D, armature and torque cap (as sim), link inertia from exp 02 gate, v_max from sigma via the manual
(sigma = 1000 -> full stroke in 0.6 s): v_max_i = sigma / 0.6 / 1000 * (servo span in rad).
Output: <output>/<run>/{explore.npz, fits.pt (exp-02 format: fits[arm][round]['theta'] (1, 6, 7)), report.json}.

Usage (VM): python scripts/real/r02_explore_real.py --at-bench [--fake]
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "INSPIRE"
sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics import servo_model as sm, explore as ex
from inspire_dynamics.real_hand import RealHand, HandFaultError, spec_params, ServoMap, DEFAULT_MAP, CONTROL_DT
from inspire_dynamics.gestures_real import RealGestures

ap = argparse.ArgumentParser()
ap.add_argument("--at-bench", action="store_true", help="required: an operator is at the E-stop")
ap.add_argument("--port", default="/dev/ttyUSB0"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--fake-contact-raw", type=int, default=None, help="test only: the simulated middle finger meets an obstacle at this raw angle")
ap.add_argument("--servo-map", default=str(DEFAULT_MAP))
ap.add_argument("--sigma", type=int, default=300); ap.add_argument("--force-set", type=int, default=500)
ap.add_argument("--rounds", default="5,5,10,20,20"); ap.add_argument("--test-chunks", type=int, default=20)
ap.add_argument("--iters", type=int, default=400); ap.add_argument("--prior-weight", type=float, default=1e-3)
ap.add_argument("--contact-g", type=float, default=200.0); ap.add_argument("--abort-g", type=float, default=350.0)
ap.add_argument("--max-contacts", type=int, default=3); ap.add_argument("--margin-step-mm", type=float, default=3.0)
ap.add_argument("--margin-mm", type=float, default=2.0, help="all link pairs (exp 02)")
ap.add_argument("--thumb-margin-mm", type=float, default=8.0, help="thumb-finger pairs (real thumb reached 4.2 mm past the hull model, 28 Nov)"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--output", default=str(ROOT / "artifacts/exp05/r1_explore"))
ap.add_argument("--recover-open", action="store_true",
                help="Return to a clearance-checked open pose when the next program cannot start safely")
args = ap.parse_args()
if not args.at_bench:
    sys.exit("refusing to move the hand without --at-bench (operator at the E-stop)")
torch.set_num_threads(4); dev = "cpu"
out = Path(args.output) / time.strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=False)
fake = None
if args.fake:
    from inspire_rh56e2_driver.fake_hand import FakeHand
    fake = FakeHand(1).start(); args.port = fake.port
    if args.fake_contact_raw is not None:
        fake.object = {"contact": [None, None, args.fake_contact_raw, None, None, None], "tactile": False}

kin = InspireKin(dev); smap = ServoMap(kin.hi.numpy(), args.servo_map)
plo, phi = smap.p_limits()
lo = torch.maximum(kin.lo, torch.tensor(plo, dtype=torch.float32)); hi = torch.minimum(kin.hi, torch.tensor(phi, dtype=torch.float32))
print(f"servo map: {smap.source}\nmodel range deg lo {np.degrees(lo.numpy()).round(1)} hi {np.degrees(hi.numpy()).round(1)}", flush=True)

gate = json.load(open(ROOT / "artifacts/exp02/gate/gate.json")); m_link = torch.tensor(gate["Mbar_diag_mean"], dtype=torch.float32)
spec = spec_params()
span = torch.tensor(smap.hi * 1000.0 / np.abs(smap.r_open - smap.r_closed), dtype=torch.float32)        # rad per 1000 raw
vmax_N0 = args.sigma / 0.6 / 1000.0 * span
th_N0 = sm.pack(spec["K"], spec["D"], m_link + spec["armature"], vmax_N0, spec["effort"])[None]          # (1, 6, 7)
sig = torch.tensor([math.log(1.5)] * 3 + [math.log(3.0), math.log(1.5), 5.0, 5.0])
print("N0 v_max deg/s", np.degrees(vmax_N0.numpy()).round(1), flush=True)

rounds = [int(x) for x in args.rounds.split(",")]; NCH = sum(rounds)
T_total = NCH * ex.CHUNK + args.test_chunks * ex.CHUNK
P = np.zeros((T_total + 1, 6), np.float32); A = np.zeros((T_total, 6), np.float32); Fz = np.zeros((T_total + 1, 6), np.float32)
pause = np.zeros(T_total + 1, bool)              # True at the first step after a pause (design / fit): no window may span it
rng = np.random.default_rng(args.seed)
fits = dict(CL=[], REG=[]); th = dict(CL=th_N0.clone(), REG=th_N0.clone()); design_stats = []; log_rounds = []


def valid_mask(T):
    p = torch.tensor(P[:T + 1]); pen = kin.penetration(p)
    contact = (pen > 5e-4) | (np.abs(Fz[:T + 1]).max(1) > args.contact_g)
    v = ~contact
    v[pause[:T + 1]] = False                     # p[s-1] before a pause is not the state the window started from
    return torch.tensor(v), float(contact.mean())


def data(T0, T1):
    """Fit windows from the data in steps [T0, T1] (all exploration rounds: T0 = 0)."""
    p = torch.tensor(P[:T1 + 1]); a = torch.tensor(A[:T1]); a = torch.cat([a, a[-1:]])
    v, cf = valid_mask(T1)
    if T0 > 0: v[:T0 + 1] = False
    s = sm.windows(p, a, v); return sm.gather(p, a, s), cf


class ContactAbort(Exception):
    def __init__(self, t, f):
        super().__init__(f"force {np.abs(f).max():.0f} g at step {t}"); self.t, self.f = t, f


def run_program(H, prog, t0):
    """Execute targets prog (n, 6) from step t0; returns the step after the last one. A force above --abort-g raises ContactAbort
    (the caller retreats, logs the contact and re-designs)."""
    for k, a in enumerate(prog):
        t = t0 + k
        p, f = H.advance(a)
        P[t], A[t], Fz[t] = p, a, f
        if not H.last_step_ok:
            pause[t] = True; pause[t + 1] = True          # no fit window may use a step whose reading was missed
        if np.abs(f).max() > args.abort_g:
            raise ContactAbort(t, f)
    t = t0 + len(prog)
    P[t] = H.read_p(); return t


contacts = []; margin = args.margin_mm / 1000; thumb_margin = args.thumb_margin_mm / 1000
FINGER_LINKS = {l for f in ("index", "middle", "ring", "pinky") for l in (f"{f}_proximal", f"{f}_intermediate")}
THUMB_PAIR = torch.tensor([a.startswith("thumb") and b in FINGER_LINKS for a, b in kin.pairs])


class MarginKin:
    """kin whose depth() is shifted per pair so that 'clearance >= margin' means >= thumb_margin on thumb-finger pairs."""
    def __init__(self, k): self.k = k
    def depth(self, a, rows=2048): return self.k.depth(a, rows) + THUMB_PAIR.float() * (thumb_margin - margin)
    def penetration(self, a): return self.k.penetration(a)


def design_safe(th_design, p0, F0, n, margin_):
    """explore.design_round, but a chunk with no candidate passing the screen becomes 'hold the current pose' (never the least-bad)."""
    mk = MarginKin(kin); prog = []; p, v = p0.clone(), torch.zeros(6); F = F0.clone(); start = p0.numpy(); rejected = holds = 0
    for _ in range(n):
        Ac = torch.tensor(ex.gen_chunks(rng, lo.numpy(), hi.numpy(), 48, start), dtype=torch.float32)
        ok, _ = ex.screen(mk, th_design, p.expand(48, 6), v.expand(48, 6), Ac, lo, hi, margin_)
        rejected += int((~ok).sum())
        if not ok.any():
            prog.append(p[None].expand(ex.CHUNK, 6).clone()); holds += 1; v = torch.zeros(6); continue
        sc, Fc = sm.info_gain(th_design, p.expand(48, 6), v.expand(48, 6), Ac, lo, hi, F)
        b = int(torch.where(ok, sc, torch.full_like(sc, -1e30)).argmax())
        prog.append(Ac[b]); F = Fc[b]; start = Ac[b, -1].numpy()
        Pp, vn = sm.rollout(th_design, p[None, None], v[None, None], Ac[b][None, None], lo, hi); p, v = Pp[0, 0, -1], vn[0, 0]
    return torch.cat(prog).numpy(), dict(rejected=rejected, candidates=48 * n, holds=holds)


def explore_round(H, th_design, t0, nch):
    """Design + run nch chunks from step t0; on a contact: retreat, widen the margin, re-design the remaining chunks. Returns t1."""
    global thumb_margin
    left = nch
    while left > 0:
        p0 = torch.tensor(P[t0]); F0 = torch.zeros(6, 7, 7)
        if t0 > 0:
            (dp, dv, dA, _), _ = data(0, t0)
            if dp.shape[0]: F0 = sm.window_info(th_design, dp[::3], dv[::3], dA[::3], lo, hi)
        tic = time.time()
        prog, st = design_safe(th_design, p0, F0, left, margin)
        design_stats.append(dict(t0=int(t0), chunks=left, seconds=time.time() - tic, rejected=st["rejected"], candidates=st["candidates"], holds=st["holds"], thumb_margin_mm=thumb_margin * 1000))
        print(f"  designed {left} chunks in {time.time() - tic:.1f} s, margins {margin * 1000:.0f}/{thumb_margin * 1000:.0f} mm "
              f"({st['rejected']}/{st['candidates']} rejected, {st['holds']} hold chunks)", flush=True)
        pause[t0] = t0 > 0
        try:
            return run_program(H, prog, t0)
        except ContactAbort as c:
            p_c = P[c.t].copy()
            pen = float(-kin.depth(torch.tensor(p_c)[None]).amax())
            print(f"  CONTACT at step {c.t}: force {c.f.round(0)} g, pose {np.degrees(p_c).round(1)} deg, model clearance {pen * 1000:.1f} mm", flush=True)
            p_r, f_r = H.retreat()
            contacts.append(dict(step=int(c.t), pose_deg=np.degrees(p_c).round(2).tolist(), force_g=c.f.round(1).tolist(),
                                 model_clearance_mm=round(pen * 1000, 2), thumb_margin_mm=thumb_margin * 1000, force_after_retreat=f_r.round(1).tolist()))
            if np.abs(f_r).max() > args.abort_g:
                raise HandFaultError(f"still {np.abs(f_r).max():.0f} g after retreat")
            if len(contacts) >= args.max_contacts:
                raise HandFaultError(f"{len(contacts)} contacts: stopping exploration")
            done = (c.t - t0) // ex.CHUNK
            left -= done + 1
            t0 = c.t + 1; P[t0] = p_r; Fz[t0] = 0
            thumb_margin += args.margin_step_mm / 1000
    return t0


def recover_if_needed(hand, index):
    """Keep recovery moves outside the logged dynamics windows."""
    if not args.recover_open:
        return
    current = hand.read_p()
    geometry = RealGestures(kin, lo.numpy(), hi.numpy(), thumb_margin)
    if geometry.thumb_clear(current) >= thumb_margin and geometry.pen(current) == 0:
        return
    waypoints = geometry.path(current, geometry.goal["open"])
    if not waypoints:
        raise HandFaultError("no clearance-checked path to open for the next program")
    print("Returning to open before designing the next program", flush=True)
    for target in waypoints:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            position, force = hand.advance(target)
            if not hand.last_step_ok:
                raise HandFaultError("missed serial reply during recovery")
            if np.abs(force).max() > args.abort_g:
                hand.retreat()
                raise HandFaultError("contact during recovery to open")
            if np.degrees(np.abs(position - target)).max() < 1.5:
                break
        else:
            raise HandFaultError("recovery to open timed out")
    P[index] = hand.hold()
    pause[index] = True
    if geometry.thumb_clear(P[index]) < thumb_margin:
        raise HandFaultError("open recovery did not restore clearance")


status = "complete"; t0 = 0
try:
    with RealHand(args.port, sigma=args.sigma, force_set=args.force_set, servo_map=args.servo_map, hi=kin.hi.numpy(), log=print) as H:
        P[0] = H.arm(); Fz[0] = 0
        for r, nch in enumerate(rounds):
            print(f"round {r}: {nch} chunks", flush=True)
            recover_if_needed(H, t0)
            t1 = explore_round(H, th["CL"], t0, nch)
            H.hold()
            tic = time.time()
            (d, cf) = data(0, t1)
            th["CL"], lc = sm.fit(th["CL"], [d], lo, hi, iters=args.iters, seed=r)
            th["REG"], lr = sm.fit(th["REG"], [d], lo, hi, iters=args.iters, seed=r, prior=th_N0, prior_sigma=sig, prior_weight=args.prior_weight)
            for a_, l_ in (("CL", lc), ("REG", lr)):
                fits[a_].append(dict(seconds=t1 * CONTROL_DT, theta=th[a_].clone(), loss=l_.tolist(), contact_frac=cf, windows=int(d[0].shape[0])))
            vm = np.degrees(sm.unpack(th["REG"])["vmax"][0].numpy()).round(1)
            log_rounds.append(dict(round=r, explored_s=t1 * CONTROL_DT, fit_s=time.time() - tic, contact_frac=cf, windows=int(d[0].shape[0]), vmax_REG_deg_s=vm.tolist()))
            print(f"round {r}: {t1 * CONTROL_DT:.0f} s explored, contact {cf * 100:.1f}%, {d[0].shape[0]} windows, fit {time.time() - tic:.1f} s, "
                  f"loss CL {float(lc[0]):.3f} REG {float(lr[0]):.3f}, v_max REG {vm} deg/s", flush=True)
            t0 = t1
        # held-out test program: random chunks screened under the current REG fit
        recover_if_needed(H, t0)
        T_explore = t0; chunks = []; p_c = torch.tensor(P[t0]); start = P[t0]
        attempts_left = 40 * args.test_chunks
        while len(chunks) < args.test_chunks:
            if attempts_left == 0:
                raise HandFaultError("could not design a complete clearance-screened validation program")
            attempts_left -= 1
            c = torch.tensor(ex.gen_chunks(rng, lo.numpy(), hi.numpy(), 16, start), dtype=torch.float32)
            ok, _ = ex.screen(MarginKin(kin), th["REG"], p_c.expand(16, 6), torch.zeros(16, 6), c, lo, hi, margin)
            if ok.any():
                b = int(ok.float().argmax()); chunks.append(c[b].numpy()); start = c[b, -1].numpy()
                Pp, _ = sm.rollout(th["REG"], p_c[None, None], torch.zeros(1, 1, 6), c[b][None, None], lo, hi); p_c = Pp[0, 0, -1]
        pause[t0] = True
        print(f"test program: {args.test_chunks * 3} s", flush=True)
        try:
            t_end = run_program(H, np.concatenate(chunks), t0)
        except ContactAbort as c:
            H.retreat(); contacts.append(dict(step=int(c.t), pose_deg=np.degrees(P[c.t]).round(2).tolist(), force_g=c.f.round(1).tolist(), during="test"))
            t_end = c.t - 12                                     # evaluate on the part before the contact
        timing = H.timing_report()
except (HandFaultError, KeyboardInterrupt) as exc:
    status = f"stopped: {exc}"; print("STOPPED:", exc, flush=True); timing = {}; t_end = None
finally:
    if fake: fake.stop()

np.savez(out / "explore.npz", P=P, A=A, F=Fz, pause=pause, rounds=np.array(rounds), lo=lo.numpy(), hi=hi.numpy())
torch.save(dict(fits=fits, th_N0=th_N0[0], spec=spec, sigma=args.sigma, servo_map=smap.source), out / "fits.pt")
rep = dict(args=vars(args), status=status, design=design_stats, rounds=log_rounds, timing=timing, contacts=contacts, final_thumb_margin_mm=thumb_margin * 1000)
if t_end is not None and t_end - T_explore < 30:
    rep["evaluation"] = f"skipped: only {t_end - T_explore} test steps before a contact"; t_end = None
if t_end is not None:
    p = torch.tensor(P[T_explore:t_end + 1]); a = torch.tensor(A[T_explore:t_end]); a = torch.cat([a, a[-1:]])
    pen = kin.penetration(p); v = torch.tensor(~((pen > 5e-4) | (np.abs(Fz[T_explore:t_end + 1]).max(1) > args.contact_g))); v[0] = False
    s = sm.windows(p, a, v); test = [sm.gather(p, a, s)]
    rep["test_windows"] = int(len(s))
if t_end is not None and rep["test_windows"] == 0:
    rep["evaluation"] = "skipped: no contact-free test windows"; t_end = None
if t_end is not None:
    rep["N0_err_deg"] = sm.window_error(th_N0, test, lo, hi)[0][0]
    for a_ in ("CL", "REG"):
        rep[a_] = [dict(seconds=f["seconds"], err_deg=sm.window_error(f["theta"], test, lo, hi)[0][0],
                        per_servo_final_deg=sm.window_error(f["theta"], test, lo, hi)[1][0]) for f in fits[a_]]
    u = sm.unpack(th["REG"])
    rep["REG_final_params"] = {k: v_[0].numpy().round(5).tolist() for k, v_ in u.items()}
    rep["REG_final_vmax_deg_s"] = np.degrees(u["vmax"][0].numpy()).round(2).tolist()
    rep["contact_frac_total"] = valid_mask(t_end)[1]
    print(f"N0 {rep['N0_err_deg']:.3f} deg | CL " + " ".join(f"{x['err_deg']:.3f}" for x in rep["CL"]) +
          " | REG " + " ".join(f"{x['err_deg']:.3f}" for x in rep["REG"]), flush=True)
json.dump(rep, open(out / "report.json", "w"), indent=1)
print("R1_COMPLETE" if status == "complete" else "R1_STOPPED", out)
