"""Demo: one self-exploration session on the real hand (or the simulated RS485 hand), end to end, with a summary file.

Stages (each is the existing exp-05 script, run as a subprocess with --live-log so the GUI can draw live curves):
  1. calibration (R0, optional)   r00_range_timing.py   loop timing, reachable range and speed per servo. The map is written to the
                                                        session folder, NOT to the shared assets/inspire_hand/servo_map_real.json
  2. self-exploration (R1)        r02_explore_real.py   closed-loop D-optimal exploration rounds + fits (uses the session map)
  3. held-out test                r02b_test_real.py     a new random program, never used for fitting
  4. delay-model fit              r02c_fit_ext.py       servo model + lumped command delay (offline)
  5. report                       make_model_report.py  curves + parameter table as JPEG
Then writes <session>/summary.json and summary.txt: calibration (range, speeds, loop timing), exploration (rounds, contacts, windows,
speed estimates per round), held-out error (N0, learned, learned + delay), delay, learned parameters, and every output path.

Stage markers on stdout (parsed by the GUI):  @@STAGE <key> start|done|fail [detail]    @@SESSION <dir>    @@SUMMARY <file>

Usage (VM):  python INSPIRE/scripts/demo/self_explore_session.py --at-bench [--calibrate] [--mode quick|full]
             python INSPIRE/scripts/demo/self_explore_session.py --fake --calibrate            # simulated RS485 hand
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "scripts/real"
MODES = {"demo": dict(rounds="3", r1_test=1, test=0, variants="", no_fit=True),            # one 12 s burst of exploration, stored model shown
         "explore": dict(rounds="5,5,10", r1_test=1, explore_only=True),                     # GUI 'Self-explore': 60 s + per-round fits, no test/fit
         "calibrate": dict(calibrate_only=True),                                            # GUI 'Calibrate': R0 only
         "quick": dict(rounds="5,5,10", r1_test=4, test=10, variants="+delay"),
         "full": dict(rounds="5,5,10,20,20", r1_test=20, test=20, variants="base,+delay,all")}
SERVOS = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]

ap = argparse.ArgumentParser()
ap.add_argument("--at-bench", action="store_true"); ap.add_argument("--fake", action="store_true"); ap.add_argument("--port", default="/dev/ttyUSB0")
ap.add_argument("--calibrate", action="store_true", help="run R0 calibration first and explore with its servo map")
ap.add_argument("--model-run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252"),
                help="demo mode: the stored learned model to show (default: the R1 run every controller uses)")
ap.add_argument("--mode", default="demo", choices=list(MODES)); ap.add_argument("--sigma", type=int, default=300)
ap.add_argument("--output", default=str(ROOT / "artifacts/demo/self_explore"))
args = ap.parse_args()
if not (args.at_bench or args.fake):
    sys.exit("refusing to move the hand without --at-bench (operator at the E-stop); use --fake for the simulated hand")
M = MODES[args.mode]
ses = Path(args.output) / (time.strftime("%Y%m%d_%H%M%S") + ("_fake" if args.fake else "")); ses.mkdir(parents=True, exist_ok=False)
live = ses / "live.jsonl"; live.touch()
print(f"@@SESSION {ses}", flush=True)
hw = ["--fake", "--at-bench"] if args.fake else ["--at-bench", "--port", args.port]   # the scripts need --at-bench even for the simulated RS485 hand


def run(key, cmd, done_marker):
    """Run one stage, echo its output, return (ok, the path printed after done_marker)."""
    print(f"@@STAGE {key} start", flush=True)
    p = subprocess.Popen([sys.executable, "-W", "ignore", *map(str, cmd)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=ROOT)
    path = None
    try:
        for line in p.stdout:
            print(line.rstrip(), flush=True)
            for m in done_marker:
                if line.startswith(m): path = line.split(None, 1)[1].strip()
        p.wait()
    except KeyboardInterrupt:
        p.send_signal(2); p.wait(); print(f"@@STAGE {key} fail interrupted", flush=True); raise
    ok = p.returncode == 0 and path is not None
    print(f"@@STAGE {key} {'done' if ok else 'fail'} {path or f'exit {p.returncode}'}", flush=True)
    return ok, path


summary = dict(session=str(ses), mode=args.mode, hand="simulated RS485 hand (--fake)" if args.fake else "real RH56E2", sigma=args.sigma,
               started=time.strftime("%Y-%m-%d %H:%M:%S"), stages={})
smap = None
try:
    if args.calibrate or M.get("calibrate_only"):
        ok, r0 = run("calibration", [REAL / "r00_range_timing.py", *hw, "--sigma", args.sigma, "--output", ses / "r00",
                                     "--write-map", ses / "servo_map.json", "--live-log", live], ["R00_COMPLETE"])
        summary["stages"]["calibration"] = r0 if ok else "failed"
        if not ok: raise SystemExit(1)
        if M.get("calibrate_only"): raise SystemExit(0)
        smap = ses / ("r00/servo_map_fake.json" if args.fake else "servo_map.json")
        if args.fake:                                             # r00 --fake writes its map next to its run folder
            cands = sorted((ses / "r00").glob("**/servo_map_fake.json")) + sorted((ses / "r00").glob("servo_map_fake.json"))
            smap = cands[-1] if cands else None
    mapargs = ["--servo-map", smap] if smap else []
    ok, r1 = run("exploration", [REAL / "r02_explore_real.py", *hw, "--sigma", args.sigma, "--rounds", M["rounds"], "--test-chunks", M["r1_test"],
                                 "--output", ses / "r1", "--live-log", live, *mapargs,
                                 *(["--no-fit"] if M.get("no_fit") else [])], ["R1_COMPLETE", "R1_STOPPED"])
    summary["stages"]["exploration"] = r1 if ok else "failed"
    if not ok: raise SystemExit(1)
    if M.get("explore_only"): raise SystemExit(0)
    if M.get("no_fit"):                                       # demo: show the stored learned model instead of fitting a new one
        print("@@STAGE model start", flush=True); model_run = args.model_run
        print(f"@@STAGE model done {model_run}", flush=True); summary["stages"]["model"] = model_run
        raise SystemExit(0)
    ok, te = run("test", [REAL / "r02b_test_real.py", *hw, "--run", r1, "--chunks", M["test"], "--live-log", live, *mapargs],
                 ["R1TEST_COMPLETE", "R1TEST_STOPPED"])
    summary["stages"]["test"] = te if ok else "failed"
    if ok:
        ok, fx = run("fit", [REAL / "r02c_fit_ext.py", "--run", r1, "--variants", M["variants"]], ["EXTFIT_COMPLETE"])
        summary["stages"]["fit"] = fx if ok else "failed"
    ok, _ = run("report", [ROOT / "scripts/demo/make_model_report.py", "--run", r1], ["saved"])
    summary["stages"]["report"] = str(Path(r1) / "report/model_report.jpg") if ok else "failed"
    print(f"@@STAGE model start", flush=True); print(f"@@STAGE model done {r1}", flush=True); summary["stages"]["model"] = r1
finally:
    # ---------------------------------------------------------------- summary file (whatever finished)
    def load(p):
        try: return json.load(open(p))
        except Exception: return None
    st = summary["stages"]
    if isinstance(st.get("calibration"), str) and st["calibration"] != "failed":
        r0 = load(Path(st["calibration"]) / "r00.json"); m = load(smap) if smap else None
        if r0:
            summary["calibration"] = dict(loop_timing_ms=r0.get("timing_hold"),
                                          speed_raw_per_s={k: {d: (v.get(d) or {}).get("speed_raw_per_s") for d in ("open", "closed")} for k, v in r0["servos"].items()},
                                          reached_raw={k: {d: (v.get(d) or {}).get("raw_reached") for d in ("open", "closed")} for k, v in r0["servos"].items()})
        if m: summary["calibration"]["servo_map"] = str(smap)
    r1 = st.get("exploration")
    if isinstance(r1, str) and r1 != "failed":
        rep = load(Path(r1) / "report.json") or {}
        summary["exploration"] = dict(status=rep.get("status"), seconds=rep["rounds"][-1]["explored_s"] if rep.get("rounds") else 0,
                                      rounds=rep.get("rounds"), contacts=len(rep.get("contacts", [])), final_thumb_margin_mm=rep.get("final_thumb_margin_mm"),
                                      loop_timing_ms=rep.get("timing"))
        tests = sorted(Path(r1).glob("test_*/report.json"))
        if tests:
            t = load(tests[-1])
            if t and "N0" in t:
                summary["held_out_error_deg"] = dict(N0_spec=t["N0"]["err_deg"], learned=t["REG"][-1]["err_deg"],
                                                     learned_per_round={f"{x['seconds']:.0f} s": x["err_deg"] for x in t["REG"]})
        ext = load(Path(r1) / "ext_fit/report.json")
        if ext and "+delay" in ext["variants"]:
            v = ext["variants"]["+delay"]
            summary.setdefault("held_out_error_deg", {})["learned_plus_delay"] = v["err_deg"]
            summary["learned_model"] = dict(delay_ms=v["delay_ms"], speed_limit_deg_s=dict(zip(SERVOS, v["vclose_deg_s"])),
                                            per_servo_error_deg=dict(zip(SERVOS, v["per_servo_final_deg"])))
        summary["outputs"] = dict(run=r1, report_jpg=str(Path(r1) / "report/model_report.jpg"), curves_jpg=str(Path(r1) / "report/model_curves.jpg"),
                                  parameters_jpg=str(Path(r1) / "report/model_parameters.jpg"), equations_jpg=str(Path(r1) / "report/model_equations.jpg"))
    mr = st.get("model")
    if isinstance(mr, str) and (Path(mr) / "ext_fit/fits_ext.pt").exists():
        try:
            import torch
            sys.path.insert(0, str(ROOT)); from inspire_dynamics import servo_model_ext as se
            X = torch.load(Path(mr) / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]; u = se.unpack(X["theta"])
            ext = load(Path(mr) / "ext_fit/report.json") or {}
            summary["learned_model"] = dict(source=mr, stored=bool(M.get("no_fit")), delay_ms=float(X["delay"][0]) * 1000,
                                            held_out_error_deg=ext.get("variants", {}).get("+delay", {}).get("err_deg"),
                                            parameters={n: dict(K=float(u["K"][0, i]), D=float(u["D"][0, i]), m_kgm2=float(u["m"][0, i]),
                                                                vmax_deg_s=float(np.degrees(u["vclose"][0, i])), umax_Nm=float(u["umax"][0, i]),
                                                                g1_mNm=float(u["g1"][0, i]) * 1e3, g2_mNm=float(u["g2"][0, i]) * 1e3)
                                                        for i, n in enumerate(SERVOS)})
            summary.setdefault("outputs", {}).update(model_run=mr, model_report_jpg=str(Path(mr) / "report/model_report.jpg"),
                                                      model_curves_jpg=str(Path(mr) / "report/model_curves.jpg"),
                                                      model_parameters_jpg=str(Path(mr) / "report/model_parameters.jpg"), model_equations_jpg=str(Path(mr) / "report/model_equations.jpg"))
        except Exception as e:
            summary["learned_model_error"] = str(e)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(summary, open(ses / "summary.json", "w"), indent=1)
    L = [f"Self-exploration session  {summary['started']} -> {summary['finished']}", f"hand: {summary['hand']}   mode: {args.mode}   sigma: {args.sigma}", ""]
    if "calibration" in summary:
        c = summary["calibration"]; L.append("CALIBRATION (R0)")
        L.append(f"  loop period median {c['loop_timing_ms'].get('period_ms_median', float('nan')):.1f} ms" if c.get("loop_timing_ms") else "  loop timing: -")
        for k, v in c["speed_raw_per_s"].items():
            sp = lambda x: f"{x:6.0f}" if x else "     –"
            L.append(f"  {k:28s} open {sp(v['open'])} raw/s   close {sp(v['closed'])} raw/s   reached {c['reached_raw'][k]}")
        L.append("")
    if "exploration" in summary:
        e = summary["exploration"]; L.append("SELF-EXPLORATION (R1)")
        L.append(f"  status {e['status']}, {e['seconds']:.0f} s explored, {e['contacts']} contacts, thumb margin {e['final_thumb_margin_mm']} mm")
        for r in e["rounds"] or []:
            L.append(f"  round {r['round']}: {r['explored_s']:.0f} s, {r['windows']} windows, contact {r['contact_frac'] * 100:.1f}%, v_max {[round(x, 1) for x in r['vmax_REG_deg_s']]} deg/s")
        L.append("")
    if "held_out_error_deg" in summary:
        h = summary["held_out_error_deg"]; L.append("HELD-OUT 0.6 s PREDICTION ERROR")
        for k in ("N0_spec", "learned", "learned_plus_delay"):
            if k in h: L.append(f"  {k:20s} {h[k]:.3f} deg")
        L.append("")
    if "learned_model" in summary and "parameters" in summary["learned_model"]:
        lm = summary["learned_model"]
        L.append(f"LEARNED MODEL ({'stored, ' if lm['stored'] else ''}{lm['source']})   command delay {lm['delay_ms']:.1f} ms"
                 + (f"   held-out error {lm['held_out_error_deg']:.2f} deg" if lm.get("held_out_error_deg") else ""))
        L.append(f"  {'servo':12s} {'K N.m/rad':>10s} {'D N.m.s/rad':>12s} {'m kg.m2':>9s} {'v_max deg/s':>12s} {'u_max N.m':>10s} {'g1 mN.m':>8s} {'g2 mN.m':>8s}")
        for k, v in lm["parameters"].items():
            L.append(f"  {k:12s} {v['K']:10.3f} {v['D']:12.4f} {v['m_kgm2']:9.5f} {v['vmax_deg_s']:12.1f} {v['umax_Nm']:10.3f} {v['g1_mNm']:8.2f} {v['g2_mNm']:8.2f}")
        L.append("")
    L.append("OUTPUTS"); L += [f"  {k}: {v}" for k, v in summary.get("outputs", {}).items()] + [f"  stage {k}: {v}" for k, v in st.items()]
    open(ses / "summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True); print(f"@@SUMMARY {ses / 'summary.json'}", flush=True)
