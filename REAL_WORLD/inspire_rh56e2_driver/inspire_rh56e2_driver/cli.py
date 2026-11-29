"""rh56e2 command-line tool, ordered like the package's commissioning procedure.

Read-only (never moves the hand):
  rh56e2 read                     one state snapshot (angles, force, current, errors, temp)
  rh56e2 monitor --hz 10          live state stream (Ctrl-C to stop)
  rh56e2 scan --ids 1-5           find which hand IDs respond
  rh56e2 tactile                  live tactile readings (press to see values)

Non-motion write:
  rh56e2 clear-errors             clear latched actuator errors

Motion (manual arming prompt; E-stop within reach):
  rh56e2 jog --joint index_joint --raw 800      move ONE channel (direction/limit checks)
  rh56e2 open                                   open the hand slowly
  rh56e2 replay --csv dry_run_joint_stream.csv --dt-s 0.01
                                                stream a prepare_joint_stream.py CSV;
                                                requires hardware_verified calibration + config

Add --fake to any command to run against the built-in simulated hand.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from . import protocol as P
from .hand import RH56E2
from .safety import JOINT_NAMES, DriverConfig, HandFault, JointMap, SafeHand

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "rh56e2_driver.json"


def _fmt_state(st, jmap: JointMap | None = None) -> str:
    lines = [f"{'DOF':<15}{'angle':>7}{'pos':>7}{'force_g':>9}{'current':>9}{'temp_C':>8}{'err':>6}  status"]
    for i, name in enumerate(P.HW_DOF):
        lines.append(f"{name:<15}{st.angle[i]:>7}{st.position[i]:>7}{st.force[i]:>9}{st.current[i]:>9}"
                     f"{st.temperature[i]:>8}{st.error[i]:>6}  {st.status[i]}")
    if jmap:
        q = jmap.hw_raw_to_rad(st.angle)
        lines.append("joint rad: " + "  ".join(f"{n}={v:.3f}" for n, v in zip(JOINT_NAMES, q)))
    lines.append("faults: " + (json.dumps(st.faults) if st.faults else "none"))
    return "\n".join(lines)


def _confirm_arm(args, cfg: DriverConfig) -> bool:
    if args.fake:
        return True
    print("\n=== ARMING RH56E2 ===")
    print(f" port={cfg.port} id={cfg.hand_id}  speed_set={cfg.speed_set}  force_set={cfg.force_set}")
    print(f" software rate limit={cfg.max_raw_rate_per_s} raw/s  clip min={cfg.raw_min} max={cfg.raw_max}")
    if not cfg.hardware_verified:
        print(" WARNING: driver config hardware_verified=false (mapping/limits not yet physically checked)")
    print(" Confirm: E-stop tested and within reach, workspace clear, hand mounted securely.")
    if not sys.stdin.isatty():
        print("refusing to arm: no interactive terminal")
        return False
    return input(" Type ARM to continue: ").strip() == "ARM"


def _open(args):
    fake = None
    cfg = DriverConfig.load(args.config)
    for k in ("port", "hand_id", "baud"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.fake:
        from .fake_hand import FakeHand
        fake = FakeHand(cfg.hand_id).start()
        cfg.port = fake.port
    hand = RH56E2(cfg.port, cfg.baud, cfg.hand_id, cfg.timeout_s, log=print if args.verbose else None)
    return cfg, hand, fake


def cmd_read(args, cfg, hand):
    jmap = JointMap(cfg)
    print(_fmt_state(hand.read_state(), jmap))


def cmd_monitor(args, cfg, hand):
    period = 1.0 / args.hz
    try:
        while True:
            t0 = time.monotonic()
            st = hand.read_state()
            print("\x1b[2J\x1b[H" + _fmt_state(st, JointMap(cfg)) + f"\nlink: {hand.stats}", flush=True)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass


def cmd_scan(args, cfg, hand):
    lo, hi = (int(x) for x in args.ids.split("-"))
    found = []
    for i in range(lo, hi + 1):
        hand.hand_id = i
        if hand.ping():
            found.append(i)
            print(f"hand responded at ID {i}")
    print(f"found: {found or 'none'} (baud {cfg.baud})")


def cmd_tactile(args, cfg, hand):
    """Live tactile view (read-only): per patch, max rise over the tare baseline and pressed taxels."""
    names = list(P.TACTILE)
    print("taring — don't touch the hand ...", flush=True)
    base = {n: [0.0] * (P.tactile_nbytes(n) // 2) for n in names}
    for _ in range(3):
        for n in names:
            base[n] = [b + v / 3 for b, v in zip(base[n], hand.read_tactile(n))]
    peak = {n: 0 for n in names}
    try:
        while True:
            lines = [f"{'patch':<8}{'max rise':>9}{'>30':>6}{'>60':>6}{'>100':>6}{'peak':>8}   (Ctrl-C to stop)"]
            for n in names:
                d = [v - b for v, b in zip(hand.read_tactile(n), base[n])]
                m = max(d)
                peak[n] = max(peak[n], m)
                bar = "#" * min(40, int(max(m, 0) / 10))
                lines.append(f"{n:<8}{m:>9.0f}{sum(x > 30 for x in d):>6}{sum(x > 60 for x in d):>6}"
                             f"{sum(x > 100 for x in d):>6}{peak[n]:>8.0f}  {bar}")
            print("\x1b[2J\x1b[H" + "\n".join(lines), flush=True)
    except KeyboardInterrupt:
        print("peak rise per patch:", {n: round(v) for n, v in peak.items()})


def cmd_clear(args, cfg, hand):
    safe = SafeHand(hand, cfg)
    before = hand.read_state()
    safe.clear_errors()
    time.sleep(0.1)
    after = hand.read_state()
    print(f"errors before {before.error} -> after {after.error}")


def _with_armed(args, cfg, hand, body):
    safe = SafeHand(hand, cfg)
    if not _confirm_arm(args, cfg):
        print("not armed")
        return 1
    try:
        safe.arm(confirm=True)
        body(safe)
    except KeyboardInterrupt:
        print("\nCtrl-C")
    except HandFault as exc:
        print(f"FAULT: {exc}")
        return 2
    finally:
        safe.disarm("command finished")
    return 0


def cmd_jog(args, cfg, hand):
    if args.joint not in JOINT_NAMES:
        sys.exit(f"--joint must be one of {JOINT_NAMES}")
    jmap = JointMap(cfg)
    hw = jmap.hw_index[JOINT_NAMES.index(args.joint)]

    def body(safe):
        before = safe.read_state()
        target = [-1] * 6
        target[hw] = args.raw
        st = safe.move_raw_blocking(target, timeout_s=args.timeout)
        print(f"{args.joint} ({P.HW_DOF[hw]}): angle {before.angle[hw]} -> {st.angle[hw]} "
              f"(target {args.raw}), force {st.force[hw]} g")
        print(_fmt_state(st, jmap))
    return _with_armed(args, cfg, hand, body)


def cmd_open(args, cfg, hand):
    def body(safe):
        st = safe.open_hand(timeout_s=args.timeout)
        print(_fmt_state(st, safe.jmap))
    return _with_armed(args, cfg, hand, body)


def cmd_replay(args, cfg, hand):
    jmap = JointMap(cfg)
    rows = list(csv.DictReader(open(args.csv, newline="", encoding="utf-8")))
    cols = [f"target_{j}_rad" for j in JOINT_NAMES]
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        sys.exit(f"CSV missing columns {missing}")
    if not args.fake:
        if not (jmap.calibration_verified and cfg.hardware_verified):
            sys.exit("refusing replay: calibration and driver config must both be hardware_verified=true "
                     "(complete the commissioning checklist first)")
        if any(str(r.get("calibration_hardware_verified", "")).lower() != "true" for r in rows):
            sys.exit("refusing replay: CSV was generated with an unverified calibration")
    out_path = Path(args.log or (Path(args.csv).with_suffix("").as_posix() + f"_hw_{int(time.time())}.csv"))

    def body(safe):
        first = [float(rows[0][c]) for c in cols]
        print("moving to first target slowly...")
        safe.move_raw_blocking(jmap.rad_to_hw_raw(first), timeout_s=args.timeout)
        with open(out_path, "x", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "t_s"] + [f"cmd_raw_{d}" for d in P.HW_DOF] + [f"act_raw_{d}" for d in P.HW_DOF]
                       + [f"force_g_{d}" for d in P.HW_DOF] + [f"err_{d}" for d in P.HW_DOF])
            t0 = time.monotonic()
            for k, row in enumerate(rows):
                tk = t0 + k * args.dt_s
                time.sleep(max(0.0, tk - time.monotonic()))
                cmd = safe.command_joints_rad([float(row[c]) for c in cols])
                st = safe.read_state()
                w.writerow([row.get("step", k), f"{time.monotonic() - t0:.4f}"] + cmd + st.angle + st.force + st.error)
            safe.hold()
        print(f"replayed {len(rows)} steps; log: {out_path}")
    return _with_armed(args, cfg, hand, body)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rh56e2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--port", default=None)
    ap.add_argument("--hand-id", dest="hand_id", type=int, default=None)
    ap.add_argument("--baud", type=int, default=None)
    ap.add_argument("--fake", action="store_true", help="use the built-in simulated hand")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("read")
    m = sub.add_parser("monitor"); m.add_argument("--hz", type=float, default=10.0)
    s = sub.add_parser("scan"); s.add_argument("--ids", default="1-10")
    sub.add_parser("clear-errors")
    sub.add_parser("tactile")
    j = sub.add_parser("jog")
    j.add_argument("--joint", required=True, help=f"one of {JOINT_NAMES}")
    j.add_argument("--raw", type=int, required=True, help="hand angle 0..1000 (1000 = open)")
    j.add_argument("--timeout", type=float, default=10.0)
    o = sub.add_parser("open"); o.add_argument("--timeout", type=float, default=10.0)
    r = sub.add_parser("replay")
    r.add_argument("--csv", required=True)
    r.add_argument("--dt-s", type=float, default=0.01)
    r.add_argument("--log", default=None)
    r.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args(argv)

    cfg, hand, fake = _open(args)
    handlers = {"read": cmd_read, "monitor": cmd_monitor, "scan": cmd_scan, "clear-errors": cmd_clear, "tactile": cmd_tactile,
                "jog": cmd_jog, "open": cmd_open, "replay": cmd_replay}
    try:
        return handlers[args.cmd](args, cfg, hand) or 0
    except P.ProtocolError as exc:
        print(f"COMMUNICATION ERROR: {exc}\n"
              f"check: hand powered? bridge running? port={cfg.port} baud={cfg.baud} id={cfg.hand_id}")
        return 3
    finally:
        hand.close()
        if fake:
            fake.stop()


if __name__ == "__main__":
    sys.exit(main())
