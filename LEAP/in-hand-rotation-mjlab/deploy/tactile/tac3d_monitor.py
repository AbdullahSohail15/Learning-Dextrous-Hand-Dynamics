"""Receive Tac3D-DL1 fingertip data (UDP from Tac3D-Core) and show / log the calibrated resultant forces.

  uv run --with opencv-python-headless --with ruamel.yaml python deploy/tactile/tac3d_monitor.py --seconds 60

Tac3D-Core (one process per sensor, on Windows: deploy/tactile/start_tac3d_windows.sh) streams each sensor's
frames to this machine's UDP port (default 9988). This script zeroes every sensor once its first frames arrive
(keep the fingertips untouched for the first seconds; the sensors drift up to ~0.25 N/min in normal force), then
prints the resultant force [N] per finger a few times per second and writes every frame to a CSV:
  t_recv, finger, SN, frame index, Fx, Fy, Fz (sensor frame: z out of the pad), |F|, markers in contact,
  and the largest / mean marker displacement [mm] (shows the gel moving even if the force solver reports zero).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "data", "tac3d", "sdk", "Tac3D-SDK-v3.3.0", "Tac3D-API", "python", "PyTac3D"))
import PyTac3D  # noqa: E402  (vendor SDK, data/tac3d)


def _finger_by_sn() -> dict[str, str]:
  """SN -> finger, from data/tac3d/configs/*/sensor.yaml (camera serial) and deploy/tactile/sensors.json."""
  with open(os.path.join(HERE, "sensors.json")) as f:
    cam_to_finger = {v["serial"]: k for k, v in json.load(f)["fingers"].items()}
  out = {}
  cfg_root = os.path.join(REPO, "data", "tac3d", "configs")
  for d in sorted(os.listdir(cfg_root)) if os.path.isdir(cfg_root) else []:
    p = os.path.join(cfg_root, d, "sensor.yaml")
    if not os.path.exists(p):
      continue
    sn = dev = None
    for line in open(p, encoding="utf-8"):
      if line.startswith("SN:"):
        sn = line.split(":", 1)[1].strip()
      elif line.startswith("device:"):
        dev = line.split(":", 1)[1].strip()
    if sn:
      out[sn] = cam_to_finger.get(dev, f"camera {dev}")
  return out


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--port", type=int, default=9988)
  p.add_argument("--seconds", type=float, default=60.0)
  p.add_argument("--zero-after-s", type=float, default=2.0, help="zero each sensor this long after its first frame")
  p.add_argument("--print-hz", type=float, default=4.0)
  p.add_argument("--contact-n", type=float, default=0.005, help="per-marker |force| counted as contact [N]")
  p.add_argument("--out", default="outputs/tactile/monitor.csv")
  a = p.parse_args()

  finger_of = _finger_by_sn()
  lock = threading.Lock()
  latest: dict[str, dict] = {}
  first_seen: dict[str, float] = {}
  zeroed: set[str] = set()
  count: dict[str, int] = {}
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  fcsv = open(a.out, "w", newline="")
  w = csv.writer(fcsv)
  w.writerow(["t_recv", "finger", "SN", "index", "Fx", "Fy", "Fz", "F_norm", "contact_markers", "disp_max_mm", "disp_mean_mm"])

  def on_frame(frame, _param):
    sn = frame["SN"]
    Fr = frame.get("3D_ResultantForce")
    F = frame.get("3D_Forces")
    if Fr is None:
      return
    Fr = np.asarray(Fr, dtype=float).reshape(3)
    n_contact = int((np.linalg.norm(np.asarray(F), axis=1) > a.contact_n).sum()) if F is not None else -1
    D = frame.get("3D_Displacements")
    dn = np.linalg.norm(np.asarray(D, dtype=float).reshape(-1, 3), axis=1) if D is not None else np.array([np.nan])
    t = time.time()
    with lock:
      latest[sn] = {"F": Fr, "index": frame["index"], "contact": n_contact, "t": t, "dmax": float(np.nanmax(dn))}
      first_seen.setdefault(sn, t)
      count[sn] = count.get(sn, 0) + 1
      w.writerow([f"{t:.4f}", finger_of.get(sn, "?"), sn, frame["index"], *(f"{v:.4f}" for v in Fr),
                  f"{np.linalg.norm(Fr):.4f}", n_contact, f"{np.nanmax(dn):.4f}", f"{np.nanmean(dn):.4f}"])

  sensor = PyTac3D.Sensor(recvCallback=on_frame, port=a.port, maxQSize=5)
  print(f"listening on UDP {a.port}; known sensors: {finger_of or 'none (add configs to data/tac3d/configs)'}", flush=True)
  t0 = time.time()
  last_print, rates_t, rates_n = 0.0, time.time(), {}
  try:
    while time.time() - t0 < a.seconds:
      time.sleep(0.02)
      now = time.time()
      with lock:
        for sn, ts in first_seen.items():
          if sn not in zeroed and now - ts > a.zero_after_s:
            sensor.calibrate(sn)
            zeroed.add(sn)
            print(f"[{finger_of.get(sn, '?')} {sn}] zeroed (keep untouched while zeroing)", flush=True)
        snap = {k: dict(v) for k, v in latest.items()}
        cnt = dict(count)
      if now - last_print >= 1.0 / a.print_hz:
        last_print = now
        if not snap:
          print(f"  t={now - t0:5.1f}s  waiting for frames ...", flush=True)
          continue
        dt = now - rates_t
        parts = []
        for sn, v in sorted(snap.items(), key=lambda kv: finger_of.get(kv[0], kv[0])):
          hz = (cnt[sn] - rates_n.get(sn, 0)) / max(dt, 1e-6)
          Fx, Fy, Fz = v["F"]
          parts.append(f"{finger_of.get(sn, sn):>6s}: F=({Fx:+6.2f},{Fy:+6.2f},{Fz:+6.2f}) N |F|={np.linalg.norm(v['F']):5.2f} "
                       f"contact {v['contact']:3d}/400  max disp {v['dmax']:4.2f} mm  {hz:4.1f} Hz" + ("" if sn in zeroed else " (not zeroed yet)"))
        rates_t, rates_n = now, cnt
        print(f"  t={now - t0:5.1f}s  " + "  |  ".join(parts), flush=True)
  finally:
    fcsv.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
