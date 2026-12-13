#!/usr/bin/env python3
"""Rollout metrics from a live track (cube_pose.py --track): yaw rate, drift, tilt, drop.

    uv run --no-project --with-requirements deploy/vision/live/requirements.txt \
      python deploy/vision/live/analyze_run.py outputs/vision/live/run1.npz --hand right \
      --policy-record outputs/real/run1.npz --out outputs/vision/live/run1

The metrics are computed by ../eval_yaw.py's analyze(), so they mean exactly what the offline iPhone
tool reports: yaw about the reference tag's up axis in the task's rewarded direction (right hand:
counter-clockwise seen from above), drift from the start position, tilt, the share of time inside the
sim reward region (20 mm, 0.35 rad), and the first drop (> 30 mm from the start, or untracked > 3 s).

--policy-record (the policy server's --record file) trims the analysis to the time the policy was
running (both files use time.time(), so run them on the same machine or with synced clocks).
Without a reference tag in view, --ref-from-start takes "up" from the cube's starting pose instead
(the cube axis pointing most towards the top of the image), which assumes the cube starts flat.
Writes <out>.json, <out>.csv and <out>.png.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # deploy/vision, for eval_yaw
from eval_yaw import _write_outputs, analyze  # noqa: E402


def load_track(path):
  z = np.load(path)

  def unstack(a):
    return [None if np.isnan(T).any() else T for T in a]

  track = {
    "t": z["t"].astype(float),
    "cube": unstack(z["cube"]),
    "ref": unstack(z["ref"]),
    "ntags": z["ntags"],
    "rms": z["rms"],
  }
  T_cam_ref = None if np.isnan(z["T_cam_ref"]).any() else z["T_cam_ref"]
  return track, T_cam_ref


def ref_from_start(track):
  """A reference frame whose z is the cube axis that points most towards image-up at the start."""
  T0 = next(T for T in track["cube"] if T is not None)
  R0 = T0[:3, :3]
  up_cam = np.array([0.0, -1.0, 0.0])  # image up in the camera frame
  k = int(np.argmax(np.abs(R0.T @ up_cam)))
  z = R0[:, k] * np.sign(R0[:, k] @ up_cam)
  x = R0[:, (k + 1) % 3]
  y = np.cross(z, x)
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = np.stack([x, y, z], 1), T0[:3, 3]
  return T


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("track", help=".npz from cube_pose.py --track")
  p.add_argument("--hand", choices=["left", "right"], required=True, help="sets the rewarded rotation direction")
  p.add_argument("--policy-record", default=None, help="policy_server.py --record file, to trim to the run")
  p.add_argument("--start-s", type=float, default=0.0, help="skip this much from the start (after any trim)")
  p.add_argument("--end-s", type=float, default=None, help="stop this long after the start (after any trim)")
  p.add_argument("--ref-from-start", action="store_true", help="no reference tag: take 'up' from the cube's start")
  p.add_argument("--drop-mm", type=float, default=30.0)
  p.add_argument("--out", default=None, help="output prefix (default: next to the track)")
  a = p.parse_args()

  track, T_cam_ref = load_track(a.track)
  t = track["t"]
  t_lo, t_hi = t[0], t[-1]
  if a.policy_record:
    rec = np.load(a.policy_record)
    t_lo, t_hi = max(t_lo, float(rec["t"][0])), min(t_hi, float(rec["t"][-1]))
    print(f"policy ran {rec['t'][-1] - rec['t'][0]:.1f} s; overlap with the track {max(t_hi - t_lo, 0):.1f} s")
  t_lo += a.start_s
  if a.end_s is not None:
    t_hi = min(t_hi, t_lo + a.end_s)
  keep = (t >= t_lo) & (t <= t_hi)
  if keep.sum() < 2:
    raise SystemExit("no frames left in the selected time window")
  track = {k: [v[i] for i in np.flatnonzero(keep)] for k, v in track.items()}
  track["t"] = np.asarray(track["t"]) - t_lo

  if a.ref_from_start:
    T_cam_ref = ref_from_start(track)
  elif T_cam_ref is None and not any(r is not None for r in track["ref"]):
    raise SystemExit("the reference tag was never locked; place it in view, or use --ref-from-start")
  summary, pf = analyze(track, a.hand, T_cam_ref, drop_mm=a.drop_mm)
  summary["source"] = "live RealSense track (deploy/vision/live)"
  summary["reference"] = "cube start pose" if a.ref_from_start else "reference tag"
  out = a.out or os.path.splitext(a.track)[0]
  _write_outputs(out, summary, pf)
  print(json.dumps(summary, indent=2))
  print(f"wrote {out}.json, {out}.csv, {out}.png")


if __name__ == "__main__":
  main()
