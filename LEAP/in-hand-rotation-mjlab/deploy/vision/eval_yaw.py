"""Evaluate a real yaw-rotation rollout from a video of the AprilTag cube (iPhone on a tripod).

  uv run --with opencv-python-headless python deploy/vision/eval_yaw.py --video run1.mov \
    --intrinsics outputs/vision/iphone_intrinsics.json --hand left --out outputs/vision/run1

Per frame: the cube pose from its face tags, expressed in the reference tag's frame (flat,
face-up next to the hand; the camera may sit anywhere it sees both). Yaw is the cube's rotation
about the reference's vertical axis, integrated from frame-to-frame rotation, so it does not
depend on which face is up and counts full turns. Reports, up to the first drop:
  yaw rate in the task's rewarded direction (left hand: clockwise seen from above; right: counter-
  clockwise), from a line fit, and per 10 s window; total rotation; how much of the time the cube
  stayed where the sim reward counts it fully (within 20 mm of its start and 0.35 rad of tilt);
  a drop (moved more than 30 mm from its start, or untracked for more than 3 s).
For reference, the released left-hand PPO yaw policy turns the cube at 0.344 rad/s in simulation
(README, 60 s on 512 environments with the measured plant randomized).
Writes <out>.csv (per frame), <out>.json (summary), <out>.png (plot); --annotate writes a video
with the detections drawn, for checking.

Trim the setup (placing the cube) with --start-s / --end-s, in video time.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cube_tags import REF_ID, Camera, TagPoseEstimator  # noqa: E402

SIM_REFERENCE_RAD_S = 0.344


def _wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi


def _twist_z(R: np.ndarray) -> float:
  """Rotation angle of R about +z (swing-twist decomposition), in (-pi, pi]."""
  x, y, z, w = Rotation.from_matrix(R).as_quat()
  return float(_wrap(2.0 * np.arctan2(z, w)))


def track_video(path: str, est_factory, start_s: float = 0.0, end_s: float | None = None,
                annotate: str | None = None, max_rms_px: float = 3.0, verbose: bool = True):
  """Detect and fit every frame. Returns dict of per-frame lists (camera frame) + the camera."""
  cap = cv2.VideoCapture(path)
  if not cap.isOpened():
    raise SystemExit(f"Cannot open video {path}")
  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  est: TagPoseEstimator = est_factory(W, H)
  writer = None
  if annotate:
    os.makedirs(os.path.dirname(os.path.abspath(annotate)), exist_ok=True)
    writer = cv2.VideoWriter(annotate, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
  out = {"t": [], "cube": [], "ntags": [], "rms": [], "ref": []}
  prev, i, last_ms = None, -1, -1.0
  while True:
    ok, frame = cap.read()
    if not ok:
      break
    i += 1
    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    t = ms / 1e3 if ms > last_ms and ms > 0 else i / fps
    last_ms = max(last_ms, ms)
    if t < start_s:
      continue
    if end_s is not None and t > end_s:
      break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dets = est.detect(gray)
    ref = est.reference_pose(dets)
    res = est.cube_pose(dets, prev)
    T, used, rms = (None, [], np.nan) if res is None else res
    if T is not None and rms > max_rms_px:
      T = None
    if T is not None:
      prev = T
    out["t"].append(t)
    out["cube"].append(T)
    out["ntags"].append(len(used))
    out["rms"].append(rms)
    out["ref"].append(ref)
    if writer is not None:
      if dets:
        ids = np.array(list(dets.keys())).reshape(-1, 1)
        cv2.aruco.drawDetectedMarkers(frame, [c.reshape(1, 4, 2).astype(np.float32) for c in dets.values()], ids)
      for Tx, L in ((T, est.cube_m * 0.8), (ref, est.ref_m)):
        if Tx is not None:
          cv2.drawFrameAxes(frame, est.cam.K, est.cam.dist, cv2.Rodrigues(Tx[:3, :3])[0], Tx[:3, 3], L)
      cv2.putText(frame, f"t={t:6.2f}s tags={len(used)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
      writer.write(frame)
    if verbose and i % 300 == 0:
      print(f"  frame {i}  t={t:.1f}s  cube tags {len(used)}  ref {'yes' if ref is not None else 'no'}", flush=True)
  cap.release()
  if writer is not None:
    writer.release()
  out["camera"] = est.cam
  out["fps"] = fps
  return out


def average_pose(Ts: list[np.ndarray]) -> np.ndarray:
  """Robust mean of a static tag's per-frame poses (rotation mean, translation median)."""
  T = np.eye(4)
  T[:3, :3] = Rotation.from_matrix(np.stack([x[:3, :3] for x in Ts])).mean().as_matrix()
  T[:3, 3] = np.median(np.stack([x[:3, 3] for x in Ts]), axis=0)
  return T


def analyze(track: dict, hand: str, T_cam_ref: np.ndarray | None, drop_mm: float = 30.0, lost_s: float = 3.0,
            max_jump_deg: float = 45.0, region_mm: float = 20.0, region_tilt: float = 0.35, window_s: float = 10.0):
  t = np.asarray(track["t"], dtype=np.float64)
  n = len(t)
  if T_cam_ref is None:
    refs = [r for r in track["ref"] if r is not None]
    if not refs:
      raise SystemExit("The reference tag was never detected; check --ref-id / --ref-mm or the camera view.")
    T_cam_ref = average_pose(refs)
  T_ref_cam = np.linalg.inv(T_cam_ref)

  R = [None] * n
  p = np.full((n, 3), np.nan)
  acc = np.zeros(n, dtype=bool)
  last = None
  for k, T in enumerate(track["cube"]):
    if T is None:
      continue
    Tr = T_ref_cam @ T
    if last is not None and t[k] - t[last] < 0.25:
      jump = np.degrees(np.arccos(np.clip((np.trace(R[last].T @ Tr[:3, :3]) - 1) / 2, -1, 1)))
      if jump > max_jump_deg:  # a one-frame pose flip, not motion
        continue
    R[k], p[k], acc[k], last = Tr[:3, :3], Tr[:3, 3], True, k
  idx = np.flatnonzero(acc)
  if len(idx) < 2:
    raise SystemExit("The cube was tracked in fewer than 2 frames.")

  # yaw about the reference z (counter-clockwise positive), integrated over accepted frames
  yaw = np.full(n, np.nan)
  yaw[idx[0]] = 0.0
  for a, b in zip(idx[:-1], idx[1:]):
    yaw[b] = yaw[a] + _twist_z(R[b] @ R[a].T)
  sign = -1.0 if hand == "left" else 1.0  # rewarded direction: left = clockwise from above
  yaw_task = sign * yaw

  t0 = t[idx[0]]
  first = idx[t[idx] <= t0 + 1.0]
  p0 = np.median(p[first], axis=0)
  R0 = R[idx[0]]
  up_axis = int(np.argmax(np.abs(R0[2, :])))  # the cube axis that starts closest to vertical
  up_sign = np.sign(R0[2, up_axis])
  drift = np.linalg.norm(p - p0, axis=1) * 1e3
  tilt = np.full(n, np.nan)
  for k in idx:
    tilt[k] = np.arccos(np.clip(up_sign * R[k][2, up_axis], -1, 1))

  # first drop: displaced for 0.3 s, or lost for lost_s
  drop_t, drop_why = None, None
  above_since = None
  for a, b in zip(np.r_[idx[0], idx[:-1]], idx):
    if t[b] - t[a] > lost_s:
      drop_t, drop_why = t[a], f"untracked for {t[b] - t[a]:.1f} s"
      break
    if drift[b] > drop_mm:
      above_since = t[b] if above_since is None else above_since
      if t[b] - above_since >= 0.3:
        drop_t, drop_why = above_since, f"moved {drift[b]:.0f} mm from its start"
        break
    else:
      above_since = None
  if drop_t is None and t[-1] - t[idx[-1]] > lost_s:
    drop_t, drop_why = t[idx[-1]], f"untracked for the last {t[-1] - t[idx[-1]]:.1f} s"
  t_end = drop_t if drop_t is not None else t[-1]
  use = idx[t[idx] <= t_end]

  slope = float(np.polyfit(t[use], yaw_task[use], 1)[0]) if len(use) > 2 else float("nan")
  windows = []
  w0 = t0
  while w0 + window_s <= t_end + 1e-9:
    sel = use[(t[use] >= w0) & (t[use] <= w0 + window_s)]
    if len(sel) > 2 and (t[sel[-1]] - t[sel[0]]) > 0.5 * window_s:
      windows.append(round(float((yaw_task[sel[-1]] - yaw_task[sel[0]]) / (t[sel[-1]] - t[sel[0]])), 4))
    w0 += window_s
  in_region = (drift[use] < region_mm) & (tilt[use] < region_tilt)
  dur = float(t_end - t0)
  frames_in = (t >= t0) & (t <= t_end)
  summary = {
    "hand": hand,
    "rewarded_direction": "clockwise seen from above" if hand == "left" else "counter-clockwise seen from above",
    "duration_evaluated_s": round(dur, 2),
    "frames": int(frames_in.sum()),
    "cube_tracked_fraction": round(float(acc[frames_in].mean()), 3),
    "reference_seen_fraction": round(float(np.mean([r is not None for r in track["ref"]])), 3),
    "yaw_rate_rad_s": round(slope, 4),
    "yaw_rate_per_10s_window_rad_s": windows,
    "total_rotation_deg": round(float(np.degrees(yaw_task[use[-1]] - yaw_task[use[0]])), 1),
    "sim_reference_rad_s": SIM_REFERENCE_RAD_S,
    "fraction_of_sim_rate": round(slope / SIM_REFERENCE_RAD_S, 3) if np.isfinite(slope) else None,
    "in_reward_region_fraction": round(float(in_region.mean()), 3),
    "max_drift_mm": round(float(np.nanmax(drift[use])), 1),
    "max_tilt_deg": round(float(np.degrees(np.nanmax(tilt[use]))), 1),
    "dropped": drop_t is not None,
    "drop_time_s": None if drop_t is None else round(float(drop_t - t0), 2),
    "drop_reason": drop_why,
    "median_reprojection_px": round(float(np.nanmedian(np.asarray(track["rms"], dtype=float)[acc])), 3),
  }
  per_frame = {"t": t - t0, "accepted": acc, "ntags": np.asarray(track["ntags"]), "rms": np.asarray(track["rms"]),
               "yaw_task_deg": np.degrees(yaw_task), "pos_mm": (p - p0) * 1e3, "drift_mm": drift,
               "tilt_deg": np.degrees(tilt), "t_end": t_end - t0}
  return summary, per_frame


def _write_outputs(out: str, summary: dict, pf: dict) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
  with open(out + ".json", "w") as f:
    json.dump(summary, f, indent=2)
  with open(out + ".csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t_s", "tracked", "n_tags", "reproj_px", "yaw_task_deg", "x_mm", "y_mm", "z_mm", "drift_mm", "tilt_deg"])
    for k in range(len(pf["t"])):
      w.writerow([f"{pf['t'][k]:.4f}", int(pf["accepted"][k]), int(pf["ntags"][k]), f"{pf['rms'][k]:.3f}",
                  f"{pf['yaw_task_deg'][k]:.2f}", *(f"{v:.2f}" for v in pf["pos_mm"][k]), f"{pf['drift_mm'][k]:.2f}",
                  f"{pf['tilt_deg'][k]:.2f}"])
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  acc = pf["accepted"]
  t = pf["t"]
  fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
  axes[0].plot(t[acc], pf["yaw_task_deg"][acc], ".", ms=2, label="real (rewarded direction)")
  axes[0].plot([0, pf["t_end"]], [0, np.degrees(SIM_REFERENCE_RAD_S) * pf["t_end"]], "--", color="0.5",
               label=f"sim reference {SIM_REFERENCE_RAD_S} rad/s")
  axes[0].set_ylabel("cube yaw [deg]")
  axes[0].legend(loc="upper left", fontsize=8)
  axes[0].set_title(f"yaw rate {summary['yaw_rate_rad_s']} rad/s"
                    + (f", dropped at {summary['drop_time_s']} s ({summary['drop_reason']})" if summary["dropped"] else ""),
                    fontsize=10)
  axes[1].plot(t[acc], pf["drift_mm"][acc], ".", ms=2)
  axes[1].axhline(20, color="0.6", ls=":", lw=1)
  axes[1].axhline(30, color="r", ls=":", lw=1)
  axes[1].set_ylabel("drift from start [mm]")
  axes[2].plot(t[acc], pf["tilt_deg"][acc], ".", ms=2)
  axes[2].axhline(np.degrees(0.35), color="0.6", ls=":", lw=1)
  axes[2].set_ylabel("tilt [deg]")
  axes[2].set_xlabel("time [s]")
  for ax in axes:
    if summary["dropped"]:
      ax.axvline(pf["t_end"], color="r", lw=1)
    ax.grid(alpha=0.3)
  fig.tight_layout()
  fig.savefig(out + ".png", dpi=120)
  plt.close(fig)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--video", required=True)
  p.add_argument("--hand", choices=["left", "right"], required=True, help="sets the rewarded rotation direction")
  p.add_argument("--intrinsics", default=None, help="JSON from calibrate_camera.py")
  p.add_argument("--hfov-deg", type=float, default=None,
                 help="no calibration: approximate pinhole from the horizontal field of view (yaw is insensitive to it)")
  p.add_argument("--out", default=None, help="output prefix (default outputs/vision/<video name>)")
  p.add_argument("--cube-mm", type=float, default=75.0)
  p.add_argument("--tag-mm", type=float, default=55.0)
  p.add_argument("--ref-mm", type=float, default=60.0)
  p.add_argument("--ref-id", type=int, default=REF_ID)
  p.add_argument("--start-s", type=float, default=0.0)
  p.add_argument("--end-s", type=float, default=None)
  p.add_argument("--drop-mm", type=float, default=30.0)
  p.add_argument("--annotate", default=None, help="also write a video with the detections drawn")
  a = p.parse_args()
  if a.intrinsics is None and a.hfov_deg is None:
    raise SystemExit("Give --intrinsics (calibrate_camera.py) or, approximately, --hfov-deg.")
  out = a.out or os.path.join("outputs", "vision", os.path.splitext(os.path.basename(a.video))[0])

  def factory(W, H):
    if a.intrinsics:
      with open(a.intrinsics) as f:
        cam = Camera.from_json(json.load(f), W, H)
    else:
      print(f"warning: approximate intrinsics from hfov {a.hfov_deg} deg; positions are approximate, yaw is not affected much")
      cam = Camera.from_hfov(a.hfov_deg, W, H)
    return TagPoseEstimator(cam, a.cube_mm, a.tag_mm, a.ref_mm, a.ref_id)

  print(f"tracking {a.video} ...", flush=True)
  track = track_video(a.video, factory, a.start_s, a.end_s, a.annotate)
  summary, pf = analyze(track, a.hand, None, drop_mm=a.drop_mm)
  _write_outputs(out, summary, pf)
  print(json.dumps(summary, indent=2))
  print(f"wrote {out}.json, {out}.csv, {out}.png" + (f", {a.annotate}" if a.annotate else ""))


if __name__ == "__main__":
  main()
