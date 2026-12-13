"""Self-test of the AprilTag yaw evaluation on rendered videos with known motion.

  uv run --with opencv-python-headless python deploy/vision/selftest.py

Renders the tagged cube (tags placed as make_tag_sheet.py instructs) and the reference tag through
a pinhole camera on a "tripod", with finger-like occluders, short full occlusions, blur and noise:
  1. a steady clockwise rotation (the left hand's rewarded direction) at 0.30 rad/s with wobble,
  2. the same, with the cube sliding 60 mm away at t = 20 s (a drop),
and checks that eval_yaw.py recovers the rate, the yaw trajectory and the drop.
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cube_tags import CUBE_IDS, DICTIONARY, REF_ID, Camera, TagPoseEstimator, face_transform  # noqa: E402
from eval_yaw import analyze, track_video  # noqa: E402

W, H, F, FPS = 1280, 720, 1000.0, 30.0
CUBE, TAG, REF = 0.075, 0.055, 0.060
RATE = 0.30  # rad/s clockwise from above = +0.30 in the left hand's rewarded direction


def _Rz(a):
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _Rx(a):
  c, s = np.cos(a), np.sin(a)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _look_at(pos, target):
  z = target - pos
  z /= np.linalg.norm(z)
  x = np.cross(z, [0, 0, 1.0])
  x /= np.linalg.norm(x)
  y = np.cross(z, x)
  R_wc = np.stack([x, y, z], axis=1)
  return R_wc.T, -R_wc.T @ pos  # world -> camera


def cube_motion(t, drop_at=None):
  yaw_ccw = -RATE * t + 0.3
  R = _Rz(yaw_ccw) @ _Rx(0.05 * np.sin(0.7 * t))
  c = np.array([0.002 * np.sin(0.9 * t), 0.002 * np.cos(0.6 * t), 0.06])
  if drop_at is not None and t > drop_at:
    c = c + np.array([0.06, 0.0, -0.02]) * min(1.0, (t - drop_at) / 1.0)
  return R, c, -yaw_ccw  # rotation, centre, yaw in the rewarded direction (+ offset)


def render(path, seconds, drop_at=None, seed=0, fingers=True):
  rng = np.random.default_rng(seed)
  K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
  R_cw, t_cw = _look_at(np.array([0.20, -0.28, 0.42]), np.array([0.0, 0.0, 0.04]))
  rv = cv2.Rodrigues(R_cw)[0]
  d = cv2.aruco.getPredefinedDictionary(DICTIONARY)
  tags = {i: cv2.aruco.generateImageMarker(d, i, 160, borderBits=1) for i in (*CUBE_IDS, REF_ID)}
  cam_pos = -R_cw.T @ t_cw

  def project(P):
    return cv2.projectPoints(np.asarray(P, np.float64), rv, t_cw, K, None)[0].reshape(-1, 2)

  def square(T, half):  # TL, TR, BR, BL of a square in frame T
    loc = np.array([[-half, half, 0, 1], [half, half, 0, 1], [half, -half, 0, 1], [-half, -half, 0, 1]])
    return (T @ loc.T).T[:, :3]

  def paste(img, tag_img, dst):
    src = np.float32([[0, 0], [160, 0], [160, 160], [0, 160]])
    Hm = cv2.getPerspectiveTransform(src, np.float32(dst))
    warped = cv2.warpPerspective(tag_img, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full((160, 160), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
    img[mask > 0] = warped[mask > 0]

  T_ref = np.eye(4)
  T_ref[:3, 3] = [-0.10, -0.07, 0.0]
  vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
  truth = []
  for k in range(int(seconds * FPS)):
    t = k / FPS
    img = np.full((H, W), 95, np.uint8)
    cv2.fillConvexPoly(img, project(square(T_ref, REF / 2 + 0.012)).astype(np.int32), 235)
    paste(img, tags[REF_ID], project(square(T_ref, REF / 2)))
    R, c, yaw_task = cube_motion(t, drop_at)
    T_cube = np.eye(4)
    T_cube[:3, :3], T_cube[:3, 3] = R, c
    for i in CUBE_IDS:
      Tf = T_cube @ face_transform(i, CUBE)
      if Tf[:3, 2] @ (cam_pos - Tf[:3, 3]) <= 0:
        continue  # back face
      cv2.fillConvexPoly(img, project(square(Tf, CUBE / 2)).astype(np.int32), 230)
      paste(img, tags[i], project(square(Tf, TAG / 2)))
    # three "fingertips" on the cube's sides (palm-up yaw grasp: the top face stays mostly clear), covering
    # side tags as the cube turns, and a full occlusion for 0.4 s every 7 s
    cpx = project([c])[0]
    for j in range(3 if fingers else 0):
      a = 2 * np.pi * j / 3 + 0.4 * np.sin(0.5 * t)
      ctr = (cpx + 140 * np.array([np.cos(a), np.sin(a)])).astype(int)
      cv2.ellipse(img, tuple(int(v) for v in ctr), (40, 22), np.degrees(a), 0, 360, 60, -1)
    if (t % 7.0) < 0.4:
      cv2.circle(img, tuple(int(v) for v in cpx), 150, 50, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    truth.append((t, yaw_task))
  vw.release()
  return K, np.array(truth)


def run_case(name, seconds, drop_at=None):
  with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, f"{name}.mp4")
    K, truth = render(path, seconds, drop_at)
    factory = lambda w, h: TagPoseEstimator(Camera(K, np.zeros(5), w, h), CUBE * 1e3, TAG * 1e3, REF * 1e3)
    track = track_video(path, factory, verbose=False)
  summary, pf = analyze(track, "left", None)
  acc = pf["accepted"]
  k0 = int(np.flatnonzero(acc)[0])
  gt = np.degrees(truth[:, 1] - truth[k0, 1])
  upto = pf["t"] <= pf["t_end"]
  err = np.abs(pf["yaw_task_deg"][acc & upto] - gt[acc & upto])
  return summary, float(err.max()), float(np.median(err))


def main() -> int:
  failures = []

  s, emax, emed = run_case("steady", 30.0)
  print(f"[steady]  rate {s['yaw_rate_rad_s']} rad/s (truth {RATE}), yaw error max {emax:.2f} deg / median {emed:.2f} deg, "
        f"tracked {s['cube_tracked_fraction']:.0%}, dropped {s['dropped']}, in-region {s['in_reward_region_fraction']:.0%}")
  if abs(s["yaw_rate_rad_s"] - RATE) > 0.005:
    failures.append("steady: rate")
  if emax > 2.0:
    failures.append("steady: yaw trajectory")
  if s["dropped"]:
    failures.append("steady: false drop")
  if s["cube_tracked_fraction"] < 0.8:
    failures.append("steady: tracking")

  s, emax, emed = run_case("drop", 26.0, drop_at=20.0)
  print(f"[drop]    dropped {s['dropped']} at {s['drop_time_s']} s ({s['drop_reason']}), truth: slides from 20.0 s; "
        f"rate before it {s['yaw_rate_rad_s']} rad/s")
  if not s["dropped"] or not (19.5 <= (s["drop_time_s"] or 0) + 0.0 <= 21.5):
    failures.append("drop: detection")
  if abs(s["yaw_rate_rad_s"] - RATE) > 0.01:
    failures.append("drop: rate before the drop")

  print("SELFTEST PASSED" if not failures else f"SELFTEST FAILED: {failures}")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())
