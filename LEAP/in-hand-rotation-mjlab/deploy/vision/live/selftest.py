#!/usr/bin/env python3
"""Self-test of the live pipeline on rendered images with known ground truth (no camera needed).

    uv run --no-project --with-requirements deploy/vision/live/requirements.txt \
      python deploy/vision/live/selftest.py

1. Sticks 24 tags on a 60 mm cube at random positions and in-plane rotations (3-5 per face, no overlap).
2. Renders a hand-held "calibration" sequence (tumbling cube, a finger-like blob in some frames) and runs
   cube_calib.solve(): checks the recovered tag map against the truth and the cube edge.
3. Renders a 0.3 rad/s rotation about a tilted vertical axis with 1-3 finger blobs per frame, tracks it
   with cube_pose.Session using the calibrated map, and runs eval_yaw.analyze() on the track: checks
   pose accuracy, tracking rate and the measured yaw rate.
Takes about 2-4 minutes on a laptop CPU. Exits non-zero if a check fails.
"""

import itertools
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from cube_calib import solve  # noqa: E402
from cube_model import DICT_NAME, FACE_NAMES, face_frame, square  # noqa: E402
from cube_pose import CubePoseEstimator, Session, to_T  # noqa: E402
from eval_yaw import analyze  # noqa: E402

E, TAG, ST = 0.060, 0.015, 0.020  # cube edge, black tag, sticker (m)
W, H = 1280, 720
K = np.array([[651.4, 0, 640.0], [0, 649.6, 360.0], [0, 0, 1]])  # D405 color at 1280x720
DIST = np.array([-0.0547, 0.0595, 0.0003, -0.0004, -0.0197])
rng = np.random.default_rng(1)


def place_tags():
  """Random free placement: {tag id: 4x3 corners in the cube frame}."""

  def overlap(A, B, gap=0.001):  # separating-axis test for two convex quads
    for P in (A, B):
      for k in range(4):
        e = P[(k + 1) % 4] - P[k]
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        if (A @ n).max() + gap < (B @ n).min() or (B @ n).max() + gap < (A @ n).min():
          return False
    return True

  counts = np.full(6, 4)
  for _ in range(3):
    i, j = rng.choice(6, 2, replace=False)
    if counts[i] < 5 and counts[j] > 3:
      counts[i] += 1
      counts[j] -= 1
  ids, truth, k = rng.permutation(24), {}, 0
  sq2 = square(ST)[:, :2]
  for f, n in zip(FACE_NAMES, counts):
    R, c = face_frame(f, E)
    for _ in range(1000):
      placed = []
      for _ in range(n):
        for _ in range(500):
          uv, th = rng.uniform(-E / 2, E / 2, 2), rng.uniform(0, 2 * np.pi)
          poly = sq2 @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T + uv
          if np.abs(poly).max() > E / 2 - 0.0015 or np.linalg.norm(uv) < 0.008:
            continue
          if any(overlap(poly, q[2]) for q in placed):
            continue
          placed.append((uv, th, poly))
          break
      if len(placed) == n:
        break
    for uv, th, _ in placed:
      Rz = Rotation.from_rotvec([0, 0, th]).as_matrix()
      truth[int(ids[k])] = (square(TAG) @ Rz.T + np.r_[uv, 0]) @ R.T + c
      k += 1
  return truth


class Renderer:
  def __init__(self, truth):
    self.truth = truth
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    self.TEX = 240
    self.tex = {}
    for i in truth:
      t = np.full((self.TEX, self.TEX), 255, np.uint8)
      s = int(self.TEX * TAG / ST)
      o = (self.TEX - s) // 2
      m = cv2.aruco.generateImageMarker(dic, i, 6, borderBits=1)
      t[o : o + s, o : o + s] = cv2.resize(m, (s, s), interpolation=cv2.INTER_NEAREST)
      self.tex[i] = t
    self.face_of = {}
    for i, cor in truth.items():
      for f in FACE_NAMES:
        R, c = face_frame(f, E)
        if abs((cor.mean(0) - c) @ R[:, 2]) < 1e-6:
          self.face_of[i] = f

  @staticmethod
  def proj(P):
    return cv2.projectPoints(np.asarray(P, float), np.zeros(3), np.zeros(3), K, DIST)[0].reshape(-1, 2)

  def _paste(self, img, tex, dst):
    x0, y0 = np.floor(dst.min(0)).astype(int) - 2
    x1, y1 = np.ceil(dst.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
      return
    n = tex.shape[0]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), (dst - [x0, y0]).astype(np.float32))
    roi = (x1 - x0, y1 - y0)
    warped = cv2.warpPerspective(tex, M, roi, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(tex, 255), M, roi)
    sub = img[y0:y1, x0:x1]
    sub[mask > 128] = warped[mask > 128]

  def render(self, T, occluders=0):
    img = np.full((H, W), 70, np.uint8)
    faces = []
    for f in FACE_NAMES:
      R, c = face_frame(f, E)
      cc = T[:3, :3] @ c + T[:3, 3]
      if (T[:3, :3] @ R[:, 2]) @ (-cc) > 0.05 * np.linalg.norm(cc):
        faces.append((np.linalg.norm(cc), f, R, c))
    for _, f, R, c in sorted(faces, key=lambda x: -x[0]):
      poly = self.proj((square(E) @ R.T + c) @ T[:3, :3].T + T[:3, 3])
      cv2.fillConvexPoly(img, poly.astype(np.int32), 150, cv2.LINE_AA)
      for i, cor in self.truth.items():
        if self.face_of[i] != f:
          continue
        x = cor[1] - cor[0]
        y = cor[0] - cor[3]
        Rt = np.stack([x / np.linalg.norm(x), y / np.linalg.norm(y), R[:, 2]], 1)
        sticker = square(ST) @ Rt.T + cor.mean(0)
        self._paste(img, self.tex[i], self.proj(sticker @ T[:3, :3].T + T[:3, 3]))
    ctr = self.proj(T[:3, 3][None])[0]
    for _ in range(occluders):  # finger-like dark blobs near the cube
      p = ctr + rng.normal(0, 45, 2)
      axes = (int(rng.uniform(15, 35)), int(rng.uniform(40, 90)))
      cv2.ellipse(img, tuple(p.astype(int)), axes, rng.uniform(0, 180), 0, 360, int(rng.uniform(40, 110)), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def check(name, ok, detail):
  print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
  return ok


def main():
  t_start = time.time()
  truth = place_tags()
  rend = Renderer(truth)
  det = CubePoseEstimator(K, DIST, truth, TAG, E)  # only its detector is used for the recording
  results = []

  print("1/2 calibration on a rendered hand-held sequence ...", flush=True)
  keys = Rotation.random(12, random_state=3)
  slerp = Slerp(np.linspace(0, 1, 12), keys)
  frames = []
  for s in np.linspace(0, 1, 500):
    T = to_T(slerp([s]).as_matrix()[0], [0.03 * np.sin(9 * s), 0.02 * np.cos(7 * s), 0.30 + 0.05 * np.sin(5 * s)])
    d = det.detect(rend.render(T, occluders=int(rng.integers(0, 2))))
    if len(d) >= 2:
      frames.append(d)
  tag_map, rep = solve(frames, K, DIST, TAG, E, verbose=False)
  # the calibration picks its own axis labels: compare up to the 24 rotations of the cube
  syms = [
    np.array(P) * np.array(s)[:, None]
    for P in itertools.permutations(np.eye(3))
    for s in itertools.product([1, -1], repeat=3)
  ]
  syms = [S for S in syms if np.isclose(np.linalg.det(S), 1)]
  common = sorted(set(tag_map) & set(truth))
  S = min(syms, key=lambda S: sum(np.linalg.norm(tag_map[i] @ S.T - truth[i], axis=1).mean() for i in common))
  err = np.array([np.linalg.norm(tag_map[i] @ S.T - truth[i], axis=1).max() for i in common]) * 1000
  edges = list(rep["edge_measured_mm"].values())
  results.append(check("tags in the map", len(common) >= 20, f"{len(common)}/24"))
  results.append(
    check("tag corner error", np.median(err) < 1.0, f"median {np.median(err):.2f} mm, max {err.max():.2f} mm")
  )
  results.append(check("cube edge", all(abs(e - 60) < 1.5 for e in edges), f"{edges} mm (true 60)"))
  results.append(check("faces found", len(rep["faces"]) == 6, f"{len(rep['faces'])}"))

  print("2/2 tracking a 0.3 rad/s rotation with finger occlusion ...", flush=True)
  est = CubePoseEstimator(K, DIST, tag_map, TAG, E)
  ses = Session(est, frame_mode="cam")
  tilt = np.radians(45)  # camera looks down at 45 deg: world 'up' in the camera frame
  up = np.array([0.0, -np.cos(tilt), -np.sin(tilt)])
  x = np.array([1.0, 0.0, 0.0])
  R_cam_ref = np.stack([x, np.cross(up, x), up], 1)
  center = np.array([0.0, 0.0, 0.30])
  R0 = Rotation.random(random_state=5).as_matrix()
  rate, fps, n = 0.30, 30.0, 450
  rot_err = []
  for i in range(n):
    ang = rate * i / fps  # counter-clockwise about 'up' (the right hand's rewarded direction)
    wob = Rotation.from_euler("xy", [4 * np.sin(i / 25), 3 * np.cos(i / 31)], degrees=True).as_matrix()
    R = R_cam_ref @ Rotation.from_rotvec([0, 0, ang]).as_matrix() @ wob @ R_cam_ref.T @ R0
    r = ses.step(i / fps, est.detect(rend.render(to_T(R, center), occluders=int(rng.integers(1, 4)))))
    if r is not None:
      Rc = r["T"][:3, :3] @ S.T
      rot_err.append(np.degrees(np.linalg.norm(Rotation.from_matrix(Rc @ R.T).as_rotvec())))
  rot_err = np.array(rot_err)
  results.append(check("frames with a pose", len(rot_err) / n > 0.85, f"{len(rot_err)}/{n}"))
  # frames that see a single tag are limited to ~5-12 deg by the small tag; the rest are well under 1 deg
  results.append(
    check(
      "rotation error",
      np.percentile(rot_err, 99) < 6 and rot_err.max() < 15,
      f"median {np.median(rot_err):.2f}, p99 {np.percentile(rot_err, 99):.2f}, max {rot_err.max():.2f} deg",
    )
  )
  track = {k: list(v) for k, v in ses.trk.items()}
  track["t"] = np.asarray(track["t"])
  summary, _ = analyze(track, "right", to_T(R_cam_ref, center))
  results.append(
    check(
      "yaw rate via eval_yaw.analyze",
      abs(summary["yaw_rate_rad_s"] - rate) < 0.015 and not summary["dropped"],
      f"{summary['yaw_rate_rad_s']} rad/s (true {rate}), dropped={summary['dropped']}",
    )
  )
  print(f"{'ALL PASS' if all(results) else 'SOME CHECKS FAILED'} ({time.time() - t_start:.0f} s)")
  sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
  main()
