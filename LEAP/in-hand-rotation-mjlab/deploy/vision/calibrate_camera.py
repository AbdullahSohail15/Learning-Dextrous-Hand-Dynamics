"""Camera intrinsics from a video (or photos) of a printed checkerboard.

  uv run --with opencv-python-headless python deploy/vision/calibrate_camera.py \
    --input calib.mov --cols 9 --rows 6 --square-mm 25 --out outputs/vision/iphone_intrinsics.json

Record it with the same phone, lens, resolution and zoom as the evaluation video, focus locked
(long-press to AE/AF-lock in the camera app). Move the board through the whole frame and tilt it.
``--cols/--rows`` count INNER corners.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np


def _frames(src: str, max_frames: int):
  paths = sorted(glob.glob(os.path.join(src, "*"))) if os.path.isdir(src) else None
  if paths:
    for pth in paths[:max_frames * 10]:
      img = cv2.imread(pth)
      if img is not None:
        yield img
    return
  cap = cv2.VideoCapture(src)
  n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
  step = max(1, n // (max_frames * 3))
  i = 0
  while True:
    ok, img = cap.read()
    if not ok:
      break
    if i % step == 0:
      yield img
    i += 1


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--input", required=True, help="video file or a folder of photos")
  p.add_argument("--cols", type=int, default=9)
  p.add_argument("--rows", type=int, default=6)
  p.add_argument("--square-mm", type=float, required=True)
  p.add_argument("--max-frames", type=int, default=60)
  p.add_argument("--out", default="outputs/vision/iphone_intrinsics.json")
  a = p.parse_args()

  pattern = (a.cols, a.rows)
  objp = np.zeros((a.cols * a.rows, 3), np.float32)
  objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_mm / 1e3
  obj_pts, img_pts, size = [], [], None
  for img in _frames(a.input, a.max_frames):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]
    ok, corners = cv2.findChessboardCornersSB(gray, pattern)
    if ok:
      obj_pts.append(objp)
      img_pts.append(corners)
    if len(obj_pts) >= a.max_frames:
      break
  if len(obj_pts) < 10:
    raise SystemExit(f"Only {len(obj_pts)} views with the {a.cols}x{a.rows} board found; need >= 10.")
  rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  with open(a.out, "w") as f:
    json.dump({"K": K.tolist(), "dist": dist.reshape(-1).tolist(), "width": size[0], "height": size[1],
               "rms_px": rms, "views": len(obj_pts)}, f, indent=2)
  print(f"{len(obj_pts)} views, reprojection rms {rms:.3f} px -> {a.out}")
  if rms > 1.0:
    print("warning: rms > 1 px; check the board is flat, the square size is right, and focus was locked")


if __name__ == "__main__":
  main()
