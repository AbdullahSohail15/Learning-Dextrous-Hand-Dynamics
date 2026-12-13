"""Make a Tac3D config tolerate the sensor's camera image being offset from its factory marker reference.

  uv run --with opencv-python-headless python deploy/tactile/reregister_markers.py <frame_1920x1080.png> <factory cfg dir> <out cfg dir>

Why: Tac3D-Core matches the dots it sees to DMP4_by_Zhang/markers.txt (and finds the grid corners from seeds.txt). If the
camera image is offset from the factory reference by more than the tracker's `tolerance` (4 px), every frame is discarded
("The average error in feature matching is too large") and the sensor streams exact zeros. This fits, per stereo view
(markers 0-399 and 400-799), an affine map from the factory marker positions to the dots in the current frame (flipped
like the config's InputSource flipX/flipY), and writes a copy of the config with the grid seeds (seeds.txt) moved by
that map and the DMP4 `tolerance` raised to cover the offset. markers.txt itself must stay as shipped: Tac3D-Core
integrity-checks it (an edited copy fails with "Incompatible configuration file (0x41)"). Everything else (camera model,
force matrix) is copied unchanged. The frame must be taken with the pad untouched.
"""
import os
import shutil
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

frame, src, dst = sys.argv[1:4]
yaml = open(os.path.join(src, "sensor.yaml"), encoding="utf-8").read()
flip_x = "flipX: true" in yaml
flip_y = "flipY: true" in yaml
g = cv2.cvtColor(cv2.imread(frame), cv2.COLOR_BGR2GRAY)
if flip_x and flip_y:
  g = cv2.flip(g, -1)
elif flip_x:
  g = cv2.flip(g, 1)
elif flip_y:
  g = cv2.flip(g, 0)
bw = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -12)
_, _, st, cen = cv2.connectedComponentsWithStats(bw)
area = st[1:, cv2.CC_STAT_AREA]
dots = cen[1:][(area >= 20) & (area <= 1500)]

m = np.loadtxt(os.path.join(src, "DMP4_by_Zhang", "markers.txt"), delimiter=",")
seeds = np.loadtxt(os.path.join(src, "DMP4_by_Zhang", "seeds.txt"), delimiter=",")
n_view = len(m) // 2
tree = cKDTree(dots)
worst = 0.0
new_m = m.copy()
new_seeds = seeds.copy()
for v in range(2):
  sl = slice(v * n_view, (v + 1) * n_view)
  P = np.eye(3)[:, :2]  # identity affine [x y 1] @ P
  for radius in (20.0, 6.0, 3.0):  # coarse-to-fine: fit, re-match with a tighter radius, refit
    pred = np.c_[m[sl], np.ones(n_view)] @ P
    dist, idx = tree.query(pred, distance_upper_bound=radius)
    ok = np.isfinite(dist)
    if ok.sum() < 0.8 * n_view:
      sys.exit(f"view {v}: only {ok.sum()}/{n_view} markers matched within {radius} px; is the pad untouched / is this the right sensor?")
    P, *_ = np.linalg.lstsq(np.c_[m[sl][ok], np.ones(ok.sum())], dots[idx[ok]], rcond=None)
  pred = np.c_[m[sl], np.ones(n_view)] @ P
  res = np.linalg.norm(pred[ok] - dots[idx[ok]], axis=1)
  shift = (pred - m[sl]).mean(0)
  print(f"view {v}: {ok.sum()}/{n_view} matched, mean shift ({shift[0]:+.2f}, {shift[1]:+.2f}) px, fit residual {res.mean():.2f} px "
        f"(before: {np.linalg.norm(m[sl][ok] - dots[idx[ok]], axis=1).mean():.2f} px)")
  new_m[sl] = pred
  worst = max(worst, float(np.percentile(np.linalg.norm(m[sl][ok] - dots[idx[ok]], axis=1), 95)))
  s = (seeds[:, 0] >= v * n_view) & (seeds[:, 0] < (v + 1) * n_view)
  new_seeds[s, 1:3] = np.c_[seeds[s, 1:3], np.ones(s.sum())] @ P

if os.path.abspath(dst) != os.path.abspath(src):
  shutil.copytree(src, dst, dirs_exist_ok=True)
np.savetxt(os.path.join(dst, "DMP4_by_Zhang", "seeds.txt"), np.rint(new_seeds), fmt="%d", delimiter=",")
import re
y = open(os.path.join(src, "sensor.yaml"), encoding="utf-8").read()
tol0 = int(re.search(r"\n    tolerance: (\d+)", y).group(1))
tol = max(tol0, int(np.ceil(worst + 2.0)))  # 95th-percentile marker offset + 2 px margin
y = re.sub(r"(\n    tolerance: )\d+", rf"\g<1>{tol}", y, count=1)
open(os.path.join(dst, "sensor.yaml"), "w", encoding="utf-8", newline="").write(y)
print(f"wrote {dst}: seeds shifted, tolerance {tol0} -> {tol} (95th-pct marker offset {worst:.1f} px); markers.txt kept as shipped")
