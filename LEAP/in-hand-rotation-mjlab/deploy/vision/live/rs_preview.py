#!/usr/bin/env python3
"""Live RealSense (D405) preview: color | depth side by side.
Keys: q/ESC quit, s save snapshot, +/- change depth display range, mouse hover shows distance."""

import time
import cv2
import numpy as np
import pyrealsense2 as rs

W, H, FPS = 848, 480, 30
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
prof = pipe.start(cfg)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)

max_m = 0.5  # depth colormap range (D405 sweet spot 0.07-0.5 m)
mouse = [W // 2, H // 2]


def on_mouse(ev, x, y, *_):
  mouse[0], mouse[1] = x % W, y


win = "RealSense D405 preview (q quit, s save, +/- range)"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, W * 2, H)
cv2.setMouseCallback(win, on_mouse)
t_last, fps = time.time(), 0.0
try:
  while True:
    f = align.process(pipe.wait_for_frames())
    d_frame, c_frame = f.get_depth_frame(), f.get_color_frame()
    if not d_frame or not c_frame:
      continue
    depth = np.asanyarray(d_frame.get_data()).astype(np.float32) * scale
    color = np.asanyarray(c_frame.get_data()).copy()
    dvis = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(depth, 0, max_m), alpha=255.0 / max_m), cv2.COLORMAP_TURBO)
    dvis[depth == 0] = 0  # invalid = black
    now = time.time()
    fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
    t_last = now
    mx, my = mouse
    dist = depth[my, mx]
    for img in (color, dvis):
      cv2.drawMarker(img, (mx, my), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
    txt = f"{fps:4.1f} fps | cursor {dist * 1000:5.0f} mm | range 0-{max_m * 100:.0f} cm"
    out = np.hstack([color, dvis])
    cv2.putText(out, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(out, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.imshow(win, out)
    k = cv2.waitKey(1) & 0xFF
    try:  # Qt backend raises instead of returning <1 once the window is closed
      closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
      closed = True
    if k in (ord("q"), 27) or closed:
      break
    if k == ord("s"):
      fn = time.strftime("rs_snap_%Y%m%d_%H%M%S.png")
      cv2.imwrite(fn, out)
      print("saved", fn, flush=True)
    if k in (ord("+"), ord("=")):
      max_m = min(max_m + 0.1, 3.0)
    if k == ord("-"):
      max_m = max(max_m - 0.1, 0.1)
finally:
  pipe.stop()
  cv2.destroyAllWindows()
