# Measuring the real cube's rotation (AprilTags, iPhone on a tripod)

> **Live alternative:** [`live/`](live/README.md) does the same measurement live at 30 fps with a RealSense D405,
> with freely stuck small tags (calibrated once) that survive fingertip occlusion better. It reuses `eval_yaw.analyze()`,
> so the metrics are identical, and it can stream the pose over ZMQ.

This measures the real cube's yaw rate, drift and drops, to compare with simulation. It runs
offline on a video you record during a rollout, so phone latency doesn't matter and the policy
loop is untouched. OpenCV comes in per run via `uv run --with opencv-python-headless`, so the
project dependencies are unchanged.

| File | What it does |
|---|---|
| `make_tag_sheet.py` | Print-ready PDF: the six cube-face tags and the reference tag (tag36h11), at exact size. |
| `calibrate_camera.py` | Phone camera intrinsics from a checkerboard video. |
| `eval_yaw.py` | Video → per-frame cube pose relative to the reference tag → yaw rate, drift, tilt, drop. Writes CSV, JSON and a plot. |
| `cube_tags.py` | Tag placement and pose estimation: each tag alone, or a joint fit over all visible tags. |
| `selftest.py` | Renders videos with known motion and checks `eval_yaw.py` against them. |

```bash
R="uv run --with opencv-python-headless python deploy/vision"
```

## 1. Make the cube and place the reference tag

1. `$R/make_tag_sheet.py --out outputs/vision/cube_tags.pdf`. Print at **100% / actual size** on
   **matte** paper (gloss glare breaks detection), then measure the 50 mm scale bar.
2. Use a 75 mm cube of about 100 g, like the training cube (3D-printed or wooden). Cut each tag
   along its dashed square and stick it centred on the face its label names, top edge as labelled.
   - Tag 0 goes on top, with its top edge toward the face carrying tag 4.
   - Tags 2–5 go on the sides, with their top edges toward tag 0.
   - Tag 1 goes on the bottom.
   - A fingertip over any part of a tag's black border hides that tag, so keep the borders flat
     and clean.
3. Glue the reference tag (id 10, page 2) **flat and face-up on a horizontal surface** next to
   the hand, such as the mount base, where it stays in view and nothing covers it. Yaw is measured
   about its upward axis, i.e. the palm normal for the palm-up hand.

## 2. Set up the iPhone and calibrate

- Put the phone on a tripod about 40–60 cm away, looking down at 30–60°, so the cube's top face and
  the reference tag are both in view.
- Use the 1× lens with macro control off, so the phone doesn't switch lenses up close.
- Record at 1080p or 4K, 30 or 60 fps, with AE/AF lock on (long-press on the cube).
- Use the same settings for calibration and every run.
- To calibrate, record about 30 s of a printed checkerboard moved through the whole frame and
  tilted, then:
  ```bash
  $R/calibrate_camera.py --input calib.mov --cols 9 --rows 6 --square-mm 25 --out outputs/vision/iphone_intrinsics.json
  ```
  `--cols/--rows` count **inner** corners. The rms should be under 1 px.
  Without a calibration, `eval_yaw.py --hfov-deg 70` gives approximate positions; yaw is barely affected.

## 3. Record and evaluate a rollout

Start recording, run the policy (`deploy/real_world/deploy.py`), place the cube, press Enter, and
let it run, e.g. 60 s or until the cube drops. Copy the video to this machine, then:

```bash
$R/eval_yaw.py --video run1.mov --intrinsics outputs/vision/iphone_intrinsics.json --hand left \
  --start-s 12 --out outputs/vision/run1 --annotate outputs/vision/run1_check.mp4
```

- **`--start-s`**: the video time when you pressed Enter.
- **`--annotate`**: draws the detected tags and axes, so you can check the tracking.
- **Output:** `run1.json` (summary), `run1.csv` (per frame) and `run1.png` (yaw, drift and tilt
  over time).

**What it reports**, measured up to the first drop:

| Field | Meaning |
|---|---|
| `yaw_rate_rad_s` | Rotation rate, positive = the rewarded direction (left hand: clockwise seen from above). Compare with the sim's **0.344 rad/s** (`fraction_of_sim_rate`). |
| `yaw_rate_per_10s_window_rad_s` | Whether it stays steady or slows down. |
| `in_reward_region_fraction` | Time within 20 mm of the start and 0.35 rad of tilt, where the sim reward counts rotation fully. |
| `dropped`, `drop_time_s` | First move of more than 30 mm from the start (`--drop-mm`), or more than 3 s untracked. |
| `cube_tracked_fraction`, `median_reprojection_px` | Tracking quality. Below about 70% tracked, use larger tags, move the camera, or check glare. |

## Self-test

```bash
$R/selftest.py
```
It renders a cube turning clockwise at 0.30 rad/s, with fingertip occluders and 0.4 s blackouts.
It recovers 0.300 rad/s with a median yaw error of 0.1° (max 1.5°), with the cube tracked in 84% of
frames. It detects a slide-off starting at 20.0 s at 20.13 s.
