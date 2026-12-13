# Live cube pose from a RealSense camera (AprilTag-style ArUco stickers)

This module measures the real cube's 6D pose **live, at 30 fps**, with an Intel RealSense D405. It is
the perception module for the real-robot runs:

- measure a rollout's yaw rate, drift from HOME, tilt and drops, with the same definitions as the
  offline iPhone tool `../eval_yaw.py` (it calls its `analyze()`);
- give a ground truth to check the tactile `CubeEstimator` on the real hand;
- stream the pose over ZMQ, ready for a future vision input to the policy (SO(3) plan, step 3).

It does not touch the policy, its observations or `parity_check.py`.

Compared with the offline tool in `deploy/vision/`:

| | `deploy/vision/` (offline) | `deploy/vision/live/` (this) |
|---|---|---|
| Camera | iPhone video, processed afterwards | RealSense D405, live |
| Tags | one tag36h11 per face, fixed placement | 24 small ArUco 4×4 stickers (15 mm), **stuck anywhere**, then calibrated |
| Occlusion | a finger on a tag hides that face | about 4 tags per face, so a fingertip on the face centre leaves the corners visible |
| Metrics | `eval_yaw.py` | `analyze_run.py`, which calls `eval_yaw.analyze()` |

All commands run from `code/in-hand-rotation-mjlab/`. The extra packages are not project dependencies:

```bash
R="uv run --no-project --with-requirements deploy/vision/live/requirements.txt python deploy/vision/live"
```

`pyrealsense2` comes as a pip wheel: no librealsense install or udev rule is needed (tested on Ubuntu 20.04,
Python 3.12).

## 0. Hardware

- **Camera:** an Intel RealSense D405 on a **USB 3** port.
  - `$R/rs_preview.py` shows colour and depth side by side.
  - The D405 is a close-range camera: depth is best at 7–50 cm.
- **Placement:**
  - Fix the camera rigidly to the hand's mount, **25–35 cm** from the cube.
  - Look down at it at 45–55° from the wrist side, so the top face and one side face are visible.
  - Closer and two faces visible is much better. Measured jitter: 0.06° at 24 cm with 8 tags in view, against 0.76° at 41 cm with 3 tags.

## 1. Print and stick the tags

1. **Print** `cube_stickers.pdf` (or regenerate it with `$R/make_sticker_sheet.py`). Use **matte** sticker paper, at
   "actual size". The scale does not have to be exact: the calibration measures the printed size
   from the known cube edge. Ours came out at 14.0 mm instead of 15 mm.
2. **Stick the tags anywhere.** Any id can go on any face, in any rotation.
   - Put about 4 on each face, spread out (e.g. near the corners).
   - Keep the face centres free for the fingertips.
   - Never wrap a sticker over an edge.
   - Keep the white border around each tag intact.
   - Don't use the same id twice.
3. **Reference tag** (id 49, optional but needed for yaw about the vertical): stick it **flat and face-up** on the
   hand mount, where the camera always sees it. It defines "up" (its z axis) and the frame the pose is given in.
   Measure its black square with a ruler and pass it as `--ref-mm`. Ours should be about 37.3 mm: 40 mm printed at the
   same 93 % scale as the cube tags.

## 2. Calibrate the tag placement (once per sticking, ~2 min)

```bash
$R/cube_calib.py record --edge-mm 60
```

1. Turn the cube slowly by hand in front of the camera, at 25–35 cm, for 1–2 minutes.
   - Show every face, and above all **every edge between two faces**: tags on two faces seen together are what links the faces.
   - Hold the cube by its edges and corners.
2. The window lists any tag with fewer than 20 views. Press **q** when it says every tag has 20 or more.
3. The solve runs straight away (about 1 min) and writes `cube_tag_map.json` next to the scripts, where
   `cube_pose.py` looks for it. The recording is kept in `outputs/vision/live/calib_frames.npz`; re-solve it
   with `$R/cube_calib.py solve outputs/vision/live/calib_frames.npz --edge-mm 60`.

Check the printout:

| Line | Good value |
|---|---|
| `faces (tag ids)` | 6 faces, with the ids you stuck on each |
| `face normal error` | under 1° (the faces of a cube are orthogonal) |
| `auto scale ... inferred printed tag size` | the size of the black squares you measure with a ruler |
| `max tag off-plane` | under 0.5 mm (a larger value means a sticker is not flat) |
| `final RMS` | under 1 px |

The committed `cube_tag_map.json` belongs to **our** 60 mm cube as tagged on 2026-11-27: 23 tags, ids 0–23
except 18, printed at 14.0 mm. Re-stick any tag and you must calibrate again.

## 3. Live pose

```bash
$R/cube_pose.py --ref-mm 37.3
```

- **Window:** the camera view with the cube's wire-frame and axes (x red, y green, z blue). A side panel shows:
  - position in mm;
  - roll/pitch/yaw and the quaternion;
  - angular velocity;
  - the accumulated rotation about the frame's z (turns);
  - the tags used, the reprojection error, and whether the reference is locked.
- **Keys:** `r` resets the turn counter, `s` saves a snapshot, `q` quits.
- **Frame:**
  - Poses are in the **reference-tag frame** once the reference has been seen 30 times. It is then averaged and frozen, since the camera is assumed static (`--ref-live` for a moving camera).
  - Before that, poses are in the camera frame (x right, y down, z forward).
  - `--frame ref` withholds output until the reference is locked; `--frame cam` never uses it.
- **Speed:** 30 fps at 1280×720, about 10–15 ms per frame on a laptop CPU.

## 4. Measure a policy rollout

Run the tracker next to the policy server, on the same machine or with NTP-synced clocks: both stamp with `time.time()`.

```bash
# terminal A: policy server as usual, with --record (see deploy/README.md)
uv run --with pyzmq ... python deploy/policy_server.py --task ... --checkpoint ... --record outputs/real/run1.npz
# terminal B: the camera
$R/cube_pose.py --ref-mm 37.3 --track outputs/vision/live/run1.npz --log outputs/vision/live/run1.csv
# afterwards
$R/analyze_run.py outputs/vision/live/run1.npz --hand right --policy-record outputs/real/run1.npz
```

`analyze_run.py` writes `run1.json`, `run1.csv` and `run1.png`. `--policy-record` trims the analysis to the policy's run. The metrics are those of
`../eval_yaw.py`:
- `yaw_rate_rad_s`: yaw rate in the rewarded direction (right hand: counter-clockwise from above), from a line fit up to the first drop, also given per 10 s window;
- `max_drift_mm` from the start position;
- `max_tilt_deg`;
- `in_reward_region_fraction`: time within 20 mm and 0.35 rad;
- `dropped`: more than 30 mm from the start, or untracked for more than 3 s.

These answer the real-hand success criteria in `code/README.md`: at least 0.15 rad/s, and within 2 cm of HOME.

Without a reference tag in view, `--ref-from-start` takes "up" from the cube's starting pose. This assumes the cube starts flat.

## 5. Live stream (ZMQ)

`$R/cube_pose.py --pub tcp://*:5557` publishes one JSON message per frame:

| Field | Meaning |
|---|---|
| `t` | `time.time()` when the frame arrived |
| `valid` | `false` if the cube is not tracked in this frame; the pose fields below are then missing |
| `frame` | `"ref"` or `"cam"` |
| `pos` | cube centre in metres, in `frame` |
| `quat_wxyz` | cube orientation in `frame` |
| `omega` | angular velocity in rad/s, smoothed, in `frame` |
| `yaw_accum` | accumulated rotation about `frame`'s z in rad. It counts full turns; `r` in the window resets it |
| `tags`, `reproj_px` | tags used and reprojection error |

`$R/pose_listen.py` is a minimal subscriber to copy from. It uses `zmq.CONFLATE`, so only the newest pose is kept.

The cube frame's axes are the cube's edges, as fixed by the calibration. Which face is which is arbitrary, so use
the relative rotation from a start pose (as `analyze_run.py` does) rather than absolute angles.

## 6. Accuracy and checks

- **`$R/selftest.py`** (about 3 min, no camera) renders a cube with 24 randomly placed stickers.
  - It calibrates from a hand-held sequence, then tracks a 0.3 rad/s rotation with finger-like occluders.
  - Last result, ALL PASS:
    - map corners within 0.45 mm (median);
    - measured edge 60.7 mm;
    - 91 % of frames with a pose;
    - rotation error 0.24° median, 5° p99, 9.6° max;
    - yaw rate 0.3007 rad/s, true 0.3.
- **Real camera, D405, our cube:**
  - static jitter 0.06° at 24 cm with 8 tags, 0.76° at 41 cm with 3 tags;
  - the accumulated angle drifted 0.6° in 91 min while static;
  - reprojection error 0.4–0.7 px.
- **Scale cross-check against the D405 depth:** distances from the tags agree with the depth sensor to about 1.5 %. This is about 5 mm at 35 cm, and does not affect angles.

## Files

| File | What it does |
|---|---|
| `cube_model.py` | Tag dictionary and sizes, detector, sub-pixel edge-line corner refinement, RealSense start-up, tag-map I/O |
| `make_sticker_sheet.py`, `cube_stickers.pdf` | A4 sheet of 24 stickers (ids 0–23) and the reference tag (id 49) |
| `cube_calib.py` | Calibration: `record` (camera) and `solve` (bundle adjustment, faces, centre, auto scale) |
| `cube_tag_map.json` | Calibrated map of our cube |
| `cube_pose.py` | Live tracker: window and panel, `--log`, `--track`, `--pub`, `--save-dets` / `--replay` |
| `analyze_run.py` | Rollout metrics from a track, via `../eval_yaw.analyze()` |
| `pose_listen.py` | Example ZMQ subscriber |
| `rs_preview.py` | Colour and depth preview, for setting up the camera |
| `selftest.py` | Synthetic end-to-end test |
| `requirements.txt` | Extra packages for `uv run --with-requirements` |

## Known limits and troubleshooting

- **Frames that see a single tag** are accurate only to about 5–12°: a small tag barely constrains its tilt.
  - A tighter per-frame jump gate (20° instead of 45°) rejects the wrong ones.
  - Seeing two faces, the error is well under 1°.
- **Occlusion:** if no tag is visible, the frame has no pose, and the panel shows CUBE LOST.
- **Corners:** OpenCV's SUBPIX corner refinement pulls small-tag corners about 0.3 px inwards, which is a 2–4 % scale error. `refine_edges()` re-fits each corner from the tag's edge lines instead. Keep it if you change the detector.
- **Low frame rate:** auto exposure can stretch frames in dim light. The script sets `auto_exposure_priority = 0`; add light if the image is dark.
- **"Tag map does not fit" / no pose with the cube in view:** the tags were re-stuck or this is another cube. Run the calibration again.
- **"reference tag was never locked":** the id-49 tag was not in view, or `--ref-mm` is wrong.
- **Two machines** (camera on one, policy server on another): sync the clocks (NTP), or the `--policy-record` trim is off by the clock difference.
