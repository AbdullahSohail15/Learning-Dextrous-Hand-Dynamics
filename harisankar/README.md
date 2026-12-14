# Harisankar | Right Inspire RH56E2 experiments

This folder contains Steps 1–10 of the right-hand project, including the calibration, learned models, simulation and hardware trials, plots, and analysis scripts.

| Step | What it does |
| --- | --- |
| **1. Calibrate the right hand** | Measures each actuator’s range and speed, maps raw encoder values to degrees, and checks control-loop timing. |
| **2. Self-exploration** | Runs selected motions on the real hand, records commands and measured positions, fits the dynamics model, and validates predictions on held-out hardware data. |
| **3. First model-based gesture** | Uses the learned model with CEM-MPC to run **Open**, then compares the model rollout with the real hand. |
| **4. Compare two controllers** | Tests direct control and CEM-MPC on **Open, Thumbs Up, and Point** on the real hand. |
| **5. Change the starting pose** | Compares direct control and CEM-MPC on **Point** from near-open and partly curled starts. |
| **6. Chain gestures together** | Runs **Open → Point → Thumbs Up → Open** continuously and compares direct control with CEM-MPC. |
| **7. Add the full stack** | Adds planning, tracking, and a clearance filter. Compares the full stack with direct control and CEM-MPC on the same sequence in MuJoCo and on hardware. |
| **8. Benchmark all 12 gestures** | Tests all three controllers on 12 matched gestures in simulation and on the real hand. Also evaluates a waypoint rule to reduce finger shaking. |
| **9. Measure command delay** | Estimates a shared **85 ms** delay from right-hand data, measures motion-onset timing in repeated **Fist** trials, and tests the delay-aware model. |
| **10. Evaluate the waypoint fix** | Compares the original controller, waypoint rule, and a rate limiter. Measures joint reversals, tracking error, settling time, clearance, and stops. |
| **11. Live teleoperation and replay** | Maps your right-hand motion from asMagic to the MuJoCo twin and the real Inspire hand. Supports recording, saving, and replaying motions. |

Step 11 is listed for project context. This contribution contains the code and results for Steps 1–10.

## Run from the repository root

These experiments use the shared `INSPIRE` and `SHADOW` code and the `REAL_WORLD` serial driver. This contribution uses MuJoCo for its simulation and live visualizations.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy torch matplotlib pillow mujoco
.venv/bin/python -m pip install -e REAL_WORLD/inspire_rh56e2_driver
```

Use a fresh result folder for new runs. The physical commands require the hand clear and an operator at the bench with access to the power cutoff. Replace `/dev/cu.usbserial-ADAPTER` with your device.

### Calibration and self-exploration

```bash
.venv/bin/python harisankar/step_1/calibrate_right_hand.py --fake

.venv/bin/python harisankar/step_2/self_explore_right_hand.py --fake
```

For a physical run, use the reviewed Step 1 calibration path printed by the calibration script.

```bash
.venv/bin/python harisankar/step_1/calibrate_right_hand.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench

.venv/bin/python harisankar/step_2/self_explore_right_hand.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench \
  --servo-map path/to/right_hand_calibration.candidate.json
```

The gesture benchmarks use the archived Step 2 fit under `step_2/runs/right_hand_20261208_123213_067458/20261208_123214/`. The [Step 2 window comparison](step_2/held_out_hardware_window_errors.png) shows the nominal, unregularized, and regularized fits on the same held-out hardware windows.

### Open, Point, and gesture sequences

- [Step 3](step_3/) compares the Open rollout and physical Open motion. Its `compare_gesture.py` takes `--port`, `--at-bench`, and a fresh `--output` directory.
- [Step 4](step_4/) uses `benchmark_controllers.py` for Open, Thumbs Up, and Point. Use `--fake` for a serial test or `--port` and `--at-bench` on hardware.
- [Step 5](step_5/README.md) uses `compare_starting_poses.py` for Point from the two starting poses.
- [Step 6](step_6/README.md) uses `compare_sequence.py` for the continuous four-pose sequence.
- [Step 7](step_7/README.md) uses `compare_three_controllers.py` for the matched controller comparison. Run `--simulate` first and pass its summary via `--rehearsal` for a physical run.

### Benchmark, delay, and smoothing

```bash
.venv/bin/python harisankar/step_8/benchmark_gestures.py \
  --simulate --output harisankar/step_8/repeats/paper_01

.venv/bin/python harisankar/step_9_find_common_delay/fit_delay_models.py

.venv/bin/python harisankar/step_10/compare_smoothing.py \
  --output harisankar/step_10/repeats/paper_01
```

The other launch options are in [Step 8](step_8/README.md), [Step 9](step_9_find_common_delay/README.md), and [Step 10](step_10/README.md). The [36 matched physical attempts](step_8/physical_summary.json) and [36 matched MuJoCo runs](step_8/mujoco_summary.json) are archived alongside the per-gesture traces. Generate videos with `step_8/render_twins.py` and FFmpeg.

### Live MuJoCo twin

The annotated live twin in Steps 3 and 8 uses the right-hand model from the [Inspire RH56E2 SDK](https://github.com/Ghiara/Inspire_Hand_SDK_RH56E2). Download it separately to keep its assets and license together.

```bash
git clone https://github.com/Ghiara/Inspire_Hand_SDK_RH56E2.git harisankar/.rh56-model
git -C harisankar/.rh56-model checkout 10402f43d4cddb8f0af797db877643a89dc9c206

.venv/bin/mjpython harisankar/step_8/live_gesture_demo.py --simulate --loop
```

Click the MuJoCo window and press Space to start. Press Q to stop. To run the same demo on the physical hand, replace `--simulate` with `--port /dev/cu.usbserial-ADAPTER --at-bench`.
