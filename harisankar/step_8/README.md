# Step 8 — Checkpoint 3 Inspire gesture benchmark

This benchmark covers the 12 gesture names on Checkpoint 3, slide 24. Each gesture has its own folder with separate results for direct control, CEM-MPC, and the full stack. The full stack uses RRT-Connect, iLQR-MPC with TVLQR feedback, and a control barrier function with hold and replan fallback. CEM-MPC and the full stack use the right-hand dynamics model learned in Step 2.

## Protocol

- All three controllers use the same right-hand start and target within each gesture. Open starts with the fingers partly curled, and the other gestures start near-open. Controller order rotates across gestures.
- The hardware targets use the measured right-hand calibration and a thumb-clearance buffer. The adjusted poses are saved with their raw servo counts in the experiment summaries. Index Pinch, Cylinder, and Tripod are pose targets evaluated in free space.
- Success means six-joint RMSE below 2° for at least 0.5 seconds while holding the target. The physical trials also check the settled pose after the hold. Clearance values are estimates from the right-hand model and recorded joint angles.
- The rehearsal and hardware both use the servo setting `150` and the 8 mm modeled thumb guard. Hardware also uses the `200 g` hand-side force setting and the `250 g` tared-force stop threshold. The bench protocol checks actuator faults and force and omits temperature polling.
- This is one matched start per gesture and per controller in each environment.

## Folder layout

```text
gesture_01_open/
  experiment_results/     Results JSON and sampled joint traces for each controller
  plots/                  Individual joint tracking plots
  comparison/             Overlaid controller metrics and comparison JSON
  twin.mp4                 Three physical joint traces replayed in MuJoCo on a shared clock
```

| Gesture | Folder | Physical comparison |
| --- | --- | --- |
| 01 Open | [Open](gesture_01_open) | [Plot](gesture_01_open/comparison/physical.png) |
| 02 Thumbs Up | [Thumbs Up](gesture_02_thumbs_up) | [Plot](gesture_02_thumbs_up/comparison/physical.png) |
| 03 Call | [Call](gesture_03_call) | [Plot](gesture_03_call/comparison/physical.png) |
| 04 Fist | [Fist](gesture_04_fist) | [Plot](gesture_04_fist/comparison/physical.png) |
| 05 Point | [Point](gesture_05_point) | [Plot](gesture_05_point/comparison/physical.png) |
| 06 Victory | [Victory](gesture_06_victory) | [Plot](gesture_06_victory/comparison/physical.png) |
| 07 Rock | [Rock](gesture_07_rock) | [Plot](gesture_07_rock/comparison/physical.png) |
| 08 Three | [Three](gesture_08_three) | [Plot](gesture_08_three/comparison/physical.png) |
| 09 Four | [Four](gesture_09_four) | [Plot](gesture_09_four/comparison/physical.png) |
| 10 Index Pinch | [Index Pinch](gesture_10_pinch_index) | [Plot](gesture_10_pinch_index/comparison/physical.png) |
| 11 Cylinder | [Cylinder](gesture_11_cylinder) | [Plot](gesture_11_cylinder/comparison/physical.png) |
| 12 Tripod | [Tripod](gesture_12_tripod) | [Plot](gesture_12_tripod/comparison/physical.png) |

The [MuJoCo rehearsal summary](mujoco_summary.json) contains all 36 runs. All passed with zero recorded contact substeps and at least 13.81 mm of modeled thumb clearance.

## Physical results

All 36 physical controller–gesture cases were attempted. **35 passed**, including every full-stack and CEM-MPC run. Direct-control Thumbs Up stopped after an index-finger force reading of 2,356.9 g crossed the 250 g stop threshold. The stationary recheck showed zero actuator fault codes and much lower readings. The hand returned to near-open and the other gestures were completed under the same force limit. The recorded stop remains in the [physical summary](physical_summary.json).

| Controller | Passes | Mean time to 2° | Mean final RMSE | Minimum modeled clearance during holds | Peak tared force reading |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct control | 11/12 | 3.19 s | 0.430° | 13.78 mm | 158.9 g |
| CEM-MPC | 12/12 | 3.19 s | 0.442° | 13.77 mm | 158.9 g |
| Full stack | 12/12 | 3.59 s | 0.430° | 11.66 mm | 164.9 g |

The time, error, clearance, and force columns use the same 11 gestures that passed with all three controllers. The maximum measured difference between prepared starting poses was 0.225° per joint. All 12 initial RRT paths on hardware were straight routes. The full stack logged zero global replans and zero barrier fallback holds. These results cover one matched start per gesture.

## Feedback fix across all 12 gestures

The original CEM-MPC and full-stack target commands repeatedly changed direction, including during the 50 ms MuJoCo trials. The measured joint traces followed those changes. The updated controllers bound each proposed target between the last sent target and the current waypoint reference for all six joints. A change in the planned reference can still change the direction of travel. The full stack applies its control barrier function after bounding the nominal command, and the actuator-fault, force, and measured-clearance checks still apply. [Controller code](../step_7/compare_three_controllers.py)

The validation uses the Step 8 calibration, speed setting, force limit, and all 12 original start and target pairs. The first physical Victory run reached its target before the clearance guard stopped the return move. The benchmark now checks a staged return that moves the thumb joints separately before reopening the fingers. [Interrupted return record](feedback_fix/interrupted_victory_return/summary.json)

Both controllers passed all 12 gestures on the right hand and in MuJoCo. The table counts direction reversals of at least 1° across all six joints. A reversal counts when a joint moves at least 1° away from the last extreme in the opposite direction. [Comparison data](feedback_fix/reversal_comparison.json) · [Comparison plot](feedback_fix/reversal_comparison.png)

| Environment | Controller | Original measured | Updated measured | Original commands | Updated commands |
| --- | --- | ---: | ---: | ---: | ---: |
| Physical | CEM-MPC | 53 | 1 | 142 | 0 |
| Physical | Full stack | 268 | 0 | 475 | 0 |
| MuJoCo | CEM-MPC | 136 | 0 | 410 | 0 |
| MuJoCo | Full stack | 528 | 0 | 1,851 | 0 |

The one remaining encoder reversal occurred in thumb rotation during CEM-MPC Thumbs Up while the target held steady. The peak tared force was 156.3 g, and the minimum sampled thumb clearance during the physical gesture trials was 13.72 mm. All MuJoCo trials recorded zero contact substeps. The hand returned near-open with zero actuator faults. [Physical summary](feedback_fix/physical_summary.json) · [MuJoCo summary](feedback_fix/mujoco_summary.json) · [Updated Point comparison](feedback_fix/gesture_05_point/comparison/physical.png)

## Live presentation demo

[The demo script](live_gesture_demo.py) runs the 12 gestures in order with the updated full stack. It holds each pose for 1.2 seconds and uses the checked near-open return between gestures. The MuJoCo window shows the current gesture and mirrors measured joint positions in hardware mode.

```bash
.venv/bin/mjpython harisankar/step_8/live_gesture_demo.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench
```

To rehearse without the hand, use `--simulate` in place of `--port` and `--at-bench`. Click the viewer and press **Space** once to start. Press **Q** or close the window to stop. Add `--loop` to repeat the entire sequence.

## Reproduce and render

Run [benchmark_gestures.py](benchmark_gestures.py) from the `MP-IH` project root. Choose a fresh output directory to keep the saved comparison available.
Pass `--feedback-only` to both benchmark commands to repeat the CEM-MPC and full-stack validation.

```bash
new_run=harisankar/step_8/repeats/trial_02
.venv/bin/python harisankar/step_8/benchmark_gestures.py --simulate --output "$new_run"
.venv/bin/python harisankar/step_8/benchmark_gestures.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench \
  --rehearsal "$new_run/mujoco_summary.json" --output "$new_run"
.venv/bin/mjpython harisankar/step_8/render_twins.py --folder "$new_run"
```

[render_twins.py](render_twins.py) uses FFmpeg to encode the MuJoCo replay. If FFmpeg is outside `PATH`, supply its executable with `--ffmpeg /path/to/ffmpeg`.
