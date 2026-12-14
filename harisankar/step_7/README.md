# Step 7 — Direct control, CEM-MPC, and the full stack

We evaluated **Open → Point → Thumbs Up → Open** in MuJoCo and on the physical right-hand Inspire RH56E2. Three matched trials per environment gave each controller the same start and goals. Controller order rotated so each ran first once. Each gesture used a common exact-target hold with at least 0.5 seconds below 2° joint RMSE before advancing.

## Setup

- **Direct control** sent fixed, clearance-checked waypoints.
- **CEM-MPC** tracked the same waypoint policy using live joint feedback and the right-hand dynamics model learned in Step 2.
- **Full stack** used RRT-Connect for global planning, iLQR-MPC with TVLQR feedback for local tracking, and a control barrier function to filter commands. A fallback hold or stall can trigger a global replan.
- All controllers shared the Step 1 calibration, servo setting `150`, and the 8 mm modeled thumb-clearance guard. The hardware runs used the `200 g` hand-side force setting and stopped above a `250 g` tared force reading. They checked actuator faults and force using the established bench protocol.
- The Point target moved the thumb farther out than in Step 6. The shared target had 14.43 mm of modeled thumb clearance. The RRT and waypoint planners used a 10 mm thumb margin to leave room for tracking error. All three controllers used the adjusted target in both environments.

## MuJoCo results

All nine simulated sequences completed, with zero recorded negative-distance contact substeps. The MuJoCo hand used rate-limited position targets based on the measured servo speeds from Step 1.

| Controller | Mean sequence time | Mean final RMSE across gestures | Minimum modeled thumb clearance | Minimum during holds |
| --- | ---: | ---: | ---: | ---: |
| Direct | 12.25 s | 0.017° | 14.33 mm | 14.44 mm |
| CEM-MPC | 12.25 s | 0.017° | 11.93 mm | 13.54 mm |
| Full stack | 12.25 s | 0.017° | 13.97 mm | 13.99 mm |

[MuJoCo trial 1 comparison](runs/mujoco_20261208_190423_647096/trial_01/comparison.png) · [All MuJoCo plots and data](runs/mujoco_20261208_190423_647096) · [MuJoCo summary](runs/mujoco_20261208_190423_647096/summary.json)

## Physical results

All nine physical sequences completed, including all 27 transitions and their half-second hold checks. The largest starting-pose difference between controllers within a trial was 0.17° per joint. After the benchmark, the hand read near-open with all six actuator fault bytes zero.

| Controller | Mean sequence time | Mean final RMSE across gestures | Minimum modeled thumb clearance | Minimum during holds | Peak tared force reading |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 13.35 s | 0.506° | 13.89 mm | 13.92 mm | 155.8 g |
| CEM-MPC | 13.28 s | 0.488° | 13.90 mm | 13.93 mm | 156.8 g |
| Full stack | 15.28 s | 0.508° | 12.85 mm | 12.85 mm | 181.0 g |

The controllers finished with similar joint accuracy. The full stack took about two seconds longer on this physical sequence. In each environment, its nine initial RRT plans found straight routes. The runs logged zero global replans and zero barrier fallback holds. These results apply to this gesture sequence and these matched trials.

Sequence time includes the holds. Mean final RMSE averages the last sample of each gesture across all three trials. The clearance values are computed from the recorded joint angles and right-hand model. Physical samples were about 96 ms apart at the median, so the clearance minima describe the recorded samples. The hardware runs omitted temperature polling under the same bench protocol used for the earlier comparisons.

[Physical trial 1 comparison](runs/physical_20261208_190545_712718/trial_01/comparison.png) · [All physical plots and traces](runs/physical_20261208_190545_712718) · [Physical summary](runs/physical_20261208_190545_712718/summary.json)

## Reproduce

From the `MP-IH` project root, launch [compare_three_controllers.py](compare_three_controllers.py) in MuJoCo mode.

```bash
.venv/bin/python harisankar/step_7/compare_three_controllers.py --simulate
```

Physical mode takes the passing MuJoCo summary printed by the current rehearsal. It checks the feedback policy, targets, model, and limits before moving the hand through three matched trials. The updated feedback policy is documented with the [Step 8 validation](../step_8/README.md#feedback-fix-across-all-12-gestures).

```bash
.venv/bin/python harisankar/step_7/compare_three_controllers.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench \
  --rehearsal "harisankar/step_7/runs/mujoco_YYYYMMDD_HHMMSS_ffffff/summary.json"
```
