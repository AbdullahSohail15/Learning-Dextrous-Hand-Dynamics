# Step 5 — Point from two starting poses

We tested whether the starting pose changes how **direct control** and **learned-model CEM-MPC** execute the same **Point** gesture on the physical right-hand Inspire RH56E2.

## Experiment setup

- **Near open.** The four fingers started at about 3° of bend. We moved the reference slightly inward after the thumb rotation stopped short of the fully open target during setup.
- **Partly curled.** The four fingers started at about 41° of bend, with the thumb in the same position as in the near-open pose.
- **Paired trials.** Each controller ran three times from each start, for six pairs and 12 physical runs. We alternated which controller went first. Both used the same clearance-checked Point target, Step 1 calibration, and speed setting (`sigma=150`). The largest measured starting difference within any pair was 0.17° on a single joint.
- **Controllers.** Direct control sent the fixed target and used joint feedback to check when it was reached. CEM-MPC used live joint feedback and the right-hand dynamics model learned in Step 2 to recalculate commands. Step 5 reused the existing model.

## Results

Each row averages three physical runs. Final error is the root mean square error (RMSE) across the six joints at the end of the trial. The force reading is the largest absolute joint reading after subtracting the shared near-open baseline.

| Starting pose | Controller | Final joint RMSE | Time to RMSE below 2° | Peak tared force reading |
| --- | --- | ---: | ---: | ---: |
| Near open | Direct | 0.717° | 3.639 s | 140.8 g |
| Near open | CEM-MPC | 0.671° | 3.635 s | 141.1 g |
| Partly curled | Direct | 0.881° | 3.189 s | 137.1 g |
| Partly curled | CEM-MPC | 0.652° | 3.155 s | 135.5 g |

All 12 runs finished below 2° joint RMSE. CEM-MPC had lower mean final error from both starts, with the larger difference from the partly curled pose. Both controllers reached the error threshold in similar times. These results cover three pairs per starting pose for Point.

## Saved plots and data

- [Overall comparison plot](runs/physical_20261208_144213_744156/comparison_overview.png)
- [Near-open trials](runs/physical_20261208_144213_744156/near_open) and [partly curled trials](runs/physical_20261208_144213_744156/partly_curled)
- [Per-trial metrics and starting-pose differences](runs/physical_20261208_144213_744156/summary.json)

Each trial folder contains separate `direct` and `cem_mpc` folders with joint tracking plots and recorded traces. Its `comparison` folder contains plots of joint motion, tracking error, and force readings. The completed run contains 25 PNGs in total.

## Rerun the experiment

Run [compare_starting_poses.py](compare_starting_poses.py) from the `MP-IH` project root with the hand connected and its fingers clear. The command moves the physical hand and saves the results in a new run folder.

```bash
.venv/bin/python harisankar/step_5/compare_starting_poses.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench
```
