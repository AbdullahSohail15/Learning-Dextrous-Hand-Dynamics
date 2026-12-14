# Step 6 — Continuous gesture sequence

We ran **Open → Point → Thumbs Up → Open** on the physical right-hand Inspire RH56E2. The comparison tests how direct control and learned-model CEM-MPC handle a new gesture from the pose reached by the previous one.

## Experiment setup

- **One continuous run per controller.** Both controllers started from the same near-open reference. The hand advanced to each new gesture after all six measured joints came within 2° of the current target. The next route started from the last measured pose. There was no repositioning between gestures.
- **Targets.** Open used the near-open pose from Step 5. Thumbs Up used the same thumb angles as Open, with the four fingers curled. Point reused the target from Steps 4 and 5. The runner checked each transition for clearance from the measured pose.
- **Controller comparison.** Direct control sent fixed waypoints and used feedback to decide when to advance. CEM-MPC reused the right-hand dynamics model learned in Step 2 and replanned from live feedback. Both used the same Step 1 calibration, speed setting (`sigma=150`), and force baseline measured at the near-open pose.
- **Repetitions.** The benchmark used three paired trials, alternating which controller went first. Only the initial pose was matched within each pair. The poses at later transitions came from each controller's own execution.

## Results

Final joint RMSE measures how far the six joints were from the current target at the last sample of a transition. Time to 2° is the first sample below 2° RMSE, measured from the first sample of that transition. The force metric is the largest absolute joint reading after subtracting the shared baseline. Full sequence time includes the time between transitions.

| Transition | Controller | Mean final joint RMSE | Mean time to RMSE below 2° | Mean peak tared force reading |
| --- | --- | ---: | ---: | ---: |
| Open → Point | Direct | 0.510° | 3.603 s | 144.3 g |
| Open → Point | CEM-MPC | 0.777° | 3.609 s | 143.6 g |
| Point → Thumbs Up | Direct | 0.706° | 3.649 s | 142.3 g |
| Point → Thumbs Up | CEM-MPC | 0.638° | 3.602 s | 150.6 g |
| Thumbs Up → Open | Direct | 0.739° | 3.677 s | 139.6 g |
| Thumbs Up → Open | CEM-MPC | 0.940° | 3.712 s | 135.3 g |

All six sequences completed with zero stops. Each of the 18 transitions finished with all joints within 2° of its target. The largest initial joint-angle difference within a pair was 0.17°. Average full sequence times were 11.57 s for direct control and 11.54 s for CEM-MPC.

Direct control had lower mean final error on Open → Point and Thumbs Up → Open. CEM-MPC had lower mean final error on Point → Thumbs Up. The comparison covers three paired runs of this sequence at one speed setting.

## Saved plots and data

- [Overall transition comparison](runs/physical_20261208_145356_545454/comparison_overview.png)
- [Trial 1](runs/physical_20261208_145356_545454/trial_01), [Trial 2](runs/physical_20261208_145356_545454/trial_02), and [Trial 3](runs/physical_20261208_145356_545454/trial_03)
- [Per-controller results and starting-pose differences](runs/physical_20261208_145356_545454/summary.json)

The run contains 13 PNGs and 18 `.npz` traces. Each trial has separate `direct` and `cem_mpc` folders with full-sequence tracking plots and traces for the three transitions. Its `comparison` folder contains overlaid joint motion, error, and force plots. Dotted vertical lines on the error and force plots mark when each controller starts a new transition.

## Rerun the experiment

Run [compare_sequence.py](compare_sequence.py) from the `MP-IH` project root with the hand connected and its fingers clear. The command moves the physical hand and saves a new run folder.

```bash
.venv/bin/python harisankar/step_6/compare_sequence.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench
```
