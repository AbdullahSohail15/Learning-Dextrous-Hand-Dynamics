# Step 10 — What the waypoint limit changes

This experiment asks whether the Step 8 waypoint limit reduces back-and-forth joint motion and how it changes accuracy, settling time, and modeled clearance. It compares the original CEM-MPC with the waypoint limit and a simple command-rate limiter.

## Protocol

- **MuJoCo.** All 12 Step 8 gestures, five repeats per gesture, and three controller variants per repeat. Each matched block uses the same starting pose, target, learned model, and CEM sampling seed. The order of the variants is randomized. The rate limiter caps each proposed target change at 60°/s per joint before the common clearance screen and servo quantization.
- **Physical archive.** The original and waypoint-limited Step 8 CEM-MPC runs are matched by named gesture and target. Each gesture has one run per variant. The physical runs came from separate benchmark sessions. The rate limiter was evaluated in MuJoCo.
- **Primary metric.** Count measured changes of direction across the six joints. A reversal counts once the angle travels at least 1° back from the last extreme.
- **Other metrics.** Final joint RMSE, time to enter the 2° RMSE band for the final uninterrupted hold of at least 0.5 seconds, minimum sampled modeled thumb clearance, and every stop or failure. Continuous paired comparisons use completed pairs and report the number of included pairs. Failure comparisons include all attempted cases.
- **Paired statistics.** Differences are waypoint-limit minus comparison, averaged with equal weight per gesture. The 95% percentile intervals use 10,000 bootstrap draws. Simulation repeats are resampled in matched blocks within each fixed gesture. Physical archive pairs are resampled by gesture. These intervals describe variability in the evaluated data on one hand and one simulation setup. A zero-width interval for failures means the matched data had identical observed outcomes.

## Archived physical results

The two controllers completed all 12 gestures each. Measured reversals fell from 53 to 1 in total. The largest difference between the matched starting joint angles was 0.17°. [Per-trial results](results/physical_archive.json) · [Metric distributions](results/physical_archive_metrics.png) · [Paired intervals](results/physical_archive_paired.png)

| Metric | Waypoint limit minus original | Paired 95% interval |
| --- | ---: | ---: |
| Measured reversals per trial | −4.33 | [−6.08, −2.67] |
| Final joint RMSE | −0.009° | [−0.023°, +0.004°] |
| Settling time | −0.012 s | [−0.040, +0.020] s |
| Minimum modeled thumb clearance | +0.050 mm | [−0.021, +0.157] mm |
| Stops or failures | 0 of 12 vs 0 of 12 | Paired risk difference 0 |

The intervals for final error, settling time, and clearance all span zero. The archive supports a reduction in reversals under these test conditions. It gives limited precision for small changes in the other metrics.

The archived full stack also completed 12 scored gestures per variant, with 268 versus 0 reversals. The paired change was −22.33 reversals per trial [−28.00, −16.42]. One extra updated Victory attempt reached the gesture and then stopped during its return to near-open. The completed matched pair uses the rerun after the return was staged. This stop is listed separately from gesture failures. [Full-stack metrics and intervals](results/physical_full_archive.json) · [Paired plot](results/physical_full_archive_paired.png) · [Return stop record](../step_8/feedback_fix/interrupted_victory_return/summary.json)

## MuJoCo results

All 180 runs completed, with 60 per variant and zero stops or failures. The original controller recorded **643** measured reversals, the 60°/s limiter recorded **813**, and the waypoint limit recorded **0**. [Per-trial results](results/mujoco.json) · [Metric distributions](results/mujoco_metrics.png) · [Paired intervals](results/mujoco_paired.png) · [Raw traces](results/mujoco_traces.npz)

| Metric | Waypoint limit minus original [95% interval] | Waypoint limit minus rate limiter [95% interval] |
| --- | ---: | ---: |
| Reversals per trial | −10.72 [−11.62, −9.87] | −13.55 [−14.45, −12.73] |
| Final joint RMSE | 0.000° [0.000°, 0.000°] | 0.000° [0.000°, 0.000°] |
| Settling time | −0.0017 s [−0.0042, 0.0000] | −0.0017 s [−0.0042, 0.0000] |
| Minimum modeled thumb clearance | +0.030 mm [−0.003, +0.079] | +0.040 mm [+0.003, +0.090] |
| Stop or failure risk difference | 0 [0, 0] | 0 [0, 0] |

The waypoint limit reduced measured reversals with effectively identical final error and settling time in this simulation. The 60°/s baseline limits how far targets can change in one step and can still change direction. The comparison covers this single rate setting and the 12 evaluated gestures. The physical evidence compares the original and waypoint-limited controllers.

## Reproduce

From the project root, run the [analysis and simulation script](compare_smoothing.py).

```bash
.venv/bin/python harisankar/step_10/compare_smoothing.py
```

The simulated trace arrays contain time in seconds, six measured angles, six sent target angles, modeled clearance in mm, and joint RMSE in degrees.
