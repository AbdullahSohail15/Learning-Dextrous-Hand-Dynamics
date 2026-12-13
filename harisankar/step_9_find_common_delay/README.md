# Step 9 — Estimate the right-hand command delay

The physical right Inspire RH56E2 has an estimated **85 ms effective command delay**. In the learned model, this is the time shift between issuing a position target and having that target take effect in the predicted motion. One fitted delay is shared by all six servos.

## How we estimated it

We refitted the servo model offline using the first 600 control steps from the [Step 2 physical recording](../step_2/runs/right_hand_20261208_123213_067458/20261208_123214/explore.npz). We reserved the final 180 steps for testing. After excluding contact and invalid samples, we evaluated predictions on 165 held-out windows, each 0.6 seconds long. Two optimizer runs started with different delay guesses and converged to 84.32 ms and 85.90 ms.

## Results

| Model | Fitted command delay | Held-out prediction error |
| --- | ---: | ---: |
| Step 2 model used in the gesture experiments | No explicit delay | 1.13° |
| Servo model refitted with delay fixed at zero | 0 ms | 1.26° |
| Servo model refitted with a shared delay | 84.32–85.90 ms | 0.57–0.58° |

Prediction error is the median across test windows of the mean absolute joint-angle error. The delay-aware model roughly halved that error relative to the Step 2 model used in the gesture experiments. See the [fit report](../step_2/right_hand_command_delay.json) for the settings and per-joint errors.

The **50 ms** interval describes how often the Step 2 controller updated. The **85 ms** estimate describes when a target takes effect in the model relative to that timing. Measuring the exact interval from a serial write to first detectable motion would require per-command timestamps. Whether delay compensation reduces finger shaking still needs a closed-loop gesture comparison.

## Open → Point validation

We reused the Step 2 physical recordings to fit and save [two servo models](right_hand_delay_models.pt). Both were initialized from the same Step 2 fit and used the same training data. One model kept the delay at zero and the other fitted a single **85.9 ms** delay. This step reused the existing self-identification data.

We scored both models on the same physical CEM-MPC Open → Point trace from Step 6. Each prediction started from the recorded joint state and used the same sent targets. The scoring used the recorded sample times and the reference servo integrator, with 41 prediction windows of up to 0.6 seconds. [Archived physical results](runs/archived_physical_20261210_001255_514230/summary.json) · [Joint prediction plots](runs/archived_physical_20261210_001255_514230/without_delay_prediction.png)

| Prediction RMSE | Without delay | With delay |
| --- | ---: | ---: |
| Next sampled position | 0.57° | 0.51° |
| 0.6 s open-loop windows | 1.04° | 0.93° |

Both CEM-MPC policies reached the same Point target in MuJoCo with zero recorded contact substeps. [MuJoCo rehearsal](runs/mujoco_20261210_001255_480759/summary.json)

The fresh physical Open → Point attempt on December 10 stopped before arming. The ring-finger temperature register returned `238`, outside the existing CEM-MPC preflight range. All six actuator fault bytes were zero. Command-to-motion timing and finger shaking remain unmeasured for the fresh trial. [Physical preflight report](runs/physical_20261210_001607_865262/summary.json)

## Fresh physical Open → Thumbs Up comparison

Both CEM-MPC passes completed on the right hand using the Step 8 start, target, and bench protocol. This protocol uses the 8 mm modeled thumb guard, a 250 g tared-force stop, and actuator fault checks. The starting joint angles differed by at most 0.17°. The post-run check returned zero actuator faults. [Physical results and timing bounds](runs/physical_20261210_002026_868951/summary.json) · [Measured motion comparison](runs/physical_20261210_002026_868951/measured_comparison.png) · [MuJoCo rehearsal](runs/mujoco_20261210_002013_669690/summary.json)

| Physical metric | CEM-MPC without delay | CEM-MPC with 85.9 ms delay |
| --- | ---: | ---: |
| Time to the 2° hold band | 3.77 s | 3.68 s |
| Final joint RMSE to target | 0.52° | 0.46° |
| Peak tared-force reading | 137.4 g | 131.4 g |
| Largest joint excursion during the target hold | 1.60° | 3.28° |
| Index-finger onset interval | 96–231 ms | 0–124 ms |

The onset interval brackets when the index finger first moved at least 0.3° after the first changed target. The sampled intervals were about 80–96 ms at the median, and each pass issued several commands before the first detectable movement. The overlapping bounds give a coarse measure of onset in this gesture. The largest hold excursion occurred in the ring finger as it approached the target. Both passes had unchanged encoder readings over the final 0.28 seconds of the hold. This pair of trials provides no evidence of reduced shaking.

The delay-aware model had lower 0.6 s prediction RMSE on both physical command streams. On the zero-delay controller's trace, RMSE decreased from 0.96° to 0.84°. On the delay-aware controller's trace it decreased from 0.91° to 0.81°. Each pair was scored against the same recorded positions and commands. [Prediction plots without delay in the controller](runs/physical_20261210_002026_868951/without_delay_prediction.png) · [Prediction plots with delay in the controller](runs/physical_20261210_002026_868951/with_delay_prediction.png)

## Five physical Open → Fist timing trials

The right hand completed all five trials using the Step 8 Fist target, speed setting `150`, and bench protocol. Each trial sent one Fist target from near-open and held that target through the onset measurement. The hand then reopened for the next trial. The runner recorded angle-poll and command-acknowledgment timestamps. First detectable motion required a 0.3° change in the commanded direction on two consecutive polls. The measurement used the four fingers that moved through most of their range in Fist. [Results and raw traces](runs/physical_fist_delay_20261210_002953_038611) · [Onset plot](runs/physical_fist_delay_20261210_002953_038611/fist_onset_comparison.png) · [Timing runner](measure_fist_delay.py)

| Trial | Typical finger onset bracket | Bracket midpoint |
| --- | ---: | ---: |
| 1 | 80–132 ms | 106 ms |
| 2 | 34–113 ms | 74 ms |
| 3 | 34–113 ms | 73 ms |
| 4 | 34–114 ms | 74 ms |
| 5 | 34–117 ms | 75 ms |

The **median trial midpoint was 74 ms**, with median lower and upper bounds of **34 and 114 ms**. These bounds reflect when movement became visible in the sampled encoder readings. The fitted **85.9 ms** model delay lies inside that bracket. Peak tared force across the trials was 152.9 g. The hand finished near-open, and the final readback showed zero actuator faults. [Physical timing summary](runs/physical_fist_delay_20261210_002953_038611/summary.json)

## Repeat the comparison

The [runner](compare_delay_gesture.py) uses the same calibration, start and target, and CEM settings for both passes. On hardware it records the host-side angle poll and write-to-ack intervals. The report uses those intervals to bracket the first detectable movement of the largest-moving joint. It also records settling time and joint variation during the target hold.

From the `MP-IH` project root, fit from the existing recording and rehearse in MuJoCo.

```bash
.venv/bin/python harisankar/step_9_find_common_delay/fit_delay_models.py
.venv/bin/python harisankar/step_9_find_common_delay/compare_delay_gesture.py --simulate
```

For the physical trial, use the passing summary from your latest rehearsal with `--rehearsal`.

```bash
.venv/bin/python harisankar/step_9_find_common_delay/compare_delay_gesture.py \
  --port /dev/cu.usbserial-ADAPTER --at-bench \
  --rehearsal harisankar/step_9_find_common_delay/runs/mujoco_20261210_001255_480759/summary.json
```
