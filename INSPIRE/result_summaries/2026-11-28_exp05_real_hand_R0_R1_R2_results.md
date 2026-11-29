# Experiment 05 results (28 Nov 2026): servo model and gestures on the real Inspire RH56E2 (stages R0, R1, R2 partial)

Plan and details: `experiments/05_2026-11-28_real_hand_transfer.md`. Hand: left RH56E2, RS485 through the Mac–VM bridge.

**R0: range and timing** (`artifacts/exp05/r00/20261128_152452`)
- Every servo reaches its full raw range: open 995–998 (thumb yaw 971), closed 0–1. The linear servo map holds, and the reachable
  range is in `assets/inspire_hand/servo_map_real.json`.
- Speed at σ = 300 (the manual gives σ/0.6 = 500 raw/s): fingers open at 400–418 raw/s and close at 516–560; thumb bend 417 / 613;
  thumb yaw ~655 both ways. A finger closing fully onto the palm reads 120–176 g with no contact.
- 20 Hz loop: 50 ms median period. Serial I/O took 47.7 ms (3 transactions); reading force only every other step brings it to ~32 ms.

**R1: closed-loop self-exploration on the hand** (`artifacts/exp05/r1_explore/20261128_155252`)
- **First attempt (σ 500, 2 mm margin):** the real thumb hit the middle finger after 8 s, at a pose where the hulls predicted **4.2 mm
  clearance** (1142 g). The abort held the pose and left the servos squeezing (relieved by hand, no fault).
- **Changes after it:**
  - retreat to the last force-free pose instead of holding;
  - 8 mm thumb-to-finger margin, growing 3 mm per contact;
  - σ 300, abort at 350 g.
- **Second attempt:** 2 min of exploration with **0 unplanned contacts**. Round 4 ended on a single missed serial reply; the driver now
  tolerates up to 2 missed steps in a row and masks them.
- **Held-out 60 s program, 0.6 s open-loop error:**

| model | error |
|---|---|
| N0 (manual speed) | 2.06° |
| fit after 15 s | 1.33° |
| fit after 30 / 60 / 120 s | 1.30 / 1.30 / 1.29° |

  Simulation (exp 02) for comparison: 0.03°.
- **Extended model** (`ext_fit/`), from PACE (Bjelonic et al., IJRR, arXiv 2509.06342): a lumped command delay of **87 ms** cuts the
  error to **0.69°** (−47%). A per-servo bias and separate closing/opening speed limits add nothing (0.69°). A 1-step delay cap gave
  0.89° with the delay stuck at the cap.
- **Hypotheses:** H1 (15 s ≤ 1.5× the 3-min error) pass. H2 (N0 ≥ 3× worse) **fail**: 1.6×. H3 (contact < 2% with the screen) pass, once
  the thumb margin was in place.

**R2: gesture benchmark, standard set** (`artifacts/exp05/r2_gestures/20261128_161020_standard`, stopped by the user after 11 of 36 tasks)
- **First attempt:** stopped on a contact (1108 g, retreat worked) while resetting to `tripod`. Seven library gestures have < 8 mm
  thumb-to-finger hull clearance, and fist, pinch_index and tripod (1–2 mm) are contact poses on the real thumb.
- **Real-hand gesture set:** for those seven, the thumb (yaw, pitch) is scaled back until the hull clearance is 8 mm: fist ×0.625,
  tripod ×0.80, pinch_index ×0.85, rock ×0.95, point and three ×0.975. Reset paths and random starts use the same margin.
- **Results, 11 paired tasks** (goals open, thumbs_up, call, fist; σ 300):

| controller | success | final RMSE (mean / max) | median time to 2° | contact | planning ms (median / max) |
|---|---|---|---|---|---|
| CEM, delay model (87 ms) | 11/11 | 0.52 / 0.55° | 1.80 s | 0 | 31 / 38 |
| CEM, exp-02 model (no delay) | 11/11 | 0.53 / 0.55° | 1.60 s | 0 | 26 / 30 |
| direct | 11/11 | 0.53 / 0.55° | 1.80 s | 0 | — |

- **Reading:**
  - As in simulation, the standard set saturates (R2-H1 holds so far).
  - The final error (~0.5°) is the raw resolution plus the servo's settling band; it is the same for every controller.
  - At σ 300 the motion is speed-limited, so CEM cannot be faster than a direct command. The delay model is not yet visible on these
    free-space tasks.
  - Not run: tasks 11–35, the crossing set, and R3 (grasp).

**R3: adaptive grasp, preliminary** (`artifacts/exp05/r3_grasp/`; 8 grasps, 1 labelled)
- Grasps: 5 with the first design (thumb to 70° first), then 3 with the adaptive design. All 3 adaptive grasps probed with four
  contacts at 18–35° and chose power.
- 30 finger stops were credited to a contact detector:

| credited to | stops | median peak force | range |
|---|---|---|---|
| model (lag behind the learned delay model's prediction > 2°) | 18 | 44 g | 22–101 g |
| force (tared > 180 g) | 10 | 612 g | 225–1027 g |
| tactile | 2 | 201 g | 59–343 g |

- Not paired, and partly built in: a joint the model stops cannot reach the force threshold. A paired study across objects, against the
  tactile-only grasp mode, is the next run.
- Some first-design logs show lag spikes (30–80°) and stops at 1–2°. These come from the first cycle after the probe starts; to check.
