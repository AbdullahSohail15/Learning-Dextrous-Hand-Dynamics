# Experiment 05: experiments 02–03 on the real Inspire RH56E2, and a model + tactile grasp for objects of any size

Date: 28 Nov 2026 (plan). Hardware: the lab's **left** Inspire RH56E2 (RS485, 115200, ID 1), driven from the Mac through the Lima VM and
`inspire_rh56e2_driver` (`REAL_WORLD/inspire_rh56e2_driver`). The simulation work is experiments 01–04b. In experiment 02, "Real-hand stage (not
run here)" said the only changes would be a servo map, the driver in place of the Isaac env, and reduced speed for the first minute. That is
what this experiment does.

## What changes from simulation

| | simulation (exps 02–03) | real hand (this experiment) |
|---|---|---|
| environment | `InspireSim` (Isaac Lab, GPU) | `inspire_dynamics/real_hand.py` (RS485 driver), one hand, VM CPU |
| servo position | joint angle (rad) | ANGLE_ACT 0–1000 → rad through `servo_map_real.json`: p_i = hi_i (r_open,i − r) / (r_open,i − r_closed,i) |
| speed | spec velocity limit | hand SPEED_SET σ (fixed per experiment; manual: σ = 1000 → full stroke in 0.6 s, unloaded) |
| force cap | torque cap | FORCE_SET (g at the fingertip), plus FORCE_ACT per servo (raw, offset ≈ −150…+20 g at rest) |
| contact mask | hull penetration of the measured pose > 0.5 mm | the same, **plus** a force jump above the tared rest value (the real hand touches things the hulls cannot know) |
| timing | lockstep 20 Hz | wall-clock 20 Hz: read ANGLE_ACT → write ANGLE_SET → (FORCE_ACT) → sleep; jitter is logged |
| hand side | right URDF | left hand. The model and the servo-space collision check are mirror-invariant, so the right URDF is used unchanged. RViz shows a mirror image. |

Assumptions to check on the hand (stage R0): the servo map is linear in the raw angle; raw 1000 is the URDF lower limit (open) and raw 0
the upper limit (closed); every servo reaches its full raw range. At rest the hand sits near raw 850 with ANGLE_SET 1000 on the index, so
the open end may stop short of 1000. R0 measures each servo's reachable range and stores it in the servo map.

## Stages

**R0: range, direction and timing check** (`scripts/real/r00_range_timing.py`). Runs 10 s of 20 Hz read/write cycles with no motion and
logs the jitter. Moves one servo at a time to its open and closed raw ends, slowly (σ = 300, FORCE_SET 300 g). Each target pose is checked
against the hulls before it is sent. Records the reachable raw range and the unloaded speed. Output: `assets/inspire_hand/servo_map_real.json`
and `artifacts/exp05/r00/`.

**R1: closed-loop self-exploration and model fit on the real hand** (`scripts/real/r02_explore_real.py`). This is exp 02 arm CL, run on
the hand:
- Rounds of 15, 15, 30, 60 and 60 s (3 min). Each round is designed with the current fit: greedy D-optimal over 48 candidate chunks,
  screened against the hulls with a 2 mm margin.
- After each round the model is refit: plain fit (as exp 02) and MAP fit (as exp 04b, prior N0).
- Then a held-out, contact-free random program of 60 s. Fixed σ = 500 and FORCE_SET 500 g throughout.
- N0 for the real hand: v_max from σ via the manual (σ/0.6 raw units/s), with K, D, m and u_max as in simulation.
- Evaluation as in exp 02: 0.6 s open-loop window error on the held-out program (N0, CL, REG), fitted v_max per servo, and the
  unplanned-contact fraction (hulls and force).
- Output: `artifacts/exp05/r1_explore/{explore.npz, fits.pt, report.json}`. `fits.pt` uses the exp-02 format, so the exp-03 controllers load it unchanged.

**R2: gesture benchmark on the real hand** (`scripts/real/r03_gestures_real.py`). Exp 03 with the 12-gesture library and the identified
model. The hand can only run one task at a time, so the set is reduced:
- **Standard set:** 12 goals × 3 starts (2 library gestures + 1 random contact-free start).
- **Crossing set:** the 6 colliding library pairs plus 6 random crossing starts.
- Controllers: direct, iLQR + TVLQR, RRT + iLQR, full (RRT + iLQR + CBF), and full with the N0 model.
- Success: final 6-servo RMSE < 2° (measured ANGLE_ACT through the servo map).
- Logged: contact (hulls and force), the peak force near contact, and latency per layer. Control runs at 20 Hz with planning in a worker
  thread, so serial I/O keeps the 50 ms period.
- RRT-Connect and PathFollower come from SHADOW (`shadow_dynamics/rrt_connect.py`, not on this machine).

**R3: grasp of objects of any size with tactile and the learned model** (`scripts/real/r04_grasp_real.py`). This builds on the tactile
grasp mode of `inspire_rh56e2_driver` (palm trigger, thumb to 70°, per-finger stop on tactile, force or stall). It adds the identified
model:
1. **Model-residual contact detection at 20 Hz.** Each step, the model predicts the next servo position from the measured state and the
   command. A finger that lags its prediction by more than a threshold is blocked, so it is in contact. This needs only ANGLE_ACT, so it
   runs every step (50 ms). The tactile check covers each finger only every ~0.4 s and the force check every ~90 ms.
2. **Collision-aware closing targets.** Each finger closes toward the deepest pose that the hulls predict free of finger-to-finger and
   thumb-to-finger contact, not toward a fixed raw limit. A grasp of a small object can then end in a pinch without the fingers crashing
   into each other.
3. **Grasp by size.** When the palm triggers, the grasp starts as a power grasp. If no finger finds the object before the predicted
   closing depth for a 2 cm object, the object is small. The hand then re-plans to a pinch or tripod (library goals pinch_index / tripod)
   with RRT + iLQR + CBF, with a speed limit near contact.

- **Test objects:** about 6 objects from 1 to 8 cm (marker, bottle cap, ball, cup, box …), 5 grasps each.
- **Metrics:** grasp holds against a gentle shake or pull (operator-labelled); peak force per finger; time to grasp; stop reasons
  (tactile, model residual, force, stall).
- **Comparison:** tactile-only grasp mode vs the model + tactile grasp on the same objects.

## Hypotheses (pre-registered)

| # | hypothesis |
|---|---|
| R1-H1 | 15 s of closed-loop exploration already gives ≤ 1.5× the 3-min error (exp 02: 15 s was enough in sim) |
| R1-H2 | the N0 model built from the manual σ is ≥ 3× worse than the fitted model (exp 02: the spec speeds were off) |
| R1-H3 | unplanned contact during model-screened exploration < 2% of steps |
| R2-H1 | the standard set saturates for every controller (≥ 95%), as in sim |
| R2-H2 | on the crossing set, RRT stacks beat direct, and the full stack has the least contact |
| R3-H1 | model-residual detection stops fingers at a lower peak force than tactile- or force-only detection (median, paired by object) |
| R3-H2 | the model + tactile grasp holds ≥ 80% of grasps across sizes; tactile-only fails mainly on small objects |

## Safety

Every run requires `--at-bench` (an operator at the E-stop) and starts disarmed. The hand runs at σ ≤ 500 and FORCE_SET ≤ 500 g, and every
target is clipped to the R0 range. Hull-predicted penetration of a commanded pose aborts that target. Any actuator error bit (or a lost
serial link) holds the hand and stops the run. A stalled finger is released after 0.5 s (lesson of 27 Nov: an index finger
locked-rotor/over-temperature fault in tactile grasp mode).

## What was run (28 Nov 2026) and deviations from the plan

Summary with tables: `result_summaries/2026-11-28_exp05_real_hand_R0_R1_R2_results.md`.

- **R0** as planned. All servos reach full range. Fingers close ~30% faster than they open at σ 300. Serial I/O fills the 50 ms step
  (47.7 ms), so FORCE_ACT is read every other step.
- **R1, first attempt (σ 500, 2 mm margin):** stopped by a real thumb–middle contact at 4.2 mm predicted hull clearance (1142 g). The
  abort held the pose (servos left squeezing).
- **Changes for the second attempt:** σ 300; 8 mm margin on thumb-finger pairs only (an 8 mm margin on every pair rejects nearly every
  chunk, because adjacent fingers sit ~8 mm apart when open); +3 mm per contact; retreat to the last force-free pose; a chunk with no
  safe candidate holds instead of taking the least-bad candidate (`explore.design_round` did that).
- **R1, second attempt:** 2 min with no contact. The held-out program ran separately (`scripts/real/r02b_test_real.py`) after a
  transient serial timeout ended round 4.
- **Deviation:** extended servo model (`inspire_dynamics/servo_model_ext.py`, `scripts/real/r02c_fit_ext.py`), after PACE (arXiv
  2509.06342). The lumped delay is the missing effect: 87 ms, held-out error 1.29° → 0.69°.
- **R2:**
  - Controllers changed at the user's request: CEM-MPC only (delay model vs exp-02 model) plus direct. RRT/iLQR/CBF deferred.
  - Real-hand gesture set: the thumb is scaled back to an 8 mm hull clearance on seven gestures.
  - A contact during an episode or reset now retreats and fails the task, and the run continues.
  - Standard set stopped by the user after 11 of 36 tasks: 11/11 for every controller, final RMSE ~0.5°, no contact.

## R3 design as built (28 Nov 2026, replaces the R3 plan above)

At the user's request there is no fixed thumb-first step. The hand probes, then chooses the digits the object needs
(`inspire_dynamics/grasp_model.py`, panel `scripts/real/r04_grasp_gui.py`):

1. **Probe.** On palm contact, the four fingers close with the thumb held open. Each finger stops on the first of: model (it lags the
   learned 87 ms-delay model's one-cycle prediction by > 2°), force (tared > 180 g), tactile (patch pressed), or limit (its
   collision-aware depth, nothing found).
2. **Choose the grasp (Auto):**
   - ≥ 3 fingers in contact at a mean stop angle ≥ 35° → **wrap** (fingers only, no thumb);
   - ≥ 3 fingers in contact at a shallower angle → **power** (thumb yaw 40°, thumb pitch closes onto the object);
   - 2 fingers in contact, including the index or middle → **tripod** (thumb + index + middle);
   - 0–1 fingers in contact → **pinch** (thumb + index).
   The operator can force any of these grasp types instead.
3. **Close** the precision digits (tripod or pinch) after the fingers reopen, with the same stop rules.
4. **Hold:** each stopped joint is backed off 2°; a joint still above 350 g eases off.
5. **Log** every grasp: the decision and its reason, the stop reason and every detector that fired, peak force, peak lag, and the thumb–finger
   gap. The operator labels each grasp HELD or SLIPPED.

**Simulated-hand check** (`scripts/real/test_grasp_model_fake.py`): cylinder across the palm → wrap; tall box → power; object at index and
middle → tripod; small object at the index → pinch; operator-forced pinch → pinch. All 5 correct. Not yet run on the real hand.
