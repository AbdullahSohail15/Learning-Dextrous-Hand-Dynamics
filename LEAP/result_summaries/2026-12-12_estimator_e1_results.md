# Experiment 02, E1: the proprioceptive contact and cube estimator in simulation — results (negative)

Date: 12 Dec 2026. Plan: `LEAP/experiments/02_2026-12-12_ppo_proposed_model_evaluated_control.md`. Estimator:
`LEAP/leap_cube/control/estimator.py` (pad-sphere contact model, geometric cube tracker; rest mode "min").

## Setup

- **Rollouts.** Team06's `proprio_mirror` (unchanged), 32 envs × 40 s, deterministic, on each simulated hand's true plant: exp 01
  `simhand0`, `simhand1` and `simhand2`, nominal, with fixed link masses (`scripts/evaluate/collect_policy_sim.py`,
  `artifacts/exp02/rollouts/`).
- **The policy on the true plants.** It turns the cube at 0.319–0.328 rad/s with no drops on all three hands.
- **Scoring.** `scripts/evaluate/eval_estimator_sim.py`, results in `artifacts/exp02/estimator/<hand>_<variant>/`.
- **Variants:**
  - `id`: the hand's exp 01 CLP fit at 180 s, at 200 Hz or 50 Hz, quantised to XC330 units or clean;
  - `truth`: the hand's true model;
  - `gear`: `gear_2026_10`.

## Results (mean over the 3 hands)

| Variant | Torque error / signal | Contact F1 (if, mf, rf, th) | Tracked | Centre error | Yaw, 2 s windows: relative error | Yaw rate, estimated / true |
|---|---|---|---|---|---|---|
| id, quantised, 200 Hz | 0.87 | 0.57, 0.56, 0.20, 0.21 | 81 % | 13.5 mm | 0.98 | 0.027 / 0.325 rad/s |
| id, quantised, 50 Hz | 0.88 | 0.54, 0.46, 0.27, 0.23 | 88 % | 14.0 mm | 0.92 | 0.048 / 0.325 |
| id, clean, 200 Hz | 0.87 | 0.58, 0.58, 0.20, 0.21 | 81 % | 14.6 mm | 0.98 | 0.019 / 0.325 |
| truth, quantised, 200 Hz | 0.86 | 0.56, 0.64, 0.19, 0.25 | 88 % | 12.5 mm | 0.90 | 0.073 / 0.325 |
| gear, quantised, 200 Hz | 0.88 | 0.61, 0.36, 0.13, 0.12 | 99 % | 11.7 mm | 1.19 | −0.044 / 0.325 |

**E1 fails clearly:**

| E1 criterion | Threshold | Result |
|---|---|---|
| Contact F1 | ≥ 0.9 | ≤ 0.64 |
| Yaw over 2 s windows | within 20 % | 90–98 % error |
| Centre error | ≤ 5 mm | 12–15 mm |

It fails with the **true** servo model as well. The cause is not the identification (or the quantisation, or the rate). The estimator's
assumptions do not hold for this policy.

## Why (diagnosed on simhand0; truth read only in the analysis)

1. **The cube is pushed by one finger at a time.** Fingers touching the cube with more than 0.5 N on any link:

   | Fingers in contact | Share of time |
   |---|---|
   | none | 42 % |
   | one | 54 % |
   | two | 3 % |
   | three or more | 0 % |

   The cube rests on the palm, which carries 56 % of its normal force, and is turned by single-finger pushes. A geometric fit of the
   cube to the contacts needs 2–3 simultaneous contacts, so the pose is not observable from contact geometry.
2. **Contact is mostly on the fingertip housing, not the gel pad.** Share of each finger's cube force on the housing front
   (`*_tac_front`): index 66 %, ring 58 % (plus 13 % on its base link), thumb 81 %; middle 1 % (99 % on the pad). Pad-only contact
   torque is 0.020 N m RMS, against 0.046 N m in total. The pad-point Jacobian is wrong for most of the force.
3. **Pushing joints are often stalled.** The XC330's gear friction (μ ≈ 0.5) then leaves the contact torque ambiguous by a factor of
   about 3. The interval itself is right: the truth was inside it 96 % of the time on the gate data. But no point estimate is good:
   "min", the lower bound, recovers about half the true magnitude.

The torque inversion itself is right where its assumptions hold: on the gate data (free motion and pad squeezes) it gave 2 mN m error in
free motion and contact F1 of 0.81–1.0.

## Consequences for experiment 02

The analytic cube estimate of the plan cannot work with this policy's contact pattern, on any servo model. Options are listed in the
conversation of 12 Dec and await the owner's choice. The main one is a physics observer: a particle filter over the cube's pose in
MuJoCo, driven by the measured joints, with the identified model's torque **intervals** as the likelihood. Nothing beyond E1 has run.

## Addendum: the physics observer (amendment 1), exploratory trials before the formal E1′ run

Trials on simhand0, env 0, with the true servo model. Implementation: `leap_cube/control/observer.py`; the trial script was not kept.

| Particles | σ (N m) | HOME prior | Time per 50 ms | Yaw, 2 s windows: relative error |
|---|---|---|---|---|
| 32 | 0.01 | no | 54 ms | 0.38 over 10 s: tracks for 5 s, then the particles collapse (ESS 1–3) |
| 32 | 0.03 | no | 33 ms | 0.90 over 20 s: the particles' cubes drift out of reach and stop turning |
| 32 | 0.06 | no | 32 ms | 1.27 |
| 32 | 0.015 | 15 mm | 41 ms | 0.76 |
| 32 | 0.025 | 15 mm | 45 ms | 0.81 |

**Oracle replay**: the decisive check. Four particles, one per friction level, start at the **true** cube pose. The measured hand is
replayed in CPU MuJoCo with no weighting, on simhand0 envs 0 and 1:

- **Hand armature 10 (kinematic hand).** After 5 s the simulated cubes have turned 0.5–1.5 rad, against a true 1.5–1.8 rad. Some
  particles blow up: the cube is thrown 0.6–1.2 m.
- **Hand armature 1.** After 5 s the cubes have turned 0.9–1.25 rad. By 20 s they are 1–7 cm from the true position.

This is the same simulator replaying itself with the same hand motion. The remaining differences are the per-env randomised contact
parameters (pad friction 0.7–1.5, other surfaces 0.3–0.8, cube mass × 0.7–1.4, centre-of-mass offset) and the sensitivity of frictional
pushing. Open-loop physics does not carry the cube's state for more than about a second. The torque intervals are too weak to correct it
at rest. This is the replay bottleneck SHADOW exp 52 found on the cube.

Conclusion: E1′ is not expected to pass. Its formal run (8 envs per hand) is left to the owner's decision.

### Tac3D fusion (amendment 2 direction, exploratory), and the replay diagnosed

- **Tac3D trial (simhand0 env 0, 20 s, 32 particles).** The pad forces are taken from the truth and passed through Team06's sensor
  model: sensor frame, ±15 % gain, 0.05–0.25 N threshold, offset, noise, 30 Hz, 75 ms latency. The estimator uses the CL fit.

  | Variant | Yaw over 2 s windows: relative error | Centre error |
  |---|---|---|
  | Pads + torque | 2.66 (one window diverged) | 6 mm |
  | Pads only | 1.07 (about zero rotation) | 29 mm |

  The pads do not help, because no particle's cube turns like the real one.
- **Replay with matching contact parameters.** A new rollout (`artifacts/exp02/rollouts/simhand0_nocontactdr`, `--no-contact-dr`: no
  cube mass, centre-of-mass or fingertip-friction randomisation; 4 envs × 20 s) was replayed from the true start with the model's own
  friction. After 5 s:

  | Hand armature | Result |
  |---|---|
  | as in the model | 3 of 4 cubes thrown 0.15–1.9 m |
  | 1 | 3 of 4 within 2–7 mm, but they turn 0.3–1.0 rad against a true 0.5–1.5 rad; one thrown 4.5 m |
  | 10 | yaw off by 0.3–3.5 rad; one thrown 0.19 m |

  So the divergence is not the unknown contact parameters. Replaying a kinematically set hand (its state overwritten every step) in CPU
  MuJoCo is not a faithful copy of the actuated hand in the GPU simulator: penetrations from the overwrite are resolved violently. A
  faithful forward model has to **actuate** the hand. That means the identified servo law driven by the measured commands (the hybrid
  surrogate), with the measured joint angles as the likelihood. It has not been tried.
