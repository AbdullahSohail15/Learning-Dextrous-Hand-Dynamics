# Experiment 01 (LEAP), stages 0–1: identification in simulation — results

Date: 12 Dec 2026. Plan: `LEAP/experiments/01_2026-12-11_leap_self_identification.md` (rescoped to identification on 12 Dec, before
these runs). Stage 2 (the real hand) has not run.

## Setup

- **"Unknown hands".** Three simulated hands (`servo_model.unknown_hand(0..2)`): `gear_2026_10` with per-joint perturbations of K_t, μ,
  f0, armature, damping and stiction, and one command delay each (2, 4 and 5 physics steps).
- **Scene.** All 9 hand-arm combinations run in one mjlab scene. The link masses are the model's (CAD × 0.724), the same values the fit
  uses; see "Side run" for what happens when they differ.
- **Arms:**
  - **CL**: D-optimal 3 s chunks, screened for self-collision;
  - **CLP**: CL with every third chunk a squeeze of the cube at HOME;
  - **R**: random chunks with no screen.
- **Rounds.** Fits after 15, 30, 60, 120 and 180 s of data. Then 60 s of held-out data per hand, from the same program for all of that
  hand's arms: free chunks plus squeezes.
- **Scoring.** `scripts/analyze/analyze_exp01_sim.py`. Truth is read only there.
- **Run:**
  - `artifacts/exp01/sim/explore` (args in `args.json`, seed 0);
  - analysis in `artifacts/exp01/sim/analysis/results.json`.

## Gate G0a (30 s, 3 hands; scratch run, 12 Dec)

With the true parameters:

| Check | Result |
|---|---|
| One-step regression residual | 11–17 % of the signal |
| 0.5 s open-loop free-motion error | 1.5–2.9 mrad RMS |

The plan's target of < 0.2 mrad was **not met**. The residual comes from contact that the pads do not measure (fixed partly by the palm
screen) and from the joint limits.

## Stage 1

Median relative error of the fitted parameters against the truth, over the 16 joints, then the median over the 3 hands:

| Arm | Round | K_t | armature | damping | f0 | μ | f_s | lag |
|---|---|---|---|---|---|---|---|---|
| CL | 60 s | 0 % | 0 % | 0 % | 0 % | 0 % | – | exact |
| CL | 180 s | 0 % | 0 % | 0 % | 0 % | 0 % | 1–9 % | exact |
| CLP | 60 s | 1 % | 2 % | 1 % | 5 % | 5 % | – | exact |
| CLP | 180 s | 1–4 % | 2–5 % | 2–4 % | 2–12 % | 4–7 % | 17–30 % | exact |
| R | 180 s | 93 % | 100 % | 93–96 % | 96–98 % | 100 % | 100 % | exact |

The current law (G, Gd, I_max) is exact in every arm.

Held-out open-loop joint error, RMS in mrad, at 180 s. Free motion is scored over 0.5 s windows and squeezes over 50 ms windows:

| Model | simhand0 free / squeeze | simhand1 | simhand2 |
|---|---|---|---|
| TRUE | 1.33 / 10.8 | 1.40 / 7.1 | 1.30 / 8.3 |
| **CL fit** | **1.35 / 10.9** | **1.44 / 7.1** | **1.31 / 8.3** |
| CLP fit | 2.43 / 11.3 | 2.67 / 7.3 | 3.14 / 9.2 |
| `gear_2026_10` (borrowed) | 11.5 / 13.7 | 18.7 / 11.2 | 16.2 / 11.6 |
| N0 (spec-sheet prior) | 78.0 / 17.7 | 82.2 / 18.1 | 79.7 / 17.8 |
| R fit | 245 / 125 | 249 / 161 | 232 / 140 |

### Hypotheses

**H1 holds for CL, partly for CLP, and fails for R.**

| Arm | Current law within 5 %, armature within 25 %, lag within 1 step at 60 s | Held-out free error ≤ 1.5 × TRUE |
|---|---|---|
| CL | yes | yes (1.0 ×) |
| CLP | yes | **no** (1.8–2.4 ×) |
| R | no | no |

**H2 fails.** μ and K_t are identified **without** squeezes: CL is within 1 %, because gravity loads every gear during free motion.
Adding squeezes (CLP) makes the fit slightly worse, and CLP's squeeze error is not ≤ 0.5 × CL's (it is about 1.0–1.1 ×). R's μ is more
than 30 % off, as predicted, but for a different reason: the whole fit collapses (see below).

### Surprises and failures

- **R collapses.** With no screen, the random chunks drive fingers into each other and into the palm. Those contact torques are not in
  the measured pad forces, and the robust least squares then explains the data with K_t at its floor (0.05), armature 0 and μ 0. The
  self-collision screen is a necessary part of the method.
- **Squeezes hurt a little.** The suspected cause is cube contact that the Tac3D pads do not see (finger links, the palm under the cube).
  It enters the equation as an unmeasured torque. This has not been checked.

  For the real hand, closed-loop free exploration (CL) is the recommended program. Squeezes would still be needed if the masses are
  uncertain: pad forces in N are the only absolute scale anchor (see "Side run").
- **Side run (`artifacts/exp01/sim/explore_linkmass_dr`).** The first stage-1 run kept the cube scene's ±20 % link-mass randomisation,
  so each simulated hand's link masses differed from the fit's model.
  - Result: CL's K_t, armature, damping and f0 were all about 8 % off. They were biased per finger (index about +7 %, middle about −9 %)
    and did not improve with more data.
  - Squeezes did not remove the bias.
  - Held-out free-motion error was still close to TRUE's (1.3–1.5 vs 1.7–2.7 mrad): the fit absorbs the mass error into the torque
    scale.
  - On the real hand, CAD-mass error will show up the same way.
- **Gate target missed** (see Gate G0a).

## Next

Stage 2: the real right hand. It needs the driver's read-current option and a person at the E-stop. Experiment 02's estimator uses
these fits: CLP, as its plan registered, with CL as an extra variant.
