# Experiment 02, amendment 2, stage A: PPO proposes, the identified model evaluates, the controller acts, in simulation — results (negative)

Date: 12 Dec 2026. Plan: `LEAP/experiments/02_2026-12-12_ppo_proposed_model_evaluated_control.md` (amendment 2).
Code: `LEAP/leap_cube/control/{proposer,evaluator,ilqr,cbf,pipeline}.py`, `LEAP/scripts/evaluate/eval_pipeline_sim.py`.

## Setup

- **Policy.** Team06's `tac3d_recover/model_4999.pt`, joints + Tac3D, unchanged (not retrained).
- **Hands.** The three simulated "unknown" hands of exp 01 (`simhand0..2`, the true plant is used only to simulate). The
  pipeline uses each hand's exp 01 CL fit at 180 s.
- **Runs.** 64 envs × 40 s per arm, seed 123, paired (same seeds and resets for all arms). Two scenarios:
  - nominal: no displaced starts, no pushes;
  - pushes: the recover task's displaced starts and random pushes on the cube.
- **Arms:**
  - T: the policy alone, its target sent to the driver as trained;
  - TC_ID: K = 16 candidates scored on the identified fit, plant-matching iLQR + TVLQR + CBF + hold on the identified fit;
  - TC_G: the same, with `gear_2026_10` as the plan model (reference = prediction, so the controller only filters);
  - TC_ID_K1: TC_ID with the policy mean only (no evaluation).
- **Outputs.** `artifacts/exp02/pipeline/simhand{0,1,2}_{nominal,pushes}/results.json`, the single-env timing in
  `artifacts/exp02/pipeline/timing_1env_simhand0/`.

## Results

Yaw rate (rad/s, counter-clockwise). None of the 24 arm × hand × scenario runs dropped the cube.

| Scenario | Hand | T | TC_ID | TC_G | TC_ID_K1 | TC_ID / T | TC_ID / TC_G |
|---|---|---|---|---|---|---|---|
| nominal | simhand0 | **0.291** | 0.262 | 0.259 | 0.268 | 0.90 | 1.01 |
| nominal | simhand1 | **0.288** | 0.225 | 0.271 | 0.231 | 0.78 | 0.83 |
| nominal | simhand2 | **0.287** | 0.231 | 0.219 | 0.232 | 0.81 | 1.06 |
| nominal | mean | **0.289** | 0.240 | 0.250 | 0.244 | **0.83** | 0.96 |
| pushes | simhand0 | **0.281** | 0.226 | 0.256 | 0.230 | 0.81 | 0.88 |
| pushes | simhand1 | **0.290** | 0.220 | 0.252 | 0.220 | 0.76 | 0.87 |
| pushes | simhand2 | **0.283** | 0.192 | 0.178 | 0.189 | 0.68 | 1.08 |
| pushes | mean | **0.285** | 0.213 | 0.229 | 0.213 | **0.75** | 0.93 |

Pad force p99 (N) and time within 2 cm of HOME:

| Scenario | Hand | Pad p99: T / TC_ID / TC_G / K1 | Within 2 cm: T / TC_ID / TC_G / K1 |
|---|---|---|---|
| nominal | simhand0 | 3.5 / 4.7 / 3.5 / 4.7 | 100 / 100 / 100 / 100 % |
| nominal | simhand1 | 3.4 / 4.6 / 3.3 / 4.5 | 100 / 100 / 100 / 100 % |
| nominal | simhand2 | 3.4 / 4.4 / 4.1 / 4.3 | 100 / 100 / 100 / 100 % |
| pushes | simhand0 | 2.8 / 3.9 / 3.0 / 4.0 | 98.3 / 96.3 / 98.2 / 97.0 % |
| pushes | simhand1 | 3.2 / 4.4 / 2.8 / 4.4 | 98.4 / 98.3 / 97.9 / 97.7 % |
| pushes | simhand2 | 2.7 / 3.7 / 3.4 / 3.7 | 98.1 / 95.3 / 90.5 / 96.3 % |

Pipeline internals:

| Arm | Plan lag (steps) | Non-mean choices | Holds | iLQR cost / uncorrected |
|---|---|---|---|---|
| TC_ID | 2 / 4 / 5 (simhand0 / 1 / 2) | 19–32 % | 0.04–0.7 % | 0.11–0.19 |
| TC_G | 3 | 13–27 % | 0.1–2.5 % | 0 (nothing to match) |
| TC_ID_K1 | as TC_ID | 0 % | 0.03–0.6 % | 0.11–0.19 |

Timing (CPU, float64, one thread):

| Run | Decision p50 / p95 | Command p50 / p95 |
|---|---|---|
| TC_ID, 64 envs batched | 142–169 / 152–188 ms | 1.2–1.4 / 1.6–1.8 ms |
| TC_G, 64 envs batched | 45–49 / 49–57 ms | 1.2–1.4 / 1.6–1.9 ms |
| TC_ID, **1 env** (simhand0, nominal, 20 s) | 82 / **92 ms** | 1.2 / 1.6 ms |
| TC_G, 1 env (same) | 22 / 24 ms | 1.2 / 1.6 ms |

## Hypotheses

| # | Threshold | Result | Verdict |
|---|---|---|---|
| T0 | T ≥ 0.15 rad/s on every hand, nominal | 0.287–0.291 | **holds** |
| C1″ | TC_ID ≥ 1.2 × T (mean over hands, nominal), drops ≤ T's + 10 % | 0.83 × T (0.78–0.90 per hand); 0 drops in both | **fails** |
| C2″ | TC_ID ≥ 1.1 × TC_G | 0.96 × (0.83–1.06 per hand) | **fails** |
| C3″ | K1 between T and TC_ID | K1 = 1.02 × TC_ID nominal, 1.00 × pushes: K1 reaches TC_ID | **evaluation adds nothing** (the outcome the plan names for this case) |
| C4″ | decision p95 ≤ 50 ms per env on one core; command ≤ 2 ms | 92 ms (1 env); command 1.6 ms | **fails** (decision); command holds |
| S1 | pad p99 under TC_ID ≤ 6 N and not above T's | ≤ 4.7 N, but 1.0–1.3 N above T's in all 6 runs | **fails** (second clause) |

The pipeline does no better than the policy alone on any hand or scenario. It is 17 % slower on nominal runs and 25 % slower
under pushes, and it presses harder. It drops nothing, but neither does T.

## What the numbers say (not yet tested by a separate run)

- **The controller layer costs speed regardless of the model.** TC_G's iLQR has nothing to match (cost ratio 0), so TC_G only
  adds the TVLQR feedback, the per-step re-issue of the command, the CBF and holds to the policy. It still turns 13 % slower
  than T on nominal runs (from −6 % to −24 % per hand).
- **Plant matching works in the model, but the speed does not follow.** The iLQR removes 81–89 % of the mismatch between the
  fit's predicted response and `gear_2026_10`'s. On the real simulated hand, TC_ID is still slower than T. Two readings:
  - the policy is already robust to these hands (they lie inside its training randomisation), so there is no gap to close;
  - the fit's errors move the matching in the wrong direction on some joints.

  The higher pad force under TC_ID (also in K1, absent in TC_G on two hands) says the matched commands lead the target harder
  than the policy's own commands do.
- **The evaluator does not pick better actions.** It chooses a non-mean candidate in 19–32 % of decisions, but K1 (mean only)
  is as fast or slightly faster. The contact-only score (saturation, limits, predicted pad force, contact loss) does not track
  what makes the cube turn: it has no cube state.
- **Not real-time.** The decision costs 92 ms on one env against 50 ms; most of it is the iLQR with line search
  (TC_G, whose line search stops at once, takes 24 ms).

## Videos (qualitative; not committed)

`artifacts/exp02/pipeline/simhand{0,1,2}_{nominal,pushes}/compare_T_vs_TC_ID.mp4`: T on the left, TC_ID on the right; 2 envs,
40 s, with turned angle, distance from HOME and pad-force bars (6 N line). Rerun the stage-A command to regenerate them.

## Not done

- Stage B (the real hand) is not run: these results give no reason to expect a gain there, and it needs a person at the E-stop.
- No arm was tuned after seeing these numbers. Diagnosing which layer costs speed (TVLQR gain, CBF, re-issue per step) needs a
  new, pre-registered amendment.
