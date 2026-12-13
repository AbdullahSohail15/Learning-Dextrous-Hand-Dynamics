# Experiment 02, amendment 3: which controller layer costs speed, in simulation — results

Date: 13 Dec 2026. Plan: `LEAP/experiments/02_2026-12-12_ppo_proposed_model_evaluated_control.md`, amendment 3 (written and
smoke-tested before these runs). Code: `pipeline.Config.feedback` / `.cbf`, the new arms in
`scripts/evaluate/eval_pipeline_sim.py`. Outputs: `artifacts/exp02/ablation/simhand{0,1,2}_{nominal,pushes}/results.json`.
TC_ID_K1 is taken from stage A (`artifacts/exp02/pipeline/`).

## Setup

As stage A: the three simulated hands, 64 envs × 40 s, seed 123, nominal and pushes. Every arm executes the **policy mean**
(no candidate evaluation). The layers:
- P0: the policy target through the pipeline's command path, nothing else;
- G_*: plan on `gear_2026_10`, so the feedforward equals the target;
- ID_*: plan on the identified fit, so the feedforward is the plant-matching iLQR command;
- FB: the TVLQR feedback;
- CBF: the filter with its holds.

**Noise.** T, rerun with the same seed, differs from stage A's T by −2.4 % to +2.9 % per hand and scenario (MuJoCo Warp is not
bit-for-bit reproducible across runs). Differences of about 3 % are within noise.

## Results

Yaw rate (rad/s), mean over the 3 hands; in brackets, the ratio to P0:

| Arm | FF | FB | CBF | Nominal | Pushes | Pad p99, nominal / pushes (N) |
|---|---|---|---|---|---|---|
| T | – | – | – | 0.289 (0.99) | 0.287 (1.01) | 3.4 / 2.7 |
| P0 | target | – | – | 0.292 (1.00) | 0.284 (1.00) | 3.4 / 2.7 |
| G_CBF | target | – | ✓ | 0.288 (0.99) | 0.287 (1.01) | 3.2 / 2.9 |
| G_FB | target | ✓ | – | 0.272 (0.93) | 0.248 (0.87) | 3.6 / 3.2 |
| G_FB_CBF | target | ✓ | ✓ | 0.255 (0.87) | 0.232 (0.82) | 3.6 / 3.2 |
| **ID_FF** | plant matching | – | – | **0.298 (1.02)** | **0.293 (1.03)** | 3.6 / 2.9 |
| ID_FB | plant matching | ✓ | – | 0.240 (0.82) | 0.215 (0.76) | 4.7 / 4.1 |
| TC_ID_K1 (stage A) | plant matching | ✓ | ✓ | 0.244 (0.84) | 0.213 (0.75) | 4.5 / 4.0 |

Per hand, nominal, ratio to P0 (simhand0 / 1 / 2):

| Arm | Ratio to P0 |
|---|---|
| T | 1.00 / 0.98 / 1.00 |
| G_CBF | 0.97 / 0.98 / 1.01 |
| G_FB | 1.02 / 0.98 / **0.80** |
| G_FB_CBF | 0.94 / 0.92 / 0.77 |
| ID_FF | 1.04 / 1.01 / 1.02 |
| ID_FB | 0.91 / **0.75** / 0.80 |
| TC_ID_K1 | 0.93 / 0.78 / 0.80 |

Under pushes, ID_FF is 1.07 / 1.01 / 1.02 × P0, and G_FB is 1.01 / 1.00 / 0.61 × P0.

How far each layer moves the command (mean |shift|, rad, nominal):
- plant-matching feedforward: 0.003–0.005;
- TVLQR on the identified plan: 0.009–0.012;
- TVLQR on the gear plan: 0.023–0.052;
- CBF: 0.0003 alone, 0.003–0.004 after the feedback.

Holds occur only when FB and CBF are both on: 0.7–2.4 % of decisions.

**Drops.** None in any arm, except G_FB and G_FB_CBF on simhand2 under pushes: 0.023 per env-minute (one drop in 64
env × 40 s). The time within 2 cm of HOME is 97–100 % everywhere, except those two arms (87 %, 90 %).

## Hypotheses

| # | Threshold | Result | Verdict |
|---|---|---|---|
| A0 | P0 within ±3 % of T | 1.009 × T | **holds**: the harness costs nothing |
| A1 | G_FB ≤ 0.95 × P0 | 0.93 | **holds**, but from one hand: simhand2 0.80, the others 0.98–1.02 |
| A2 | G_CBF ≤ 0.95 × P0 | 0.99 | **fails**: the CBF alone costs nothing |
| A3 | ID_FF ≤ 0.95 × P0 | 1.02 | **fails**: plant matching alone costs nothing (1.02 × P0, within noise) |
| A4 | the slowest single-layer arm closes ≥ 50 % of the P0 → TC_ID_K1 gap | G_FB closes 41 % | **fails**: no single layer explains the gap; ID_FB (two layers) closes 108 % |
| A5 | ID_FF pad p99 ≥ P0 + 0.5 N, and G_FB < P0 + 0.5 N | ID_FF +0.2 N; G_FB +0.2 N | **fails** (first clause): the harder press comes from the feedback on the identified plan (ID_FB +1.3 N) |

## What this says

- **The TVLQR feedback is what costs speed.** Every arm with feedback is slower, and the arms without it are not:
  - the harness, the CBF alone and the plant-matching feedforward alone cost nothing (P0, G_CBF, ID_FF ≈ T);
  - feedback alone on the gear plan costs speed only on simhand2 (0.80, 0.61 under pushes);
  - on the identified plan, feedback costs speed on every hand (0.75–0.91), and accounts for all of TC_ID_K1's loss.
- **The CBF matters only after the feedback.** It barely touches the policy's own commands (0.0003 rad). It corrects the feedback's
  commands about ten times as much and holds in 1–2 % of decisions, which adds a further ~6 % loss (G_FB → G_FB_CBF).
- **The harder press comes from the feedback**, not from plant matching: ID_FB raises pad p99 by 1.3 N, ID_FF by 0.2 N.
- **Plant matching alone is the best arm, but not a gain worth claiming.** ID_FF is ≥ P0 on all 6 hand × scenario pairs: +2 %
  nominal, +3 % under pushes, against about ±3 % noise. It is far from C1″'s 1.2 × T.
- **Why the feedback hurts (a reading, not tested).** The plan holds the contact torque at its value at the decision. When the
  fingers press on the cube, the measured hand lags the plan, and TVLQR leads the command further into the cube. That fits the
  higher pad force and the extra CBF corrections. The gains also act on a deviation measured `lag` steps before the command
  arrives. A feedback that treats contact as a disturbance (or none: ID_FF) avoids this.

## Not done

- No rerun of the stage-A arms with evaluation (TC_ID, TC_G); the ablation arms all use the mean.
- No repeat seeds: the ±3 % noise band comes from one T-vs-T comparison per hand.
- Stage-A verdicts (C1″–S1) are unchanged.
