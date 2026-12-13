# Experiment 02 (LEAP): a blind PPO policy proposes, the identified hand model estimates and evaluates, the combined controller acts

Date: 12 Dec 2026 (plan; not started). Follows experiment 01: the right LEAP hand's own servo model, identified by self-exploration. That
identification is the **only learning in this experiment**. No policy is trained or retrained.

## Why

Team06's blind (joints-only) cube-yaw policy, `proprio_mirror`, was trained with PPO on a servo model borrowed from another hand
(`gear_2026_10`). Its touch-based counterparts reach 0.30–0.33 rad/s in simulation but only 1–6 °/s on the real right hand.

Instead of retraining on a better surrogate (the first version of exp 01), the policy is kept as it is and wrapped in model-based control
built on the hand's own model. This is the LEAP form of SHADOW exp 13 ("PPO-proposed MPC"), with two differences:

- the forward model is the identified physical servo model (exp 01), not a learned world model;
- the executor is the repository's combined stack (iLQR-MPC + TVLQR + CBF + hold-and-replan, SHADOW exps 50–54), with the PPO policy in the
  place of RRT-Connect as the source of the reference.

## Pipeline: one decision every 50 ms (the policy's 20 Hz)

Inputs are proprioception only: joint angles q, velocities q̇, motor currents I and the last commands. The Tac3D pads and the camera are
recorded for scoring and are never read by the pipeline.

| Step | What | How |
|---|---|---|
| 1. Estimate | contact forces and the cube's pose from proprioception | see "1. Estimate" below |
| 2. Propose | K candidate futures | see "2. Propose" below |
| 3. Evaluate | score every candidate | see "3. Evaluate" below |
| 4. Act | the combined controller executes the best candidate | see "4. Act" below |

### 1. Estimate

1. **External joint torque.** This is the exp 01 regression read backwards:

       τ̂_ext = K_t I − F(q̇, load) − b q̇ − (M(q) + armature) q̈ − bias(q, q̇)

   It uses the identified parameters, and replaces q̈ with a generalised-momentum observer, so no second derivative is needed.
2. **Pad forces.** Per finger, f̂_i = argmin ‖J_iᵀ f − τ̂_ext,i‖ at the pad point. A pad is in contact when ‖f̂_i‖ is above a threshold
   set from the model's free-motion residual (3σ, exp 01 gate).
3. **Cube pose.** The 6 cm cube is fitted to the contact points (forward kinematics) and normals (−f̂_i), on the faces nearest to them:
   centre c and yaw ψ, with tilt assumed 0. Yaw is unwrapped over time; the cube's 90° symmetry does not matter for a rate.
4. **Few contacts.** With fewer than 3 contacts, the pose is propagated by no-slip pad motion.

### 2. Propose

The unchanged `proprio_mirror` policy (`Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Proprio`, `model_2999.pt`) is rolled out closed-loop for
H = 5 policy steps (0.25 s) inside the identified model. Its observation (10 × [q, previous target]) contains only quantities the model
predicts.

- Candidate 0 is the policy mean.
- Candidates 1..K−1 add N(0, (σ·std_π)²) to the actions.
- Defaults: K = 32, σ = 1.

### 3. Evaluate

Each candidate is scored with the identified servo law (`sysid/law.rollout`, batched). The contact load is held at the estimated τ̂_ext
over the horizon.

The cube's motion is the least-squares no-slip twist of the contacting pads' predicted motion. Score:

    J = Δψ_ccw − w_g · (pads leaving the estimated faces by > 2 mm) − w_h · ‖c − HOME‖ − w_f · (estimated pad force > 6 N)
        − w_s · (current saturation, joint-limit and self-collision margin violations) − β · spread

`spread` is the disagreement of the predictions over the model's bootstrap samples: a lower confidence bound, as in SHADOW exp 13. Weights
are set once on sim hand 0, then frozen for every other hand and for the real hand.

### 4. Act

The best candidate's predicted joint trajectory is the reference.

- **iLQR-MPC.** Batched iLQR on the identified servo model, tracking the reference over H steps. The augmented state carries the command
  delay buffer. The slew limit is the driver's 0.15 rad lead clamp.
- **TVLQR.** Its gains correct between decisions at the host rate (80 Hz).
- **CBF safety filter.** Joint limits, self-collision clearance (`programs.Screen` distances, 3 mm), the current limit (550 mA, not
  raised) and an estimated pad force of at most 6 N.
- **Hold-and-replan.** If the filter has no feasible command, or fewer than 2 pads have been in contact for more than 0.2 s, the hand
  holds the last safe command for one decision. The pipeline then re-plans from the measured state, with the policy's history kept.

Real time: steps 1–4 must take at most 50 ms on one CPU core, the laptop that drives the real hand. Timing is reported per step.

The modules are written for LEAP (16 joints, rad, the servo-law state). They follow the SHADOW `ilqr.py` / `cbf.py` equations without
editing them: those are shared with INSPIRE.

## Stages and arms

### Stage A: simulation (no hardware)

Simulated "real hand": the exp 01 unknown hands (`servo_model.unknown_hand(k)`, k = 0, 1, 2). Each is an mjlab scene with the hand's true
servo plant, the 6 cm cube and Team06's proprio env, so `proprio_mirror` sees what it was trained on. The pipeline's model is that hand's
fit from exp 01 (CLP, 180 s). Truth is read only by the scoring.

Paired: the same 3 hands, 256 envs each, 40 s, seed 123, the nominal and pushed scenarios of `eval_tactile_yaw.py`.

| Arm | Propose | Model in steps 1, 3, 4 | Cube in step 3 |
|---|---|---|---|
| **P** | PPO mean, executed directly | none | none |
| **P+C(ID)** | PPO, K = 32 | identified (exp 01) | estimated |
| **P+C(G)** | PPO, K = 32 | `gear_2026_10` (borrowed) | estimated |
| **P+C(ID)-K1** | PPO mean only | identified | estimated (the controller without evaluation) |
| **P+C(ID)-oracle** | PPO, K = 32 | identified | true cube pose (bounds the estimator's cost) |

### Stage B: the real right hand (needs a person at the E-stop)

1. The pipeline first runs on the fake hand (`--fake`), then on the real hand only with `--at-bench`.
2. The driver must publish the motor current (`leap_hand_controller` read-current option). This is read-only, and no limit changes.
3. Protocol:
   - 6 cm cube at HOME with the placement guide;
   - arms P, P+C(G) and P+C(ID);
   - 6 runs × 60 s each, in ABBA order;
   - Tac3D recorded for every run.
4. Ground truth: RealSense D405 tracking (Team06 `deploy/vision/live`, `analyze_run.py`).

## Amendment 1 (12 Dec 2026, after E1 failed; before any further run)

E1 failed with every servo model, including the true one (`result_summaries/2026-12-12_estimator_e1_results.md`).

- **Why.** The policy turns the cube on the palm with one finger at a time, mostly with the fingertip housing, so the cube's pose cannot
  be fitted geometrically from contacts.
- **Decision.** The owner chose the physics observer and the simulation evaluator.

**Step 1 becomes a particle filter over the cube** (`leap_cube/control/observer.py`):

- **Particles.** N = 64 particles of the cube's state (pose and velocity) plus the palm/housing friction (4 levels within the training
  range, 0.35–0.8). Each particle is a CPU MuJoCo copy of the scene (hand + cube).
- **Driving.** The hand's joints are set to the measured q, q̇ every 5 ms (kinematic), and MuJoCo moves the cube through the contacts.
- **Likelihood**, every 50 ms:
  - the particle's cube-contact joint torque, averaged over the 50 ms, against the identified model's **interval** for the external joint
    torque (`TorqueEstimator`: exact while sliding, the friction band at rest);
  - the distance outside the interval, Gaussian with σ = 0.01 N m per joint.
- **Resampling** when the effective sample size drops below N / 2, with jitter of 1 mm and 2° on the cube pose.
- **Outputs:** the weighted cube xy, yaw (unwrapped through the particles' own increments), yaw rate, and per-finger contact probability.

**Step 3 evaluates candidates by simulating** them from the particles, with the identified servo law driving the hand. This is the
hybrid surrogate.

**Model.** The CL fit at 180 s replaces CLP everywhere. In exp 01 stage 1, CL was within 1 % of the truth on every parameter, and CLP
was 1–12 % off.

**E1′ (replaces E1; same rollouts, `artifacts/exp02/rollouts/`; 8 envs per hand):**

| Quantity | Threshold |
|---|---|
| Yaw over 2 s windows | within 25 % of the truth |
| Centre error | median ≤ 6 mm |
| Per-finger contact detection (truth: > 0.5 N on any link of the finger) | F1 ≥ 0.8 |
| Observer time per 50 ms on one CPU core | ≤ 35 ms, leaving 15 ms for steps 2–4 |

The thresholds are looser than E1's because the observer integrates single-finger pushes over time. If E1′ fails, the fallback is the
contact-only pipeline (no cube state).

## Hypotheses (pre-registered)

| # | Hypothesis |
|---|---|
| E1 | Sim, estimator with the identified model: pad contact detection F1 ≥ 0.9 against the truth (contact = true pad force > 0.5 N); cube yaw rate over 2 s windows within 20 % of the truth; median centre error ≤ 5 mm. |
| E2 | Real: contact detection against Tac3D, F1 ≥ 0.8; yaw rate over 2 s windows within 25 % of the D405 measurement. |
| C1 | Sim, primary: P+C(ID)'s yaw rate ≥ 1.2 × P's on the same hands, with drops per env-minute no higher than P's + 10 %. |
| C2 | Sim: P+C(ID) beats P+C(G) by ≥ 10 % in yaw rate, so the hand's own model matters. Fewer than 10 % means the gain comes from the structure (evaluation + control), not the identification. |
| C3 | Sim: P+C(ID)-K1 sits between P and P+C(ID). If it reaches P+C(ID), evaluating candidates adds nothing. |
| C4 | The p95 time per decision is ≤ 50 ms on one laptop CPU core. |
| C5 | Real, primary: P+C(ID)'s yaw rate ≥ 1.5 × P's, paired over 6 runs, with no more drops. The p99 pad force (Tac3D) is ≤ 6 N. |

Success threshold (as exp 01): a real run "rotates" when the vision-measured yaw rate exceeds 0.1 rad/s over 60 s without a drop.

A negative C1 or C5 is a result. If E1 holds but C1 fails, the 0.25 s analytic contact model is the suspect. The next step would then
evaluate the candidates in MuJoCo branched from the estimated state (the "oracle"-style forward model of SHADOW exp 13), at a lower
re-planning rate.

## Code touched

All new files are under `LEAP/`. `SHADOW/`, `INSPIRE/` and the vendored package's trained tasks stay unchanged.

- `LEAP/leap_cube/control/estimator.py`: steps 1–3 of "1. Estimate" (momentum observer, pad forces, cube fit).
- `LEAP/leap_cube/control/proposer.py`: `proprio_mirror` loaded with its obs normaliser; K-candidate imagined rollouts.
- `LEAP/leap_cube/control/evaluator.py`: the score.
- `LEAP/leap_cube/control/ilqr.py`, `cbf.py`, `pipeline.py`: the combined controller and the 50 ms loop.
- `LEAP/scripts/evaluate/eval_pipeline_sim.py`: stage A with every arm, writing `results.json`.
- `LEAP/scripts/real/run_pipeline_real.py`: stage B, `--fake` / `--at-bench`.
- Removed from the first version of exp 01: the PPO training wrapper and the 2 × 2 task grid, since no policy is trained.

## Commands

Filled in as the scripts land. Outputs go to fresh `LEAP/artifacts/exp02/...` folders. From `LEAP/in-hand-rotation-mjlab`:

```bash
# E1 (first plan): rollouts of proprio_mirror on each truth, then the estimator scored with that hand's fit
MUJOCO_GL=egl .venv/bin/python ../scripts/evaluate/collect_policy_sim.py --policy <Team06>/models/proprio_mirror/model_2999.pt \
    --plant ../artifacts/exp01/sim/explore/truth/simhand<h>.json --nominal --output ../artifacts/exp02/rollouts/simhand<h>
.venv/bin/python ../scripts/evaluate/eval_estimator_sim.py --rollout ../artifacts/exp02/rollouts/simhand<h> \
    --model ../artifacts/exp01/sim/explore/fits/180s/simhand<h>_CLP.json --quantize --output ../artifacts/exp02/estimator/simhand<h>_id_q200

# Stage A, amendment 2: arms T, TC_ID, TC_G, TC_ID_K1 for h = 0, 1, 2 and scenario = nominal, pushes
MUJOCO_GL=egl .venv/bin/python ../scripts/evaluate/eval_pipeline_sim.py --policy <Team06>/models/tac3d_recover/model_4999.pt \
    --truth ../artifacts/exp01/sim/explore/truth/simhand<h>.json --fit ../artifacts/exp01/sim/explore/fits/180s/simhand<h>_CL.json \
    --gear ../artifacts/exp02/servo_models/gear_2026_10.json --scenario <scenario> --envs 64 --seconds 40 --seed 123 \
    --video-envs 2 --output ../artifacts/exp02/pipeline/simhand<h>_<scenario>
```

## Amendment 2 (12 Dec 2026, after the observer failed; before any controller run): joints + Tac3D, contact-only

The observer trials (E1′ direction) and the Tac3D fusion trial failed: `result_summaries/2026-12-12_estimator_e1_results.md`, addendum.
The cube's pose is not estimated at all from here on. The owner chose the **contact-only** pipeline, with Team06's joints + Tac3D
policy as the proposer. That policy also brings the cube back to HOME, so the pipeline needs no cube state.

**Proposer.** `tac3d_recover` (`models/tac3d_recover/model_4999.pt`, task `Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Recover`), unchanged.

- Observation: 440 dims, 10 steps of history of q − q_default, the commanded target, and the four Tac3D resultants (sensor frames, ×0.2/N).
  All three are measured on the real hand, so the policy runs on measurements only.
- Action decode, as the training env: target ← target + δ(a), δ ∈ ±0.0417 rad per step, then the 0.15 rad lead clamp around the measured
  q, then the soft joint limits. EMA is off in this checkpoint.
- Candidates: candidate 0 is the actor mean μ. Candidates 1..K−1 are μ + σ·std_π·ε, clipped to [−1, 1], with std_π the checkpoint's
  `distribution.std_param`. Defaults: K = 16, σ = 0.5.
- **One step only (50 ms).** The candidates are not rolled out over several policy steps, because future Tac3D readings cannot be
  predicted without the cube.

**Evaluator (contact-only, no cube).** Each candidate target is held and simulated through the identified servo law
(`sysid/law.rollout`) from the measured state, over the identified lag plus 10 physics steps: every candidate then drives the
hand for a full 50 ms after the commands already in the delay. The terms are held over the horizon:

- the link inertia and bias, from the prior kinematics;
- the contact torque, from the "min" estimate of `TorqueEstimator` (exp 01 inversion).

Score (higher is better):

    J_k = −½ ‖(a_k − μ)/std_π‖² / 16                         policy preference
          − w_sat · (share of joint-steps with the predicted current at its limit)
          − w_lim · Σ (predicted excursion past the soft limits, rad)
          − w_F  · Σ_i [F̂_i,k − 6 N]_+ ,  F̂_i,k = |F_i| + k_pad · max(0, Δp_i,k · f̂_i)
          − w_c  · Σ_{i in contact} [−Δp_i,k · f̂_i − 2 mm]_+

- F_i is the Tac3D reading; a finger is "in contact" when |F_i| > 0.3 N.
- f̂_i is the unit direction in which the pad pushes the cube (env frame, from the pad body's rotation).
- Δp_i,k is the pad centre's predicted displacement over 50 ms, J_pad Δq (mm).
- k_pad = 1 N/mm is an **assumed** gel stiffness, not measured.
- Weights, set once and frozen for every hand: w_sat = 1, w_lim = 10 /rad, w_F = 1 /N, w_c = 0.5 /mm.

**Controller (plant matching).** The policy was trained on `gear_2026_10`. The controller makes the hand respond to the selected
target as `gear_2026_10` would.

- **Reference.** The `gear_2026_10` response to the selected target over H = 20 physics steps (100 ms). It starts from the measured
  state, with the same command delay as the identified model: a delay cannot be compensated, so it is not matched.
- **iLQR-MPC** (`control/ilqr.py`). Per joint, the state is (q, q̇, goal held by the driver) and the input is the command reaching the
  driver after the identified lag. The model is the identified servo law with analytic derivatives (lead clamp, current saturation,
  stick/slip friction).
  - Cost: Σ (q − q_ref)² + ρ (c − c_policy)², with ρ = 10⁻³.
  - Commands already inside the delay are fixed.
  - At most 5 iterations, with a line search.
- **TVLQR.** At every 5 ms physics step between decisions, the command is c*_t + K_t (x_meas − x*_t) on (q, q̇), using the gains of
  iLQR's last backward pass. The driver itself samples at 80 Hz.
- **CBF filter** (`control/cbf.py`), on every issued command:
  - the soft joint limits with a 0.02 rad margin (box);
  - per finger with a Tac3D reading, the pad force barrier h_i = 6 N − |F_i|, as the linear constraint
    d̂_iᵀ diag(K_t G)(c − c_prev) ≤ α h_i, with d̂_i the unit vector along J_padᵀ f̂_i and α = 0.05 N m/N;
  - solved by alternating projections (halfspaces, then the box).
- **Hold-and-replan.** The hand holds the last safe command for the rest of the decision, then re-plans from the measured state, if:
  - the filter is infeasible after 10 projections (residual violation > 10⁻³);
  - or iLQR returns a non-finite plan or ends with a higher cost than the uncorrected policy target.

**Model.** The CL fit at 180 s, as amendment 1.

### Stage A, re-registered (simulation)

The "real hand" is each exp 01 truth (simhand 0, 1, 2) in Team06's recover env (`leap_cube_env_cfg(base="recover", nominal=True)`):

- nominal hand masses;
- Tac3D through Team06's sensor model (noise, threshold, latency);
- 64 envs per hand, 40 s, seed 123 (fewer than the 256 first registered: the CPU torque estimator runs per env);
- two scenarios: nominal (no displaced starts, no pushes), and pushed (the recipe's displaced starts plus pushes every 4–8 s).

| Arm | Propose | Evaluate | Act |
|---|---|---|---|
| **T** | policy mean | – | target executed directly: the complete PPO pipeline, states from the simulated world |
| **T+C(ID)** | K = 16 | identified model | iLQR + TVLQR + CBF + hold, on the identified model |
| **T+C(G)** | K = 16 | `gear_2026_10` | the same controller on `gear_2026_10` (reference = prediction: the controller only filters) |
| **T+C(ID)-K1** | mean only | – | as T+C(ID) |

Videos: MuJoCo renders of T and T+C(ID) side by side, same hand, envs and seed. They are qualitative and not scored.

### Hypotheses (replace C1–C4; E1, E1′ and C5 stand as registered)

| # | Hypothesis |
|---|---|
| T0 | Sanity: T turns the cube at ≥ 0.15 rad/s on every hand, nominal scenario (as Team06 measured it in simulation). |
| C1″ | Primary: T+C(ID)'s yaw rate ≥ 1.2 × T's, mean over the 3 hands, nominal scenario, with drops per env-minute ≤ T's + 10 %. |
| C2″ | T+C(ID) ≥ 1.1 × T+C(G) in yaw rate. |
| C3″ | T+C(ID)-K1 lies between T and T+C(ID). If it reaches T+C(ID), candidate evaluation adds nothing. |
| C4″ | p95 time per decision (propose + evaluate + iLQR) ≤ 50 ms on one CPU core, per env, plus ≤ 2 ms per TVLQR/CBF substep. |
| S1 | p99 Tac3D pad force under T+C(ID) ≤ 6 N, and not above T's. |

A cube **drop** is a reset by the env's termination (the cube leaves the hand). The yaw rate is computed over envs and time with no reset.

## Amendment 3 (12 Dec 2026, after stage A; before any ablation run): which controller layer costs speed

**Why.** Stage A (`result_summaries/2026-12-12_pipeline_stageA_sim_results.md`) was negative. T+C(ID) turned the cube at 0.83 × T's
yaw rate in the nominal scenario. T+C(G), whose iLQR has nothing to match, was still 0.87 × T. Some layer between the policy's
target and the issued command costs speed, whatever the model. This amendment switches the layers off one at a time. It is a
diagnosis only: no weight, gain or threshold is changed, and C1″–S1 keep their stage-A verdicts.

**Layers:**
- the harness: the policy's target issued through `pipe.command` instead of the action term;
- FF: the plan's feedforward command, equal to the target on `gear_2026_10`, the plant-matching iLQR command on the identified fit;
- FB: the TVLQR feedback;
- CBF: the CBF filter with its infeasibility holds;
- evaluation: K = 16 candidates scored (stage A's C3″ found it adds nothing). It is **off in every ablation arm**, so all arms
  execute the policy mean.

**Code.** `pipeline.Config.feedback` and `pipeline.Config.cbf` switch FB and CBF off (both default on, so stage A reproduces).
`Pipeline.summary` adds the mean |shift| of the command caused by FF (from the target), FB and CBF, in rad.
`eval_pipeline_sim.py` adds the arms below.

| Arm | Plan model | FF | FB | CBF + hold |
|---|---|---|---|---|
| T | – | – | – | – (the action term, as stage A) |
| P0 | gear | target | – | – |
| G_FB | gear | target | ✓ | – |
| G_CBF | gear | target | – | ✓ |
| G_FB_CBF | gear | target | ✓ | ✓ |
| ID_FF | identified | plant matching | – | – |
| ID_FB | identified | plant matching | ✓ | – |
| (TC_ID_K1, stage A) | identified | plant matching | ✓ | ✓ |

**Runs.** As stage A: simhand 0, 1, 2; 64 envs × 40 s; seed 123; nominal, then pushes. No videos.

### Hypotheses

A layer "costs speed" if removing it gives ≥ 5 % more yaw rate.

| # | Hypothesis |
|---|---|
| A0 | Harness: P0's yaw rate is within ±3 % of T's (mean over hands, nominal). If not, the other arms are read against P0. |
| A1 | Feedback costs speed: G_FB ≤ 0.95 × P0 (mean over hands, nominal). |
| A2 | The CBF costs speed: G_CBF ≤ 0.95 × P0. |
| A3 | Plant matching costs speed: ID_FF ≤ 0.95 × P0. |
| A4 | The layers found in A1–A3 explain the stage-A gap: the slowest single-layer arm closes ≥ 50 % of the gap from P0 to TC_ID_K1. |
| A5 | The harder press under T+C(ID) (S1) comes from plant matching: ID_FF's pad p99 ≥ P0's + 0.5 N, and G_FB's < P0's + 0.5 N. |

The pushes scenario is reported with the same comparisons, descriptively.

### Commands

```bash
cd LEAP/in-hand-rotation-mjlab
for sc in nominal pushes; do for h in 0 1 2; do
  MUJOCO_GL=egl .venv/bin/python ../scripts/evaluate/eval_pipeline_sim.py \
      --policy <Team06>/models/tac3d_recover/model_4999.pt \
      --truth ../artifacts/exp01/sim/explore/truth/simhand$h.json \
      --fit ../artifacts/exp01/sim/explore/fits/180s/simhand${h}_CL.json \
      --gear ../artifacts/exp02/servo_models/gear_2026_10.json \
      --arms T,P0,G_FB,G_CBF,G_FB_CBF,ID_FF,ID_FB --scenario $sc --envs 64 --seconds 40 \
      --output ../artifacts/exp02/ablation/simhand${h}_$sc
done; done
```
