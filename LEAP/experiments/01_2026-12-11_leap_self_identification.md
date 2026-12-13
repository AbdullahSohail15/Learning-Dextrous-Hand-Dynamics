# Experiment 01 (LEAP): the right LEAP hand identifies its own servo model

Date: 11 Dec 2026 (plan; not started). **Rescoped 12 Dec 2026, before any scored run:** this experiment is now the identification only
(stages 0–2). Retraining policies on a surrogate (old stages 3–5, H4–H7) is dropped. The model is used instead by the PPO-proposed,
model-evaluated controller of **experiment 02**, around the unchanged Team06 `proprio_mirror` policy. Only the gates below have run. Third hand of the repository, after SHADOW (exp 49) and INSPIRE (exps 02, 05). Policy training,
tactile model and real deployment come from the Team06 project (`~/ROB8103/in-hand-rotation-mjlab`, mjlab / MuJoCo Warp, right LEAP hand
with four Tac3D-DL1 fingertips; summary in `~/ROB8103/2026Autumn-Team06/code/CLAUDE.md`).

## Why

The Team06 tactile policies rotate a 6 cm cube at 0.30–0.33 rad/s in simulation but only **1–6 °/s on the real right hand** (2026-11-30
runs), and the thumb rarely touches the cube. Every Team06 cube policy trained on `gear_2026_10`, a servo model **identified on someone else's
LEAP hand** (the upstream author's left hand, 2026-10-07, by hand sweeps and gauge pushes). The right hand itself has never been
identified.

This repository's method, a kinematics-only prior plus a few minutes of self-exploration, gives the hand its own model. This experiment:

1. checks that the method identifies a LEAP servo in simulation, where the truth is known;
2. identifies the real right hand;
3. hands the model to experiment 02. It estimates contact and the cube from proprioception, evaluates the policy's candidate actions,
   and drives the iLQR / TVLQR / CBF controller.

Caveat. Team06 found that the real joints already track their commands to about 0.01 rad, and attributes the gap to **contact
geometry** (pad mount offsets, the thumb's zero). Experiment 02's C2 (identified vs borrowed model inside the same controller) tests how
much the hand's own model matters.

## The model (per joint j, 16 joints; units rad, s, A, N m)

The structure is the measured Dynamixel XC330-M288 law of `gear_servo.py`. Its parameters are learned per joint from the hand's own data,
instead of one value shared by all 16 joints:

    driver   every 12.5 ms: goal_j = q_j + clip(a_j(t − d) − q_j, ±0.15)           80 Hz lead clamp, command delay d (identified)
    servo    I_j = clip(G_j (goal_j − q_j) − Gd_j q̇_j, ±I_max,j)                   current-based position mode (Mode 5)
    plant    m_j(q) q̈_j = K_t,j I_j − s_j g_j(q) − b_j q̇_j − F_j(q̇_j, τ_load,j) + τ_load,j
    friction F_j = (f0_j + μ_j |τ_load,j| + f_s,j 1[|q̇_j| < v_s]) · smooth-sign(q̇_j)  gear friction grows with the load the gear carries
                                                                                         (driving ≈ K_t I/(1+μ), backdriven ≈ K_t I/(1−μ))

| Term | Prior (kinematics only) | Learned |
|---|---|---|
| m_j(q) | composite link inertia from the LEAP + Tac3D model (FK + parallel axis) | armature_j (reflected rotor inertia) |
| g_j(q) | gravity torque from the CAD masses | scale s_j |
| G_j, Gd_j, I_max,j | driver setting (800 mA/rad, 200 mA·s/rad, 550 mA; abduction × 0.75) | checked from the measured current |
| K_t,j, μ_j, f0_j, f_s,j, b_j, d | none (start at the data-sheet K_t = 0.53 N m/A, μ = f0 = f_s = b = 0, d = 0) | yes |

**Measured channels:** q and q̇ from the driver; motor current I (needs the driver change below); and pad force from the four Tac3D
sensors, which gives τ_load = Jᵀ F during presses. As on SHADOW, **least squares first fits the current law** (G, Gd, I_max: the current
is measured directly). **Then the plant parameters are fitted by rollout error** over 0.5 s windows, with Adam, a robust loss and
linear-scale armature and friction (SHADOW exps 44 and 47).

Identifiability, as INSPIRE exp 02 found: free motion identifies the current law, armature, f0 and d, but **not μ or K_t**. Those show up
only under load. So the exploration includes **self-presses** (the thumb pad against the index, middle and ring pads), with Tac3D
measuring the force.

## Stages and arms

### Stage 0: gates (no hardware)

- **G0a.** With the true parameters, the torch model reproduces mjlab's `LeapGearServoActuator` in free air. Target: 0.5 s open-loop joint
  error < 0.2 mrad median.
- **G0b (offline, real logs).** Replay the target sequences of the five `results/real_runs/*.npz` recordings (7.9k steps of q and target
  at 20 Hz, with the cube in hand) through the `gear_2026_10` model. Record the 50 and 100 ms one-shot q-prediction RMSE per joint. This is
  the baseline that H3b must beat. Upstream reported 4.92 / 6.72 mrad on its own hand.

### Stage 1: identification in simulation (truth known)

"Unknown hands" are `gear_2026_10` with per-joint perturbations: K_t × 0.75–1.0, μ 0.35–0.65, f0 × 0.5–2, armature × 0.6–1.5,
d = 0–6 physics steps. That makes 3 hands, set per env. Simulated truth is used only in the scoring scripts.

| Arm | Programs |
|---|---|
| **CL** | closed loop as INSPIRE exp 02: 3 s chunks, D-optimal over 48 candidates, screened for self-collision with the current fit (every link and Tac3D-housing pair ≥ 3 mm apart, except the planned pad–pad presses) |
| **CL+P** | CL plus press chunks: thumb–index, thumb–middle and thumb–ring pad presses, held 0.5 s, pad force 1–6 N |
| **R** | random chunks, no screen |

Rounds end at 15, 30, 60, 120 and 180 s. There is one fitter for all arms. Evaluation: a held-out 60 s program plus held-out presses, per
hand.

### Stage 2: identification on the real right hand (needs a person at the hand)

The same CL+P programs run through the Mode 5 driver. Safety:

- current limit 550 mA, **not raised**;
- the first 15 s at half speed;
- presses abort when any Tac3D pad reads > 6 N (the sensors are rated 10 N; Team06 saw spurious readings above 8 N);
- the self-collision screen as in stage 1;
- `--fake` (a simulated hand behind the same interface) for every dry run.

The result is `LEAP/artifacts/exp01/real/fit/model.json`, containing the per-joint parameters and their bootstrap spread over windows.

### Stages 3–5: moved

The surrogate, the policy training and the real-hand policy test are replaced by experiment 02.

## Hypotheses (pre-registered)

| # | Hypothesis |
|---|---|
| H1 | Sim, all arms: 60 s of data fits the current law (G, Gd, I_max) within 5 % of the truth, armature within 25 % and d within 1 physics step. Held-out free-motion 0.5 s error ≤ 1.5 × the TRUE model's. |
| H2 | Sim: μ and K_t are within 15 % of the truth **only with presses** (CL+P). Without presses (CL, R), μ is more than 30 % off. On held-out presses, CL+P's pad-force prediction error is ≤ 0.5 × CL's. |
| H3 | Real: (a) on held-out real free motion, the identified model's 0.5 s open-loop RMSE is ≥ 25 % lower than `gear_2026_10`'s; (b) on the in-hand logs of G0b, its 50 ms RMSE is ≥ 15 % lower. |


## Code touched (as built)

**This repository, new `LEAP/` folder.** It runs in the vendored package's uv venv (Python 3.12, torch 2.11, mjlab / MuJoCo Warp), not in
Isaac.

| Path | What |
|---|---|
| `LEAP/in-hand-rotation-mjlab/` | Team06's mjlab package, vendored at commit `a5f6244` (code only; provenance and the two local edits in `VENDORED.md`) |
| `leap_cube/servo_model.py` | the per-joint model as JSON (`ServoModel`), the N0 prior, `gear_2026_10` as a `ServoModel`, the unknown hands |
| `leap_cube/id_servo.py` | a `ServoModel` as an mjlab actuator (per-joint `LeapGearServoActuator`) with its randomisation |
| `leap_cube/tasks.py` | the cube env on any plant (`leap_cube_env_cfg`): the simulated "real hand" for exp 02 |
| `leap_cube/sysid/law.py` | the driver + servo law and a batched torch rollout (implicit damping, as MuJoCo's `implicitfast`) |
| `leap_cube/sysid/fit.py` | current-law least squares (lag/phase grid), plant regression (bounded robust least squares), block bootstrap, open-loop check |
| `leap_cube/sysid/programs.py` | free chunks, squeeze chunks, the self-collision screen, the D-optimal designer |
| `leap_cube/sysid/sim_hand.py` | E simulated hands, each on its own truth, logging what the real hand measures |
| `scripts/identify/{gate01,exp01_explore_sim,make_servo_models}.py` | gate G0a, stage 1, the reference model JSONs |

Still to write: `LEAP/leap_cube/real_hand.py` and `scripts/real/r01_explore_real.py` (stage 2), `scripts/real/g0b_replay_logs.py`,
`scripts/analyze/analyze_exp01_sim.py`.

**`leap_hand_controller` (driver), not in this repository.** An opt-in `~read_current` parameter in `mode5_rigid/leaphand_node.py` makes
the loop use `read_pos_vel_cur()` and publish the current as `effort`. Today `effort` is always zero. This is read-only: no new register
writes, and gains and limits are unchanged.

## Deviations from the first plan (found while building and gating, before any scored run)

- **Borrowed model.** Team06's cube tasks use `gear_2026_10` (with `LEAP_GEAR_SERVO_2026_10_DR`), not `gear_2026_10b`. The text above is
  corrected.
- **Presses.** Presses are squeezes of the 6 cm cube at HOME (thumb plus 1–3 fingers, with the Tac3D measuring), not pad-against-pad
  presses. Pad-against-pad contact puts force on links the pads do not cover.
  - Arm **CL+P** is called **CLP** in the code.
  - Squeeze paths are screened at 1 mm finger-to-finger.
- **Fit.** The plant parameters are fitted by bounded robust least squares on the one-step regression (pre-step state, backward-difference
  acceleration, implicit damping), not by Adam on rollout error. Rollout error is used to check the fit. Spread = 2 × the bootstrap
  relative std, clipped to [0.10, 0.6].
- **Self-collision screen.** It uses MuJoCo's own collision pass with margins, because `mj_geomDistance` disagreed with the contacts.
  Besides finger-to-finger contact, it also rejects contact between the palm and the distal links. That contact puts unmeasured
  torque on the joints, and was the main outlier in gate G0a.
- **Gate G0a**, 30 s, 3 hands, 12 Dec. With the true parameters:
  - the regression residual is 11–17 % of the signal;
  - the 0.5 s open-loop free-motion error is 1.5–2.9 mrad RMS (median joint 0.65–1.8 mrad).

  The < 0.2 mrad target is **not met**. The remaining error comes from contact the pads do not see and from joint limits; the target was
  set for free air without the cube in the scene. On those 30 s, the fit gets:
  - K_t, armature and damping within 7–13 % of the truth;
  - the lag exactly;
  - f0 and μ within 10–28 %;
  - stiction poorly (29–100 %).

## Compute (RTX 3060 Laptop, 6 GB, WSL2)

Stages 0–1: under 2 h. No policy training.

## Commands

Filled in as the scripts land. Every output goes to a fresh `LEAP/artifacts/exp01/...` folder, and nothing there is overwritten.
