# LEAP: the right Tac3D LEAP hand learns its own servo model, and a PPO policy is wrapped in model-based control with it

The third hand of this repository, after `SHADOW/` and `INSPIRE/`. The hand is a right LEAP hand: 16 Dynamixel XC330-M288 servos in
current-based position mode, with four Tac3D-DL1 fingertips. The task is to turn a 6 cm cube about the vertical (continuous yaw) without vision, from joint
angles and fingertip forces only.

| Experiment | What | Plan |
|---|---|---|
| 01 | Self-exploration and identification of the per-joint servo model: in simulation on "unknown hands" (truth known), then on the real hand | `experiments/01_2026-12-11_leap_self_identification.md` |
| 02 | A PPO policy **proposes**, the identified model **evaluates**, and iLQR-MPC + TVLQR + CBF + hold-and-replan **acts**. First plan: the joints-only `proprio_mirror` with a proprioceptive cube estimate, which failed (E1). Amendment 2: Team06's joints + Tac3D `tac3d_recover` as the proposer, contact-only evaluation, no cube state. Stage A (simulation) is negative: the pipeline turns the cube at 0.83 × the policy alone's yaw rate (0.75 × under pushes), with no drops in either, and decides in 92 ms against 50 ms (`result_summaries/2026-12-12_pipeline_stageA_sim_results.md`). Amendment 3, the ablation: the TVLQR feedback is what costs speed; the plant-matching feedforward alone matches the policy alone, within noise (`result_summaries/2026-12-13_pipeline_ablation_sim_results.md`). | `experiments/02_2026-12-12_ppo_proposed_model_evaluated_control.md` |

The only learning is the identification (exp 01). No policy is trained or retrained.

## Layout

| Path | What |
|---|---|
| `in-hand-rotation-mjlab/` | Team06's mjlab package (MuJoCo Warp), vendored code-only; see `VENDORED.md` there |
| `leap_cube/servo_model.py` | the per-joint servo model as JSON (`ServoModel`): identified, prior N0, `gear_2026_10`, simulated unknown hands |
| `leap_cube/id_servo.py` | a `ServoModel` as an mjlab actuator, with its randomisation |
| `leap_cube/tasks.py` | the cube scene on any plant (the simulated "real hand"), on Team06's recover or proprio env |
| `leap_cube/sysid/` | the law and its torch rollout (`law.py`), the fit (`fit.py`), exploration programs and the self-collision screen (`programs.py`), simulated collection (`sim_hand.py`) |
| `leap_cube/control/estimator.py` | exp 02: external joint torque from q, q̇ and current (used by the pipeline); pad forces and the cube's planar pose (E1, failed) |
| `leap_cube/control/observer.py` | exp 02 amendment 1: particle filter over the cube in CPU MuJoCo (failed; kept for the record) |
| `leap_cube/control/proposer.py` | K candidate actions and targets from an unchanged PPO policy (mean + scaled policy noise) |
| `leap_cube/control/evaluator.py` | contact-only score of each candidate on a servo model (saturation, limits, Tac3D force, contact loss) |
| `leap_cube/control/ilqr.py` | batched iLQR / TVLQR on the per-joint servo law (analytic derivatives) |
| `leap_cube/control/cbf.py` | CBF filter on the issued command: joint limits, Tac3D pad-force barrier |
| `leap_cube/control/pipeline.py` | the 50 ms decision and the 5 ms command: propose, evaluate, plant-matching iLQR, TVLQR + CBF, hold |
| `scripts/identify/` | `gate01.py` (gate G0a), `exp01_explore_sim.py` (stage 1), `make_servo_models.py` (reference model JSONs) |
| `scripts/analyze/analyze_exp01_sim.py` | stage 1 scored against the truths (parameters, held-out open-loop error, H1/H2) |
| `scripts/evaluate/collect_policy_sim.py` | rolls out `proprio_mirror` on a plant and logs every physics step, with truth for scoring |
| `scripts/evaluate/eval_estimator_sim.py` | exp 02's E1: the estimator against the truth |
| `scripts/evaluate/eval_pipeline_sim.py` | exp 02 stage A (amendment 2): the arms T, TC_ID, TC_G, TC_ID_K1 on a simulated hand, with side-by-side MuJoCo videos; amendment 3's ablation arms (`--arms P0,G_FB,...`) |

## Setup

Everything runs in the vendored package's uv environment (Python 3.12, torch 2.11 + CUDA, mjlab), not in Isaac:

```bash
cd LEAP/in-hand-rotation-mjlab && uv sync --frozen
```

The policy checkpoints are not in this repository. `proprio_mirror/model_2999.pt` and `tac3d_recover/model_4999.pt` come from
the Team06 project (`2026Autumn-Team06/code/models/`).

## Commands

All are run from `LEAP/in-hand-rotation-mjlab`. Every script writes a fresh output folder and refuses an existing one.

```bash
# exp 01, gate G0a and stage 1 (simulation, ~15 min on an RTX 3060 laptop)
MUJOCO_GL=egl .venv/bin/python ../scripts/identify/gate01.py --output ../artifacts/exp01/gate
MUJOCO_GL=egl .venv/bin/python ../scripts/identify/exp01_explore_sim.py --output ../artifacts/exp01/sim/explore
.venv/bin/python ../scripts/analyze/analyze_exp01_sim.py --explore ../artifacts/exp01/sim/explore --output ../artifacts/exp01/sim/analysis

# exp 02, estimator (E1): roll out the policy on a simulated hand's truth, then score the estimator with that hand's fit
MUJOCO_GL=egl .venv/bin/python ../scripts/evaluate/collect_policy_sim.py --policy <Team06>/models/proprio_mirror/model_2999.pt \
    --plant ../artifacts/exp01/sim/explore/truth/simhand0.json --nominal --output ../artifacts/exp02/rollouts/simhand0
.venv/bin/python ../scripts/evaluate/eval_estimator_sim.py --rollout ../artifacts/exp02/rollouts/simhand0 \
    --model ../artifacts/exp01/sim/explore/fits/180s/simhand0_CLP.json --quantize --output ../artifacts/exp02/estimator/simhand0_id

# exp 02, amendment 2, stage A: tac3d_recover alone (T) and in the pipeline (TC_*), on one simulated hand, with a video of
# the first two arms side by side (compare_T_vs_TC_ID.mp4); ~25 min per hand and scenario at 64 envs
MUJOCO_GL=egl .venv/bin/python ../scripts/evaluate/eval_pipeline_sim.py --policy <Team06>/models/tac3d_recover/model_4999.pt \
    --truth ../artifacts/exp01/sim/explore/truth/simhand0.json --fit ../artifacts/exp01/sim/explore/fits/180s/simhand0_CL.json \
    --gear ../artifacts/exp02/servo_models/gear_2026_10.json --scenario nominal --envs 64 --seconds 40 --video-envs 2 \
    --output ../artifacts/exp02/pipeline/simhand0_nominal

# exp 02, amendment 3: the layer ablation (same arguments, other arms; ~25 min per hand and scenario)
MUJOCO_GL=egl .venv/bin/python ../scripts/evaluate/eval_pipeline_sim.py --policy <Team06>/models/tac3d_recover/model_4999.pt \
    --truth ../artifacts/exp01/sim/explore/truth/simhand0.json --fit ../artifacts/exp01/sim/explore/fits/180s/simhand0_CL.json \
    --gear ../artifacts/exp02/servo_models/gear_2026_10.json --arms T,P0,G_FB,G_CBF,G_FB_CBF,ID_FF,ID_FB --scenario nominal \
    --envs 64 --seconds 40 --output ../artifacts/exp02/ablation/simhand0_nominal
```

Videos (`*.mp4`) and the compiled scenes (`model.mjb`) are not committed: rerun the command to regenerate them.

Not done yet:
- the real-hand logger and stage 2 (the real hand runs only with a person at the E-stop);
- the driver's read-current option.
