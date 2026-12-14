# Experiment 06: demo tools — two controller stacks on the learned real-hand model, and cube rotation in MuJoCo

Date: 13 Dec 2026. Written up after the runs (the work was built for a live demo on 14 Dec); the settings below are the ones that ran.

## Why

1. Show, on the real left RH56E2, the two controller stacks of exp 03 side by side on the model the hand learned in exp 05 R1
   (servo model + 87 ms command delay), with live plots and a paired comparison.
2. Port the exp 04 cube task (turn a cube lying on the palm to a goal yaw) to MuJoCo on the Mac, with the learned real-hand model as
   the hand, since Isaac is not available on the demo machine.

## What changes

| Piece | Code |
|---|---|
| Stack 1: staged collision-checked waypoints (`gestures_real.path`) + CEM-MPC on the +delay model (exp 05 settings) | `inspire_dynamics/stacks.py` `CEMStack` |
| Stack 2: RRT-Connect in servo space (8 mm thumb margin in the edge check) + iLQR-MPC/TVLQR + CBF, all on the +delay model; the CBF barrier uses a 6 mm thumb margin (goals keep 8 mm), iLQR 4 first / 3 warm iterations | `stacks.py` `FullStack`, `ILQRExt`, `CBFExt`, `rrt_connect` (SHADOW's BatchRRTConnect is not on the Mac/VM) |
| Direct baseline: the staged waypoints sent straight to the servos | `stacks.py` `Direct` |
| Simulated hand for `--sim`: the +delay model stepped in real time, 0.1° noise, hull penetration → 400 g force (same retreat logic) | `inspire_dynamics/sim_hand.py` |
| MuJoCo scene: URDF → MJCF, linkage joint equalities, palm up as exp 04, 4 cm / 30 g cube at x = −0.105 m, **y = +3.5 mm** (between the middle and ring fingers) | `sim_mujoco/inspire_mjcf.py` |
| Cube CEM-MPC: 32 candidates × 3 iterations, 4 knots over a **2.0 s** horizon, half of the candidates uniform held targets, re-solved every 0.15 s; rollouts in MuJoCo (`mujoco.rollout`, 12 threads) with the learned servo model predicting each servo's position every 20 Hz step as the target of a stiff, torque-capped position actuator | `sim_mujoco/inspire_cube.py` |

Two settings differ from exp 04 and were chosen during development, not pre-registered:
- **Horizon 2.0 s (exp 04: 1.2 s) and uniform candidates.** The real hand at σ 300 closes at ~41°/s (Isaac's spec hand: 260°/s), so
  within 1.2 s no sampled finger reaches the cube and CEM holds still (0/4 goals reached).
- **Cube 3.5 mm off-centre.** At y = 0 the reachable yaw from single postures was −13° / +2°; at y = +3.5 mm it is −15° / +13°.

## Tasks and success

- Gestures: every library gesture from the open hand, paired across controllers; success = final 6-servo RMSE < 2°.
- Cube: goals ±10, ±20, ±30° relative to the settled yaw, 10 s cap, small random spawn offsets; success = |yaw error| < 5.7° (0.1 rad)
  at any time with the cube on the palm; drop = cube 12 mm below its rest height or 45 mm from its spawn point.

## Commands

```bash
./demo.sh bench --sim                         # gestures, simulated hand (VM)
./demo.sh gestures                            # GUI on the real hand (operator at the E-stop)
./demo.sh cube-bench 24                       # cube, 24 episodes (Mac)
```
