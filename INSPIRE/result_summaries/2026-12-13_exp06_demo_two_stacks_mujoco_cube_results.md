# Experiment 06 results (13 Dec 2026): two stacks on the learned real-hand model, and cube rotation in MuJoCo

Plan and settings: `experiments/06_2026-12-13_demo_two_stacks_mujoco_cube.md`. Runs in `artifacts/demo/gesture_bench/` and
`artifacts/exp06_mujoco_cube/`.

**Gestures, simulated hand (learned +delay model), 11 library gestures from the open hand** (`20261213_185047_sim.json`):

| Controller | Success | Final RMSE (mean) | Time to 2° (median) | Planning per solve (median) |
|---|---|---|---|---|
| Stack 1: CEM-MPC | 11/11 | 0.42° | 1.97 s | 22 ms |
| Stack 2: RRT + iLQR + CBF | 11/11 | 0.33° | 2.06 s | 47 ms |

- First run (`20261213_184949_sim.json`): Stack 2 missed `fist` (4.9°). The fist goal sits exactly at the 8 mm thumb margin, so a CBF
  with the same margin cannot settle on it. The barrier margin was then set to 6 mm (still above the 4.2 mm the real thumb reaches past
  the hulls, exp 05 R1). The 11/11 above is after that change.
- In the GUI, Stack 2's solves take ~100–140 ms (vs 47 ms headless) because the live plots share the CPU; final-waypoint timeout raised
  from 5 s to 10 s so it is not cut off while converging.

**Gestures on the real left hand (GUI, `gui_*_real.csv`)**: `call` reached by both stacks (Stack 1 0.53° in 2.1 s, Stack 2 0.54° in
2.3 s); Stack 2 also reached `fist` (0.38°, 2.3 s) and `thumbs up` (0.53°, 2.4 s). No contact stops. Not a paired benchmark: only the
gestures clicked during testing.

**Removed arm, recorded here: CEM-MPC on a deliberately wrong model** (offset +20° on every servo, speed ×2.5, stiffness ×0.3, no
delay). Simulated hand: 3/5 gestures (`fist` 10.8°, `pinch_index` 12.0° off; mostly-open gestures still finish, an offset cannot push
past fully open), paths up to 2.5× longer (`20261213_195305_sim.json`). Real hand: missed `fist` 9.2°, `pinch_index` 11.7°, `point` 8.5°,
`victory` 13.0°, with paths of 330–800° and a minimum thumb clearance of 4.2 mm on `point` (other controllers ≥ 7.5 mm). It was removed
from the GUI at the user's request.

**Self-exploration from the GUI on the real left hand, 14 Dec** (`artifacts/demo/self_explore/20261214_081834/summary.txt`; quick mode
with R0 calibration, 8.7 min end to end):

| Model | Held-out 0.6 s error |
|---|---|
| N0 (spec speeds) | 1.77° |
| learned (MAP fit, 60 s of exploration) | 1.10° |
| learned + delay (84 ms) | **0.57°** |

0 contacts in 60 s of exploration; loop period 50 ms; learned speed limits 39–48°/s (fingers, thumb yaw) and 17°/s (thumb pitch). The
delay (84 ms) and the errors agree with the R1 run of 28 Nov (87 ms, 1.29° → 0.69°) with half the exploration data.

**Cube rotation in MuJoCo, 24 episodes** (`exp06_mujoco_cube/benchmark_24.json`):

| Goal | Reached |
|---|---|
| ±10° | 8/8 |
| ±20° | 8/8 |
| ±30° | 5/8 |
| **all** | **21/24 (87.5%)**, 0 drops, median 2.35 s to the goal, 133 ms per CEM solve (near real time at a 150 ms replan) |

- Development checks: with the exp 04 settings (1.2 s horizon, Gaussian candidates around the open hand) 0/4 goals; 2.0 s horizon + half
  uniform candidates: 4/4 (±10, ±20).
- Comparison with exp 04 (Isaac, spec-speed "unknown" hand): oracle 87.8%, spec parameters 81.1%. Different simulator, cube placement
  and hand speed, so this is a sanity check, not a paired comparison.
