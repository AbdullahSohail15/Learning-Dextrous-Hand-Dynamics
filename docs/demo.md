# Inspire RH56E2 demo runbook

Everything runs from one script on the Mac, in this folder:

```bash
cd Learning-Dextrous-Hand-Dynamics      # repository root, mounted in the VM at the same path (real_world.md §1)
./demo.sh setup-mac                     # once: Mac Python (.venv_mac) for MuJoCo and the report
./demo.sh help
```

Real-hand GUIs and RViz open on the **Ubuntu VM screen** (the Lima window `ros2`). The MuJoCo cube simulation opens **on the Mac**.

## 0. Before the demo (2 min)

| step | command | expect |
|---|---|---|
| hand powered (24 V), USB-RS485 adapter plugged **directly** into the Mac | `ls /dev/cu.usbserial-*` | `/dev/cu.usbserial-BG0328ER` |
| start the VM | `./demo.sh vm` | `ros2  Running` |
| start the serial bridge | `./demo.sh bridge` | `Bridging /dev/cu.usbserial-… <-> tcp://127.0.0.1:5555` |
| check the hand | `./demo.sh status` | six rows of angle / force / temperature, `faults: none` |
| open the hand | `./demo.sh open` | hand opens |

If `status` hangs or shows no adapter, re-plug the adapter and run `pkill -f mac_serial_bridge; ./demo.sh bridge`.
`./demo.sh stop` closes every GUI/RViz in the VM (the hand holds its pose). The E-stop / power switch is the backstop.

## 1. Self-exploration and fitting the model (real hand)

```bash
./demo.sh explore --quick     # ~4 min: 60 s of exploration, 30 s held-out test, delay-model fit, report
./demo.sh explore             # full R1 (~10 min): 180 s of exploration, 60 s held-out test, all model variants
./demo.sh report              # JPEGs for the latest run (no hand needed)
./demo.sh report INSPIRE/artifacts/exp05/r1_explore/20261128_155252     # the run all results use
```

What happens, step by step (each is its own script, so you can show any of them):

1. `INSPIRE/scripts/real/r02_explore_real.py` — closed-loop self-exploration: rounds of 3 s chunks; each round is designed with the model fitted
   so far (D-optimal over 48 candidate programs per chunk), screened for self-collision (2 mm, thumb 8 mm), run at 20 Hz, then both fits refresh.
2. `INSPIRE/scripts/real/r02b_test_real.py` — a held-out random program, never used for fitting, scores N0 (spec) and the fits.
3. `INSPIRE/scripts/real/r02c_fit_ext.py` — refits with a lumped command delay (PACE, Bjelonic et al., IJRR, arXiv 2509.06342).
4. `INSPIRE/scripts/demo/make_model_report.py` — writes `<run>/report/`:
   - `model_curves.jpg` — held-out trace per servo: command, measured, N0, learned, learned + delay; error vs exploration time; per-servo error
   - `model_parameters.jpg` — every learned parameter per servo (K, D, inertia, torque cap, gravity, speed limit, delay) for three models
   - `model_report.jpg` — both in one image

Results of the run in use (`20261128_155252`): held-out 0.6 s error — N0 2.06°, learned 1.29°, learned + 87 ms delay **0.69°**.

To make the GUIs use a new run: `RUN=<run dir> ./demo.sh gestures`.

## 2. Gesture benchmark GUI — two controller stacks

```bash
./demo.sh gestures            # REAL hand + RViz
./demo.sh gestures-sim        # same GUI, simulated hand (learned model) + RViz — no hardware
./demo.sh bench --sim         # headless: all 11 gestures x 2 stacks, comparison table
./demo.sh bench --real        # same on the real hand (~4 min)
```

In the GUI: **ARM** → pick a controller → click a gesture. **STOP** (or Esc) halts and holds; **DISARM** releases.

| choice | what runs |
|---|---|
| Compare both stacks | each stack starts from the open hand and goes to the gesture: Stack 1, then Stack 2 |
| Stack 1 | staged collision-checked waypoints + **CEM-MPC** on the learned + delay model (64 candidates x 3 iterations, 0.6 s horizon, re-solved every 0.15 s) |
| Stack 2 | **RRT-Connect** in servo space (8 mm thumb margin) + **iLQR-MPC** with TVLQR feedback + **CBF** self-collision filter, all on the learned + delay model |

**SELF-EXPLORATION button** (purple, in the header). It opens a second window that runs a whole session on the hand the GUI is
connected to (the GUI hands the serial port over and takes it back, DISARMED, at the end): optional R0 calibration (range, speed, loop
timing; saved in the session folder, the shared servo map is not changed) → R1 closed-loop exploration → held-out test → delay-model
fit → report JPEGs. `demo` (default) ≈ 15 s: one 12 s burst of exploration, no new fit, then the **stored** learned model (the one the
controllers use) is shown. `quick` ≈ 6 min and `full` ≈ 12 min fit a new model. Calibration ≈ 3 min more. The **Learned model** tab
shows the model equations, the full parameter table and the held-out curves, and says where they are stored:
`INSPIRE/artifacts/exp05/r1_explore/<run>/report/model_{equations,parameters,curves,report}.jpg` (equations = the learned model in closed form: M, D, K matrices, exact 20 Hz state-space update, saturations, linkage matrix C, joint rotation matrices, fingertip position; `INSPIRE/scripts/demo/model_equations.py`), the parameters in `<run>/ext_fit/fits_ext.pt`
(+delay) and `<run>/fits.pt`, the equations in `INSPIRE/inspire_dynamics/servo_model.py` / `servo_model_ext.py` (report Sec. IV-C). Live: commands vs measured angles, largest servo force
against the abort level, speed limits learned per round, held-out error (spec / learned / learned + delay), a log, and the stage list.
On the real hand it first asks for confirmation that an operator is at the E-stop. The stats are saved in
`INSPIRE/artifacts/demo/self_explore/<time>/summary.json` and `summary.txt` (calibration, rounds, contacts, held-out errors, delay,
speed limits, output paths). Same thing without the GUI: `python INSPIRE/scripts/demo/self_explore_session.py --at-bench [--calibrate]`.

Panels: live servo angles (measured vs target), RMSE-to-goal curve per run (colour = controller), planning time per solve, and a table of
every run (success, final RMSE, time to 2°, path length, minimum thumb clearance, planning ms, force, RRT time / waypoints, CBF corrections) with a
per-controller summary. Every run is appended to `INSPIRE/artifacts/demo/gesture_bench/gui_<time>_{real|sim}.csv`.
RViz shows the measured hand (left) and the target gesture as a ghost (right).

Simulated benchmark (11 gestures from the open hand, `artifacts/demo/gesture_bench/20261213_185047_sim.json`):

| controller | success | final RMSE | time to 2° | planning per solve |
|---|---|---|---|---|
| Stack 1 CEM-MPC | 11/11 | 0.42° | 1.97 s | 22 ms |
| Stack 2 RRT + iLQR + CBF | 11/11 | 0.33° | 2.06 s | 47 ms |

Real hand (exp 05 R2, 11 tasks): CEM on the delay model 11/11, 0.52°, plan 31 ms; at the speed setting σ = 300 the motion is speed-limited, so
the stacks differ in accuracy, path and safety margin rather than speed.

## Model Lab: tweak the learned model and watch it go wrong

```bash
./run_guis.sh model               # or: REAL_WORLD/host_setup/start_model_lab.sh in the VM
```

Sliders scale the learned servo model of one servo or all six (stiffness, damping, inertia, speed limit, torque cap) and set the
command delay and a position offset; presets (learned, no delay, too fast/slow, too soft, heavy, offset +10°, weak torque, wrong
everything). Click a gesture: CEM-MPC planning with the learned model and CEM-MPC planning with your model run side by side, live,
on the simulated hand (the learned model), from the open hand; result cards, servo angles, error over time, per-servo error and a run
table. The second tab compares the predictions against the real hand's held-out data (badge: OK / a bit off / WRONG) and shows a step
response. Example: "wrong everything" gives 7.75° against 0.69° and misses the fist (3.7° vs 0.5°).
With `./run_guis.sh model --real` the gesture clicks can also run on the REAL hand ("run on: REAL hand", after ARM): your model,
then (optionally) the learned model, each from the open hand, 8 s max, with the gesture GUI's safety layer (thumb-margin guard on
every command, force abort, STOP/Esc). The gesture GUI is closed first because one program at a time owns the serial port.
"Use this model in the gesture GUI" sends the tweak to the real-hand gesture GUI (controller "CEM-MPC · Model Lab model").
Code: `INSPIRE/scripts/demo/model_lab_gui.py`.

## Teleoperation from the asMagic iPhone app

```bash
./demo.sh teleop                  # your hand drives the REAL hand (VM window + RViz); default phone IP 10.127.125.253
./demo.sh teleop --ip <phone IP>  # another phone / network
./demo.sh teleop-sim              # same on the learned-model hand;  ./demo.sh teleop-sim --fake-stream  without the phone
```

The phone does the hand tracking (asMagic app); the VM only needs the Python SDK (`asmagic`, installed by the launcher). On the phone:
asMagic → **Stream** → Send settings → enable **hand tracking** (rear camera; point it at your hand), or **Face and Hand Tracking** →
Face and hands → **Network broadcast** (front camera). Phone and Mac on the same Wi-Fi; allow asMagic local-network access in iOS
Settings. The stream is TCP 8101 on the phone.

In the window: show your open hand → **CALIBRATE OPEN HAND**, make a fist → **CALIBRATE FIST**, check the grey target bars follow your
fingers, then **ARM**. STOP (or Esc) holds the hand; a stale stream (> 0.5 s) also holds it. Mapping: finger curl = fingertip-to-wrist
distance / palm length, thumb bend = thumb tip to index base, thumb yaw = thumb tip to little-finger base, each normalised between the
two calibrations; the target then goes through the 8 mm thumb-margin projection and the collision-checked staged path; force abort as
in the gesture GUI. Code: `INSPIRE/scripts/demo/teleop_asmagic.py`, launcher `REAL_WORLD/host_setup/start_teleop.sh`.

## 3. Cube rotation in MuJoCo (Mac)

```bash
./demo.sh cube                    # viewer window: goals +20, -20, +30, -30 deg (one episode each)
./demo.sh cube --loop             # keep going until the window is closed
./demo.sh cube --goals 10,-10     # other goals
./demo.sh cube-bench 24           # headless success rate (24 episodes, +-10/20/30 deg)
./demo.sh cube-video              # MP4 backup: INSPIRE/artifacts/exp06_mujoco_cube/cube_rotation.mp4
```

- Scene (`INSPIRE/sim_mujoco/inspire_mjcf.py`): our URDF converted to MuJoCo, palm up, linkages coupled as in the URDF, 4 cm / 30 g cube on the palm
  between the middle and ring fingers (same mount as experiment 04).
- Hand model ("our best model"): the learned real-hand servo model with the 87 ms delay predicts every 20 Hz where each servo goes; that is the target
  of a stiff, torque-capped MuJoCo actuator, so the simulated hand moves like the real one and pushes the cube with a bounded force.
- Planner (`INSPIRE/sim_mujoco/inspire_cube.py`): CEM-MPC, 32 candidates x 3 iterations over a 2 s horizon, each candidate rolled out in MuJoCo
  (multi-threaded) with the learned servo model in the loop; re-solved every 0.15 s (~130 ms per solve, near real time).
- Result: **21/24 episodes (87.5%)**, 0 drops, median 2.35 s to the goal (`artifacts/exp06_mujoco_cube/benchmark_24.json`); all ±10° and ±20° goals
  reached, ±30° 2 of 4 within 10 s. Experiment 04 (Isaac, spec-speed hand): 81–88%.
- Window: drag to rotate, scroll to zoom; the green ghost is the goal orientation; the overlay shows goal, cube yaw, error, solve time.

## Where things are

```
demo.sh                                   one entry point (this page)
.venv_mac/                                Mac Python (MuJoCo, torch, matplotlib), made by ./demo.sh setup-mac, not in git
REAL_WORLD/host_setup/                    start_gesture_bench.sh, gesture_bench.rviz, vm_stop_all.sh, mac_serial_bridge.py, ...
INSPIRE/inspire_dynamics/                 stacks.py (Stack 1 / Stack 2 + RRT-Connect), sim_hand.py, gesture_runner.py
INSPIRE/scripts/demo/                     make_model_report.py, gesture_bench_gui.py, gesture_bench_headless.py, make_rviz_urdf.py
INSPIRE/sim_mujoco/                       inspire_mjcf.py (MuJoCo scene from the URDF), inspire_cube.py (cube CEM-MPC)
INSPIRE/artifacts/exp05/r1_explore/20261128_155252/report/   model JPEGs
INSPIRE/artifacts/exp06_mujoco_cube/      cube benchmark (videos are regenerated with ./demo.sh cube-video, not in git)
INSPIRE/artifacts/demo/gesture_bench/     gesture benchmark runs (headless JSON, GUI CSV)
```
