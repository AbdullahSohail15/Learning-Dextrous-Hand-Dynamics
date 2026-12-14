# Inspire RH56E2 demo runbook

Every demo starts from the Mac terminal in the repository root. The GUIs open on the **Ubuntu VM screen** (the Lima window `ros2`);
the MuJoCo cube opens on the Mac. One-time setup of the Mac and the VM: [real_world.md §1](real_world.md#1-set-up-the-mac-and-the-ubuntu-vm-once).

```bash
cd Learning-Dextrous-Hand-Dynamics
./demo.sh setup-mac        # once: Mac Python (.venv_mac) for MuJoCo, the report and the demo video
./run_guis.sh              # prints the GUI commands below
```

| command | what opens | hardware |
|---|---|---|
| `./run_guis.sh gesture` | gesture benchmark GUI + RViz, two controller stacks, self-exploration window | real hand |
| `./run_guis.sh gesture --sim` | the same on the simulated hand (learned model) | none |
| `./run_guis.sh model` | Model Lab: tweak the learned model, click a gesture, see the response | none |
| `./run_guis.sh model --real` | Model Lab with the gesture clicks linked to the real hand | real hand |
| `./run_guis.sh teleop [--ip <phone IP>]` | live teleoperation from the asMagic iPhone app + RViz | real hand + phone |
| `./run_guis.sh teleop --sim` | teleoperation on the simulated hand | phone |
| `./run_guis.sh stop` | closes every GUI and RViz in the VM; the hand holds its pose | — |
| `./run_guis.sh record start NAME` / `record stop` | screen-records the VM screen to `.video_tmp/raw/NAME.mp4` | — |

Only one program at a time can own the hand's serial port: `run_guis.sh` closes the other GUI when you switch.

## Safety rules (real hand)

- An operator stands at the E-stop / power switch whenever the real hand is armed. Nothing in or near the hand.
- Every GUI starts **DISARMED**. Nothing moves until you press **ARM**. **STOP** (or Esc) halts and holds; **DISARM** releases.
- Every command is filtered: collision-checked paths with an 8 mm thumb-finger margin, and a tared servo force above 350 g makes the
  hand retreat (the motion stops).

## 0. Before a real-hand demo (2 min)

| step | command / action | expect |
|---|---|---|
| 1 | power the hand (24 V); plug the USB-RS485 adapter **directly** into the Mac (not a hub) | `ls /dev/cu.usbserial-*` shows `/dev/cu.usbserial-…` |
| 2 | start the VM (also done by `run_guis.sh`) | `./demo.sh vm` → `ros2 Running` |
| 3 | start the serial bridge (also done by `run_guis.sh`) | `./demo.sh bridge` → `Bridging /dev/cu.usbserial-… <-> tcp://127.0.0.1:5555` |
| 4 | check the hand | `./demo.sh status` → six rows of angle / force / temperature, `faults: none` |

If `status` hangs or shows no adapter: re-plug the adapter, then `pkill -f mac_serial_bridge; ./demo.sh bridge`.

## 1. Gesture benchmark GUI (real hand)

```bash
./run_guis.sh gesture            # real hand;  --sim for the simulated hand
```

1. Wait for the window **Inspire RH56E2 — gesture benchmark [REAL HAND]** and RViz (measured hand left, green target ghost right).
2. Press **ARM**.
3. Pick a controller:

   | choice | what runs |
   |---|---|
   | Compare both stacks | Stack 1, then Stack 2, each from the open hand (2 runs per click) |
   | Stack 1 · CEM-MPC | staged collision-checked waypoints + CEM-MPC on the learned + delay model (64 candidates x 3 iterations, 0.6 s horizon, re-solved every 0.15 s) |
   | Stack 2 · RRT + iLQR + CBF | RRT-Connect in servo space (8 mm thumb margin) + iLQR-MPC with TVLQR feedback + CBF self-collision filter |
   | CEM-MPC · Model Lab model | Stack 1's planner on the model saved in the Model Lab (§3), with a thumb-margin guard on every command |

4. Click a gesture. It runs **once**; the next click runs the next gesture.
5. Watch: live servo angles (solid measured, dashed target), error-to-goal curve per run, planning time per solve, a summary card per
   controller and a table of every run (success, final RMSE, time to 2°, path, minimum thumb clearance, planning ms, force, RRT, CBF).
6. **DISARM** when done. Every run is appended to `INSPIRE/artifacts/demo/gesture_bench/gui_<time>_{real|sim}.csv`.

Headless version (all gestures x both stacks, comparison table): `./demo.sh bench --sim` or `./demo.sh bench --real`.

## 2. Self-exploration, calibration and the learned model (button in the gesture GUI)

Press **SELF-EXPLORATION** (purple, gesture GUI header). The window has four **independent** buttons:

| button | duration | what it does |
|---|---|---|
| **Demo motion (8 s)** | 8 s, starts at once | the gesture GUI moves the hand with exploration-like random moves (safe targets, collision-checked paths, force abort). No fitting. Press **ARM** in the gesture GUI first. |
| **Self-explore** | ≈ 2.5 min | closed-loop self-exploration (R1): three rounds (15, 15, 30 s) of 3 s chunks, each round designed with the model fitted so far (D-optimal over 48 candidates per chunk), then both fits refresh. Live: commands vs measured angles, servo force vs the abort level, speed limits learned per round. |
| **Calibrate** | ≈ 3 min | R0: loop timing, range and speed of every servo. Saved in the session folder; the shared servo map is not changed. |
| **View model (JPEG)** | instant, no hand | the stored learned model the controllers use: parameter table, closed-form equations, curves. |

Self-explore and Calibrate ask you to confirm that an operator is at the E-stop, take the serial port from the gesture GUI and give it
back **DISARMED** when they finish. **STOP** halts any of them. Sessions are saved in `INSPIRE/artifacts/demo/self_explore/<time>/`
(`summary.json`, `summary.txt`, `live.jsonl`).

The stored model (run `20261128_155252`): held-out 0.6 s prediction error on the real hand, spec model 2.06°, learned 1.29°, learned +
87 ms command delay **0.69°**. Its JPEGs: `INSPIRE/artifacts/exp05/r1_explore/20261128_155252/report/model_{parameters,equations,curves,report}.jpg`;
parameters `…/ext_fit/fits_ext.pt`; equations `INSPIRE/inspire_dynamics/servo_model(_ext).py`.

Full offline pipeline (exploration → held-out test → delay-model fit → report), without the GUI:

```bash
./demo.sh explore --quick     # ~4 min: 60 s exploration, 30 s held-out test, delay-model fit, report JPEGs
./demo.sh explore             # full R1 (~10 min)
./demo.sh report [<run dir>]  # report JPEGs only (no hand)
RUN=<run dir> ./run_guis.sh gesture     # make the controllers use another run
```

## 3. Model Lab (simulated hand, or linked to the real hand)

```bash
./run_guis.sh model           # simulated hand only
./run_guis.sh model --real    # gesture clicks can also run on the real hand
```

1. Choose **which servo** (all six or one) and move the sliders (× the learned value): stiffness, damping, inertia, speed limit, torque
   cap; command delay (ms); position offset (°). Or press a preset: Learned (reset), Wrong everything, No delay, Too fast ×2,
   Too slow ×0.5, Too soft, Heavy, Offset +10°, Weak torque.
2. The badge (top right) shows how wrong the model is: held-out prediction error on the real hand's data, yours vs the learned 0.69°.
3. Click a gesture:
   - **Simulated hand**: CEM-MPC with the learned model and CEM-MPC with your model run side by side for 5 s from the open hand.
   - **REAL hand** (`--real`, after **ARM**, "run on: REAL hand"): one run with your model from the current pose (8 s max, thumb guard,
     force abort). Tick **+ learned model (2 runs)** to also run the learned model, each from the open hand.
4. Read the result cards (reached / missed), the servo angles, error over time, per-servo error and the run table.
5. Tab **Prediction vs real data**: per-servo prediction against the real held-out recording, and a step response.
6. **Use this model in the gesture GUI** saves the tweak for the gesture GUI's controller "CEM-MPC · Model Lab model".

Example: "Wrong everything" (stiffness ×0.25, speed ×2, no delay, +10° offset) gives 7.75° held-out error and misses the fist
(3.7° vs 0.5° with the learned model).

## 4. Teleoperation from the asMagic iPhone app (real hand)

```bash
./run_guis.sh teleop                     # default phone IP 10.127.125.253
./run_guis.sh teleop --ip <phone IP>     # asMagic: Stream > Send settings > IP address
```

1. Phone and Mac on the same Wi-Fi; allow asMagic local-network access in iOS Settings.
2. On the phone: asMagic → **Stream** → Send settings → enable **hand tracking** (rear camera, point it at your hand), or **Face and Hand
   Tracking** → Face and hands → **Network broadcast** (front camera). The stream is TCP 8101 on the phone.
3. In the window, show your open hand → **CALIBRATE OPEN HAND**; make a fist → **CALIBRATE FIST**.
4. Check that the grey target bars follow your fingers, then press **ARM**. Your hand now drives the robot.
5. **STOP** / Esc holds the hand. A stale stream (> 0.5 s) also holds it. Every target goes through the 8 mm thumb-margin projection,
   the collision-checked path and the force abort.

## 5. Cube rotation in MuJoCo (Mac, simulation)

```bash
./demo.sh cube                    # viewer: goals +20, -20, +30, -30 deg;  --loop to repeat;  --goals 10,-10 for others
./demo.sh cube-bench 24           # headless success rate
```

The learned real-hand servo model (87 ms delay) drives a MuJoCo version of our URDF; CEM-MPC (32 candidates x 3 iterations, 2 s horizon,
MuJoCo rollouts) turns a 4 cm cube on the palm. Result: 21/24 episodes reached, 0 drops, median 2.35 s.

## 6. Recording the demonstration video

Each clip is labelled SIMULATION (blue) or HARDWARE (red) with the human intervention stated.

1. Simulation clips: recorded from the GUIs in `--sim` mode / the MuJoCo cube (`./demo.sh cube-video`).
2. Hardware clips: film the hand with a phone and record the VM screen at the same time:
   ```bash
   ./run_guis.sh record start screen_gestures     # then run the demo in the GUI (press ARM on camera: sync mark)
   ./run_guis.sh record stop
   ```
   Copy the phone video to `.video_tmp/raw/phone_gestures.mov` (likewise `phone_explore`, `phone_teleop` with `screen_explore`, `screen_teleop`).
3. Build the video (segments and labels in `docs/demo_video_segments.json`; missing clips are skipped):
   ```bash
   .venv_mac/bin/python INSPIRE/scripts/demo/make_demo_video.py --out ~/Downloads/Inspire_demo_video.mp4
   ```

## Where things are

```
run_guis.sh, demo.sh                      entry points (this page)
REAL_WORLD/host_setup/                    start_gesture_bench.sh, start_model_lab.sh, start_teleop.sh, vm_stop_all.sh, mac_serial_bridge.py
INSPIRE/scripts/demo/                     gesture_bench_gui.py, model_lab_gui.py, teleop_asmagic.py, self_explore_session.py,
                                          make_model_report.py, model_equations.py, gesture_bench_headless.py, make_demo_video.py
INSPIRE/inspire_dynamics/                 stacks.py (Stack 1 / Stack 2 / Model Lab controller), model_tweak.py, sim_hand.py, gesture_runner.py
INSPIRE/sim_mujoco/                       inspire_mjcf.py, inspire_cube.py
INSPIRE/artifacts/exp05/r1_explore/20261128_155252/   the learned model in use (+ report JPEGs)
INSPIRE/artifacts/demo/                   gesture_bench/ (run logs), self_explore/ (sessions), model_lab/ (saved tweak)
```
