# Real-world experiments: the Inspire RH56E2 hand

This page takes the Inspire pipeline from simulation (experiments 01–04b) to our **real Inspire RH56E2** (left hand, RS485). On the real
hand, the hand:

- explores by itself,
- identifies its servo model,
- runs the gesture benchmark with CEM-MPC on that model,
- grasps objects of different sizes, using the learned model together with its tactile sensors.

Everything here was run on the real hand on 28 Nov 2026. The plan, every deviation and the full results are in
[`INSPIRE/experiments/05_2026-11-28_real_hand_transfer.md`](../INSPIRE/experiments/05_2026-11-28_real_hand_transfer.md) and
[`INSPIRE/result_summaries/2026-11-28_exp05_real_hand_R0_R1_R2_results.md`](../INSPIRE/result_summaries/2026-11-28_exp05_real_hand_R0_R1_R2_results.md).

<p align="center">
  <img src="media/real/gesture_gui.png" width="470" alt="Gesture GUI: click a gesture, CEM-MPC on the learned model reaches it">
  <img src="media/real/gesture_rviz.png" width="300" alt="RViz: measured hand and translucent target">
</p>
<p align="center"><sub>Gesture GUI (left) and RViz (right): the solid hand is the measured real hand; the translucent one is the target.</sub></p>

```
section 1  set up the Mac + Ubuntu VM (ROS 2 Humble, RViz)      once
section 2  connect the hand (RS485 bridge) + read-only checks   every session
section 3  the driver: CLI, safety model, tests
section 4  stage R0   range, speed and loop timing              ~2 min on the hand
section 5  stage R1   closed-loop self-exploration + model fit  ~5 min on the hand, then offline refits
section 6  stage R2   gesture benchmark (CEM-MPC)               ~25 s per task
section 7  gesture GUI   click a gesture, the hand reaches it
section 8  stage R3   adaptive grasp (learned model + tactile)
section 9  other ROS 2 modes: live sliders, tactile-only grasp
section 10 results
section 11 files
section 12 troubleshooting
```

> **Safety.** The real hand can pinch fingers and overheat its motors.
> - Run every motion stage with someone at the **E-stop** (or the hand's power switch) and nothing near the fingers.
> - Every script **starts disarmed**, and stages that move the hand need `--at-bench`.
> - The software limits speed and force, retreats on contact, and stops on any actuator error. It **cannot cut power**: the E-stop
>   is the primary stop.

---

## How the pieces connect

The hand speaks RS485. A USB–RS485 adapter is plugged into the Mac, and ROS 2 and the Python stack run in an Ubuntu VM on the same Mac.
Apple's virtualization (Lima `vz`) cannot pass USB through to a VM. A small bridge therefore forwards the serial bytes over localhost,
and the VM side turns them back into `/dev/ttyUSB0`.

```mermaid
flowchart LR
  subgraph MAC[Mac: Apple Silicon]
    A[USB-RS485 adapter<br/>/dev/cu.usbserial-*] <--> B[mac_serial_bridge.py<br/>127.0.0.1:5555]
  end
  subgraph VM[Ubuntu 22.04 VM: Lima, ROS 2 Humble]
    C[vm_serial_link.sh<br/>socat → /dev/ttyUSB0] --> D[inspire_rh56e2_driver<br/>RS485 protocol + safety]
    D --> E[INSPIRE real stages<br/>R0 R1 R2 R3, GUIs]
    D --> F[ROS 2 nodes<br/>/joint_states → RViz]
  end
  B <--> C
  A <-->|RS485, 115200 8N1, ID 1| H[Inspire RH56E2]
```

On Linux with the adapter plugged in directly, skip the VM and the bridge. The adapter is `/dev/ttyUSB0`, and every command below
runs unchanged.

---

## 1. Set up the Mac and the Ubuntu VM (once)

Tested on an Apple Silicon Mac (macOS 27) with Lima 2.3. The VM has Ubuntu 22.04 arm64, ROS 2 Humble with its desktop (RViz), 8 CPUs,
12 GB of RAM and an 80 GB disk. No GPU is needed: model fitting and the controllers run on the CPU in real time.

```bash
# on the Mac: install Lima into ~/.local (no sudo, no Homebrew needed)
mkdir -p ~/.local/lima && curl -fsSL https://github.com/lima-vm/lima/releases/download/v2.3.0/lima-2.3.0-Darwin-arm64.tar.gz | tar xz -C ~/.local/lima
echo 'export PATH="$HOME/.local/lima/bin:$PATH"' >> ~/.zshrc && export PATH="$HOME/.local/lima/bin:$PATH"

# clone the repository (the VM mounts this folder read-write at the same path)
git clone https://github.com/AbdullahSohail15/Learning-Dextrous-Hand-Dynamics.git ~/Learning-Dextrous-Hand-Dynamics
cd ~/Learning-Dextrous-Hand-Dynamics

# create and start the VM (installs ROS 2 Humble, ros2_control, the Ubuntu desktop, serial tools; ~15 min)
limactl create --name=ros2 --tty=false REAL_WORLD/host_setup/ros2-humble.yaml
limactl edit ros2 --tty=false --set ".mounts=[{\"location\":\"$PWD\",\"writable\":true}]"   # mount only the repo
limactl start ros2
```

Lima's template also mounts your home folder read-only, on top of the repository mount, which makes the repository read-only in the
VM. The `edit` line above removes that mount. If the clone lives somewhere other than `~/Learning-Dextrous-Hand-Dynamics`, the `edit`
line also points the mount at the right place.

Then, **inside the VM**, install the Python environment and build the ROS 2 package. Run this once:

```bash
limactl shell ros2                                   # opens a shell in the VM, in the repository folder
REAL_WORLD/host_setup/vm_bootstrap.sh                # ~/inspire_venv (CPU torch + driver), ~/ros2_ws build, GUI tools, no screen lock
```

Daily use:

```bash
limactl start ros2        # boots the VM; a window with the Ubuntu desktop opens (auto-login, RViz and the GUIs appear there)
limactl shell ros2        # terminal into Ubuntu
limactl stop ros2
```

- The VM user has no password and `sudo` needs none.
- Never accept the "upgrade to Ubuntu 24.04" offer: ROS 2 Humble needs 22.04. The VM recipe disables the prompt.

---

## 2. Connect the hand (every session)

Keep two terminals open:

```bash
# Mac terminal: waits for the adapter and re-connects by itself if it is unplugged
python3 REAL_WORLD/host_setup/mac_serial_bridge.py --baud 115200

# VM terminal: creates /dev/ttyUSB0 and re-links if the bridge drops
REAL_WORLD/host_setup/vm_serial_link.sh
```

The `start_*.sh` scripts start the VM link themselves if `/dev/ttyUSB0` is missing. The bridge listens on 127.0.0.1 only.

**Read-only checks.** These never move the hand.

```bash
R=~/inspire_venv/bin/rh56e2
$R scan --ids 1-5        # which hand IDs answer (ours: ID 1 at 115200 baud)
$R read                  # angle, actuator position, force, current, temperature, error and status of all 6 servos
$R monitor --hz 10       # live
$R tactile               # live tactile per patch (palm, 4 fingers, thumb): press to see values; Ctrl-C prints the peaks
$R clear-errors          # clears latched actuator errors (an over-temperature error clears itself once the motor cools)
```

Raw angle convention, from the manual: **1000 = open, 0 = closed**. The hardware order on the bus is little, ring, middle, index,
thumb bend, thumb rotation.

---

## 3. The driver (`REAL_WORLD/inspire_rh56e2_driver`)

The driver is a Python package (`rh56e2` CLI) plus a ROS 2 package (`ros2/inspire_rh56e2_ros`). The full reference is
[`REAL_WORLD/inspire_rh56e2_driver/README.md`](../REAL_WORLD/inspire_rh56e2_driver/README.md).

- **Protocol** (`protocol.py`): written from the Inspire RH56 user manual, §2.2 and §2.6. Frames start with `EB 90` (request) or
  `90 EB` (reply); `0x11` reads and `0x12` writes; the checksum is the low byte of the sum after the header; values are little-endian
  shorts. The tactile arrays are read in chunks of at most 240 bytes. Unit tests check the manual's example frames byte for byte.
- **Safety** (`safety.py`):
  - Arming is an explicit step (`ARM`, or `arm(confirm=True)`). It refuses while any actuator error bit is set.
  - Arming writes `SPEED_SET` and `FORCE_SET`, then reads them back.
  - Every target is clipped to the configured raw range and rate-limited, unless the motion is paced by the hand itself.
  - An actuator error holds the hand and disarms it.
  - The driver writes only `ANGLE_SET`, `SPEED_SET`, `FORCE_SET` and `CLEAR_ERROR`. ID, baud rate, flash save and factory reset
    are refused.
  - The serial port is opened exclusively, so two programs can never interleave frames.
  - A lost serial link raises a communication error. It does **not** reconnect silently: a vanished pty name can be reused by an
    unrelated terminal.
- **Simulated hand** (`fake_hand.py`): it speaks the same protocol over a pty. It moves at the speed `SPEED_SET` gives, has tactile
  patches, and can hold a simulated object that blocks fingers and presses pads. Add `--fake` to any CLI command, GUI or ROS launch.

```bash
cd REAL_WORLD/inspire_rh56e2_driver && ~/inspire_venv/bin/python -m pytest -q tests     # 28 tests: protocol vs manual, driver vs fake hand
```

---

## 4. Stage R0: range, speed and loop timing

R0 holds the hand still for 10 s to measure the 20 Hz loop timing. It then moves **one servo at a time**, slowly (σ = 300, 300 g), to
its open end (raw 1000) and back, then to its closed end (raw 0) and back. A target whose collision-hull penetration is above 0.5 mm
is skipped.

```bash
cd INSPIRE
~/inspire_venv/bin/python scripts/real/r00_range_timing.py --at-bench          # add --fake to try it without the hand
```

Outputs:

- `assets/inspire_hand/servo_map_real.json`: the reachable raw range per servo, used by every later stage;
- `artifacts/exp05/r00/<run>/r00.json` and `trace.npz`.

The linear map is p = hi·(1000 − raw)/1000, where p is the URDF joint angle (raw 1000 is the URDF lower limit).

---

## 5. Stage R1: closed-loop self-exploration and the learned model

This is experiment 02 on the real hand. Each round's 3 s chunks are designed with the current model fit: D-optimal over 48 candidates,
and screened so the predicted motion keeps 2 mm of hull clearance on all link pairs and 8 mm on thumb–finger pairs. The hand runs
the chunks, and the model is refit after every round (plain fit and MAP fit with the N0 prior). The rounds total 15 + 15 + 30 + 60 +
60 s. A contact (force above 350 g) retreats to the last force-free pose and widens the thumb margin by 3 mm; three contacts stop the
run.

```bash
cd INSPIRE
~/inspire_venv/bin/python scripts/real/r02_explore_real.py --at-bench                            # explores and fits
~/inspire_venv/bin/python scripts/real/r02b_test_real.py --at-bench --run artifacts/exp05/r1_explore/<run>   # held-out 60 s test program
~/inspire_venv/bin/python scripts/real/r02c_fit_ext.py --run artifacts/exp05/r1_explore/<run>    # offline: delay / bias / asymmetry ablation
```

- `r02_explore_real.py` writes `explore.npz`, `fits.pt` and `report.json`. `fits.pt` uses the exp-02 format.
- `r02b_test_real.py` scores N0 and the fit after every round with the exp-02 metric: the open-loop error over 0.6 s windows.
- `r02c_fit_ext.py` writes `ext_fit/fits_ext.pt`. Its `+delay` entry is the model every controller below uses.

**The extended model** (`inspire_dynamics/servo_model_ext.py`) follows PACE (Bjelonic et al., IJRR, arXiv 2509.06342). It adds a
lumped **command delay**, so the commands of up to 3 earlier steps are still in flight, plus an optional per-servo bias and separate
opening and closing speed limits. On the real hand only the delay matters: it is **87 ms**, and it halves the held-out error.

Our run is included: `artifacts/exp05/r1_explore/20261128_155252` (fits, data, held-out test, extended fits).

---

## 6. Stage R2: gesture benchmark (CEM-MPC on the learned model)

This is experiment 03's benchmark on the real hand: one task at a time, 4 s per task, success when the final 6-servo RMSE is under 2°.
Three controllers run on the same tasks, in pairs:

- `cem`: CEM-MPC on the delay model. The commands in flight are part of the state (`inspire_dynamics/control_ext.py`).
- `cem_nodelay`: the same CEM on the exp-02 model fitted to the same data.
- `direct`: the servo command is the goal.

The library gestures use a **real-hand version** in which the thumb is pulled back to 8 mm of hull clearance: the real thumb reaches
at least 4.2 mm past the hulls. Resets between tasks move through collision-checked stages. A contact retreats, fails the task, and the
run continues.

```bash
cd INSPIRE
~/inspire_venv/bin/python scripts/real/r03_gestures_real.py --at-bench --sigma 300 --run artifacts/exp05/r1_explore/20261128_155252
#   --task-set crossing     the 6 colliding library pairs + 6 random crossing starts
#   --runs cem,direct       choose controllers;  --max-tasks N  shorter run;  --fake  simulated hand
```

Output: `artifacts/exp05/r2_gestures/<run>/{results.json, traces.npz}`. `results.json` is written after every controller run.

---

## 7. Gesture GUI

Click a gesture and the hand goes there. CEM-MPC on the learned delay model tracks collision-checked waypoints (`inspire_dynamics/gestures_real.py`).
RViz shows the measured hand and, beside it, the target as a translucent ghost. The hand is shown live in RViz even while disarmed.

```bash
REAL_WORLD/host_setup/start_gesture_gui.sh            # real hand (starts disarmed: press ARM)
REAL_WORLD/host_setup/start_gesture_gui.sh --fake     # simulated hand
```

- **Buttons:** ARM, STOP and DISARM are in the top bar; Esc means STOP.
- **Controller:** CEM on the learned model, or a direct servo command.
- **Contact:** a force above 350 g makes the hand retreat to its last contact-free pose.
- **Thumbnails:** rendered from the URDF at the exact real-hand targets (`scripts/real/render_gesture_thumbs.py`). A `*` marks a
  gesture whose thumb is pulled back for the real hand.

<p align="center"><img src="media/real/gesture_thumbnails.png" width="760" alt="Real-hand gesture targets"></p>

---

## 8. Stage R3: adaptive grasp (learned model + tactile)

The hand works out what the object needs and uses only the digits that help (`inspire_dynamics/grasp_model.py`).

1. **Probe.** When something touches the palm, the four fingers close gently while the thumb stays open. Each finger stops on its
   first contact, or at its collision-aware limit.
2. **Decide** from which fingers touched and how deep:

   | Probe result | Grasp | Digits |
   |---|---|---|
   | ≥ 3 fingers in contact, wrapped deep (mean ≥ 35°) | **wrap** | fingers only, **no thumb** |
   | ≥ 3 fingers in contact, shallow (a tall or wide object) | **power** | fingers + thumb (yaw 40°) |
   | 2 fingers in contact, including the index or middle | **tripod** | thumb + index + middle |
   | 0–1 fingers in contact (small object) | **pinch** | **thumb + index only** |

3. **Close** the chosen digits. Each joint stops on the first of four detectors:
   - **model**: the joint lags the learned delay model's one-cycle prediction by more than 2°, so it is blocked, wherever along the
     finger the contact is;
   - **force**: the tared force exceeds 180 g;
   - **tactile**: its pad patch is pressed (at least 2 taxels more than 100 above baseline, or one more than 400);
   - **limit**: it reached its safe depth with nothing found.
4. **Hold:** every stopped joint backs off 2° so it no longer pushes, and a joint still above 350 g eases off further (motor
   protection).

```bash
REAL_WORLD/host_setup/start_grasp_model.sh            # real hand (disarmed: press ARM, then touch the palm with the object)
REAL_WORLD/host_setup/start_grasp_model.sh --fake     # simulated hand with a demo object (cylinder across the palm → wrap)
~/inspire_venv/bin/python INSPIRE/scripts/real/test_grasp_model_fake.py   # headless check: 5 simulated objects → wrap/power/tripod/pinch
```

- **Panel:** for each joint it shows the angle, the model prediction, the lag, the force, what stopped it, and where.
- **Decision:** the chosen grasp and the reason, in words.
- **Grasp type:** Auto, or forced to Wrap, Power, Tripod or Pinch.
- **Labels:** HELD or SLIPPED, with an object name, after a gentle shake or pull.
- **Log:** every grasp goes to `INSPIRE/artifacts/exp05/r3_grasp/<session>/grasps.jsonl` (decision, stop reasons, every detector that
  fired, peak force, peak lag, thumb–finger gap), with `trace_<n>.json` and `labels.jsonl`.

<p align="center">
  <img src="media/real/r3_panel.png" width="560" alt="R3 grasp panel: wrap decision, thumb not needed">
  <img src="media/real/r3_rviz.png" width="250" alt="RViz: measured hand and learned-model prediction">
</p>

---

## 9. Other ROS 2 modes

```bash
REAL_WORLD/host_setup/start_hand_gui.sh       # live sliders: ARM, then each slider drives a servo (% closed, capped at 70 %); RViz
REAL_WORLD/host_setup/start_grasp_mode.sh     # tactile-only grasp mode (the R3 baseline): palm → thumb 70° → fingers stop on tactile/force/stall

# or directly
ros2 launch inspire_rh56e2_ros hand.launch.py port:=/dev/ttyUSB0 rviz:=true            # driver node, /joint_states, /rh56e2/* services
ros2 service call /rh56e2/arm std_srvs/srv/SetBool "{data: true}"
ros2 topic pub -r 20 /rh56e2/joint_command sensor_msgs/msg/JointState \
  "{name: [thumb_joint1,thumb_joint2,index_joint,middle_joint,ring_joint,pinky_joint], position: [0.3,0.3,1.0,1.0,1.0,1.0]}"
```

The ROS node refuses to arm until both the calibration and the driver config are marked `hardware_verified: true`. Use
`allow_unverified:=true` during commissioning; the start scripts pass it.

| Topic / service | Type | |
|---|---|---|
| `/joint_states` | JointState | measured, rad; effort = fingertip force (N) |
| `/rh56e2/urdf_joint_states` | JointState | the same values under the URDF names (RViz) |
| `/rh56e2/joint_command` | JointState | targets in rad; ignored when disarmed or older than 0.2 s |
| `/rh56e2/armed`, `/diagnostics` | Bool, DiagnosticArray | armed state, errors, temperatures, link statistics |
| `/rh56e2/arm`, `/hold`, `/open`, `/clear_errors` | services | |

---

## 10. Results (real hand, 28 Nov 2026)

**R0.**
- Every servo reaches its full raw range: open 995–998 (thumb yaw 971), closed 0–1.
- At σ = 300 the fingers close at 520–560 raw/s and open at 400–418; the manual gives 500.
- A finger closing fully onto the palm reads 120–176 g with nothing in the hand.
- Serial I/O takes 47.7 ms of each 50 ms step when force is read every step, so force is read every other step.

**R1.**

| | exploration | held-out 0.6 s error |
|---|---|---|
| Manual speeds (N0) | — | 2.06° |
| Learned model | 15 s | 1.33° |
| Learned model | 120 s | 1.29° |
| **Learned model + 87 ms delay** | 120 s | **0.69°** |
| simulation (exp 02), for comparison | 15 s | 0.03° |

- 15 s of exploration is already enough.
- The first attempt (σ 500, 2 mm margin) hit a thumb–middle contact where the hulls predicted 4.2 mm of clearance. With the 8 mm thumb
  margin, there were **0 unplanned contacts** in 2 minutes.
- A per-servo bias and separate opening and closing speeds did not lower the error.
- The full table of learned parameters is in `artifacts/exp05/model_params_full.json`.

**R2.** The standard set was stopped by us after 11 of 36 tasks (σ 300):

| Controller | Success | Final RMSE | Median time to 2° | Contact |
|---|---|---|---|---|
| CEM, learned model + delay | 11/11 | 0.52° | 1.80 s | 0 |
| CEM, learned model, no delay | 11/11 | 0.53° | 1.60 s | 0 |
| direct | 11/11 | 0.53° | 1.80 s | 0 |

Free-space gestures saturate on the real hand as they did in simulation. The final error (about 0.5°) is the raw resolution plus the
servo's settling band. The crossing set has not been run yet.

**R3 (preliminary: 8 grasps, 1 labelled).** Five grasps used the first design (thumb to 70° first) and three the adaptive design; all
three adaptive grasps chose power. Over all 8 grasps, 30 finger stops were credited to a contact detector:

| Credited to | Stops | Median peak force | Range |
|---|---|---|---|
| model | 18 | **44 g** | 22–101 g |
| force | 10 | 612 g | 225–1027 g |
| tactile | 2 | 201 g | 59–343 g |

- The model stops fingers early, before the force builds up. The comparison is unpaired, though, and partly built in: a finger the
  model stops cannot reach the force threshold.
- A paired comparison across objects, and against the tactile-only grasp, is the next run.

---

## 11. Files

```
REAL_WORLD/
├── host_setup/
│   ├── ros2-humble.yaml          Lima VM recipe: Ubuntu 22.04 arm64, ROS 2 Humble (+ desktop, ros2_control), serial tools
│   ├── vm_bootstrap.sh           once inside the VM: ~/inspire_venv, ROS workspace, GUI tools, no screen lock
│   ├── mac_serial_bridge.py      Mac: USB-RS485 adapter <-> 127.0.0.1:5555 (re-connects when the adapter returns)
│   ├── vm_serial_link.sh         VM: socat pty -> /dev/ttyUSB0 (re-links when the bridge returns)
│   ├── _common.sh                shared by the start scripts (paths, ROS, display, RViz with a ghost hand)
│   ├── start_gesture_gui.sh      section 7
│   ├── start_grasp_model.sh      section 8
│   ├── start_hand_gui.sh, start_grasp_mode.sh    section 9
│   └── gesture_gui.rviz          RViz: measured hand + translucent second hand
└── inspire_rh56e2_driver/        RS485 driver, CLI, simulated hand, tests, ROS 2 package, configs (README inside)

INSPIRE/
├── inspire_dynamics/
│   ├── real_hand.py              the real hand as the environment: servo map, 20 Hz step, arm/hold/retreat, missed-reply tolerance
│   ├── servo_model_ext.py        servo model + lumped command delay (+ optional bias, asymmetric speed)
│   ├── control_ext.py            CEM-MPC on the delay model (commands in flight are state)
│   ├── gestures_real.py          real-hand gesture set (8 mm thumb margin) + collision-checked staged paths
│   └── grasp_model.py            R3 adaptive grasp: probe → wrap / power / tripod / pinch; model, force and tactile stops
├── scripts/real/
│   ├── r00_range_timing.py       R0
│   ├── r02_explore_real.py       R1 exploration + fits;  r02b_test_real.py  held-out test;  r02c_fit_ext.py  delay ablation
│   ├── r03_gestures_real.py      R2
│   ├── gesture_gui.py            section 7;  render_gesture_thumbs.py  its thumbnails
│   ├── r04_grasp_gui.py          section 8;  test_grasp_model_fake.py  headless check
│   ├── bench_cpu.py              real-time budget of the model and controllers on the CPU
│   ├── gesture_clearance.py      thumb-finger clearance of each library gesture
│   └── export_model_viz.py, export_params_full.py   data for the model page and the parameter table
├── assets/inspire_hand/servo_map_real.json, gesture_thumbs/
├── artifacts/exp05/              r00/, r1_explore/ (data, fits, held-out test, extended fits), r2_gestures/, r3_grasp/, model_*.json
└── experiments/05_*.md, result_summaries/2026-11-28_exp05_*.md
```

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `no /dev/ttyUSB0` | Start `mac_serial_bridge.py` on the Mac. Check `ls /dev/cu.usbserial*` on the Mac; the adapter may be unplugged. |
| `COMMUNICATION ERROR` / `serial link lost` | Check the cable and the hand's power. The bridge re-connects by itself; restart the script or GUI afterwards (no silent reconnect). |
| `actuator error bits` / `over_temperature` | A motor stalled against something. Take the object out or relieve the squeeze, wait 10–15 min, then run `rh56e2 clear-errors`. |
| The repository is read-only inside the VM | Lima's read-only home mount sits on top of the repository mount: run the `limactl edit … .mounts=…` line of section 1. |
| A GUI window is missing or too small | `wmctrl -l` lists the windows. The scripts place them; move them by hand on small screens. |
| A shell command never returns in the VM | Don't `pkill -f <pattern>` inside `limactl shell … bash -c '…'` when the pattern also occurs in that command line: it kills the shell itself. Use `pkill -f "[p]attern"`. |
| RViz shows red RobotModel displays | Nothing is publishing `/joint_states`. Start a GUI or the ROS node; the GUIs publish even while disarmed. |
| `refusing to arm: not hardware_verified` (ROS) | Commissioning: pass `allow_unverified:=true` (the start scripts do). |
