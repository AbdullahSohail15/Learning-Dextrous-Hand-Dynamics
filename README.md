# Learning Dextrous Hand Dynamics

**Abdullah Sohail · Anush Lakshman · Harisankar**

A robot hand **learns its own dynamics model from self-exploration**, then plans and controls with it. Two controller stacks are
compared on simulated hands in Isaac Sim 4.2 / Isaac Lab 1.2, and the Inspire pipeline then runs on our **real Inspire RH56E2 hand**
([real-world experiments](#real-world-inspire-rh56e2)):

| Stack | What it does |
|---|---|
| **CEM-MPC** | Sampling-based MPC: sample command sequences, roll them through the learned model, refit to the best ones, replan. |
| **RRT + iLQR-MPC/TVLQR + CBF** | RRT-Connect plans a collision-free path in joint space. iLQR-MPC tracks it, with TVLQR feedback between solves. A control barrier function (CBF) filter minimally edits each command so fingers never go through each other. If the filter fails, the hand holds and RRT replans. |

The repository has two parts:

| Folder | Hand | Model the hand identifies by itself |
|---|---|---|
| [`SHADOW/`](SHADOW) | Shadow Dexterous Hand: 24 joints, 20 tendon-driven actuators | tendon dynamics (Li et al. form), 388 parameters |
| [`INSPIRE/`](INSPIRE) | Inspire RH56: 6 linear servos driving 12 joints through linkages (the hand in our lab) | servo–linkage model |
| [`REAL_WORLD/`](REAL_WORLD) | the real Inspire RH56E2 (RS485): driver, ROS 2 package, Mac/VM setup | servo–linkage model + 87 ms command delay, learned on the hand |

<p align="center">
  <img src="docs/media/shadow/self_exploration.gif" width="300" alt="Shadow Hand self-exploration">
  <img src="docs/media/shadow/gesture_ok_stack.gif" width="300" alt="Shadow Hand OK sign with the full stack">
  <img src="docs/media/inspire/gesture_call_full_stack.gif" width="300" alt="Inspire hand gesture with the full stack">
</p>

```mermaid
flowchart LR
  K[Kinematics only<br/>links, axes, limits] --> E[Self-exploration<br/>D-optimal programs<br/>+ collision check]
  E --> F[Fit the hand model<br/>equation error / rollouts]
  F --> E
  F --> C1[CEM-MPC]
  F --> R[RRT-Connect<br/>collision-free path]
  R --> I[iLQR-MPC + TVLQR<br/>track the path]
  I --> B[CBF filter<br/>keep fingers apart]
  B --> H{safe?}
  H -- yes --> HAND[Hand]
  H -- no --> HOLD[HOLD servos<br/>then RRT replans]
  HOLD --> R
  C1 --> HAND
```

## Results

### Shadow Hand: gesture reaching

Each task is a move to one of 15 gestures in 6 s; success means final joint error below 2°. There are 450 tasks (3 seeds × 150),
and every controller uses the model the hand identified itself (experiment 50).

| Controller | Success | Fingertip < 5 mm | Mean joint error | Steps with penetration |
|---|--:|--:|--:|--:|
| direct command | 74.4% | 0.0% | 2.09° | 6.85% |
| CEM-MPC | 85.3% | 63.1% | 1.66° | 4.92% |
| iLQR-MPC + TVLQR | 94.4% | 90.2% | 1.02° | 3.09% |
| RRT + iLQR-MPC | 99.8% | 96.4% | 0.72° | 0.91% |
| **RRT + iLQR-MPC + CBF** | **100%** | **99.6%** | **0.68°** | **0.77%** |

In each pair below, CEM-MPC (left) ends in the wrong gesture and the full stack (right) reaches it. The goal is the green ghost.

<p align="center">
  <img src="docs/media/shadow/final_task84_cem.png" width="200" alt="CEM final pose, cylindrical grasp, 25.6 degrees off">
  <img src="docs/media/shadow/final_task84_stack.png" width="200" alt="Full stack final pose, cylindrical grasp, 0.59 degrees">
  &nbsp;&nbsp;
  <img src="docs/media/shadow/final_task106_cem.png" width="200" alt="CEM final pose, thumb-ring pinch, 16.7 degrees off">
  <img src="docs/media/shadow/final_task106_stack.png" width="200" alt="Full stack final pose, thumb-ring pinch, 0.50 degrees">
</p>
<p align="center"><sub>Cylindrical grasp: CEM 25.6° → stack 0.59° &nbsp;·&nbsp; Thumb–ring pinch: CEM 16.7° → stack 0.50°</sub></p>

| CEM-MPC | RRT + iLQR-MPC/TVLQR |
|:--:|:--:|
| <img src="docs/media/shadow/gesture_pinch_cem.gif" width="320"> | <img src="docs/media/shadow/gesture_pinch_rrt_ilqr.gif" width="320"> |

### Shadow Hand: in-hand cube reorientation

Each task turns a 6 cm cube to a goal orientation in 10 s. There are 240 paired cases (experiment 51).

| Controller | Success |
|---|--:|
| **CEM-MPC** (PPO proposals, Isaac cube in the planner) | **64.6%** |
| CEM + RRT + iLQR-MPC + CBF | 36.7% |

On the cube the stack *hurts*: each layer edits CEM's commands using a hand model that knows nothing about the cube. A cube-aware
version (experiment 54) adds:

- contact-aware TVLQR references;
- an overlap cost;
- a light CBF.

It reaches 93.3% with a 20 s cap, against 71.7% for the plain stack and 85.8% for CEM.

| CEM-MPC: solved in 3.9 s | CEM + stack: ends 16.8° off |
|:--:|:--:|
| <img src="docs/media/shadow/cube_case087_cem.gif" width="320"> | <img src="docs/media/shadow/cube_case087_stack.gif" width="320"> |

### Inspire RH56

**Self-exploration (experiment 02).**

- 15 s of closed-loop exploration predicts free motion to 0.03°; the spec model is off by 0.74°.
- The servo speed limits come out within 1% of the truth.
- Finger contact while exploring is 0%, against 11–15% for random motion.

| Closed-loop exploration (collision-screened) | Random exploration |
|:--:|:--:|
| <img src="docs/media/inspire/explore_closed_loop.gif" width="300"> | <img src="docs/media/inspire/explore_random.gif" width="300"> |

**Crossing gestures (experiment 03).** These are transitions whose straight-line move would drive the thumb through a finger: 360
tasks, success means final error below 2°.

| Controller | Success | Finger contact (steps) |
|---|--:|--:|
| direct command | 95.6% | 8.6% |
| CEM-MPC | 95.0% | – |
| iLQR-MPC + TVLQR | 96.7% | – |
| CEM + CBF (no planner) | 88.6% (deadlocks) | – |
| RRT + iLQR-MPC | 100% | – |
| **Full stack + fallback** | **100%** | **1.4%** |

The fallback (hold, then replan) fired 9 times and recovered every time. On one hand and one CPU core the full stack takes about
97 ms per 150 ms cycle, so it runs in real time.

| No safety layer: thumb 2.7 mm inside the index finger | Full stack, same task and moment: gap ≥ 4.7 mm |
|:--:|:--:|
| <img src="docs/media/inspire/bad_state_direct.png" width="300"> | <img src="docs/media/inspire/bad_state_full_stack.png" width="300"> |

**Cube on the palm (experiment 04).** The cube is turned to a goal yaw with CEM-MPC and the Isaac cube in the planner, over 90
paired tasks:

| Branch-hand model | Success |
|---|--:|
| oracle | 87.8% |
| spec parameters | 81.1% |
| identified parameters | 51.1% |

A regularised refit (experiment 04b) gets 70.0% against 46.7% for the plain fit on seed 0.

<p align="center">
  <img src="docs/media/inspire/inspire_model.png" width="220" alt="Inspire RH56 model">
  <img src="docs/media/inspire/gesture_library.png" width="520" alt="Inspire gesture library">
</p>

### Real world: Inspire RH56E2

The same pipeline runs on our real left Inspire RH56E2 over RS485, from a Mac through an Ubuntu VM with ROS 2. Every stage is in
[docs/real_world.md](docs/real_world.md).

- **Self-exploration on the real hand (R1).**
  - 2 minutes of collision-screened closed-loop exploration with 0 unplanned contacts, after the thumb margin was learned from one
    contact.
  - The learned servo model predicts held-out motion to **1.29°**, against 2.06° for the manual's speeds; 15 s of data is already
    enough.
  - Adding a lumped **87 ms command delay** (after PACE, Bjelonic et al., IJRR) halves this to **0.69°**.
- **Gestures with CEM-MPC on the learned model (R2).** 11 of 11 tasks for CEM with and without the delay and for direct commands,
  with a final RMSE of about 0.5° and no contact. A gesture GUI reaches any library gesture on click, mirrored in RViz.
- **Adaptive grasp (R3).**
  - The fingers probe the object first, then the hand chooses a wrap (fingers only), power, tripod or pinch (thumb and index) grasp.
  - Each joint stops when it lags the learned model's prediction, or on force or tactile.
  - In the first 8 real grasps, the joints stopped by the model peaked at a median of **44 g**, against 612 g for those stopped by the
    force threshold (preliminary, unpaired).

| Gesture GUI (CEM-MPC on the learned model) | RViz: real hand + target | Adaptive grasp panel |
|:--:|:--:|:--:|
| <img src="docs/media/real/gesture_gui.png" width="300"> | <img src="docs/media/real/gesture_rviz.png" width="200"> | <img src="docs/media/real/r3_panel.png" width="320"> |

## Quick start

```bash
git clone https://github.com/AbdullahSohail15/Learning-Dextrous-Hand-Dynamics.git && cd Learning-Dextrous-Hand-Dynamics
export ISAAC_PYTHON=~/envs/isaac42/bin/python      # Isaac Sim 4.2 + Isaac Lab 1.2 (docs/installation.md)

cd INSPIRE && ./run_demo.sh                         # Inspire: crossing gestures, 3 controllers, 2 rendered clips (minutes)
cd ../SHADOW && QUICK=1 ./run_demo.sh               # Shadow: 1 gesture + 3 cube cases + videos (~75 min; needs step 0 of docs/shadow.md)
```

Real hand (Mac with an Ubuntu VM; full setup in [docs/real_world.md](docs/real_world.md), section 1):

```bash
python3 REAL_WORLD/host_setup/mac_serial_bridge.py               # Mac: USB-RS485 adapter -> VM
REAL_WORLD/host_setup/start_gesture_gui.sh                       # VM: click a gesture, the real hand reaches it (CEM on the learned model)
REAL_WORLD/host_setup/start_grasp_model.sh                       # VM: adaptive grasp with the learned model + tactile
REAL_WORLD/host_setup/start_gesture_gui.sh --fake                # either one without the hand (simulated RS485 hand)
```

Demo (one script for every step: exploration + report, two-stack gesture GUI, MuJoCo cube; [docs/demo.md](docs/demo.md)):

```bash
./demo.sh help
./demo.sh gestures-sim      # gesture benchmark GUI on the learned-model hand + RViz (no hardware)
./demo.sh cube              # MuJoCo cube rotation on the Mac (CEM-MPC + learned servo model)
```

## Real-world demos (Inspire RH56E2)

Step-by-step runbook: [docs/demo.md](docs/demo.md). From the Mac terminal in the repository root:

1. Power the hand (24 V), plug the USB-RS485 adapter directly into the Mac, check with `./demo.sh status` (six rows, `faults: none`).
2. Start a GUI; it opens on the Ubuntu VM screen, starts the VM and the serial bridge if needed, and starts **DISARMED**:

   | command | demo |
   |---|---|
   | `./run_guis.sh gesture` | click a gesture, the real hand reaches it with Stack 1 (CEM-MPC) or Stack 2 (RRT + iLQR + CBF); live plots and a run table |
   | SELF-EXPLORATION button (in the gesture GUI) | independent buttons: Demo motion (8 s), Self-explore (≈ 2.5 min), Calibrate (≈ 3 min), View model (parameter table, equations, curves) |
   | `./run_guis.sh model [--real]` | Model Lab: tweak the learned model with sliders, click a gesture, compare with the learned model (simulated or real hand) |
   | `./run_guis.sh teleop` | live teleoperation from the asMagic iPhone app (calibrate open hand and fist, then ARM) |
   | `./run_guis.sh stop` | close everything; the hand holds its pose |

3. Press **ARM** to move; **STOP** / Esc halts and holds. An operator stays at the E-stop; paths keep an 8 mm thumb-finger margin and
   a servo force above 350 g makes the hand retreat.

Without hardware: add `--sim` (`./run_guis.sh gesture --sim`, `./run_guis.sh teleop --sim`); `./demo.sh cube` runs the MuJoCo cube on the Mac.

## Documentation

| Page | Contents |
|---|---|
| [docs/installation.md](docs/installation.md) | Isaac Sim / Isaac Lab, rendering environment, data not in git |
| [docs/shadow.md](docs/shadow.md) | Shadow Hand commands: self-exploration → fit → gesture and cube benchmarks → analysis → videos → demo |
| [docs/inspire.md](docs/inspire.md) | Inspire RH56 commands: setup → self-exploration → gestures → cube → analysis → videos → demo |
| [docs/real_world.md](docs/real_world.md) | Real Inspire RH56E2: Mac/VM setup, RS485 driver, R0 range → R1 self-exploration + learned model → R2 gestures → gesture GUI → R3 adaptive grasp, results, troubleshooting |
| [docs/demo.md](docs/demo.md) | Demo runbook, step by step: gesture GUI (two stacks), self-exploration / calibration / model view buttons, Model Lab, asMagic teleoperation, MuJoCo cube, recording the demo video |
| [docs/method.md](docs/method.md) | The model, D-optimal exploration, CEM, RRT, iLQR/TVLQR, CBF, terminal state and fallback (with equations) |
| [SHADOW/README.md](SHADOW/README.md), [INSPIRE/README.md](INSPIRE/README.md) | Code layout: what every module and script does |
| `*/experiments/`, `*/result_summaries/` | Plan and full results of every experiment above |

## Repository layout

```
Learning-Dextrous-Hand-Dynamics/
├── README.md, LICENSE
├── docs/                       installation, per-hand commands, method; media/ holds the README GIFs and images
├── SHADOW/
│   ├── run_demo.sh             both stacks, both tasks, videos
│   ├── run_python.sh           launcher for Isaac scripts
│   ├── shadow_dynamics/        library: Isaac environment, tendon hand model, RRT-Connect, iLQR/TVLQR, CBF, CEM-MPC
│   ├── shadow_viz/             numpy forward kinematics + viser replay (videos)
│   ├── scripts/                identify/ evaluate/ analyze/ render/ train/ tools/
│   ├── artifacts/              identified hand models, PPO proposer, cube models, 1-minute exploration data
│   └── experiments/, result_summaries/
├── INSPIRE/
│   ├── run_demo.sh             crossing gestures + clips
│   ├── run_python.sh           launcher for Isaac scripts (puts ../SHADOW on PYTHONPATH)
│   ├── inspire_dynamics/       Isaac scene, servo-linkage model, exploration, controllers, kinematics;
│   │                           real hand: real_hand, servo_model_ext, control_ext, gestures_real, grasp_model
│   ├── scripts/                setup/ identify/ evaluate/ analyze/ render/; real/ = real-hand stages R0–R3, gesture GUI, grasp panel
│   ├── assets/inspire_hand/    simulation URDF, meshes (dex-urdf, MIT), gesture library, real servo map, gesture thumbnails
│   ├── artifacts/              identified models, results, replay clips; exp05/ = real-hand data, learned models, results
│   └── experiments/, result_summaries/
└── REAL_WORLD/
    ├── host_setup/             Lima VM recipe, VM bootstrap, Mac serial bridge, VM serial link, start scripts, RViz config
    └── inspire_rh56e2_driver/  RS485 driver + CLI + simulated hand + tests, ROS 2 package (driver node, sliders, tactile grasp)
```

## Notes

- The Shadow results and Inspire experiments 01–04b are in simulation. Experiment 05 (`docs/real_world.md`) runs on the real Inspire
  RH56E2. The real-hand R2 standard set was stopped after 11 of 36 tasks, and R3 is preliminary (8 grasps); the crossing set and a
  paired grasp study are next.
- Isaac's RTX renderer could not create a device on our GPUs. Physics therefore runs headless, and videos are replays of the recorded
  joint trajectories. The motion in the videos is the simulated closed loop.
- The Shadow Hand meshes come from NVIDIA's Isaac Lab asset and are not included; `docs/shadow.md` step 0 exports them.

## Licence

Code: MIT ([LICENSE](LICENSE)). The Inspire hand asset keeps its dex-urdf licence (`INSPIRE/assets/inspire_hand/LICENSE.txt`).
