# Deploying the proprio hand_cube policy on the LEAP hand

Real-robot deployment for the joints-only cube yaw policy, by default
`Mjlab-Leap-Right-HandCube-Rotate` (right LEAP hand). Ported from the `v1` branch's
`real_world/` + `policy_server/` to v2's task configs. It adds the command-lead clamp the v2
policies are trained with, and a right-hand joint map.

```
LEAP hand ──USB── leap_hand_controller (ROS1 Noetic, github.com/Msornerrrr/leap_hand_controller)
                   │ /leap_hand_state            ▲ /leaphand_node/cmd_leap   (hardware joint order)
                   ▼                             │ 200 Hz, interpolated + lead-clamped setpoints
         real_world/deploy.py   (robot PC, Docker, Python 3.8)  ── joint_map.py: hardware <-> policy order
                   │ ZMQ: measured q             ▲ joint target, 20 Hz   (policy joint order)
                   ▼                             │
         policy_server.py → policy.py  (this repo, uv env; GPU optional)
```

| File | What it does |
|---|---|
| `policy.py` | `DeployPolicy`: encoder reading → actor observation (10-step history) → policy → next joint target (delta, lead clamp, soft limits). Task constants and the network come from a one-env instance of the task itself. |
| `policy_server.py` | ZMQ server around `DeployPolicy`. |
| `parity_check.py` | Checks all of the above against the training env, step by step. |
| `real_world/deploy.py` | Robot-side loop: start pose, wait for Enter, run the policy. |
| `real_world/joint_check.py` | Moves one joint at a time to verify the hardware joint order and signs. |
| `real_world/joint_map.py` | Hardware ↔ policy joint order and sign (`right`, `left-custom`). |
| `real_world/interp.py` | 20 Hz → 200 Hz setpoint interpolation with the per-substep lead re-clamp, as in the sim. |
| `real_world/leap_hand.py`, `policy_client.py` | ROS topics; ZMQ client. |

## 1. Parity check (simulation, before any hardware)

```bash
uv run --with pyzmq python deploy/parity_check.py --checkpoint <run>/model_3000.pt --zmq
```

It drives the play env with the checkpoint and gives the deployment side only the encoder reading.
It then checks that the observation, action, joint target, every 200 Hz setpoint and the ZMQ +
remap path all match the env exactly. On `model_3000.pt` of the right-hand run, all checks pass
with zero difference over 1200 steps (60 s, 3 env resets). The lead clamp was active on 465 of
those steps. With the clamp removed, as in v1's server, the targets drift 0.78 rad from the sim
within 10 s.

`--with pyzmq` adds pyzmq for that run only; the project's dependencies are unchanged.

## 2. Install

**Robot PC** (Ubuntu with the hand on USB): Docker + Docker Compose and the two containers below.
Neither needs a GPU or ROS on the host.

1. **The LEAP driver** ([`leap_hand_controller`](https://github.com/Msornerrrr/leap_hand_controller):
   ROS Noetic, dynamixel-sdk, in its own Docker image, `privileged`, host network):
   ```bash
   git clone https://github.com/Msornerrrr/leap_hand_controller && cd leap_hand_controller && docker compose build
   # once: a stable device name for the hand's FTDI adapter (find its serial with `udevadm info -a /dev/ttyUSB0 | grep serial`)
   echo 'SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6014", ATTRS{serial}=="<SERIAL>", SYMLINK+="ttyLEAP_RIGHT"' \
     | sudo tee /etc/udev/rules.d/99-leap-hand.rules && sudo udevadm control --reload-rules && sudo udevadm trigger
   # once, inside the container: the motors ship at 4 Mbaud, the driver runs at 2 Mbaud (persists across power cycles)
   docker compose run --rm leap_compliance bash -c \
     "python3 /catkin_ws/src/leap_hand/utils/set_baudrate.py --from 4000000 --to 2000000"
   ```
   The container's entrypoint sets the USB latency timer to 1 ms.
2. **This client** (ROS Noetic + numpy + pyzmq):
   ```bash
   cd deploy/real_world && export HOST_UID=$(id -u) HOST_GID=$(id -g) && docker compose build && cd ../..
   ```

**Policy server** (this repo, can be the same PC or another on the network): `uv sync`, as for
training, plus pyzmq through `uv run --with pyzmq`. Tested with an NVIDIA GPU, where one policy
step takes about 3.5 ms. CPU-only is untested: at startup the server builds a one-env instance of
the task (MuJoCo Warp), which is meant to run on CUDA.

**Networking:** both robot containers use host networking. `roslaunch` in the driver container
starts the ROS master. On the same PC the defaults work. Otherwise set
`export ROS_MASTER_URI=http://<driver-pc>:11311 ROS_IP=<this-pc-ip>` before `docker compose run`.
The server's ZMQ port (5555) must be reachable from the robot PC.

## 3. On the robot

1. **Start the driver in Mode 5, the position-current control the servo model was measured on:**
   ```bash
   cd leap_hand_controller && docker compose run --rm leap_compliance bash
   roslaunch leap_hand leap.launch hand:=right      # not leap_compliance.launch (MCC impedance control)
   ```
   It publishes `/state` and subscribes `/cmd_leap`, which are the client's defaults. Check with
   `rostopic list`. A different namespace or an older driver (v1 used `/leap_hand_state` and
   `/leaphand_node/cmd_leap`) needs `--state-topic` / `--cmd-topic`. Keep the driver's defaults:
   kP 800 / kD 200, 550 mA current limit, and its 0.15 rad per-step clamp around the measured
   position. That clamp is the training env's command-lead clamp (`max_command_lead`).
2. **Check the joint map, with the hand empty:**
   ```bash
   docker compose -f deploy/real_world/docker-compose.yml run --rm policy-runtime \
     python3 deploy/real_world/joint_check.py --hand right
   ```
   Every joint must print `OK`: the named joint moves, in its positive direction (flexion for
   mcp/pip/dip). The hardware order in `joint_map.py` comes from the v1 deployment, which was for
   the left hand. This is the step most likely to need a fix for the right hand.
3. **Start the policy server** on the machine with this repo:
   ```bash
   uv run --with pyzmq python deploy/policy_server.py --checkpoint <run>/model_3000.pt --bind tcp://0.0.0.0:5555
   ```
4. **Run the policy:**
   ```bash
   docker compose -f deploy/real_world/docker-compose.yml run --rm policy-runtime \
     python3 deploy/real_world/deploy.py --server tcp://<server-ip>:5555
   ```
   The hand moves to the training start pose over 3 s. Place the cube, a 7.5 cm cube of about
   100 g like the training cube, then press Enter. Ctrl+C stops publishing, and the driver holds
   the last setpoint.

`deploy.py` aborts if the measured pose is far outside the policy's joint range (usually a
joint-map or calibration error), if joint states stop arriving, or if the server doesn't reply
within 500 ms.

## Options worth knowing

- `policy_server.py --obs-delay`: also replays the training observation delay (0–1 random steps).
  It's off by default, because the real sensing latency plays that role.
- `deploy.py --no-lead-clamp`: skips the client-side 200 Hz re-clamp, if your driver already clamps.
  Keeping it is harmless.
- `deploy.py --hand`: the joint map. By default it's chosen from the server's task id: `right`, `left`,
  or `left-custom` for `…-Left-Custom-…` tasks. Both left maps negate `th_cmc`, because the thumb is
  mirrored. A hand that doesn't match the task's side is refused. `joint_check.py` needs `--hand`
  given explicitly.
- Setpoints follow the task. `…-Rotate` tasks interpolate each target across the 50 ms step;
  `…-Gear` tasks hold one target per step. The server reports which, and the client does the same.

## Tactile policy (right hand, Tac3D-DL1 fingertips)

`Mjlab-Leap-Right-Tac3D-HandCube-Rotate` sees joints plus the four Tac3D sensors' resultant forces (no camera). The
robot side is unchanged: the **policy server reads the sensors itself**. Tac3D-Core (Windows) streams each sensor
over UDP to WSL, and `tactile/tac3d_reader.py` turns that into the (4, 3) N input the policy was trained on (index,
middle, ring, thumb; each sensor's own frame). `parity_check.py` passes with zero difference on this task, with the
simulated pad forces as the touch input.

| File | What it does |
|---|---|
| `tactile/start_tac3d_windows.sh` | Starts one Tac3D-Core per sensor on Windows, streaming to WSL UDP 9988. |
| `tactile/tac3d_reader.py` | Live forces per finger; zeroing; stream health. |
| `tactile/touch_check.py` | Hardware check: four streams at ~30 Hz, finger↔sensor mapping, each sensor's axis signs vs the model. |
| `policy_server.py` | For tactile tasks: waits for the four sensors, zeroes them, reads them every step, `--record`. |

**Connect:** the hand's USB adapter (usbipd bus 1-4 → `/dev/ttyLEAP_RIGHT`) and power. The sensor cables **A and B
go into two different laptop USB ports, not the dock**: only two sensors stream full resolution per USB bus.

```bash
# 0. (Windows side) attach the hand to WSL
usbipd.exe attach --wsl --busid 1-4
# 1. sensors: start Tac3D-Core (fingertips untouched for its first seconds)
bash deploy/tactile/start_tac3d_windows.sh start
# 2. once per setup (and after re-mounting a sensor): check streams, mapping and axis signs
uv run --with opencv-python-headless --with ruamel.yaml python deploy/tactile/touch_check.py
# 3. driver (Mode 5), as for the joint-only policy (section 3.1), with hand:=right
# 4. policy server: zeroes the sensors at startup, so keep the fingertips untouched until it prints "listening"
uv run --with pyzmq --with opencv-python-headless --with ruamel.yaml python deploy/policy_server.py \
  --task Mjlab-Leap-Right-Tac3D-HandCube-Rotate \
  --checkpoint logs/rsl_rl/leap_right_tactile_cube_rotate/2026-11-26_19-12-11_tac3d_ppo_a13/model_3999.pt \
  --record outputs/real/tac3d_run1.npz
# 5. robot client, as before
docker compose -f deploy/real_world/docker-compose.yml run --rm policy-runtime \
  python3 deploy/real_world/deploy.py --server tcp://127.0.0.1:5555
```

The hand opens to the start pose. Place the **6 cm cube** (70-140 g) flat on the palm, centred in line with the
middle finger, its front face against the finger knuckles (`outputs/policy_eval/tac3d_cube_placement.png`), not
touching the pads, then press Enter. It grasps, then turns the cube counter-clockwise seen from above; push the cube
off-centre and it pulls it back. Ctrl+C stops (the hand holds its last setpoint).

The server logs each pad's |F| every 200 steps (10 s). A sensor whose frames are more than 0.2 s old reads zero, as
the dead sensors in training; a sensor silent for 1 s stops the run (`--stale-s`, `--max-silent-s`).

In simulation (`scripts/tactile/eval_tactile_yaw.py`, 512 envs x 40 s per scenario, training randomization on):
0.33 rad/s (0.30 with 0.1-0.25 m/s kicks every 4-8 s), no drops, the cube 5-6 mm from HOME on average, recovered
from 1-3 cm displacements in a median of 2.1 s, pad forces median 0.5 N / p99 2.5 N (rated 10 N).

**Cube-state estimate (for the real-world study).** The policy has no explicit cube state, so a separate network
(`world_model/cube_estimator.py`) reads the policy's own input (10 steps of joints, targets and the four sensor
forces) and estimates the cube's position relative to HOME, its yaw modulo 90 deg (with a confidence) and its tilt.
It was trained in simulation on rollouts of the policy (`scripts/tactile/train_cube_estimator.py`; held-out error,
deterministic sensors: 1.0 mm position, 0.5 deg median yaw, 0.6 deg tilt; before the first contact it can only
guess). The server loads `cube_estimator.pt` from the checkpoint's folder automatically, records the estimate with
`--record`, and publishes every step on `--viz-pub` (default tcp://0.0.0.0:5556). Watch it live:

```bash
uv run --with pyzmq python deploy/tactile/viz_cube_estimate.py --live tcp://127.0.0.1:5556
uv run python deploy/tactile/viz_cube_estimate.py --replay outputs/real/tac3d_run1.npz          # afterwards
MUJOCO_GL=egl uv run python deploy/tactile/viz_cube_estimate.py --sim <run>/model_3999.pt      # with the true cube
```
`viz_cube_estimate_3d.py` takes the same arguments and shows it in 3D in the MuJoCo viewer: the hand posed from the
joint angles, the estimated cube (orange), the true cube's edges (white, `--sim` only), each pad's push on the cube
(red arrows) and HOME (green). Add `--save out.mp4 --seconds 30` to either to write a video instead of opening a window. The real accuracy is unknown until
compared with the AprilTag measurement (`deploy/vision/`, or live with `deploy/vision/live/`).

**Not verified on hardware yet:** the sensor mounting (`touch_check.py` checks the axis signs, not the mm offsets),
the touch latency (training assumed 1-2 control steps, 50-100 ms), and the policy itself.

## Left hand

Launch the driver with `hand:=left`. It opens `/dev/ttyLEAP_LEFT`, so the udev rule needs
`SYMLINK+="ttyLEAP_LEFT"`. Then pick the task by fingertips:

| Your left hand | Task | Checkpoint |
|---|---|---|
| M2826 / PaXini tactile fingertips (the authors' hand) | `Mjlab-Leap-Left-Custom-HandCube-Rotate-Gear` | `ckpts/yaw/ppo_gear_yaw.pt` (released, deployed on the real hand) |
| stock LEAP fingertips | `Mjlab-Leap-Left-HandCube-Rotate` | train one, as for the right hand |

`parity_check.py --task Mjlab-Leap-Left-Custom-HandCube-Rotate-Gear --checkpoint ckpts/yaw/ppo_gear_yaw.pt --zmq`
passes with zero difference.

## Measuring the real cube's rotation

[`vision/`](vision/README.md) measures a rollout's yaw rate, drift and drops from an iPhone video
of an AprilTag cube, for comparison with simulation (0.344 rad/s for the released left-hand policy).
[`vision/live/`](vision/live/README.md) does it live with a RealSense D405 (30 fps, ZMQ stream, same metrics), which
also gives the ground truth for checking the cube-state estimator on the real hand.

## What is and isn't verified

- **Verified in simulation:** the server, wire format, right-hand remap round trip and setpoint
  interpolation (`parity_check.py`).
- **Exercised without ROS:** `deploy.py` and `joint_check.py` ran end to end against a stand-in
  rospy and a simulated driver.
- **Not verified:** the real hardware joint order and calibration, the controller settings, and
  the code under real ROS Noetic. Check these with `joint_check.py`, then a first run with the
  hand empty.
