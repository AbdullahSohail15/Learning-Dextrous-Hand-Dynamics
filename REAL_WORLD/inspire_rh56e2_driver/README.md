# Inspire RH56E2 RS485 driver

Python driver + ROS 2 node for the Inspire RH56E2 (RS485) hand. It is the "vendor transport"
a learned controller (policy, MPC) needs between its joint targets and the hand:

```
controller (CEM-MPC, grasp, policy) -> 6 joint targets (rad) -> THIS DRIVER -> RS485 -> hand
```

Protocol source: Inspire-Robots *RH56DFTP User Manual* (PRJ-02-TS-U-010), distributed as the
RH56E2 manual: §2.2 RS485 frames (`EB 90` / `90 EB`, cmd 0x11 read / 0x12 write, byte-sum
checksum), §2.6 registers. Unit tests check the manual's example frames byte-for-byte.

## Layout

```
inspire_rh56e2_driver/protocol.py   frames, checksum, register map (no I/O)
inspire_rh56e2_driver/hand.py       RH56E2: serial transport, register read/write, read_state()
inspire_rh56e2_driver/safety.py     DriverConfig, JointMap (rad <-> 0..1000), SafeHand (arming/limits)
inspire_rh56e2_driver/fake_hand.py  simulated hand on a pty (test without hardware)
inspire_rh56e2_driver/cli.py        `rh56e2` command-line tool
config/rh56e2_driver.json           port, ID, mapping, limits  (hardware_verified: false)
config/rh56e2_first_motion.json     slower settings used for commissioning and the sliders
config/rh56e2_grasp.json            tactile grasp mode settings (measured contact thresholds)
config/rh56e2_left_calibration.json joint order and limits (rad) of the left RH56E2 used by JointMap
ros2/inspire_rh56e2_ros/            ROS 2 Humble node + launch (+ RViz)
tests/                              pytest: protocol vs manual, driver vs fake hand
```

## Safety model

- **Disarmed at start.** Reading is always allowed. Motion needs a manual arming step: type `ARM` at
  an interactive terminal (CLI), or call the `/rh56e2/arm` service (ROS).
- **On arming:** refuses if the hand reports any actuator error. Writes conservative `SPEED_SET` (300,
  about 2 s per full stroke) and `FORCE_SET` (500 g fingertip), then holds the current position.
- **Every command** is clipped to `raw_min..raw_max` and rate-limited (`max_raw_rate_per_s`)
  inside the driver, on top of the package's own rate limiter.
- **Actuator error bit** (locked rotor, over-temperature, overcurrent, motor fault, communication
  error): the driver holds the current position and disarms. **Feedback timeout** in the ROS node: it disarms.
- **Registers the driver writes:** only `ANGLE_SET`, `SPEED_SET`, `FORCE_SET` and `CLEAR_ERROR`. ID, baud,
  flash save and factory reset are refused, and so is `POS_SET`.
- **Serial port** is opened exclusively, so a second driver or node on the same bus fails to start.
- **Replay** of policy CSVs and **arming from ROS** both require `hardware_verified: true` in the package
  calibration and in `config/rh56e2_driver.json`. The ROS override `allow_unverified:=true` exists
  only for commissioning.
- **This software cannot cut actuator power.** The physical E-stop is the primary stop.

## Commissioning order (matches `templates/commissioning_checklist.csv`)

Run inside the VM (`limactl shell ros2`). Keep the Mac serial bridge and `vm_serial_link.sh`
running (see `docs/real_world.md`, section 2). `R=~/inspire_venv/bin/rh56e2`.

| step | command | moves? |
|---|---|---|
| communication + ID | `$R scan --ids 1-5` then `$R read` | no |
| all six positions readable | `$R monitor` | no |
| clear latched errors | `$R clear-errors` | no |
| direction, one channel at a time | `$R jog --joint index_joint --raw 800` (then 1000 to reopen) | yes, ARM |
| open pose | `$R open` | yes, ARM |
| policy dry-run stream | `$R replay --csv results/dry_run_joint_stream.csv --dt-s 0.01` | yes, ARM, verified only |

Raw angle: **1000 = open, 0 = closed** (manual). Jog in small steps first (1000 → 900 → 800 …).
For each joint, record the direction and the physical limits, then update `raw_at_lower_rad` /
`raw_at_upper_rad` / `raw_min` / `raw_max`. Pay particular attention to **thumb_rotation**, whose
direction is assumed, not measured. Only after that, set `hardware_verified: true`.

Hardware DOF order on the bus is `little, ring, middle, index, thumb_bend, thumb_rotation`. The
package order `thumb_joint1 (opposition), thumb_joint2 (flexion), index, middle, ring, pinky`
is mapped in `joint_to_hw`.

Add `--fake` to any command to run it against the simulated hand.

## ROS 2

```bash
ros2 launch inspire_rh56e2_ros hand.launch.py                       # real hand on /dev/ttyUSB0
ros2 launch inspire_rh56e2_ros hand.launch.py fake:=true allow_unverified:=true rviz:=true   # demo

ros2 service call /rh56e2/arm std_srvs/srv/SetBool "{data: true}"
ros2 topic pub -r 50 /rh56e2/joint_command sensor_msgs/msg/JointState \
  "{name: [thumb_joint1,thumb_joint2,index_joint,middle_joint,ring_joint,pinky_joint], position: [0.3,0.3,1.0,1.0,1.0,1.0]}"
ros2 service call /rh56e2/open std_srvs/srv/Trigger
ros2 service call /rh56e2/arm std_srvs/srv/SetBool "{data: false}"
```

| interface | type | |
|---|---|---|
| `/joint_states` | JointState pub | package joint names, rad; effort = fingertip force (N) |
| `/rh56e2/urdf_joint_states` | JointState pub | same values, INSPIRE URDF names (feeds RViz) |
| `/diagnostics` | DiagnosticArray pub | armed, errors, temperatures, link stats |
| `/rh56e2/joint_command` | JointState sub | targets in rad; ignored when disarmed or older than `cmd_timeout_s` (0.2 s) |
| `/rh56e2/armed` | Bool pub | armed state, every tick |
| `/rh56e2/arm` `/hold` `/open` `/clear_errors` | services | |

The RViz model is the **right**-hand URDF from `INSPIRE/assets`, used for visualisation only. Your
hand is a left hand.

## Live sliders (real hand + RViz)

Mac: `python3 REAL_WORLD/host_setup/mac_serial_bridge.py`
VM:  `REAL_WORLD/host_setup/start_hand_gui.sh`

This opens the **RH56E2 live control** panel and RViz, with the hand **disarmed**.
- **While disarmed**, the sliders follow the hand.
- **ARM** snaps the sliders to the current pose. From then on, they stream commands at 15 Hz.
- **OPEN** sends all sliders to 0. **HOLD here** stops the hand where it is.
- **DISARM**, the **Esc** key and **closing the window** all hold the current pose, then disarm.

The sliders are capped at `MAX_CLOSURE` (default 0.7 = 70 % closed). The run uses
`config/rh56e2_first_motion.json`: SPEED_SET 200, FORCE_SET 500 g, 250 raw/s software rate limit.
For a different cap, run `MAX_CLOSURE=0.9 start_hand_gui.sh`. Commissioning-wise, joint directions
are verified (2026-11-27) but limits are not, so `allow_unverified:=true` is still in use.

The CLI cannot run while the node is up, because the port is locked. Stop the launcher first (Ctrl-C).

## Tactile grasp mode

Mac: `python3 REAL_WORLD/host_setup/mac_serial_bridge.py`
VM:  `REAL_WORLD/host_setup/start_grasp_mode.sh`

This opens the **RH56E2 grasp mode** panel and RViz, with the hand disarmed. Press **ARM** and the
hand goes through these steps:
1. It opens to the ready pose and zeroes the tactile sensors. Don't touch it during this step.
2. It waits for a palm touch.
3. On palm contact, it closes. The thumb first rotates into opposition. Each finger then stops
   (holds its current angle) as soon as its own tactile patch detects the object.
4. It holds. **RELEASE** opens the hand, and grasp mode re-arms once the palm has been clear for 1 s.

Code: `inspire_rh56e2_driver/grasp.py` (state machine), `ros2/.../grasp_node.py`, `grasp_gui.py`.
Settings: `config/rh56e2_grasp.json`.
- **Ready pose and limits:** `ready_raw`, `closed_raw`, `grasp_thumb_rotation_raw`.
- **Closing speed:** `step_raw` per cycle.
- **Force limits:** actuator `force_set` of 300 g, plus the software `force_backstop_g`.
- **Contact thresholds:** `palm_contact` and `finger_contact`.

**Tuning the thresholds:** run `~/inspire_venv/bin/rh56e2 tactile` (read-only) and press the
palm and fingers to see the real values. With no touch, the noise is ≤3 counts.

**Speed:** the hand can read only about 3 full tactile scans per second over 115200 baud. So in
CLOSING, a finger advances at most `step_raw` (40) between two reads of its own tactile.

## Tests

```bash
cd REAL_WORLD/inspire_rh56e2_driver && ~/inspire_venv/bin/python -m pytest -q tests
```

## Not yet verified on the real hand

The frames and registers follow the manual. Everything was tested against the simulator, **not
the physical hand**. Before the first live command, confirm with `read`/`monitor`:
- the hand answers at 115200 baud and ID 1;
- the firmware uses this (non-Modbus) protocol;
- the angle values change in the expected direction when you move a finger by hand while it is unpowered.
