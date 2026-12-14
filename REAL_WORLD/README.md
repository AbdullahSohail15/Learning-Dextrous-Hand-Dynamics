# REAL_WORLD: the real Inspire RH56E2 hand

Everything needed to run the INSPIRE pipeline on the real hand. Commands for every step are in
[`../docs/real_world.md`](../docs/real_world.md).

| Folder | Contents |
|---|---|
| [`host_setup/`](host_setup) | Lima VM recipe (Ubuntu 22.04 + ROS 2 Humble + RViz on an Apple Silicon Mac), one-time VM bootstrap, Mac serial bridge, VM serial link, start scripts for the gesture GUI / gesture benchmark GUI (two stacks, `--sim`) / adaptive grasp / sliders / tactile grasp, RViz configs, `vm_stop_all.sh` |
| [`inspire_rh56e2_driver/`](inspire_rh56e2_driver) | RS485 driver written from the Inspire manual (`rh56e2` CLI), safety layer, simulated RS485 hand, 28 tests, ROS 2 package `inspire_rh56e2_ros`, configs |

The learning, control and grasp code that uses the driver lives in `../INSPIRE/inspire_dynamics` and `../INSPIRE/scripts/real`.
