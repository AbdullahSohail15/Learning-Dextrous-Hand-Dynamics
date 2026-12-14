#!/bin/bash
# Run INSIDE the VM: stop every demo GUI / RViz / state publisher started by the start_*.sh scripts (the hand holds its pose).
PATS="gesture_bench_gui teleop_asmagic start_teleop model_lab_gui start_model_lab gesture_gui.py r04_grasp_gui grasp_gui slider_gui start_gesture start_grasp start_hand rviz2 robot_state_publisher static_transform_publisher r02_explore_real r02b_test_real gesture_bench_headless"
for pat in $PATS; do pkill -f "$pat" 2>/dev/null; done
sleep 2
for pat in $PATS; do pkill -9 -f "$pat" 2>/dev/null; done      # rclpy GUIs can ignore SIGTERM
echo "stopped demo processes in the VM"
