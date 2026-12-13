# Step 8 feedback fix

## What changed and why

The fix changes **which commands CEM-MPC and the full stack are allowed to send**. Both still use joint feedback to calculate their next move. Each proposed command now has to move the joint toward its current waypoint without overshooting it.

Take **Point**. The index finger starts extended and should stay almost still as the other fingers curl. In the original full-stack trial, the controller sent index targets of **4.8°, 6.1°, 1.0°, 0.6°, then 9.8°**. The physical finger followed those changing targets and moved back and forth. Direct control kept sending the same waypoint, so the index stayed steady.

We saw similar command reversals in MuJoCo at the intended 50 ms update interval. That gave us a specific problem to fix in the commands themselves.

For **every joint**, we use the **last target sent** and the **current waypoint** as the two ends of an allowed range. We clamp the controller’s proposal to that range.

Suppose the last command was **25°** and the waypoint is **40°**.

| Controller proposes | Command sent | Why |
| ---: | ---: | --- |
| 19° | 25° | Hold the previous target instead of stepping backward |
| 32° | 32° | Move toward the waypoint |
| 47° | 40° | Stop at the waypoint |

The same rule works when the angle needs to decrease. If the last command and waypoint are both **2.6°**, the joint keeps that target while the other fingers move. A new waypoint can change the direction. In the full stack, the **clearance filter runs after this limit**, so it can still override a command for safety. [Controller code](../../step_7/compare_three_controllers.py)

Both controllers passed all **12 gestures**. Counting direction reversals of **1° or more** across all six joints, measured reversals fell from **53 to 1** for CEM-MPC and from **268 to 0** for the full stack. Neither controller sent another reversal of that size. The one remaining measured reversal was in the thumb during Thumbs Up while its target held steady. [Before-and-after plot](reversal_comparison.png) · [Updated Point replay](gesture_05_point/comparison/physical.png)

## The idea in plain language

Imagine a finger is supposed to close. The controller kept telling it **“close a little, open a little, close again”** while it was still moving. The finger tried to follow every instruction, so it shook.

I changed the rule. While the gesture calls for closing, the controller can tell the finger to **close farther or hold its current target**. It tells the finger to open when the gesture plan calls for opening. The same rule applies to each finger separately.

## When a gesture needs to reverse direction

It can still move back and forth when the gesture calls for it. For example, a wave can use **open → half-close → open**. The finger closes toward the first waypoint, then reverses when the next waypoint tells it to open.

The rule applies **one waypoint at a time**. It prevents back-and-forth corrections while the finger is still trying to reach the same waypoint.

## Command delay in these runs

The Step 8 feedback fix uses the original Step 2 servo model, which applies each target immediately in its predictions. The fitted **85.9 ms command delay** was used in the separate **Step 9 delay-aware CEM-MPC** Thumbs Up trial. The Step 8 results above measure the effect of bounding commands toward their waypoints. [Step 9 physical comparison](../../step_9_find_common_delay/runs/physical_20261210_002026_868951/summary.json)
