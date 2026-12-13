from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import leap_right_tac3d_proprio_env_cfg, leap_right_tac3d_recover_env_cfg, leap_right_tactile_env_cfg
from .rl_cfg import leap_right_tac3d_proprio_ppo_cfg, leap_right_tactile_ppo_cfg

# Right LEAP hand with Tac3D-DL1 fingertips, 6 cm cube, the measured gear servo and the driver's joint ranges: a blind
# (joints + touch) yaw-rotation policy that also brings the cube back to the palm's centre (env_cfgs.py).
register_mjlab_task(
  task_id="Mjlab-Leap-Right-Tac3D-HandCube-Rotate",
  env_cfg=leap_right_tactile_env_cfg(),
  play_env_cfg=leap_right_tactile_env_cfg(play=True),
  rl_cfg=leap_right_tactile_ppo_cfg(),
)

# The same task with a 6x larger bonus for pads in contact (pads_in_contact weight 0.6 instead of 0.1): the policy
# is pushed to keep more pads on the cube, which gives the blind policy (and the cube-state estimator) more touch.
register_mjlab_task(
  task_id="Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Contact06",
  env_cfg=leap_right_tactile_env_cfg(contact_weight=0.6),
  play_env_cfg=leap_right_tactile_env_cfg(play=True, contact_weight=0.6),
  rl_cfg=replace(leap_right_tactile_ppo_cfg(), experiment_name="leap_right_tactile_cube_rotate_contact06"),
)

# Contact 0.6, retuned to bring a drifting cube back to HOME (stronger pull, a reward for approaching HOME, the
# contact bonus gated near HOME, wider displaced starts and kicks, encoder offsets); fine-tuned from the Contact06
# checkpoint (env_cfgs.py: leap_right_tac3d_recover_env_cfg).
register_mjlab_task(
  task_id="Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Recover",
  env_cfg=leap_right_tac3d_recover_env_cfg(),
  play_env_cfg=leap_right_tac3d_recover_env_cfg(play=True),
  rl_cfg=replace(leap_right_tactile_ppo_cfg(), experiment_name="leap_right_tactile_cube_rotate_recover"),
)

# The authors' joints-only left-hand yaw recipe (their deployed ppo_gear_yaw.pt), mirrored onto this right hand with
# its Tac3D fingertips and the 6 cm cube: the blind baseline to compare the tactile policies with (env_cfgs.py).
register_mjlab_task(
  task_id="Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Proprio",
  env_cfg=leap_right_tac3d_proprio_env_cfg(),
  play_env_cfg=leap_right_tac3d_proprio_env_cfg(play=True),
  rl_cfg=leap_right_tac3d_proprio_ppo_cfg(),
)
