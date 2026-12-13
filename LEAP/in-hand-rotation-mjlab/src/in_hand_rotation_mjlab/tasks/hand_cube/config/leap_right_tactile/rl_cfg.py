from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def leap_right_tactile_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """The yaw task's PPO (``leap_right/rl_cfg.py``) for the blind tactile policy."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 512, 256),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.7, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 512, 256), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.003,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="leap_right_tactile_cube_rotate",
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=32,
    max_iterations=4000,
    clip_actions=1.0,
  )


def leap_right_tac3d_proprio_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """The authors' left-hand yaw PPO (``leap_left_custom_hand_cube_rotate_gear_ppo_cfg``: action std bounded to
  0.05-1.0), 3000 iterations like their released ppo_gear_yaw.pt (iteration 2999)."""
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_left_custom.rl_cfg import (
    leap_left_custom_hand_cube_rotate_gear_ppo_cfg,
  )

  cfg = leap_left_custom_hand_cube_rotate_gear_ppo_cfg()
  cfg.experiment_name = "leap_right_tac3d_proprio"
  cfg.max_iterations = 3000
  return cfg
