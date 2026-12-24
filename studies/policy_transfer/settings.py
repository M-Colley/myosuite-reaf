# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tasks, seeds and training settings of the policy transfer study (see PROTOCOL.md)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    """Training budget and evaluation settings of one environment."""

    iterations: int
    steps_per_env: int = 24
    gamma: float = 0.97
    perturb_from_dof: int | None = None  # first perturbed velocity, for tasks with a fixed start


TASKS = {
    "myoElbowPose1D6MRandom-v0": Task(200),
    "myoFingerPoseRandom-v0": Task(500),
    "myoHandReachRandom-v0": Task(2000),
    "myoArmReachRandom-v0": Task(3000),
    "myoTorsoPoseFixed-v0": Task(300, perturb_from_dof=0),
    "myoLegWalk-v0": Task(3000, steps_per_env=48, gamma=0.99, perturb_from_dof=6),
}
SIMULATORS = ("reaf", "myosuite")
EVALUATORS = ("reaf", "myosuite", "myosuite_mj4")
SEEDS = (1, 2, 3, 4, 5)
NUM_ENVS = 2048
EPISODES = 100
START_SEED = 7_000_000  # far from the training seeds
QVEL_NOISE = 0.05  # rad/s, standard deviation


def ppo_config(task: Task, obs_group: str) -> dict:
    """RSL-RL runner settings, identical for both simulators.

    The values are MyoSuite's own (``myo_ppo_runner_cfg`` and ``leg_walk_ppo_runner_cfg``). The
    action noise uses RSL-RL's Gaussian with the same limits, because MyoSuite's variant is not
    available in the ``myosuite-reaf`` environment.
    """
    network = {"class_name": "MLPModel", "activation": "elu", "obs_normalization": True}
    noise = {
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
        "std_range": (0.05, 1.0),
    }
    return {
        "class_name": "OnPolicyRunner",
        "num_steps_per_env": task.steps_per_env,
        "obs_groups": {"actor": [obs_group], "critic": [obs_group]},
        "save_interval": 1000,
        "logger": "tensorboard",
        "actor": network | {"hidden_dims": (128,) * 4, "distribution_cfg": noise},
        "critic": network | {"hidden_dims": (256,) * 4, "distribution_cfg": None},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 8,
            "num_mini_batches": 8,
            "learning_rate": 3e-4,
            "schedule": "adaptive",
            "gamma": task.gamma,
            "lam": 0.95,
            "entropy_coef": 0.001,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.3,
        },
    }
