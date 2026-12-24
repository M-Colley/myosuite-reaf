# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the study code. The MyoSuite side needs its own environment (see README.md)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from settings import TASKS  # noqa: E402

from myosuite_reaf.tasks.registry import get_registered_task  # noqa: E402


@pytest.mark.parametrize("env_id", TASKS)
def test_tasks_exist(env_id: str) -> None:
    assert get_registered_task(env_id).max_episode_steps >= TASKS[env_id].steps_per_env


def test_training_and_evaluation_run_on_the_cpu(tmp_path: Path) -> None:
    """One PPO iteration, then an episode of the exported policy from a given start state."""
    import torch

    env_id = "myoElbowPose1D6MRandom-v0"
    command = [sys.executable, str(HERE / "train.py"), "--simulator", "reaf", "--task", env_id]
    command += ["--seed", "1", "--out", str(tmp_path), "--iterations", "1", "--num-envs", "4"]
    subprocess.run([*command, "--device", "cpu"], check=True)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["gpu_returns"]) == 4 and np.isfinite(meta["gpu_returns"]).all()

    from evaluate import ReafSide, run_episode

    side = ReafSide(env_id)
    start = {"seed": 1, "qpos": np.array([0.5]), "qvel": np.zeros(1), "target": np.array([1.0])}
    start["weight"] = None
    start["obs"] = side.reset(seed=1, start=start)
    policy = torch.jit.load(str(tmp_path / "final.pt"))
    first, second = (run_episode(side, policy, start) for _ in range(2))
    assert first == second and first["steps"] == 100
    side.close()
