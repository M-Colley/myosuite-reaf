# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The walking task follows MyoSuite's centre of mass velocity and ``solved`` rule."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

from myosuite_reaf import make_env
from myosuite_reaf.tasks.walk import WalkFeatureProducer


def test_com_velocity_matches_mujoco_subtree_velocity() -> None:
    env = make_env("myoLegWalk-v0")
    model = env.mj_model
    qvel = np.random.default_rng(0).normal(0.0, 1.0, model.nv).astype(np.float32)
    env.reset(seed=0, options={"reset_override": {"qpos": model.key_qpos[2], "qvel": qvel}})
    sim_data = env.reaf_env.device_layer.sim.data

    data = mujoco.MjData(model)
    data.qpos[:] = sim_data.qpos[0].cpu().numpy()
    data.qvel[:] = sim_data.qvel[0].cpu().numpy()
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)

    np.testing.assert_allclose(
        env.get_obs_dict()["com_vel"], -data.subtree_linvel[0, :2], atol=1e-5
    )
    env.close()


def _producer(nworld: int = 1) -> WalkFeatureProducer:
    return WalkFeatureProducer(
        body_mass=np.ones(2),
        body_rootid=np.array([0, 1]),
        torso_id=1,
        pelvis_id=1,
        talus_l_id=1,
        talus_r_id=1,
        hip_flex_indices=(0, 0),
        hip_angle_indices=(0, 0, 0, 0),
        target_rot=np.zeros(4),
        ctrl_dt=0.25,
        nworld=nworld,
    )


@pytest.mark.parametrize("nworld", [1, 3])
def test_streak_counts_control_steps_and_restarts(nworld: int) -> None:
    producer = _producer(nworld)

    def update(step: float, on_target: float) -> float:
        streak = producer._update_streak(
            torch.full((nworld,), step), torch.full((nworld,), on_target)
        )
        assert streak.shape == (nworld,)
        return float(streak[-1])

    assert producer._solved_steps == 4  # 1 s of 0.25 s control steps
    assert update(0, 1) == 0  # the reset state does not count
    assert [update(k, 1) for k in (1, 2, 2, 3)] == [1, 2, 2, 3]  # a repeated step counts once
    assert update(4, 0) == 0  # leaving the target restarts the count
    assert update(5, 1) == 1
    assert update(40, 1) == 1  # a clock jump restarts the count
    assert update(0, 1) == 0
