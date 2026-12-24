# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MyoSuite rules that the port once missed. scripts/validation compares all environments."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

from myosuite_reaf import EnvConfig, make_env, make_reaf_env


def test_walking_ground_is_flat() -> None:
    model = make_env("myoLegWalk-v0").mj_model
    assert model.geom("floor").pos[2] == 0.0
    ground = (model.geom_bodyid == 0) & (model.geom_contype > 0)
    names = {model.geom(int(g)).name for g in np.flatnonzero(ground)}
    assert names == {"floor", "terrain"}  # no pedestal


def test_fatigue_rates_depend_on_the_muscle() -> None:
    state = make_env("myoFatiLegWalk-v0").pipeline.fatigue_state
    assert torch.unique(state._F).numel() > 1


def test_sarcopenia_scales_the_passive_force() -> None:
    healthy = make_env("myoElbowPose1D6MFixed-v0").mj_model
    weak = make_env("myoSarcElbowPose1D6MFixed-v0").mj_model
    passive = healthy.actuator_biastype == mujoco.mjtBias.mjBIAS_MUSCLE
    assert passive.any()
    np.testing.assert_allclose(
        weak.actuator_biasprm[passive, 2], 0.5 * healthy.actuator_biasprm[passive, 2]
    )


def test_payload_inertia_follows_the_mass() -> None:
    env = make_env("myoElbowPose1D6MExoRandom-v0")
    env.reset(options={"reset_override": {"carry_weight": 2.0}})
    body = env.mj_model.body("carry_weight")
    np.testing.assert_allclose(body.inertia, 0.4 * 2.0 * 0.06**2, rtol=1e-6)


@pytest.mark.parametrize(
    "env_id", ["myoFingerPoseFixed-v0", "myoHandReachFixed-v0", "myoLegWalk-v0"]
)
def test_failed_simulation_ends_the_episode(env_id: str) -> None:
    env = make_env(env_id)
    env.reset(seed=0)
    env.reaf_env.device_layer.sim.data.qvel[:, 0] = 1e11
    _, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert terminated and not truncated
    assert reward <= 0.0 and not info["solved"]
    env.reset()
    assert not env.step(env.action_space.sample())[2]


@pytest.mark.cuda
def test_failed_world_does_not_affect_other_worlds() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    config = EnvConfig(impl="warp", num_envs=2, device="cuda:0", seed=0)
    env = make_reaf_env("myoFingerPoseFixed-v0", config=config)
    env.reset()
    env.device_layer.sim.data.qvel[0] = float("nan")
    actions = torch.zeros((2, 5), device="cuda:0")
    timestep = env.step({"actions": actions})
    assert timestep.discount.tolist() == [0.0, 1.0]
    assert float(timestep.reward["reward"][0]) <= 0.0
