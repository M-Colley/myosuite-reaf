# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End an episode whose simulation failed, with MyoSuite's scoring of that step.

MyoSuite terminates the episode, caps the reward at 0 and clears ``solved``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from reaf.simulation.torch import TerminationResult, flat_scene
from reaf.simulation.torch._src.common.functional_reward import FunctionalRewardProvider

_DIVERGED = "kinematics/diverged"


class CappedRewardProvider(FunctionalRewardProvider):
    """Weighted reward sum, at most 0 in worlds whose simulation failed."""

    def __init__(
        self, terms: Mapping[str, flat_scene.Reward], nworld: int = 1, xpu_device: str = "cpu"
    ) -> None:
        del nworld, xpu_device  # passed by the reaf-sim builder, not needed here
        super().__init__(name="rewards", terms=terms, required_keys=[])

    def compute_reward(self, required_features: Mapping[str, torch.Tensor]) -> Any:
        out = super().compute_reward(required_features)
        diverged = required_features[_DIVERGED] > 0.5
        out["reward"] = torch.where(diverged, out["reward"].clamp(max=0.0), out["reward"])
        return out


def _term_diverged(features: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.where(
        features[_DIVERGED] > 0.5,
        int(TerminationResult.TERMINATE),
        int(TerminationResult.DO_NOT_TERMINATE),
    )


def _unless_diverged(
    features: Mapping[str, torch.Tensor], *, term: flat_scene.Metric
) -> torch.Tensor:
    return torch.where(features[_DIVERGED] > 0.5, 0.0, term.func(features, **term.params))


def guarded_task_layer(
    *,
    rewards: Mapping[str, flat_scene.Reward],
    metrics: Mapping[str, flat_scene.Metric],
    terminations: Mapping[str, flat_scene.Term],
    **kwargs: Any,
) -> flat_scene.TaskLayer:
    """Build a ``TaskLayer`` that handles failed simulations.

    Needs the ``diverged`` measurement of a ``KinematicsDevice`` named ``kinematics``.
    """
    solved = flat_scene.Metric(_unless_diverged, term=metrics["solved"])
    return flat_scene.TaskLayer(
        reward_provider=flat_scene.Component(CappedRewardProvider, terms=dict(rewards)),
        metrics={**metrics, "solved": solved},
        terminations={**terminations, "diverged": flat_scene.Term(_term_diverged)},
        **kwargs,
    )
