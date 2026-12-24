# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run policies on the CPU from given start states. Runs in the environment of the evaluator."""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from settings import EPISODES, EVALUATORS, QVEL_NOISE, START_SEED, TASKS

# The validation adapters give both packages the same reset and step interface.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "validation"))
from worker import MyoSuiteSide, ReafSide, _start_of  # noqa: E402

FIELDS = ("episode", "return", "success", "solved_share", "steps", "terminated")


def make_starts(side: MyoSuiteSide, env_id: str, episodes: int) -> list[dict]:
    """Draw start states from MyoSuite, with velocity noise in tasks with a fixed start."""
    from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

    couplings = JointCouplings.from_model(side.model)
    rng = np.random.default_rng(START_SEED)
    first = TASKS[env_id].perturb_from_dof
    starts = []
    for i in range(episodes):
        start = _start_of(side, START_SEED + i)
        if first is not None:
            start["qvel"][first:] += rng.normal(0.0, QVEL_NOISE, start["qvel"].size - first)
            # Coupled joints (knees) must follow the joints that drive them.
            project_joint_couplings(couplings, start["qpos"], start["qvel"])
        start["obs"] = side.reset(seed=start["seed"], start=start)
        starts.append(start)
    return starts


@torch.inference_mode()
def run_episode(side, policy, start: dict) -> dict:
    """One episode with the mean action."""
    obs = side.reset(seed=start["seed"], start=start)
    if not np.allclose(obs, start["obs"], rtol=0.0, atol=1e-4):
        raise RuntimeError(f"Start states differ by {np.abs(obs - start['obs']).max():.2g}.")
    total, solved = 0.0, []
    while True:
        action = policy(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()
        step = side.step(action)
        obs = step["obs"]
        total += float(step["reward"])
        solved.append(bool(step["solved"]))
        if step["terminated"] or step["truncated"]:
            break
    return {
        "return": total,
        "success": int(solved[-1]),
        "solved_share": float(np.mean(solved)),
        "steps": len(solved),
        "terminated": int(bool(step["terminated"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", choices=EVALUATORS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--starts", type=Path, required=True)
    parser.add_argument("--make-starts", type=int, nargs="?", const=EPISODES)
    parser.add_argument("--pairs", type=Path, nargs="*", default=[], help="POLICY CSV ...")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)

    side = (ReafSide if args.evaluator == "reaf" else MyoSuiteSide)(args.task)
    if args.make_starts:
        starts = make_starts(side, args.task, args.make_starts)
        args.starts.parent.mkdir(parents=True, exist_ok=True)
        args.starts.write_bytes(pickle.dumps(starts))
    starts = pickle.loads(args.starts.read_bytes())
    for policy_path, out in zip(args.pairs[::2], args.pairs[1::2], strict=True):
        policy = torch.jit.load(str(policy_path)).eval()
        rows = [{"episode": i} | run_episode(side, policy, s) for i, s in enumerate(starts)]
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".tmp")
        with partial.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        partial.replace(out)
    side.close()


if __name__ == "__main__":
    main()
