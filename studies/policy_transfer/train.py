# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Train one policy with RSL-RL in one simulator. Runs in the environment of that simulator."""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner
from settings import NUM_ENVS, SIMULATORS, TASKS, ppo_config

PACKAGES = ("mujoco", "mujoco-warp", "warp-lang", "myo-sim", "rsl-rl-lib", "torch")
PACKAGES += ("reaf-sim", "playground", "myosuite-reaf", "mjlab", "myosuite")


def make_vec_env(simulator: str, env_id: str, num_envs: int, seed: int, device: str):
    """Return the simulator's RSL-RL environment and the name of its observation group."""
    if simulator == "reaf":
        from myosuite_reaf import EnvConfig, ensure_windows_fcntl_shim, make_reaf_env

        ensure_windows_fcntl_shim()
        from mujoco_playground._src.rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper

        config = EnvConfig(impl="warp", num_envs=num_envs, device=device, seed=seed)
        return RslRlVecEnvWrapper(make_reaf_env(env_id, config)), "policy"

    import myosuite
    from mjlab.rl import RslRlVecEnvWrapper

    env = myosuite.make_env(env_id, backend="mjlab", num_envs=num_envs, device=device, seed=seed)
    return RslRlVecEnvWrapper(env), "actor"


@torch.inference_mode()
def first_episode_returns(env, policy) -> list[float]:
    """Return of the first episode in every world with the mean action."""
    obs, _ = env.reset()
    total = torch.zeros(env.num_envs, device=env.device)
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(int(env.max_episode_length)):
        obs, reward, done, _ = env.step(policy(obs))
        total += reward * active
        active &= ~done.bool()
        if not active.any():
            break
    return total.cpu().tolist()


def package_versions() -> dict[str, str]:
    """Versions of the packages that can influence the result."""
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", choices=SIMULATORS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, help="Only for tests and time estimates.")
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    task = TASKS[args.task]
    iterations = args.iterations or task.iterations
    env, group = make_vec_env(args.simulator, args.task, args.num_envs, args.seed, args.device)
    torch.manual_seed(args.seed)  # after the simulators set their own seeds
    config = ppo_config(task, group) | {"seed": args.seed}
    runner = OnPolicyRunner(env, config, log_dir=str(args.out), device=args.device)
    runner.export_policy_to_jit(str(args.out), "untrained.pt")
    start = time.perf_counter()
    runner.learn(iterations, init_at_random_ep_len=True)
    seconds = time.perf_counter() - start
    runner.export_policy_to_jit(str(args.out), "final.pt")
    meta = {
        "simulator": args.simulator,
        "task": args.task,
        "seed": args.seed,
        "iterations": iterations,
        "num_envs": args.num_envs,
        "train_seconds": seconds,
        "gpu_returns": first_episode_returns(env, runner.get_inference_policy(args.device)),
        "versions": package_versions(),
    }
    env.close()
    # Written last, so its presence marks a complete run.
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
