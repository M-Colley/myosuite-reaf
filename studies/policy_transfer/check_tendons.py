# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare tendon lengths of MuJoCo and MuJoCo Warp in random poses of the study tasks."""

from __future__ import annotations

import argparse
from importlib.metadata import version

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from settings import SIMULATORS, TASKS

POSES = 512
LIMIT = 1e-4  # m


def load_model(simulator: str, env_id: str) -> mujoco.MjModel:
    """Compiled model of the CPU environment."""
    if simulator == "reaf":
        from myosuite_reaf import make_env

        return make_env(env_id, impl="cpp", seed=0).mj_model
    import myosuite

    return myosuite.make_env(env_id).unwrapped.model


def length_errors(model: mujoco.MjModel) -> np.ndarray:
    """Absolute length difference per pose and tendon."""
    joints = model.jnt_type >= int(mujoco.mjtJoint.mjJNT_SLIDE)
    low, high = model.jnt_range[joints].T
    poses = np.tile(model.qpos0, (POSES, 1))
    poses[:, model.jnt_qposadr[joints]] = np.random.default_rng(0).uniform(
        low, high, (POSES, joints.sum())
    )
    data = mujoco.MjData(model)
    expected = []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        expected.append(data.ten_length.copy())
    warp_model, warp_data = mjw.put_model(model), mjw.make_data(model, nworld=POSES)
    wp.copy(warp_data.qpos, wp.array(poses.astype(np.float32), dtype=wp.float32))
    for stage in (mjw.kinematics, mjw.com_pos, mjw.tendon):
        stage(warp_model, warp_data)
    return np.abs(warp_data.ten_length.numpy() - np.array(expected))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", choices=SIMULATORS, required=True)
    args = parser.parse_args()
    print("mujoco-warp", version("mujoco-warp"))
    for env_id in TASKS:
        error = length_errors(load_model(args.simulator, env_id))
        share = (error.max(axis=1) > LIMIT).mean()
        print(f"{env_id}: largest error {error.max() * 1e3:.4f} mm, {share:.1%} of poses > 0.1 mm")


if __name__ == "__main__":
    main()
