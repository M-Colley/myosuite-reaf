# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the interface of every registered environment with an installed MyoSuite.

MyoSuite needs MuJoCo 3 and this package needs MuJoCo 4, so MyoSuite runs in its own
interpreter. Compared are the spaces, the episode length, the model size, the names of
actuators and joints, and the peak muscle forces. Exits 1 if an environment differs.

    python scripts/check_myosuite_interface.py --myosuite-python ../myosuite/.venv/bin/python
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# Runs in both interpreters. ``make`` returns the environment and its MuJoCo model.
_DESCRIBE = """
import json, sys
def describe(env_ids, make):
    out = {}
    for env_id in env_ids:
        env, model, steps = make(env_id)
        out[env_id] = {
            "observation": list(env.observation_space.shape),
            "action": list(env.action_space.shape),
            "action_low": float(env.action_space.low.min()),
            "action_high": float(env.action_space.high.max()),
            "episode_steps": steps,
            "nq_nv_nu_na": [int(model.nq), int(model.nv), int(model.nu), int(model.na)],
            "actuators": [model.actuator(i).name for i in range(model.nu)],
            "joints": [model.joint(i).name for i in range(model.njnt)],
            "peak_force": model.actuator_gainprm[:, 2].tolist(),
        }
        env.close()
    return out
"""

_MYOSUITE_WORKER = (
    _DESCRIBE
    + """
import gymnasium, myosuite
from importlib.metadata import version
def make(env_id):
    env = myosuite.make_env(env_id)
    env.reset(seed=0)
    return env, env.unwrapped.model, gymnasium.spec(env_id).max_episode_steps
result = {"version": version("myosuite"), "envs": describe(json.load(sys.stdin), make)}
print("RESULT" + json.dumps(result))
"""
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--myosuite-python", type=Path, required=True)
    args = parser.parse_args()

    from myosuite_reaf import make_env
    from myosuite_reaf.tasks.registry import list_envs

    def make(env_id: str):
        env = make_env(env_id)
        env.reset(seed=0)
        return env, env.mj_model, env.max_episode_steps

    env_ids = list(list_envs())
    proc = subprocess.run(
        [str(args.myosuite_python), "-c", _MYOSUITE_WORKER],
        input=json.dumps(env_ids),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT"))
    reference = json.loads(line.removeprefix("RESULT"))
    namespace: dict = {}
    exec(_DESCRIBE, namespace)  # the same description code as in the MyoSuite interpreter
    actual = namespace["describe"](env_ids, make)

    failed = 0
    for env_id in env_ids:
        ours, theirs = actual[env_id], reference["envs"][env_id]
        forces = ours.pop("peak_force"), theirs.pop("peak_force")
        differs = [key for key in ours if ours[key] != theirs[key]]
        if len(forces[0]) != len(forces[1]) or not np.allclose(*forces):
            differs.append("peak_force")
        if differs:
            failed += 1
            print(f"{env_id}: {', '.join(differs)}")
    print(f"MyoSuite {reference['version']}: {len(env_ids) - failed} of {len(env_ids)} match")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
