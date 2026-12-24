# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate or replay validation episodes in one interpreter (see docs/VALIDATION_PROTOCOL.md).

Runs in MyoSuite environments and in the ``myosuite-reaf`` environment, so it imports
only numpy and mujoco at module level. ``run.py`` starts it.
"""

from __future__ import annotations

import argparse
import contextlib
import pickle
import warnings
import zlib
from pathlib import Path

import numpy as np

SEED = 20261224
N_PROBES, PROBE_STEPS = 40, 4
DIVERGING_QVEL = 1e11


class MyoSuiteSide:
    """MyoSuite CPU environment."""

    def __init__(self, env_id: str) -> None:
        import myosuite

        self.env = myosuite.make_env(env_id)
        self.env.reset(seed=0)
        self.host = self.env.unwrapped
        self.model, self.data = self.host.model, self.host.data
        self.fatigue = None
        with contextlib.suppress(AttributeError):
            self.fatigue = self.env.get_wrapper_attr("muscle_fatigue")

    @property
    def weights(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.host.rwd_keys_wt.items()}

    @property
    def horizon(self) -> int:
        return int(self.env.spec.max_episode_steps)

    @property
    def pose_dim(self) -> int:
        return len(self.host.target_jnt_value)

    def random_fatigue(self) -> None:
        self.env.get_wrapper_attr("set_fatigue_reset_random")(True)

    def reset(self, seed: int | None = None, start: dict | None = None) -> np.ndarray:
        obs, _ = self.env.reset(seed=seed)
        if start is None:
            return obs
        import mujoco

        if start["target"] is not None:
            self.set_target(start["target"])
        if start["weight"] is not None:
            bid = self.model.body("carry_weight").id
            assert np.isclose(self.model.body_mass[bid], start["weight"])  # same seed
        self.data.qpos[:], self.data.qvel[:] = start["qpos"], start["qvel"]
        mujoco.mj_forward(self.model, self.data)
        return self.host._obs_dict_to_vec(self.host.get_obs_dict(self.host._accessor))

    def get_target(self) -> np.ndarray | None:
        if hasattr(self.host, "target_sids") and hasattr(self.host, "target_reach_range"):
            return self.model.site_pos[self.host.target_sids].copy()
        if getattr(self.host, "target_jnt_value", None) is not None:
            return np.array(self.host.target_jnt_value, dtype=float)
        return None

    def set_target(self, target: np.ndarray) -> None:
        if hasattr(self.host, "target_reach_range"):
            self.model.site_pos[self.host.target_sids] = target
        else:
            self.host.target_jnt_value = np.array(target, dtype=float)

    def get_state(self) -> dict[str, np.ndarray]:
        d = self.data
        return {k: getattr(d, k).copy() for k in ("qpos", "qvel", "act", "qacc_warmstart")}

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        for key, value in state.items():
            getattr(self.data, key)[:] = value

    def step(self, action: np.ndarray) -> dict:
        obs, reward, terminated, truncated, info = self.env.step(action)
        terms = {k: float(np.asarray(v).item()) for k, v in info["rwd_dict"].items()}
        return {
            "obs": np.array(obs),
            "reward": float(reward),
            "terms": terms,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "solved": bool(terms["solved"]),
            "ctrl": self.data.ctrl.copy(),
        }

    def override_ctrl(self, ctrl: np.ndarray) -> None:
        """Run the next step with the given controls instead of the computed ones."""
        original = type(self.host)._apply_action

        def apply(action: np.ndarray) -> None:
            original(self.host, action)  # still advances the fatigue state
            self.data.ctrl[:] = ctrl

        self.host._apply_action = apply

    def fatigue_state(self) -> np.ndarray:
        f = self.fatigue
        return np.zeros((3, 0)) if f is None else np.stack([f.MA, f.MR, f.MF]).copy()

    def carry_weight(self) -> np.ndarray:
        return _carry_weight(self.model, self.model.body_mass, self.model.geom_size)

    def close(self) -> None:
        self.env.close()


class ReafSide:
    """``myosuite-reaf`` environment on the MuJoCo C++ backend."""

    def __init__(self, env_id: str) -> None:
        import torch

        from myosuite_reaf import make_env

        self.torch = torch
        self.env = make_env(env_id, impl="cpp", seed=0)
        self.env.reset(seed=0)
        self.sim = self.env.reaf_env.device_layer.sim
        self.model = self.env.mj_model
        self.pipeline = self.env.pipeline
        self.task = "Pose" if "Pose" in env_id else "Reach" if "Reach" in env_id else "Walk"
        self.resetter = next(
            r for r in self.env._leaf_resetters if hasattr(r, "set_next_reset_override")
        )

    def random_fatigue(self) -> None:
        self.env.set_fatigue_reset_random(True)

    def _np(self, tensor) -> np.ndarray:
        return self.torch.as_tensor(tensor[:]).detach().cpu().numpy()[0].copy()

    def reset(self, seed: int | None = None, start: dict | None = None) -> np.ndarray:
        options = None
        if start is not None:
            override = {"qpos": start["qpos"], "qvel": start["qvel"]}
            if self.task != "Walk":
                key = "target_angles" if self.task == "Pose" else "target_pos"
                override[key] = start["target"]
            if start["weight"] is not None:
                override["carry_weight"] = start["weight"]
            options = {"reset_override": override}
        return self.env.reset(seed=seed, options=options)[0]

    def get_target(self) -> np.ndarray | None:
        if self.task == "Pose":
            return self.resetter._target_state._target_angles[0].numpy().astype(float).copy()
        if self.task == "Reach":
            return self._np(self.sim.model.site_pos)[self.resetter._target_sids]
        return None

    def get_state(self) -> dict[str, np.ndarray]:
        d = self.sim.data
        return {k: self._np(getattr(d, k)) for k in ("qpos", "qvel", "act")}

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        for key, value in state.items():
            if value.size:
                getattr(self.sim.data, key)[:] = self.torch.as_tensor(value)[None]

    def step(self, action: np.ndarray) -> dict:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return {
            "obs": obs,
            "reward": reward,
            "terms": info["rwd_dict"],
            "terminated": terminated,
            "truncated": truncated,
            "solved": info["solved"],
            "ctrl": self._np(self.sim.data.ctrl),
        }

    def fatigue_state(self) -> np.ndarray:
        f = self.pipeline.fatigue_state
        if f is None:
            return np.zeros((3, 0))
        return self.torch.stack([f.MA[0], f.MR[0], f.MF[0]]).numpy().astype(float).copy()

    def carry_weight(self) -> np.ndarray:
        sim_model = self.sim.model
        return _carry_weight(
            self.model, self._np(sim_model.body_mass), self._np(sim_model.geom_size)
        )

    def close(self) -> None:
        self.env.close()


def _carry_weight(model, body_mass: np.ndarray, geom_size: np.ndarray) -> np.ndarray:
    """Mass and radius of the randomised payload, empty in models without one."""
    try:
        bid = model.body("carry_weight").id
    except KeyError:
        return np.zeros(0)
    return np.array([body_mass[bid], geom_size[model.body_geomadr[bid], 0]])


def model_constants(model) -> dict[str, np.ndarray]:
    """Physical constants of a compiled model, for diagnosis."""
    skip = ("rgba", "mesh", "tex", "mat_", "bvh", "cam_", "light", "name", "hfield", "oct")
    skip += ("user", "adr", "id", "skin", "vis", "plugin", "path", "text", "flex", "tree")
    out = {}
    for key in dir(model):
        if key.startswith("_") or any(s in key for s in skip):
            continue
        value = getattr(model, key)
        if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
            out[key] = value.copy()
    for key in ("timestep", "integrator", "cone", "solver", "iterations", "tolerance", "gravity"):
        out[f"opt.{key}"] = np.array(getattr(model.opt, key))
    out["opt.flags"] = np.array([model.opt.disableflags, model.opt.enableflags])
    return out


def _run_step(side, action: np.ndarray, forced: dict | None) -> dict:
    pre = forced if forced is not None else side.get_state()
    if forced is not None:
        side.set_state(forced)
    out = side.step(action)
    return {
        "pre": pre,
        "action": action,
        "fatigue": side.fatigue_state(),
        "post": side.get_state(),
    } | out


def _start_of(side, seed: int) -> dict:
    side.reset(seed=seed)
    state, weight = side.get_state(), side.carry_weight()
    return {
        "seed": seed,
        "qpos": state["qpos"],
        "qvel": state["qvel"],
        "target": side.get_target(),
        "weight": float(weight[0]) if weight.size else None,
    }


def _random_actions(rng, low, high, steps: int, hold: bool) -> np.ndarray:
    if not hold:
        return rng.uniform(low, high, (steps, low.size)).astype(np.float32)
    span = 0.2 * (high - low)
    blocks = rng.uniform(low - span, high + span, (steps // 10 + 1, low.size))
    return np.repeat(blocks, 10, axis=0)[:steps].astype(np.float32)


def _shifted_target(side, start: dict, rng, probe: int) -> np.ndarray:
    """Target at a random distance around the success (odd probes) or failure threshold."""
    host = side.host
    if hasattr(host, "target_reach_range"):
        tips, n = side.data.site_xpos[host.tip_sids].copy(), len(host.tip_sids)
        near, far = 0.0125 * n, host.far_th * n
        origin = tips
    else:
        n = side.pose_dim
        near = host.pose_thd
        far = np.pi if type(host).__name__ == "TorsoEnvV0" else 2 * np.pi
        origin = start["qpos"][:n]
    direction = rng.normal(size=origin.shape)
    direction /= np.linalg.norm(direction)
    radius = near * rng.uniform(0.0, 2.5) if probe % 2 else far * rng.uniform(0.6, 1.4)
    return origin + radius * direction


def _walk_state(side, rng, *, on_target: bool) -> dict[str, np.ndarray]:
    model = side.model
    qpos = model.key_qpos[2].copy()
    qpos[7:] += rng.normal(0, 0.02, qpos.size - 7)
    qvel = np.zeros(model.nv)
    if on_target:
        qvel[1] = -1.2
    else:
        qpos[2] = rng.uniform(0.7, 1.05)
        yaw = rng.uniform(-np.pi / 3, np.pi / 3)
        w, x, y, z = qpos[3:7]
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        qpos[3:7] = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
    zeros = {"act": np.zeros(model.na), "qacc_warmstart": np.zeros(model.nv)}
    return {"qpos": qpos, "qvel": qvel} | zeros


def generate(env_id: str) -> dict:
    """Create all episodes with the reference setup."""
    side = MyoSuiteSide(env_id)
    rng = np.random.default_rng([SEED, zlib.crc32(env_id.encode())])
    low, high = side.env.action_space.low, side.env.action_space.high
    walk = "Walk" in env_id
    episodes = []

    def episode(kind: str, seed: int, start: dict, actions: np.ndarray, states=None) -> None:
        reset_obs = side.reset(seed=seed, start=start)
        steps = []
        for i, action in enumerate(actions):
            steps.append(_run_step(side, action, None if states is None else states[i]))
            if steps[-1]["terminated"] or steps[-1]["truncated"]:
                break
        episodes.append({"kind": kind, "start": start, "reset_obs": reset_obs, "steps": steps})

    for hold in (False, True):
        seed = 1 + int(hold)
        actions = _random_actions(rng, low, high, side.horizon, hold)
        episode("full", seed, _start_of(side, seed), actions)
    for probe in range(N_PROBES):
        seed = 100 + probe
        start = _start_of(side, seed)
        actions, states = _random_actions(rng, low, high, PROBE_STEPS, False), None
        if walk:
            states = [_walk_state(side, rng, on_target=False) for _ in range(PROBE_STEPS)]
        else:
            start["target"] = _shifted_target(side, start, rng, probe)
        episode("probe", seed, start, actions, states)
    if walk:
        gap = round(1.0 / side.host.dt) + 5  # just after the one-second success rule applies
        steps = 2 * gap + 1
        states = [_walk_state(side, rng, on_target=True) for _ in range(steps)]
        states[gap]["qvel"][1] = 0.0
        actions = _random_actions(rng, low, high, steps, False)
        episode("streak", 500, _start_of(side, 500), actions, states)
    start = _start_of(side, 600)
    diverging = side.get_state()
    diverging["qvel"][0] = DIVERGING_QVEL
    episode("diverge", 600, start, _random_actions(rng, low, high, 1, False), [diverging])
    out = {"episodes": episodes, "weights": side.weights}
    side.close()
    return out


def replay(side, reference: dict) -> dict:
    """Step the given states and actions, then the first episode without state overwrites."""
    episodes = []
    for ep in reference["episodes"]:
        reset_obs = side.reset(seed=ep["start"]["seed"], start=ep["start"])
        steps = [_run_step(side, s["action"], s["pre"]) for s in ep["steps"]]
        episodes.append({"reset_obs": reset_obs, "steps": steps})
    first = reference["episodes"][0]
    side.reset(seed=first["start"]["seed"], start=first["start"])
    side.set_state(first["steps"][0]["pre"])
    free = [_run_step(side, s["action"], None)["post"]["qpos"] for s in first["steps"]]
    return {"episodes": episodes, "free_qpos": np.array(free)}


def replay_controls(side: MyoSuiteSide, reference: dict, controls: dict) -> dict:
    """Replay with the controls recorded in another setup (rounding analysis)."""
    episodes = []
    for ep, other in zip(reference["episodes"], controls["episodes"], strict=True):
        reset_obs = side.reset(seed=ep["start"]["seed"], start=ep["start"])
        steps = []
        for s, o in zip(ep["steps"], other["steps"], strict=True):
            side.override_ctrl(o["ctrl"])
            steps.append(_run_step(side, s["action"], s["pre"]))
        episodes.append({"reset_obs": reset_obs, "steps": steps})
    return {"episodes": episodes}


def sample_resets(side, n: int) -> dict[str, np.ndarray]:
    """Stack the initial states of *n* consecutive resets."""
    rows: dict[str, list] = {}
    for i in range(n):
        side.reset(seed=SEED if i == 0 else None)
        target = side.get_target()
        row = {k: v for k, v in side.get_state().items() if k != "qacc_warmstart"}
        row["target"] = np.zeros(0) if target is None else target
        row["carry_weight"], row["fatigue"] = side.carry_weight(), side.fatigue_state()
        for key, value in row.items():
            rows.setdefault(key, []).append(np.ravel(value))
    return {k: np.array(v) for k, v in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", choices=("myosuite", "reaf"), required=True)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--controls", type=Path, help="Replay the controls of this setup.")
    parser.add_argument("--reference", type=Path, required=True, help="Folder of the episodes.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resets", type=int, default=1000)
    parser.add_argument("env_ids", nargs="+")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    if args.side == "reaf":
        import torch

        torch.set_num_threads(1)

    make = MyoSuiteSide if args.side == "myosuite" else ReafSide
    args.out.mkdir(parents=True, exist_ok=True)
    for env_id in args.env_ids:
        if args.generate:
            args.reference.mkdir(parents=True, exist_ok=True)
            (args.reference / f"{env_id}.pkl").write_bytes(pickle.dumps(generate(env_id)))
        reference = pickle.loads((args.reference / f"{env_id}.pkl").read_bytes())
        side = make(env_id)
        if args.controls:
            controls = pickle.loads((args.controls / f"{env_id}.pkl").read_bytes())
            result = replay_controls(side, reference, controls)
            side.close()
            (args.out / f"{env_id}.pkl").write_bytes(pickle.dumps(result))
            continue
        result = {"constants": model_constants(side.model)} | replay(side, reference)
        result["resets"] = sample_resets(side, args.resets)
        if "Fati" in env_id:
            side.random_fatigue()
            result["resets_random_fatigue"] = sample_resets(side, args.resets)
        side.close()
        (args.out / f"{env_id}.pkl").write_bytes(pickle.dumps(result))


if __name__ == "__main__":
    main()
