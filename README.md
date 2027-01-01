# myosuite-reaf

[![CI](https://github.com/M-Colley/myosuite-reaf/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Colley/myosuite-reaf/actions/workflows/ci.yml)

**MyoSuite musculoskeletal environments authored on Google DeepMind's [`reaf-sim`](https://github.com/google-deepmind/reaf-sim) and [`mujoco_playground`](https://github.com/google-deepmind/mujoco_playground) (PyTorch + MuJoCo 4 + MuJoCo Warp 4).**

`myosuite-reaf` is a standalone prototype and dogfooding suite that brings [MyoSuite](https://github.com/MyoHub/myosuite)'s Hill-type muscle biomechanics, physiological excitation pipeline, and cross-backend Gymnasium contract onto Google DeepMind's PyTorch Robotics Environment Authoring Framework (`reaf-sim` >= 1.0.1) and MuJoCo 4 (`mujoco` >= 4.0.1, `mujoco-warp` >= 4.0.1).

It is engineered with two goals:
1. **Stress-test `reaf-sim`, `mujoco_playground`, and MuJoCo 4** on stiff over-actuated musculoskeletal systems (up to 216 muscles, spatial cylinder/sphere tendon wrapping, polynomial `JointCouplings`, passive exosuits with multiple unnamed `<freejoint/>`s and `<weld>` constraints, and stateful 3-compartment muscle fatigue). See [`DOGFOODING_REPORT.md`](DOGFOODING_REPORT.md) for all **14 empirical upstream findings** and proposed patches.
2. **Prototype a unified CPU + GPU backend (`myosuite/envs/myo/backends/reaf/`)** for direct integration into MyoSuite once MyoSuite migrates its dependency floor from MuJoCo 3.x to MuJoCo 4.x.

---

## Architecture

Unlike split NumPy-CPU / PyTorch-GPU architectures, `myosuite-reaf` authors each anatomical model, observation, reward, termination, and muscle excitation stage **once** in PyTorch over `reaf.simulation.torch`:

```mermaid
flowchart LR
    subgraph Sim["Simulator (MuJoCo 4.0.1)"]
        CPP["Impl.CPP (CPU C++ MjData)"]
        WARP["Impl.WARP (GPU MuJoCo Warp)"]
    end

    subgraph Dev["reaf-sim DeviceLayer"]
        KIN["KinematicsDevice\n(qpos, qvel, cvel, site_xpos, subtree_com)"]
        MUS["MuscleActuatorDevice\n(ctrl, act, actuator_length/vel/force)"]
        SYNC["SyncForwardDevice\n(last-substep mj_forward sync)"]
    end

    subgraph Task["reaf-sim TaskLayer"]
        PIPE["ExcitationPipelineProcessor\n(Sigmoid -> MotorNoise -> 3CC-r Fatigue -> Reafferentation -> Custom)"]
        MDP["Pose / Reach / Walk MDP\n(Features, Rewards, Terminations, Masked DR Resets)"]
    end

    subgraph Frontends["Execution Frontends"]
        GYM["GymnasiumEnvAdapter\n(5-tuple API + Physiological Wrappers)"]
        RSL["mujoco_playground RslRlVecEnvWrapper\n(Batched GPU PPO via rsl-rl-lib)"]
    end

    Sim <--> Dev
    Dev <--> Task
    Task --> GYM
    Task --> RSL
```

### Key Primitives Implemented

- **[`MuscleActuatorDevice`](src/myosuite_reaf/devices/muscle_actuator_device.py):** Extends `reaf-sim`'s `DeviceLayer` with Hill-type muscle activation reads (`act`), tendon/muscle kinematics (`actuator_length`, `actuator_velocity`, `actuator_force`), hybrid muscle + motor indexing via `actuator_actadr`, uniform `float32` tensor views across `Impl.CPP` and `Impl.WARP`, and masked `set_act()` puppet resets.
- **[`KinematicsDevice`](src/myosuite_reaf/devices/kinematics_device.py):** Exposes generalized coordinates (`qpos`, `qvel`), body twist (`cvel`), world-frame site positions (`site_xpos`), CoM (`subtree_com`), and torso orientation (`xmat`) while supporting unnamed `<freejoint/>` elements and coupled joints cleanly.
- **[`SyncForwardDevice`](src/myosuite_reaf/devices/sync_forward_device.py):** Runs `sim.forward()` on the final physics substep before `DeviceLayer` collects measurements, eliminating the 1-substep kinematic/force lag on derived quantities (`site_xpos`, `cvel`, `actuator_force`).
- **[`ExcitationPipelineProcessor`](src/myosuite_reaf/processors/excitation_pipeline.py):** Vectorized PyTorch command processor implementing MyoSuite's canonical muscle pipeline across `(nworld, nu)` worlds:
  1. Optional normalized action `[-1, 1] -> [0, 1]` logistic sigmoid (`sigmoid_excitation`).
  2. Signal-dependent + constant Gaussian motor noise (`van Beers et al., 2004`).
  3. 3-compartment (3CC-r) cumulative muscle fatigue (`myo_sim.fatigue.TorchFatigueState`).
  4. Tendon-transfer reafferentation (`EIP -> EPL` excitation rerouting).
  5. Arbitrary user-authored `ExcitationStage` plugins (e.g., `LowPassStage`, spasticity, FES).
- **[`GymnasiumEnvAdapter`](src/myosuite_reaf/wrappers/gymnasium_adapter.py):** Enforces MyoSuite's five cross-backend contract invariants (`Box(-inf, inf, float32)` observations, `obs_dict` / `rwd_dict` info keys, `dt == frame_skip * sim_dt`, exact step-count truncation, and deterministic per-seed resets) plus drop-in `MotorNoiseWrapper`, `FatigueWrapper`, `SarcopeniaWrapper`, `ReafferentationWrapper`, `ExcitationStageWrapper`, and `DictObservationWrapper`.

---

## Installation

Requires **Python 3.12–3.15** and [`uv`](https://docs.astral.sh/uv/). `reaf-sim>=1.1.1` and `playground>=1.1.1` support this Python range and `torch<2.16`. `myo-sim>=0.3.0` allows MuJoCo 4 (`mujoco<4.3`), so no dependency override is needed.

### Linux / Windows with NVIDIA CUDA GPU (Recommended)

```bash
git clone https://github.com/M-Colley/myosuite-reaf.git
cd myosuite-reaf

uv venv --python 3.13
# Install CUDA-enabled PyTorch first (adjust cu128 / cu132 for your driver), then myosuite-reaf:
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install -e ".[dev]"
```

### CPU-Only (Linux / macOS / Windows)

```bash
uv sync --extra dev --python 3.13
```

---

## Quickstart

### 1. MyoSuite `make_env` Gymnasium API (CPU or Single-World GPU)

```python
import numpy as np
from myosuite_reaf import make_env

# Run on MuJoCo 4 C++ CPU ("cpp") or MuJoCo Warp GPU ("warp") with identical code:
env = make_env("myoHandReachRandom-v0", impl="cpp", seed=42)
obs, info = env.reset(seed=42)

for _ in range(20):
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

print("obs shape:", obs.shape, "tip_pos:", info["obs_dict"]["tip_pos"].shape)
env.close()
```

### 2. Physiological Wrappers & Custom `ExcitationStage` Plugins

```python
from myosuite_reaf import (
    ExcitationStageWrapper,
    FatigueWrapper,
    LowPassStage,
    MotorNoiseCfg,
    MotorNoiseWrapper,
    ReafferentationWrapper,
    SarcopeniaWrapper,
    make_env,
)

env = make_env("myoHandPoseFixed-v0", impl="cpp", seed=0)
env = SarcopeniaWrapper(env, force_scale=0.5)              # 50% peak muscle strength reduction
env = MotorNoiseWrapper(env, MotorNoiseCfg.van_beers_2004())
env = FatigueWrapper(env, fatigue_reset_random=False)      # 3CC-r active/fatigued/resting pools
env = ReafferentationWrapper(env, "EIP_r", "EPL_r")        # Tendon-transfer rerouting
env = ExcitationStageWrapper(env, lambda: LowPassStage(alpha=0.3))

obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

### 3. Native Batched `reaf-sim` GPU Execution (4,096 Parallel Worlds)

```python
import torch
from myosuite_reaf import EnvConfig, FatigueSpec, SarcopeniaSpec, make_reaf_env

reaf_env = make_reaf_env(
    "myoLegWalk-v0",
    config=EnvConfig(
        impl="warp",
        num_envs=4096,
        device="cuda:0",
        seed=0,
        features=(SarcopeniaSpec(0.75), FatigueSpec()),
    ),
)

ts = reaf_env.reset()
actions = torch.zeros((4096, 80), device="cuda:0", dtype=torch.float32)
ts = reaf_env.step({"actions": actions})
print("Batched policy obs:", ts.observation["policy"].shape)  # (4096, 403)
reaf_env.close()
```

### 4. `mujoco_playground` + `rsl-rl-lib` GPU PPO Training

All 59 environments register directly into `mujoco_playground`'s `env_registry` via `register_with_playground()`:

```bash
# Train a 512-world GPU PPO policy on 1D 6-muscle elbow pose tracking:
python scripts/train_rsl_rl.py --env myoElbowPose1D6MRandom-v0 --num-envs 512 --iterations 50

# Train on 39-muscle dexterous 5-finger hand reaching:
python scripts/train_rsl_rl.py --env myoHandReachRandom-v0 --num-envs 2048 --iterations 300
```

**Use many seeds for walking.** After 3000 iterations with equal PPO settings, 5 of 20 `myoLegWalk-v0` policies from this package and 4 of 20 from MyoSuite had a success rate below 50 % ([results](studies/policy_transfer/RESULTS_WALKING.md)). With this failure rate, three training runs of one method include at least one failed policy in about half of the cases. Report the success rate of each seed.

---

## Registered Environments (21 Base Tasks / 59 Total Variants)

Every `myo*` task automatically registers **Sarcopenia** (`myoSarc*`, 50% force scale) and **3CC-r Fatigue** (`myoFati*`) variants, and every `myoHand*` task additionally registers a **Reafferentation** (`myoReaf*`, `EIP -> EPL`) variant, totaling **59 registered environments**:

| Environment ID | Anatomy & Actuation | `nq` | `nv` | `nu` | `na` | `obs` | `frame_skip` | `max_steps` | Physiological Variants |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `motorFingerPose{Fixed,Random}-v0` | 4-DoF index finger (5 torque motors) | 4 | 4 | 5 | 0 | 12 | 5 | 200 | — |
| `motorFingerReach{Fixed,Random}-v0` | 4-DoF index finger 3D reach (5 motors) | 4 | 4 | 5 | 0 | 14 | 5 | 200 | — |
| `myoElbowPose1D6M{Fixed,Random}-v0` | 1-DoF elbow (6 Hill-type muscles) | 1 | 1 | 6 | 6 | 9 | 10 | 100 | `myoSarc*`, `myoFati*` |
| `myoElbowPose1D6MExo{Fixed,Random}-v0` | Hybrid 6 muscles + 1 exo motor + payload DR | 1 | 1 | 7 | 6 | 9 | 10 | 100 | `myoSarc*`, `myoFati*` |
| `myoFingerPose{Fixed,Random}-v0` | 4-DoF index finger (5 muscles) | 4 | 4 | 5 | 5 | 17 | 10 | 100 | `myoSarc*`, `myoFati*` |
| `myoFingerReach{Fixed,Random}-v0` | 4-DoF index finger 3D reach (5 muscles) | 4 | 4 | 5 | 5 | 19 | 10 | 100 | `myoSarc*`, `myoFati*` |
| `myoHandPose{Fixed,Random}-v0` | 23-DoF dexterous hand (39 muscles, ASL poses) | 23 | 23 | 39 | 39 | 108 | 10 | 100 | `myoSarc*`, `myoFati*`, `myoReaf*` |
| `myoHandReach{Fixed,Random}-v0` | 23-DoF 5-fingertip 3D reach (39 muscles) | 23 | 23 | 39 | 39 | 115 | 10 | 100 | `myoSarc*`, `myoFati*`, `myoReaf*` |
| `myoArmReach{Fixed,Random}-v0` | 18-DoF shoulder+elbow+wrist `IFtip` reach (50 muscles) | 18 | 18 | 50 | 50 | 92 | 10 | 150 | `myoSarc*`, `myoFati*` |
| `myoTorsoPoseFixed-v0` | 18-DoF articulated lumbar/thoracic spine (216 muscles) | 18 | 18 | 216 | 216 | 270 | 5 | 200 | `myoSarc*`, `myoFati*` |
| `myoTorsoExoPoseFixed-v0` | 216-muscle spine + passive exosuit (2 freejoints + 2 welds) | 32 | 30 | 216 | 216 | 296 | 5 | 200 | `myoSarc*`, `myoFati*` |
| `myoLegWalk-v0` | 34-DoF floating-base bipedal locomotion (80 muscles) | 35 | 34 | 80 | 80 | 403 | 10 | 1000 | `myoSarc*`, `myoFati*` |

---

## Empirical Validation

### MuJoCo 4.0.1 CPU (`impl="cpp"`, float64) vs GPU Warp (`impl="warp"`, float32) Parity

Verified across 9 anatomical & actuation families over 10 control steps (`100` physics substeps, `nworld=8` parallel GPU worlds vs CPU reference) in [`tests/test_cpu_warp_parity.py`](tests/test_cpu_warp_parity.py):

| Environment | `max \|Δqpos\|` | `max \|Δact\|` | `max \|Δobs\|` | `max \|Δrwd\|` | Inter-World GPU `Δqpos` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `1.48e-06` | `5.50e-08` | `1.43e-06` | `1.91e-06` | `1.19e-07` |
| `myoElbowPose1D6MExoRandom-v0` | `2.56e-07` | `7.59e-08` | `2.38e-07` | `3.58e-07` | `0.00e+00` |
| `myoFingerPoseRandom-v0` | `6.59e-06` | `8.45e-08` | `6.59e-06` | `5.72e-06` | `5.96e-07` |
| `motorFingerReachRandom-v0` | `8.31e-07` | `0.00e+00` | `8.34e-07` | `1.64e-07` | `3.73e-09` |
| `myoHandPoseRandom-v0` | `1.40e-06` | `8.69e-08` | `2.16e-06` | `9.54e-07` | `1.43e-06` |
| `myoHandReachRandom-v0` | `1.51e-06` | `8.69e-08` | `1.49e-06` | `2.24e-07` | `2.74e-06` |
| `myoArmReachFixed-v0` | `4.23e-06` | `1.28e-07` | `5.12e-06` | `5.36e-07` | `9.62e-06` |
| `myoTorsoExoPoseFixed-v0` | `4.40e-07` | `1.45e-07` | `4.40e-07` | `0.00e+00` | `1.19e-07` |
| `myoLegWalk-v0` | `1.88e-05` | `1.91e-07` | `5.46e-05` | `4.36e-05` | `9.54e-07` |

The `myoLegWalk-v0` rows here and below were measured before the ground of the walk task was corrected.

### Throughput Scaling (`NVIDIA GeForce RTX 4070 Ti SUPER` 16 GiB, `substeps=10`)

Measured end-to-end through the full `reaf-sim` `Environment.step()` loop (including `ExcitationPipelineProcessor`, `SyncForwardDevice`, observation assembly, rewards, and auto-resets) via [`scripts/benchmark_throughput.py`](scripts/benchmark_throughput.py):

| Environment (`DoF / Muscles`) | CPU C++ (`1` env) | Warp (`1`) | Warp (`64`) | Warp (`512`) | Warp (`2048`) | Warp (`4096` envs) | Peak Physics Substeps/s | GPU Speedup vs CPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` (`1 / 6`) | 1,394 | 248 | 16,404 | 121,216 | 404,165 | **609,097** | **6.09M / s** | **437x** |
| `myoHandReachRandom-v0` (`23 / 39`) | 914 | 200 | 10,542 | 53,796 | 127,534 | **163,271** | **1.63M / s** | **179x** |
| `myoArmReachFixed-v0` (`18 / 50`) | 517 | 146 | 7,532 | 33,090 | 67,503 | **80,906** | **809k / s** | **156x** |
| `myoLegWalk-v0` (`34 / 80`) | 587 | 156 | 7,967 | 35,792 | 77,839 | **93,550** | **935k / s** | **160x** |

---

## Testing & Verification

The test suite covers upstream `reaf-sim` / `mujoco_playground` bug reproducers, device/excitation pipeline mechanics, Gymnasium contract invariants, CPU-vs-Warp numerical parity, and end-to-end 512-world GPU PPO policy improvement:

```bash
# Lint & formatting
ruff check src tests scripts
ruff format --check src tests scripts

# Full test suite (CPU + CUDA GPU)
pytest -v

# CPU-only subset (no CUDA GPU required)
pytest -v -m "not cuda"

# Throughput & cross-version (MuJoCo 3 vs MuJoCo 4) probes
python scripts/benchmark_throughput.py
python scripts/probe_mj3_vs_mj4.py --mj3-python <python of a MyoSuite environment>
python scripts/check_myosuite_interface.py --myosuite-python <python of a MyoSuite environment>
```

### Compatibility with MyoSuite

`scripts/validation` replays the same states and actions in MyoSuite and in this package, for all 59 environments. It compares observations, rewards, terminations, resets and muscle conditions. The [protocol](docs/VALIDATION_PROTOCOL.md) with the tolerances was fixed before the first run.

Result against MyoSuite 3.2.0 on 2026-12-29, on the CPU with MuJoCo 4.2.0 and `myo-sim` 0.3.0 in both packages ([full table](docs/validation/results.md)):

- 58 environments pass. The largest error is 0.18 of the tolerance.
- `myoFatiFingerPoseRandom-v0` exceeds the observation tolerance in 1 of 338 steps, by a factor of 2.1. The cause is `float32` rounding of the muscle controls. MyoSuite gives the same output when it receives the rounded controls.
- The [first run](docs/validation/results_first_run.md) found five porting errors, now corrected: the ground of the walk task, the fatigue rates, the passive force with sarcopenia, the inertia of the elbow payload, and failed simulations that did not end the episode. **Policies and scores from earlier versions of the `myoFati*`, `myoSarc*` and walk environments and of `myoElbowPose1D6MExoRandom-v0` are not comparable with the current ones.**
- MuJoCo 3 and 4 give the same results in all tasks except walking. There, the wrapping of some leg tendons differs in certain poses, mainly of the medial gastrocnemius and the rectus femoris. This affected 0 of 214 steps of the random-action episodes, but 20 to 23 % of the steps at walking speed.

The weekly workflow `validation.yml` repeats the comparison with the current MyoSuite `dev` branch. It fails when MyoSuite changed and this package did not. To run it locally:

```bash
bash scripts/validation/install_reference.sh .venv-myosuite v3.2.0
python scripts/validation/run.py --reference-python .venv-myosuite/bin/python --out validation
```

The comparison runs on the CPU. The tests marked `cuda` compare the CPU with the GPU.

**Trained policies transfer in both directions.** In six tasks with five policies per simulator, the mean success rate in the other package differs by at most 0.4 percentage points ([results](studies/policy_transfer/RESULTS.md)). The muscle condition variants were not part of this study.

`reaf-sim` and `playground` limit `torch` to versions below 2.16 and `warp-lang` to versions below 1.20.1.

---

## Roadmap for Direct Integration into `MyoSuite`

`myosuite-reaf` is intentionally structured so its modules map 1-to-1 into `MyoSuite` once `MyoSuite` and `myo-sim` lift their `mujoco<4` cap:

1. **Submitted Upstream `reaf-sim`, `mujoco_playground`, & `dm-tree` PRs** (detailed in [`DOGFOODING_REPORT.md`](DOGFOODING_REPORT.md)):
   - [`reaf-sim#11`](https://github.com/google-deepmind/reaf-sim/pull/11): Refresh post-step derived simulator quantities via `self.sim.forward()` on `is_last_substep` in `DeviceLayer._substep()`.
   - [`reaf-sim#12`](https://github.com/google-deepmind/reaf-sim/pull/12): Prevent `torch.inference_mode()` tensor tainting across `Environment`, `DeviceLayer`, `TaskLayer`, `Simulator`, `Clock`, and `TorchTensor`.
   - [`reaf-sim#13`](https://github.com/google-deepmind/reaf-sim/pull/13): Support zero-host-sync `act` and `act_dot` spans on `BoundDataAccessor` (`data.act` / `data.act_dot` indexed via `actuator_actadr` / `actuator_actnum`).
   - [`reaf-sim#14`](https://github.com/google-deepmind/reaf-sim/pull/14): Add `"act"`, `"actuator_length"`, `"actuator_velocity"`, and `set_act()` to `ActuatorDevice`.
   - [`reaf-sim#15`](https://github.com/google-deepmind/reaf-sim/pull/15): Retain unnamed `<freejoint/>` joints and fix `joint_range` `(num_joints, 2)` shapes in `ArticulatedDevice`.
   - [`reaf-sim#17`](https://github.com/google-deepmind/reaf-sim/pull/17): Support Python 3.15 (`requires-python = ">=3.12,<3.16"`) and `torch<2.16`.
   - [`mujoco_playground#390`](https://github.com/google-deepmind/mujoco_playground/pull/390): Split flat RSL-RL actions across multi-key `action_spec` dicts and round `checker.timeout / control_dt`.
   - [`mujoco_playground#391`](https://github.com/google-deepmind/mujoco_playground/pull/391): Support Windows file locking in `asset_loader.py` (`msvcrt.locking` fallback for `fcntl.flock`).
   - [`mujoco_playground#393`](https://github.com/google-deepmind/mujoco_playground/pull/393): Support Python 3.14 and 3.15 (`requires-python = ">=3.12,<3.16"`) for simulation and `rl` extras.
   - [`tree#162`](https://github.com/google-deepmind/tree/pull/162): Build and ship Python 3.15 (`cp315` and free-threaded `cp315t`) wheels for `dm-tree`.
2. **`myo-sim` MuJoCo 4 Audit:** Audit spatial-tendon side-site wrapping against MuJoCo 4 (`MyoHub/myo_sim@57743dc`, specifically `recfem_r` / `recfem_l` on `MyoLeg`) and widen `mujoco>=3.4,<5`.
3. **Move `src/myosuite_reaf/` -> `myosuite/envs/myo/backends/reaf/`:** Wire `make_env(..., backend="reaf")` alongside `MyoGymnasiumEnv` and `mjlab`, regenerating parity baselines under MuJoCo 4 (accounting for MuJoCo 4's updated cylinder/sphere spatial tendon `actuator_acc0` on `recfem_r`/`recfem_l`).

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
