# Policy transfer study

Trains policies in `myosuite-reaf` and in MyoSuite and tests every policy in both. The question, conditions and decision rules are in [PROTOCOL.md](PROTOCOL.md). The results are in [RESULTS.md](RESULTS.md). This folder is study code. The library in `src` does not import it.

| File | Purpose |
| :--- | :--- |
| `settings.py` | tasks, seeds, PPO settings |
| `train.py` | trains one policy in one simulator |
| `evaluate.py` | runs policies on the CPU from given start states |
| `run.py` | runs everything and skips finished parts |
| `check_tendons.py` | compares tendon lengths of MuJoCo and MuJoCo Warp in the study tasks |
| `analyse.py` | gaps, confidence intervals and verdicts |

The packages need different MuJoCo versions, so the study uses three environments. Training needs an NVIDIA GPU. `torch` must be below 2.16, because 2.16 cannot load TorchScript policies.

```bash
MYOSUITE="git+https://github.com/MyoHub/myosuite@f15e00039a106b6f5aaaa6d8ba0ae6e132eb2c7f"
CUDA=cu132  # as supported by the driver

uv venv --python 3.13 .venv-reaf
uv pip install --python .venv-reaf --torch-backend $CUDA -e .

# mjlab limits MuJoCo to 3.11, whose GPU version has wrong tendon lengths (see PROTOCOL.md).
printf 'mujoco==3.17.0\nmujoco-warp==3.17.0\n' > overrides-mj3.txt
uv venv --python 3.13 .venv-myosuite
uv pip install --python .venv-myosuite --torch-backend $CUDA --override overrides-mj3.txt "myosuite[mjlab] @ $MYOSUITE" "torch<2.16"

printf 'mujoco==4.2.0\nmyo-sim==0.3.0\n' > overrides-mj4.txt
uv venv --python 3.13 .venv-myosuite-mj4
uv pip install --python .venv-myosuite-mj4 --torch-backend $CUDA --override overrides-mj4.txt "myosuite @ $MYOSUITE" "torch<2.16"
```

On Windows, replace `bin/python` with `Scripts/python.exe`.

```bash
python studies/policy_transfer/run.py --out policy_transfer_runs \
  --reaf-python .venv-reaf/bin/python \
  --myosuite-python .venv-myosuite/bin/python \
  --myosuite-mj4-python .venv-myosuite-mj4/bin/python
.venv-myosuite/bin/python studies/policy_transfer/analyse.py policy_transfer_runs --out studies/policy_transfer/results
```

Start the same command again after an interruption. Finished policies and evaluations are kept.

If one process does not use the GPU fully, two processes with different tasks can run at the same time in the same output folder, for example `--stage train --tasks myoLegWalk-v0` and `--stage train` with the other five tasks. Run `--stage evaluate` afterwards.

## Follow-up: walking training

[PROTOCOL_WALKING.md](PROTOCOL_WALKING.md) describes a follow-up with 15 new walking policies per simulator. The results are in [RESULTS_WALKING.md](RESULTS_WALKING.md). It uses the same scripts and a separate output folder. `compare_walking.py` runs the test and additionally needs `statsmodels`.

```bash
python studies/policy_transfer/run.py --out walking_runs --tasks myoLegWalk-v0 --seeds $(seq 6 20) \
  --reaf-python .venv-reaf/bin/python \
  --myosuite-python .venv-myosuite/bin/python \
  --myosuite-mj4-python .venv-myosuite-mj4/bin/python
.venv-myosuite/bin/python studies/policy_transfer/analyse.py walking_runs --out studies/policy_transfer/results_walking
.venv-myosuite/bin/python studies/policy_transfer/compare_walking.py studies/policy_transfer/results_walking/scores.csv
```
