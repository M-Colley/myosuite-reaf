#!/usr/bin/env bash
# Install MyoSuite with the MuJoCo and myo-sim versions of the active myosuite-reaf environment.
#
#   bash scripts/validation/install_reference.sh TARGET_VENV [MYOSUITE_REF]
#
# MyoSuite requires MuJoCo 3 and one exact myo-sim, so both are overridden.
set -euo pipefail
target=$1
ref=${2:-dev}
overrides=$(mktemp)
uv run --no-sync python - > "$overrides" <<'PY'
from importlib.metadata import version

for name in ("mujoco", "myo-sim"):
    print(f"{name}=={version(name)}")
PY
cat "$overrides"
uv venv --python 3.12 "$target"
uv pip install --python "$target" --override "$overrides" \
  "myosuite @ git+https://github.com/MyoHub/myosuite@$ref"
