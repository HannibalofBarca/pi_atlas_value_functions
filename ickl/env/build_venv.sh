#!/usr/bin/env bash
# Build the openpi venv ($ICKL_VENV, new path only) on scratch from uv.lock. Run on a compute node:
#   ickl/slurm/submit.sh env-build -c 8 --mem=32G -t 1:30:00 -- ickl/env/build_venv.sh
# Only deviation from uv.lock: opencv-python is removed (needs libGL, absent on Torch CPU nodes); opencv-python-headless
# (same version, already in the lock) is reinstalled --no-deps to restore the cv2 files opencv-python overwrote.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$ICKL_ROOT"
[[ ! -e "$ICKL_VENV" ]] || { echo "$ICKL_VENV exists; never modify an existing venv" >&2; exit 1; }
"$UV" --version
"$UV" sync --frozen
"$UV" pip uninstall --python "$ICKL_VENV/bin/python" opencv-python
"$UV" pip install --python "$ICKL_VENV/bin/python" --reinstall --no-deps opencv-python-headless==4.11.0.86
# Verify: installed versions vs uv.lock (expected diff: opencv-python only).
"$UV" export --frozen --no-hashes --no-emit-project 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+==' | sed 's/ .*//' | tr 'A-Z_' 'a-z-' | sort > "$ICKL_STORE/logs/lock.txt"
"$UV" pip freeze --python "$ICKL_VENV/bin/python" | grep -E '^[A-Za-z0-9_.-]+==' | tr 'A-Z_' 'a-z-' | sort > "$ICKL_STORE/logs/venv.txt"
echo "== diff lock vs venv"; diff "$ICKL_STORE/logs/lock.txt" "$ICKL_STORE/logs/venv.txt" || true
"$ICKL_VENV/bin/python" -c "import cv2, numpy, jax, lerobot, openpi.training.config as c; print('cv2', cv2.__version__, 'numpy', numpy.__version__, 'jax', jax.__version__, c.get_config('pi05_icl_sort').name)"
