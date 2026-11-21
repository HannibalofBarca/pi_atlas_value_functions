# Sourced by ickl/ scripts. Code in $ICKL_ROOT (home); artifacts in $ICKL_STORE (scratch).
export ICKL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ICKL_STORE="${ICKL_STORE:-/scratch/as20424/projects/icl_knowledge_insulation}"
export ICKL_VENV="${ICKL_VENV:-/scratch/as20424/environments/ickl-openpi-headless}"
# uv + managed Pythons on scratch (shared with LMIS); venv outside the repo so nothing big lands in $HOME.
export UV="/scratch/as20424/environments/uv/bin/uv"
export UV_PROJECT_ENVIRONMENT="$ICKL_VENV" UV_PYTHON_INSTALL_DIR=/scratch/as20424/environments/python
export UV_CACHE_DIR=/scratch/as20424/cache/uv UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1
# Local LeRobot cache holding adityx23/icl-dataset (LeRobot v2.1).
# EE dataset (Hannibal52Barca/icl-dataset-end-effector-space: sort-episode parquet + meta, videos symlinked from
# adityx23/icl-dataset) and adityx23/icl-dataset itself (symlink to the Robo-Dopamine cache).
export HF_LEROBOT_HOME=$ICKL_STORE/lerobot
export HF_HOME=/scratch/as20424/cache/hf HF_HUB_OFFLINE=1
# openpi downloads (pi05_base params/assets from gs://openpi-assets) cache here.
export OPENPI_DATA_HOME="$ICKL_STORE/openpi_data"
export WANDB_DIR="$ICKL_STORE/wandb"
export XDG_CACHE_HOME=/scratch/as20424/cache/xdg
