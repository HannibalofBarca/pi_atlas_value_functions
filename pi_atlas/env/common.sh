# Sourced by pi_atlas/ scripts. Code in $PI_ATLAS_ROOT (home); artifacts in $PI_ATLAS_STORE (scratch).
export PI_ATLAS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PI_ATLAS_STORE="${PI_ATLAS_STORE:-/scratch/as20424/projects/pi_atlas}"
export PI_ATLAS_VENV="${PI_ATLAS_VENV:-/scratch/as20424/environments/pi_atlas-openpi-headless}"
# uv + managed Pythons on scratch (shared with LMIS); venv outside the repo so nothing big lands in $HOME.
export UV="/scratch/as20424/environments/uv/bin/uv"
export UV_PROJECT_ENVIRONMENT="$PI_ATLAS_VENV" UV_PYTHON_INSTALL_DIR=/scratch/as20424/environments/python
export UV_CACHE_DIR=/scratch/as20424/cache/uv UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1
# Local LeRobot cache: adityx23/Pi-Atlas-Full (and the old adityx23/Pi-Atlas_Sanity_Check_Dataset).
export HF_LEROBOT_HOME=$PI_ATLAS_STORE/lerobot
export HF_HOME=/scratch/as20424/cache/hf HF_HUB_OFFLINE=1
# openpi downloads (pi05_base params/assets from gs://openpi-assets) cache here.
export OPENPI_DATA_HOME="$PI_ATLAS_STORE/openpi_data"
export WANDB_DIR="$PI_ATLAS_STORE/wandb"
export XDG_CACHE_HOME=/scratch/as20424/cache/xdg
