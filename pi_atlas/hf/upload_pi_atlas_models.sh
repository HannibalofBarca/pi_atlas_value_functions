#!/usr/bin/env bash
# Upload the Pi-Atlas-Full models to two PUBLIC HF model repos (params + norm-stats assets + metadata; no optimizer
# state), each with its model card. CPU job:
#   pi_atlas/slurm/submit.sh hf-upload -c 4 --mem=16G -t 12:00:00 -- bash pi_atlas/hf/upload_pi_atlas_models.sh
set -euo pipefail
unset HF_HUB_OFFLINE  # common.sh (via submit.sh) sets it; uploads need the network
HF=/scratch/as20424/environments/hf-cli/bin/hf
C=/scratch/as20424/projects/pi_atlas/checkpoints
HERE="$(cd "$(dirname "$0")" && pwd)"
NS=Hannibal52Barca

up() {  # repo, local checkpoint step dir, folder in repo
  $HF upload "$1" "$2" "$3" --include "params/**" --include "assets/**" --include "_CHECKPOINT_METADATA" \
    --commit-message "$3 ($(basename "$(dirname "$(dirname "$2")")") step $(basename "$2"))"
}

$HF auth whoami
R="$NS/Pi_atlas_RECAP"
$HF repos create "$R" --repo-type model --exist-ok
up "$R" "$C/pi05_recap_full_terminal/v1/9999" recap_full_terminal
up "$R" "$C/pi05_recap_full_dense/v1/4000" recap_full_dense
for v in term_st term_st_h30 term_st_h30_bellman term_st_critic; do
  up "$R" "$C/pi05_recap_$v/v1/9999" "recap_$v"
done
$HF upload "$R" "$HERE/Pi_atlas_RECAP_README.md" README.md --commit-message "model card"

R="$NS/Pi_atlas_KI"
$HF repos create "$R" --repo-type model --exist-ok
up "$R" "$C/pi05_atlas_KI_vla_ki/v1/9999" ki
up "$R" "$C/pi05_atlas_KI_vla_noki/v1/9999" noki
$HF upload "$R" "$HERE/Pi_atlas_KI_README.md" README.md --commit-message "model card"
echo done
