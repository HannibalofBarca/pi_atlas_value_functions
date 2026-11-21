#!/bin/bash
#SBATCH --job-name=ickl-hf-upload-vfe
#SBATCH --account=torch_pr_212_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/as20424/projects/icl_knowledge_insulation/logs/slurm/%x_%j.out
# Upload pi05_atlas_value2_{terminal,dense} step 9999 (params + assets) to HF.
set -euo pipefail
HF=/scratch/as20424/environments/hf-cli/bin/hf
C=/scratch/as20424/projects/icl_knowledge_insulation/checkpoints
HERE=/home/as20424/git/icl_knowledge_insulation/ickl/hf

USER_NS=Hannibal52Barca
REPO="$USER_NS/pi_atlas_VFE_visual"
echo "repo: $REPO"
$HF repos create "$REPO" --repo-type model --private --exist-ok
for t in terminal dense; do
  $HF upload "$REPO" "$C/pi05_atlas_value2_$t/v2/9999" "value2_$t" \
    --include "params/**" --include "assets/**" --include "_CHECKPOINT_METADATA" \
    --commit-message "pi05_atlas_value2_$t step 9999"
done
$HF upload "$REPO" "$HERE/vfe_visual_README.md" README.md --commit-message "model card"
echo done
