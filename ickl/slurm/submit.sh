#!/usr/bin/env bash
# Submit a job. Name ickl-<name>, log $ICKL_STORE/logs/slurm/ickl-<name>_<jobid>.out, run from the repo root.
#   ickl/slurm/submit.sh <name> [sbatch args...] -- <command...>
# ACCOUNT overrides the account (default torch_pr_52_tandon_priority). No --partition (~/HPC_RULES.md).
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
name="${1:?usage: ickl/slurm/submit.sh <name> [sbatch args...] -- <command...>}"; shift
args=()
while [[ $# -gt 0 && "$1" != "--" ]]; do args+=("$1"); shift; done
[[ "${1:-}" == "--" ]] && shift
[[ $# -gt 0 ]] || { echo "missing command after --" >&2; exit 1; }
sbatch --account="${ACCOUNT:-torch_pr_52_tandon_priority}" --job-name="ickl-$name" --chdir="$ICKL_ROOT" \
    --output="$ICKL_STORE/logs/slurm/%x_%j.out" "${args[@]}" --wrap="$(printf '%q ' "$@")"
