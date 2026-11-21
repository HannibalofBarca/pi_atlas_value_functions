#!/usr/bin/env bash
# Clone adityx23/Pi-Atlas-Full (LeRobot v2.1, 1080p/720p video) into $HF_LEROBOT_HOME, pinned revision, in passes so
# the LeRobot parts land first: (1) README + meta + data, (2) videos, (3) depth, (4) native.
# ~57k files: Xet is disabled (one API call per file for a read token -> 429 at 1000 calls / 5 min) and each pass is
# retried with a pause; huggingface-cli resumes, skipping files already complete.
#   PASSES="lerobot videos depth native" (default: all, in this order)
set -uo pipefail
set -f  # the --include globs are for huggingface-cli, not the shell
source "$(dirname "$0")/../env/common.sh"
REPO=adityx23/Pi-Atlas-Full
REV=${REV:-d852ba6e2c57a48f612d9c43ff0a110fd99613ac}
DEST=$HF_LEROBOT_HOME/$REPO
mkdir -p "$DEST"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_PROGRESS_BARS=1
declare -A INCLUDE=([lerobot]='README.md meta/* data/*' [videos]='videos/*' [depth]='depth/*' [native]='native/*')
for pass in ${PASSES:-lerobot videos depth native}; do
    ok=0
    for attempt in $(seq 1 40); do
        echo "== pass $pass attempt $attempt $(date)"
        # shellcheck disable=SC2086
        if "$PI_ATLAS_VENV/bin/huggingface-cli" download "$REPO" --repo-type dataset --revision "$REV" --local-dir "$DEST" \
            --include ${INCLUDE[$pass]} --max-workers 4 --quiet; then ok=1; break; fi
        echo "pass $pass attempt $attempt failed; sleeping 120 s"; sleep 120
    done
    [[ $ok == 1 ]] || { echo "pass $pass failed after retries" >&2; exit 1; }
    echo "== pass $pass done $(date): $(du -sh "$DEST" | cut -f1)"
done
echo "$REV" > "$DEST/.revision"
echo "parquet $(find "$DEST/data" -name '*.parquet' | wc -l)  mp4 $(find "$DEST/videos" -name '*.mp4' 2>/dev/null | wc -l)"
