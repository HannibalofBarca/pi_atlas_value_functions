#!/usr/bin/env bash
# Download adityx23/pi-atlas-pi0.5-baseline-dataset (LeRobot v2.1) into $HF_LEROBOT_HOME, pinned revision.
# LeRobot parts only (data/ meta/ videos/ README); depth/ and native/ (~58 GB, not loaded by LeRobot) are skipped.
# ~16k files: Xet is disabled (it spends one API call per file on a read token -> 429 at 1000 calls / 5 min) and the
# download is retried with backoff; huggingface-cli resumes, skipping files already complete.
# meta/episodes_stats.jsonl is excluded: HF serves bytes that fail the LFS size check (see meta/EPISODES_STATS_MISMATCH.txt
# in the local copy); it was fetched once with curl.
set -uo pipefail
source "$(dirname "$0")/../env/common.sh"
REPO=adityx23/pi-atlas-pi0.5-baseline-dataset
REV=${REV:-57b443a11a8fdc4936feada1578b6671589f39dc}
DEST=$HF_LEROBOT_HOME/$REPO
mkdir -p "$DEST"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_PROGRESS_BARS=1
ok=0
for attempt in $(seq 1 30); do
    echo "== attempt $attempt $(date)"
    if "$PI_ATLAS_VENV/bin/huggingface-cli" download "$REPO" --repo-type dataset --revision "$REV" --local-dir "$DEST" \
        --include "data/*" "meta/*" "videos/*" "README.md" --exclude "meta/episodes_stats.jsonl" --max-workers 4 --quiet; then ok=1; break; fi
    echo "attempt $attempt failed; sleeping 120 s"; sleep 120
done
[[ $ok == 1 ]] || { echo "download failed after retries" >&2; exit 1; }
echo "$REV" > "$DEST/.revision"
du -sh "$DEST"
find "$DEST" -name '*.parquet' -not -path '*/.cache/*' | wc -l
find "$DEST" -name '*.mp4' -not -path '*/.cache/*' | wc -l
