#!/usr/bin/env bash
# Clone adityx23/pi-atlas-full-640p-spatialanno (LeRobot v2.1, 640x360 video, spatial annotations) into
# $HF_LEROBOT_HOME, pinned revision, in passes: (1) README + meta + data + spatial, (2) videos. depth/ and native/ are
# skipped (byte-identical to Pi-Atlas-Full). Xet off and retries, as download_atlas_full.sh.
#   PASSES="lerobot videos" (default)
set -uo pipefail
set -f
source "$(dirname "$0")/../env/common.sh"
REPO=adityx23/pi-atlas-full-640p-spatialanno
REV=${REV:-39362da1d5cbd2b2d361d7d3e2139b87c9e3efce}
DEST=$HF_LEROBOT_HOME/$REPO
mkdir -p "$DEST"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_PROGRESS_BARS=1
declare -A INCLUDE=([lerobot]='README.md meta/* data/* spatial/*' [videos]='videos/*')
for pass in ${PASSES:-lerobot videos}; do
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
echo "parquet $(find "$DEST/data" -name '*.parquet' | wc -l)  spatial $(find "$DEST/spatial" -name '*.parquet' | wc -l)  mp4 $(find "$DEST/videos" -name '*.mp4' | wc -l)"
