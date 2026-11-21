"""Decode a LeRobot v2.1 dataset's videos once into per-episode uint8 arrays at the model resolution, so training reads
frames instead of decoding video (DataConfig.frame_cache).

Frame i of an episode = the video frame whose timestamp rounds to i / fps (missing -> previous frame; leading missing
-> first decoded frame), resized with openpi's resize_with_pad (aspect kept, black padding) to 224x224, exactly as
transforms.ResizeImages would. Frames are streamed into the output memmap in batches (memory stays ~constant even for
20k-frame episodes).

    python pi_atlas/tools/frame_cache.py REPO_ID OUT_DIR TASK_ID NUM_TASKS
      -> OUT_DIR/<video_key>/episode_XXXXXX.npy  [length, 224, 224, 3] uint8   (episodes TASK_ID::NUM_TASKS)
Env: PI_ATLAS_CACHE_KEYS = comma-separated video keys (default: all video keys). Episodes without their parquet file are
skipped (an incomplete upload).
"""
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import av
import jax
import numpy as np

from openpi.shared import image_tools

repo, out, task, ntask = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
root = Path(os.environ["HF_LEROBOT_HOME"]) / repo
info = json.load(open(root / "meta/info.json"))
fps = info["fps"]
vkeys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
if os.environ.get("PI_ATLAS_CACHE_KEYS"):
    want = os.environ["PI_ATLAS_CACHE_KEYS"].split(",")
    assert set(want) <= set(vkeys), f"unknown video keys {set(want) - set(vkeys)}"
    vkeys = want
eps = [json.loads(l) for l in open(root / "meta/episodes.jsonl")]
resize = jax.jit(lambda x: image_tools.resize_with_pad(x, 224, 224))
B = 64

for e in eps[task::ntask]:
    ep, n = e["episode_index"], e["length"]
    chunk = ep // info["chunks_size"]
    if not (root / info["data_path"].format(episode_chunk=chunk, episode_index=ep)).exists():
        print(f"ep {ep}: no parquet, skipped", flush=True)
        continue
    for k in vkeys:
        dst = out / k / f"episode_{ep:06d}.npy"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        path = root / info["video_path"].format(episode_chunk=chunk, video_key=k, episode_index=ep)
        tmp = dst.with_suffix(".tmp.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, 224, 224, 3))
        filled = np.zeros(n, bool)
        buf, idx = [], []

        def flush():
            if buf:
                arr[np.array(idx)] = np.asarray(resize(np.stack(buf)))
                filled[idx] = True
                buf.clear(), idx.clear()

        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for fr in c.decode(s):
                i = int(round(float(fr.pts * s.time_base) * fps))
                if 0 <= i < n and not filled[i] and i not in idx:
                    buf.append(fr.to_ndarray(format="rgb24"))
                    idx.append(i)
                    if len(buf) == B:
                        flush()
            flush()
        missing = np.flatnonzero(~filled)
        assert filled.any(), f"ep {ep} {k}: no frames decoded"
        first = int(np.flatnonzero(filled)[0])
        for i in missing:  # forward fill; leading gap takes the first decoded frame
            arr[i] = arr[first] if i < first else arr[i - 1]
        arr.flush()
        del arr
        tmp.rename(dst)
        print(f"ep {ep} {k}: {n} frames, {len(missing)} filled, {time.time() - t0:.1f}s", flush=True)
