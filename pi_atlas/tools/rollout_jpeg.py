"""Native-resolution (640x360) JPEG frames of the cached eval-comparison rollouts, for the VLM judges
(eval_rollouts_judge.py; their envs have no AV1 decoder): per attempt and camera one file holding every video frame
as JPEG (quality 92), frame i = frames.jsonl line i as in rollout_cache.py.

    python pi_atlas/tools/rollout_jpeg.py SRC_DIR CACHE_DIR [GROUP ...]
      -> CACHE_DIR/<group>/<attempt_id>/<cam>_jpg.npz: data (uint8, all JPEGs concatenated), offsets [n + 1]
"""
import io
import json
from pathlib import Path
import sys

import av
import numpy as np

CAMS = ("zed_left", "left_gripper", "right_gripper")


def main():
    src, cache = Path(sys.argv[1]), Path(sys.argv[2])
    groups = sys.argv[3:] or sorted(p.name for p in cache.iterdir() if (p / "attempts.json").exists())
    for g in groups:
        for a in json.load(open(cache / g / "attempts.json")):
            if not a["cached"]:
                continue
            fdir = src / "rollout_frames" / a["rel"]
            vid = json.load(open(fdir / "video.json"))
            for c in CAMS:
                dst = cache / g / a["id"] / f"{c}_jpg.npz"
                if dst.exists():
                    continue
                info = vid["cameras"][f"{c}_color"]
                n = info["frames"]
                bufs = []
                for fr in av.open(str(fdir / "cameras" / info["file"])).decode(video=0):
                    b = io.BytesIO()
                    fr.to_image().save(b, format="JPEG", quality=92)
                    bufs.append(np.frombuffer(b.getvalue(), np.uint8))
                    if len(bufs) == n:
                        break
                while len(bufs) < n:  # fewer decoded than logged: repeat the last (as rollout_cache.py)
                    bufs.append(bufs[-1])
                off = np.cumsum([0] + [len(x) for x in bufs])
                np.savez(dst, data=np.concatenate(bufs), offsets=off)
            print(f"{g} {a['id']}: done", flush=True)


if __name__ == "__main__":
    main()
