"""Verify a local Pi-Atlas LeRobot copy (default adityx23/Pi-Atlas-Full; PI_ATLAS_ATLAS_REPO) and map the old Pi-Atlas split into it.

1. Integrity: every episode in meta/episodes.jsonl has its parquet and 4 videos; parquet row counts match `length`;
   frame_index is 0..length-1; global `index` is contiguous; total frames match info.json.
2. LeRobot load: LeRobotDataset opens it (v2.1) and returns one item with the 4 cameras decoded.
3. Old -> new map by source_episode_id: old Pi-Atlas_Sanity_Check_Dataset episodes (train / 28 holdout / 5 excluded,
   from teammates_subtask_summary.json) -> new episode indices. Unmatched old episodes are listed.

    python pi_atlas/tools/check_atlas_full.py   (writes $PI_ATLAS_STORE/atlas_baseline/{check.json,old_to_new.json})
"""
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

STORE = Path(os.environ["PI_ATLAS_STORE"])
REPO = os.environ.get("PI_ATLAS_ATLAS_REPO", "adityx23/Pi-Atlas-Full")
D = Path(os.environ["HF_LEROBOT_HOME"]) / REPO
OLD = Path("/scratch/as20424/projects/data/Pi-Atlas_Sanity_Check_Dataset")
TEAM = STORE / "atlas/teammates_subtask_summary.json"
OUT = Path(os.environ.get("PI_ATLAS_CHECK_OUT", STORE / "atlas_full"))
OUT.mkdir(parents=True, exist_ok=True)

info = json.load(open(D / "meta/info.json"))
eps = [json.loads(l) for l in open(D / "meta/episodes.jsonl")]
assert [e["episode_index"] for e in eps] == list(range(len(eps))), "episode_index not 0..N-1"
vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
cs = info["chunks_size"]

problems, total, next_index, present = [], 0, 0, []
for e in eps:
    i, n = e["episode_index"], e["length"]
    p = D / info["data_path"].format(episode_chunk=i // cs, episode_index=i)
    if not p.exists():
        problems.append(f"ep {i}: missing parquet"); continue
    present.append(i)
    t = pq.read_table(p, columns=["frame_index", "index", "episode_index"])
    fi, gi = t["frame_index"].to_numpy(), t["index"].to_numpy()
    if len(t) != n:
        problems.append(f"ep {i}: {len(t)} rows != length {n}")
    if not np.array_equal(fi, np.arange(len(t))):
        problems.append(f"ep {i}: frame_index not 0..n-1")
    if gi[0] != next_index or not np.array_equal(np.diff(gi), np.ones(len(gi) - 1)):
        problems.append(f"ep {i}: global index not contiguous (starts {gi[0]}, expected {next_index})")
    next_index = gi[-1] + 1
    total += len(t)
    for k in vkeys:
        v = D / info["video_path"].format(episode_chunk=i // cs, video_key=k, episode_index=i)
        if not v.exists() or v.stat().st_size == 0:
            problems.append(f"ep {i}: missing/empty video {k}")
if total != info["total_frames"]:
    problems.append(f"total frames {total} != info.json {info['total_frames']}")

# LeRobot load of one item (middle of a middle episode).
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Video timestamp drift vs the parquet grid (frame_index / fps): packet pts only (demux, no decode), all 4 cameras of
# the 15 longest episodes + 35 random ones. LeRobot's default tolerance_s is 1e-4.
import av

fps = info["fps"]
rng = np.random.default_rng(0)
by_len = sorted(present, key=lambda i: -eps[i]["length"])
sample = sorted(set(by_len[:15]) | set(rng.choice(present, 35, replace=False).tolist()))
drift = []
for i in sample:
    for k in vkeys:
        v = D / info["video_path"].format(episode_chunk=i // cs, video_key=k, episode_index=i)
        with av.open(str(v)) as c:
            s = c.streams.video[0]
            pts = np.sort([float(p.pts * s.time_base) for p in c.demux(s) if p.pts is not None])
        n = min(len(pts), eps[i]["length"])
        d = np.abs(pts[:n] - np.arange(n) / fps)
        drift.append({"ep": i, "cam": k, "frames_video": len(pts), "length": eps[i]["length"],
                      "max_drift_s": float(d.max()), "end_drift_s": float(d[-1])})
max_drift = max(r["max_drift_s"] for r in drift)
frame_count_mismatch = [r for r in drift if r["frames_video"] != r["length"]]

# Only episodes whose parquet exists (the HF upload at 57b443a stops at episode 3120; 3121-3166 are missing).
# Tolerance: 2x the measured max drift, at least LeRobot's 1e-4; it must stay far below half a frame (16.7 ms).
tol = max(1e-4, 2 * max_drift)
ds = LeRobotDataset(REPO, episodes=present, video_backend="pyav", tolerance_s=tol)  # torchcodec: no FFmpeg libs
item = ds[len(ds) // 2]
for i in by_len[:3]:  # last frame of the longest episodes, where drift is largest
    last = ds.episode_data_index["to"][present.index(i)].item() - 1
    _ = ds[last]
load = {k: list(item[k].shape) for k in vkeys + ["observation.state", "action", "auxiliary.state_21",
                                                  "auxiliary.action_21"]}
load["task"] = item["task"]

# Old -> new map.
by_src = {}
for e in eps:
    by_src.setdefault(e["source_episode_id"], []).append(e["episode_index"])
old = [json.loads(l) for l in open(OLD / "meta/episodes.jsonl")]
team = json.load(open(TEAM))
hold, excl = set(team["holdout_episodes"]), set(team["excluded_episodes"])
mapping, unmatched, multi = {}, [], []
for o in old:
    new = by_src.get(o["source_episode_id"], [])
    split = "holdout" if o["episode_index"] in hold else "excluded" if o["episode_index"] in excl else "train"
    mapping[o["episode_index"]] = {"split": split, "source_episode_id": o["source_episode_id"], "new": new,
                                   "task_old": o["tasks"][0], "task_new": [eps[j]["tasks"][0] for j in new]}
    if not new:
        unmatched.append(o["episode_index"])
    elif len(new) > 1:
        multi.append(o["episode_index"])
json.dump(mapping, open(OUT / "old_to_new.json", "w"), indent=1)

counts = {s: {"old": sum(m["split"] == s for m in mapping.values()),
              "matched": sum(m["split"] == s and bool(m["new"]) for m in mapping.values()),
              "new_episodes": sum(len(m["new"]) for m in mapping.values() if m["split"] == s)}
          for s in ("train", "holdout", "excluded")}
report = {"dataset": str(D), "revision": (D / ".revision").read_text().strip() if (D / ".revision").exists() else None,
          "video_max_drift_s": max_drift, "tolerance_s_used": tol, "video_frame_count_mismatch": frame_count_mismatch[:50], "n_video_frame_count_mismatch": len(frame_count_mismatch), "drift_worst": sorted(drift, key=lambda r: -r["max_drift_s"])[:10],
          "episodes": len(eps), "episodes_present": len(present), "missing_episodes": [e["episode_index"] for e in eps if e["episode_index"] not in set(present)], "frames": total, "video_keys": vkeys, "problems": problems[:200],
          "n_problems": len(problems), "lerobot_item": load, "old_to_new": counts,
          "old_unmatched": unmatched, "old_multi_match": multi}
json.dump(report, open(OUT / "check.json", "w"), indent=1)
print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=1))
print("problems (first 20):", *problems[:20], sep="\n  ")
