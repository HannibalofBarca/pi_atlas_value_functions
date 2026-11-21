"""Norm stats for pi05_atlas_KI: auxiliary.state_21 over the VKI train samples, auxiliary.action_21 over the train
episodes' frames whose 21 legacy action components are valid (annotation.action_valid). Read straight from the
parquet files (per-frame action stats; openpi's script would see each frame ~50x through the chunks, same
distribution up to the episode-end padding).

    python pi_atlas/tools/vki_norm_stats.py TRAIN_INDEX.npz OUT_DIR   -> OUT_DIR/norm_stats.json
"""
import dataclasses
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from openpi.shared import normalize

D = Path(os.environ["HF_LEROBOT_HOME"]) / os.environ.get("PI_ATLAS_ATLAS_REPO", "adityx23/Pi-Atlas-Full")
A21 = [f"left_joints_cmd.j{i}" for i in range(7)] + [f"right_joints_cmd.j{i}" for i in range(7)] + [
    "right_gripper_cmd", "cmd_vel.vx", "cmd_vel.vy", "cmd_vel.wz", "lift_cmd", "neck_cmd_deg.pan", "neck_cmd_deg.tilt"]

z = np.load(sys.argv[1])
out = Path(sys.argv[2])
info = json.load(open(D / "meta/info.json"))
cs = info["chunks_size"]
a_idx = [info["features"]["action"]["names"].index(n) for n in A21]
rows_by_ep = {}
for ep, t in zip(z["episode_index"], z["t"]):
    rows_by_ep.setdefault(int(ep), []).append(int(t))
stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
n_s = n_a = 0
lo = {k: np.full(21, np.inf) for k in stats}
hi = {k: np.full(21, -np.inf) for k in stats}
for ep, ts in sorted(rows_by_ep.items()):
    t = pq.read_table(D / info["data_path"].format(episode_chunk=ep // cs, episode_index=ep),
                      columns=["auxiliary.state_21", "auxiliary.action_21", "annotation.action_valid"])
    s = np.stack(t["auxiliary.state_21"].to_numpy(zero_copy_only=False))[ts]
    a = np.stack(t["auxiliary.action_21"].to_numpy(zero_copy_only=False))
    av = np.stack(t["annotation.action_valid"].to_numpy(zero_copy_only=False))[:, a_idx].all(1)
    a = a[av]
    assert np.isfinite(s).all() and np.isfinite(a).all(), ep
    stats["state"].update(s)
    lo["state"], hi["state"] = np.minimum(lo["state"], s.min(0)), np.maximum(hi["state"], s.max(0))
    n_s += len(s)
    if len(a):
        stats["actions"].update(a)
        lo["actions"], hi["actions"] = np.minimum(lo["actions"], a.min(0)), np.maximum(hi["actions"], a.max(0))
        n_a += len(a)
norm = {k: v.get_statistics() for k, v in stats.items()}
# A dimension that is constant on >= 98% of frames (e.g. lift_cmd, -1/0/1, mostly 0) has q01 == q99, and quantile
# normalization would map its rare other values to ~1e6: widen such dimensions to the observed min..max.
for k, v in norm.items():
    flat = (v.q99 - v.q01) < 1e-3
    if flat.any():
        q01, q99 = np.where(flat, lo[k], v.q01), np.where(flat, hi[k], v.q99)
        norm[k] = dataclasses.replace(v, q01=q01, q99=q99)
        print(f"{k}: widened flat dims {np.flatnonzero(flat).tolist()} to min..max {lo[k][flat].tolist()}..{hi[k][flat].tolist()}")
out.mkdir(parents=True, exist_ok=True)
normalize.save(out, norm)
print(f"state frames {n_s}, action frames {n_a} -> {out}/norm_stats.json")
for k, v in norm.items():
    print(k, "q01", np.round(v.q01, 3).tolist(), "\n", k, "q99", np.round(v.q99, 3).tolist())
