"""Per-subtask terminal targets for the VKI index: derive vki_st_{train,holdout_old,holdout_new}.npz from the existing
vki_*.npz (same frames, splits and columns) plus four columns. Each subtask is its own task: a subtask segment is the
run of frames vki_index.py gives the same segment (one segment per episode unless annotation.segments has several).

  value_terminal_st      success: -(T_seg - 1 - t_seg) / (T_seg - 1), -1 -> 0 over the segment; failure: -1.
  value_terminal_st_h{H} the same target H frames ahead, held at the segment's end value past its end.
  next_row_h{H}          row (same split file) of frame t + H when it is in the same segment and in the index, else -1.
  fast_ok_{H}            the H-step action chunk t..min(t + H - 1, T - 1) is fully valid on the 21 legacy action dims.

Segments are recomputed exactly as vki_index.py does (annotation.segments by start_ms; a frame takes the last segment
started, before the first: the first) and checked against the stored subtask_id on every frame.

    python pi_atlas/tools/vki_st_index.py IN_PREFIX OUT_PREFIX [--horizon 30]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

D = Path(os.environ["HF_LEROBOT_HOME"]) / os.environ.get("PI_ATLAS_ATLAS_REPO", "adityx23/Pi-Atlas-Full")
ACTION_21 = [f"left_joints_cmd.j{i}" for i in range(7)] + [f"right_joints_cmd.j{i}" for i in range(7)] + [
    "right_gripper_cmd", "cmd_vel.vx", "cmd_vel.vy", "cmd_vel.wz", "lift_cmd", "neck_cmd_deg.pan", "neck_cmd_deg.tilt"]

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--horizon", type=int, default=30)
args = ap.parse_args()
H = args.horizon

info = json.load(open(D / "meta/info.json"))
fps, cs = info["fps"], info["chunks_size"]
a_idx = [info["features"]["action"]["names"].index(n) for n in ACTION_21]
eps = {e["episode_index"]: e for e in map(json.loads, open(D / "meta/episodes.jsonl"))}

summary = {"horizon": H, "splits": {}}
for split in ("train", "holdout_old", "holdout_new"):
    z = dict(np.load(f"{args.inp}_{split}.npz"))
    subtasks = [str(s) for s in z["subtasks"]]
    n = len(z["index"])
    v, vh = np.empty(n, np.float32), np.empty(n, np.float32)
    nxt, fok = np.full(n, -1, np.int64), np.zeros(n, bool)
    n_multi = 0
    for ep in np.unique(z["episode_index"]):
        rows = np.flatnonzero(z["episode_index"] == ep)
        e = eps[int(ep)]
        T, t = e["length"], z["t"][rows]
        assert (z["T"][rows] == T).all(), ep
        # Segment id per frame, as vki_index.py.
        seg = (e.get("annotation") or {}).get("segments") or []
        if len(seg) > 1:
            n_multi += 1
            starts = np.array([s["start_ms"] for s in seg])
            order = np.argsort(starts)
            k = np.maximum(np.searchsorted(starts[order], np.arange(T) / fps * 1000, side="right") - 1, 0)
            labels = [seg[order[j]]["label"] for j in range(len(seg))]
        else:
            k, labels = np.zeros(T, np.int64), [e["tasks"][0]]
        got = [subtasks[s] for s in z["subtask_id"][rows]]
        assert got == [labels[j] for j in k[t]], f"segment labels != stored subtask_id in episode {ep}"
        # Contiguous runs of k are the subtask segments (k is non-decreasing in t).
        start = np.searchsorted(k, k, side="left")
        T_seg = np.searchsorted(k, k, side="right") - start
        t_seg, Ts = t - start[t], T_seg[t]
        if e["success"] == "success":
            den = np.maximum(Ts - 1, 1)
            v[rows] = -(Ts - 1 - t_seg) / den
            vh[rows] = -np.maximum(Ts - 1 - (t_seg + H), 0) / den
        else:
            v[rows], vh[rows] = -1.0, -1.0
        # Row of t + H in the same segment (and in the index).
        pos = {int(tt): int(r) for tt, r in zip(t, rows)}
        for tt, r in zip(t, rows):
            j = int(tt) + H
            if j < T and k[j] == k[tt] and j in pos:
                nxt[r] = pos[j]
        # H-step action validity (clipped at the episode end), from annotation.action_valid.
        av = pq.read_table(D / info["data_path"].format(episode_chunk=int(ep) // cs, episode_index=int(ep)),
                           columns=["annotation.action_valid"])["annotation.action_valid"].to_numpy(zero_copy_only=False)
        av = np.stack(av)[:, a_idx].all(1)
        assert len(av) == T, ep
        bad = np.concatenate([[0], np.cumsum(~av)])
        fok[rows] = (bad[np.minimum(t + H, T)] - bad[t]) == 0
    # Same-episode success frames: the stored terminal target and the new one agree where the episode is one segment.
    z.update({"value_terminal_st": v, f"value_terminal_st_h{H}": vh, f"next_row_h{H}": nxt, f"fast_ok_{H}": fok})
    np.savez(f"{args.out}_{split}.npz", **z)
    summary["splits"][split] = {
        "frames": n, "episodes": int(len(np.unique(z["episode_index"]))), "multi_segment_episodes": n_multi,
        "value_st_mean": float(v.mean()), "value_st_h_mean": float(vh.mean()),
        "next_row_frac": float((nxt >= 0).mean()), f"fast_ok_{H}_frac": float(fok.mean()),
        "starts_at_minus1_frac": float(np.mean([v[np.flatnonzero(z["episode_index"] == ep)][0] <= -0.999
                                                for ep in np.unique(z["episode_index"])])),
    }
    print(split, json.dumps(summary["splits"][split]), flush=True)
json.dump(summary, open(f"{args.out}_summary.json", "w"), indent=1)
