"""Sample index for the spatial-annotation value runs (pi05_recap_sa_*, config.py) on
adityx23/pi-atlas-full-640p-spatialanno (PI_ATLAS_ATLAS_REPO overrides): per-subtask RECAP terminal targets on the
dataset's merged prompts, plus one spatial target per frame (Luca's one-target-per-subtask recipe, extended to every
prompt), in the robot base frame.

Samples: one per frame whose 21-dim legacy state is fully valid (as vki_index.py). Episodes: success in {success, fail}
(unknown dropped), legacy_21_error not a ValueError, not one of the old Pi-Atlas excluded episodes.

Subtask: the frame's merged prompt (task_index -> meta/tasks.jsonl `task`), verbatim. A segment = a run of frames with
the same prompt in an episode. Task = the subtask (the prompt has no separate task part).
  value_terminal_st      success: -(T_seg - 1 - t_seg) / (T_seg - 1), -1 -> 0 over the segment; failure: -1.
  value_terminal_st_h{H} the same target H frames ahead, held at the segment's end value past its end.
  next_row_h{H}          row (same split file) of frame t + H when it is in the same segment and in the index, else -1.
  fast_ok, fast_ok_{H}   50- / H-step action chunk fully valid on the 21 legacy action dims.
Trajectory (wrong-subtask negatives): a cycle lap (cycle_run_id, cycle_lap); an episode outside a cycle is its own.

Spatial target (target_base, NaN = not given): one object per segment, chosen from the episode's map
(meta/spatial_maps.jsonl objects, spatial/ positions):
  pick / handoff pick / operate / wait / open / close / go to <landmark>: the object the prompt names.
  place X on/in Y (Y plate, basket, drawer, microwave, ...): Y.  place X on the table / place X with no receptacle:
      where X ends up (X's last position in the segment, a static point), as Luca's "table (under X)".
  go to the table / workshop table / table in the living room / living room: the table nearest the robot at the
      segment's end (Luca's "nearest stop").
  "pick up a different item" / "place the item on ...": the object held (status 4) longest in the segment.
  Several instances of the named object (fridge 1 / fridge 2, table #1 / #2, ...): for a pick, the one held longest
  in the segment; otherwise the one nearest the robot base at the segment's last frame with positions.
  No named object in the map, or no position for it at this frame (no map, no row): not given.
Names map prompt words to map names: red chili -> chili, T -> T block, freezer meal -> freezer meal / food, measuring
tape -> tape measure, white bottle -> pill bottle, marker -> red marker, rubik's cube -> rubiks cube, the cube (handoff)
-> black / orange cube.
target_alt[row, j]: the target for traj_prompt_ids[traj, j] at this frame (the wrong subtask of a negative), from
frame t's information only: the named object (place: the named receptacle, else the named object; go to table: the
table nearest the robot now), nearest instance now. Saved as OUT_PREFIX_{split}_target_alt.npy (memmap-able).

Splits (episode level, carried over by source_episode_id from the Pi-Atlas-Full index, atlas_full/vki_*.npz):
  holdout_old / holdout_new: the episodes of those splits; train: the rest of the old train episodes; episodes new in
  this release: ~5% of each first prompt's episodes (>= 1 when >= 10) to holdout_new, seed 0, the rest train.

    python pi_atlas/tools/spatial_index.py OUT_PREFIX [--horizon 30]
      -> OUT_PREFIX_{train,holdout_old,holdout_new}.npz (+ _target_alt.npy), OUT_PREFIX_summary.json
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

STORE = Path(os.environ["PI_ATLAS_STORE"])
HOME = Path(os.environ["HF_LEROBOT_HOME"])
D = HOME / os.environ.get("PI_ATLAS_ATLAS_REPO", "adityx23/pi-atlas-full-640p-spatialanno")
OLD_FULL = HOME / "adityx23/Pi-Atlas-Full"  # the d852ba6 copy the vki_* index was built on
OLD_IDX = STORE / "atlas_full/vki"
OLD_MAP = STORE / "atlas_full/old_to_new.json"

STATE_21 = [f"left_joints.j{i}" for i in range(7)] + [f"right_joints.j{i}" for i in range(7)] + [
    "left_gripper", "right_gripper", "neck_deg.pan", "neck_deg.tilt", "enc_vel.vx", "enc_vel.vy", "enc_vel.wz"]
ACTION_21 = [f"left_joints_cmd.j{i}" for i in range(7)] + [f"right_joints_cmd.j{i}" for i in range(7)] + [
    "right_gripper_cmd", "cmd_vel.vx", "cmd_vel.vy", "cmd_vel.wz", "lift_cmd", "neck_cmd_deg.pan", "neck_cmd_deg.tilt"]
FAST_H = 50

# Prompt noun -> map base names (longest prompt nouns are matched first).
NOUNS = {
    "red chili": ["chili"], "chili": ["chili"], "eggplant": ["eggplant"], "plate": ["plate"], "basket": ["basket"],
    "freezer meal": ["freezer meal", "food"], "tool": ["tool"], "soda": ["soda"], "spray bottle": ["spray bottle"],
    "white bottle": ["pill bottle"], "marker": ["red marker"], "mallet": ["mallet"], "measuring tape": ["tape measure"],
    "rubik's cube": ["rubiks cube"], "yellow cube": ["yellow cube"], "cube": ["black cube", "orange cube"],
    "T": ["T block"], "box": ["box"], "shelf": ["shelf"], "robot": ["robot"], "workshop cabinet": ["workshop cabinet"],
    "fridge": ["fridge"], "freezer": ["freezer"], "microwave": ["microwave"], "left drawer": ["left drawer"],
    "middle drawer": ["middle drawer"], "right drawer": ["right drawer"],
    "drawer": ["drawer", "left drawer", "middle drawer", "right drawer"], "table": ["table"],
}
ORDER = sorted(NOUNS, key=len, reverse=True)
TABLE_GOTOS = {"go to the table", "go to the workshop table", "go to the table in the living room",
               "go to the living room"}
HELD_PROMPTS = {"pick up a different item", "place the item on the drawer", "place the item on the table"}


def base_name(o: str) -> str:
    return re.sub(r" \d+$", "", o.split(" #")[0].split(" (")[0])


def nouns_in(text: str) -> list[str]:
    """Prompt nouns in order of appearance (longest match wins at each position)."""
    found, t = [], f" {text} "
    taken = np.zeros(len(t), bool)
    for n in ORDER:
        for m in re.finditer(rf"(?<=[ ']){re.escape(n)}(?=[ ,.])", t):
            if not taken[m.start():m.end()].any():
                taken[m.start():m.end()] = True
                found.append((m.start(), n))
    return [n for _, n in sorted(found)]


def parse(prompt: str, skill: str):
    """(kind, object noun, receptacle noun). kind: none | named | place | table_goto | held."""
    if prompt in HELD_PROMPTS:
        rec = nouns_in(prompt)[-1:] if prompt.startswith("place") else []
        rec = rec[0] if rec and rec[0] != "table" else None
        return "held", None, rec
    if prompt in TABLE_GOTOS:
        return "table_goto", None, None
    n = nouns_in(prompt)
    if not n or skill in ("explore", "idle", "move", "calibrate", "record", "long horizon"):
        # stay idle (handoff): the cube is the subject; everything else here has no object.
        return ("named", "cube", None) if prompt == "stay idle" else ("none", None, None)
    if skill in ("place", "pick and place") or (skill == "handoff" and prompt.startswith("place")):
        obj = n[0]
        rec = n[1] if len(n) > 1 else None
        return "place", obj, (None if rec == "table" else rec)
    return "named", n[0], None


def se3_inv_apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """world point p (3,) -> base frame per row of T (N, 16 row-major T_world_base)."""
    M = T.reshape(-1, 4, 4)
    return np.einsum("nji,nj->ni", M[:, :3, :3], p[None] - M[:, :3, 3])


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--horizon", type=int, default=30)
ap.add_argument("--holdout-frac", type=float, default=0.05)
args = ap.parse_args()
H = args.horizon

info = json.load(open(D / "meta/info.json"))
fps, cs = info["fps"], info["chunks_size"]
names = {k: info["features"][k]["names"] for k in ("observation.state", "action")}
s_idx = [names["observation.state"].index(n) for n in STATE_21]
a_idx = [names["action"].index(n) for n in ACTION_21]
tasks = {t["task_index"]: t for t in map(json.loads, open(D / "meta/tasks.jsonl"))}
maps = {m["map_index"]: m for m in map(json.loads, open(D / "meta/spatial_maps.jsonl"))}
eps = [json.loads(l) for l in open(D / "meta/episodes.jsonl")]
assert len(eps) == info["total_episodes"]

# Old splits by source_episode_id.
old_eps = {e["episode_index"]: e for e in map(json.loads, open(OLD_FULL / "meta/episodes.jsonl"))}
old_split_by_sid = {}
for s in ("train", "holdout_old", "holdout_new"):
    for i in np.unique(np.load(f"{OLD_IDX}_{s}.npz")["episode_index"]):
        old_split_by_sid[old_eps[int(i)]["source_episode_id"]] = s
excluded_sids = {m["source_episode_id"] for m in json.load(open(OLD_MAP)).values() if m["split"] == "excluded"}

drop = collections.Counter()
usable = []
for e in eps:
    if e["success"] not in ("success", "fail"):
        drop["unknown_success"] += 1
    elif (e["legacy_21_error"] or "").startswith("ValueError"):
        drop["legacy_21_error"] += 1
    elif e["source_episode_id"] in excluded_sids:
        drop["old_excluded"] += 1
    else:
        usable.append(e)

split, new_by_prompt = {}, collections.defaultdict(list)
for e in usable:
    s = old_split_by_sid.get(e["source_episode_id"])
    if s is None:
        split[e["episode_index"]] = "train"
        new_by_prompt[e["tasks"][0]].append(e["episode_index"])
    else:
        split[e["episode_index"]] = s
rng = np.random.default_rng(0)
for p, idx in sorted(new_by_prompt.items()):
    k = int(round(args.holdout_frac * len(idx)))
    if k == 0 and len(idx) >= 10:
        k = 1
    for i in rng.choice(sorted(idx), k, replace=False):
        split[int(i)] = "holdout_new"

subtasks = [tasks[k]["task"] for k in sorted(tasks)]  # subtask_id = task_index
skill_of = [tasks[k]["skill"] for k in sorted(tasks)]
assert [tasks[k]["task_index"] for k in sorted(tasks)] == list(range(len(tasks)))
parsed = [parse(p, s) for p, s in zip(subtasks, skill_of)]

# Pass 1: trajectories and their prompts.
traj_of, trajs = {}, {}
for e in usable:
    key = (e["cycle_run_id"], e["cycle_lap"]) if e["cycle"] and e["cycle_run_id"] else ("ep", e["episode_index"])
    traj_of[e["episode_index"]] = trajs.setdefault(key, [len(trajs), set()])
D_COLS = ["index", "frame_index", "task_index", "annotation.state_valid", "annotation.action_valid",
          "spatial.map_index", "spatial.T_world_base"]

def load(e):
    i = e["episode_index"]
    t = pq.read_table(D / info["data_path"].format(episode_chunk=i // cs, episode_index=i), columns=D_COLS)
    return t


for e in usable:
    ti = pq.read_table(D / info["data_path"].format(episode_chunk=e["episode_index"] // cs,
                                                    episode_index=e["episode_index"]), columns=["task_index"])
    ti = ti["task_index"].to_numpy()
    traj_of[e["episode_index"]][1].update(np.unique(ti).tolist())
width = max(len(s) for _, s in trajs.values())
traj_prompt_ids = np.full((len(trajs), width), -1, np.int64)
for j, s in trajs.values():
    traj_prompt_ids[j, : len(s)] = sorted(s)

how = collections.Counter()
cols = collections.defaultdict(list)
alt_parts, rows_split = [], []
stats = collections.Counter()
for e in usable:
    i, T = e["episode_index"], e["length"]
    t = load(e)
    assert len(t) == T and np.array_equal(t["frame_index"].to_numpy(), np.arange(T)), i
    ti = t["task_index"].to_numpy()
    sv = np.stack(t["annotation.state_valid"].to_numpy(zero_copy_only=False))[:, s_idx].all(1)
    av = np.stack(t["annotation.action_valid"].to_numpy(zero_copy_only=False))[:, a_idx].all(1)
    bad = np.concatenate([[0], np.cumsum(~av)])
    ar = np.arange(T)
    fast = (bad[np.minimum(ar + FAST_H, T)] - bad[:T]) == 0
    fast_h = (bad[np.minimum(ar + H, T)] - bad[:T]) == 0
    mi = t["spatial.map_index"].to_numpy()
    Twb = np.stack(t["spatial.T_world_base"].to_numpy(zero_copy_only=False)).astype(np.float64)
    # Object tracks in base frame: pos[frame, obj] (NaN = no row), status, world.
    m_ids = np.unique(mi[mi >= 0])
    assert len(m_ids) <= 1, (i, m_ids)  # one map per episode
    objs = maps[int(m_ids[0])]["objects"] if len(m_ids) else []
    K = len(objs)
    pos = np.full((T, K, 3), np.nan, np.float32)
    wpos = np.full((T, K, 3), np.nan, np.float32)
    st = np.full((T, K), 3, np.int8)
    sp = D / "spatial" / f"chunk-{i // cs:03d}" / f"episode_{i:06d}.parquet"
    if K and sp.exists():
        s = pq.read_table(sp, columns=["frame_index", "object_index", "status", "world", "base"])
        f, o = s["frame_index"].to_numpy(), s["object_index"].to_numpy()
        pos[f, o] = np.stack(s["base"].to_numpy(zero_copy_only=False))
        wpos[f, o] = np.stack(s["world"].to_numpy(zero_copy_only=False))
        st[f, o] = s["status"].to_numpy()
    bnames = [base_name(o) for o in objs]
    cand = lambda noun: [k for k, b in enumerate(bnames) if b in NOUNS[noun]]  # noqa: E731
    dist = np.linalg.norm(pos[..., :2], axis=-1)  # (T, K) horizontal distance to the base

    def nearest_at_end(ks, s0, s1):
        if len(ks) == 1:
            return ks[0]
        d = dist[s0:s1][:, ks]
        ok = np.flatnonzero(np.isfinite(d).any(1))
        return ks[int(np.nanargmin(d[ok[-1]]))] if len(ok) else None

    def held_longest(ks, s0, s1):
        n = (st[s0:s1][:, ks] == 4).sum(0)
        return ks[int(n.argmax())] if len(ks) and n.max() > 0 else None

    def static_point(k, s0, s1):
        ok = np.flatnonzero(np.isfinite(wpos[s0:s1, k]).all(1))
        return wpos[s0 + ok[-1], k].astype(np.float64) if len(ok) else None

    tgt = np.full((T, 3), np.nan, np.float32)
    ch = np.flatnonzero(ti[1:] != ti[:-1]) + 1
    edges = [0, *ch.tolist(), T]
    v = np.empty(T, np.float32)
    seg_end = np.empty(T, np.int64)
    succ = e["success"] == "success"
    for s0, s1 in zip(edges[:-1], edges[1:]):
        L = s1 - s0
        v[s0:s1] = -(L - 1 - np.arange(L)) / max(L - 1, 1) if succ else -1.0
        seg_end[s0:s1] = s1
        kind, obj, rec = parsed[int(ti[s0])]
        k, point = None, None
        if kind == "held":
            held = held_longest(list(range(K)), s0, s1)
            if rec is not None and cand(rec):
                k = nearest_at_end(cand(rec), s0, s1)
            elif held is not None:
                point = static_point(held, s0, s1)
        elif kind == "table_goto":
            k = nearest_at_end(cand("table"), s0, s1) if cand("table") else None
        elif kind == "place":
            if rec is not None:
                k = nearest_at_end(cand(rec), s0, s1) if cand(rec) else None
            elif cand(obj):
                ko = held_longest(cand(obj), s0, s1)
                ko = ko if ko is not None else nearest_at_end(cand(obj), s0, s1)
                point = static_point(ko, s0, s1) if ko is not None else None
        elif kind == "named" and cand(obj):
            ks = cand(obj)
            k = held_longest(ks, s0, s1) if skill_of[int(ti[s0])] in ("pick", "handoff") else None
            k = k if k is not None else nearest_at_end(ks, s0, s1)
        how[(subtasks[int(ti[s0])], kind, "point" if point is not None else ("track" if k is not None else "none"))] += 1
        if point is not None:
            tgt[s0:s1] = se3_inv_apply(Twb[s0:s1], point)
            tgt[s0:s1][mi[s0:s1] < 0] = np.nan
        elif k is not None:
            tgt[s0:s1] = pos[s0:s1, k]
    end_v = np.where(succ, 0.0, -1.0)
    th = np.minimum(ar + H, T - 1)
    vh = np.where(ar + H < seg_end, v[th], end_v).astype(np.float32)

    # Alternative targets for the trajectory's other prompts, from frame t only.
    tj, _ = traj_of[i]
    alt = np.full((T, width, 3), np.nan, np.float32)
    for j, p in enumerate(traj_prompt_ids[tj]):
        if p < 0:
            continue
        kind, obj, rec = parsed[p]
        noun = "table" if kind == "table_goto" else (rec if kind in ("place", "held") and rec else obj)
        if noun is None or not cand(noun):
            continue
        ks = cand(noun)
        d = dist[:, ks]
        has = np.isfinite(d).any(1)
        pick = np.where(has, np.nanargmin(np.where(np.isfinite(d), d, np.inf), axis=1), 0)
        a = pos[ar, np.array(ks)[pick]]
        a[~has] = np.nan
        alt[:, j] = a

    keep = np.flatnonzero(sv)
    stats["frames"] += T
    stats["state_invalid"] += int((~sv).sum())
    stats["kept"] += len(keep)
    stats["kept_with_target"] += int(np.isfinite(tgt[keep]).all(1).sum())
    cols["index"].append(t["index"].to_numpy()[keep])
    cols["episode_index"].append(np.full(len(keep), i))
    cols["t"].append(keep)
    cols["T"].append(np.full(len(keep), T))
    cols["subtask_id"].append(ti[keep])
    cols["value_terminal_st"].append(v[keep])
    cols[f"value_terminal_st_h{H}"].append(vh[keep])
    cols["seg_end"].append(seg_end[keep])
    cols["fast_ok"].append(fast[keep])
    cols[f"fast_ok_{H}"].append(fast_h[keep])
    cols["traj_id"].append(np.full(len(keep), tj))
    cols["success"].append(np.full(len(keep), succ))
    cols["target_base"].append(tgt[keep])
    alt_parts.append(alt[keep])
    rows_split.append(np.full(len(keep), split[i]))

cols = {k: np.concatenate(v) for k, v in cols.items()}
alt_all = np.concatenate(alt_parts)
rows_split = np.concatenate(rows_split)
cols["task_id"] = cols["subtask_id"].copy()  # task = the subtask (VKIIndexDataset reads a task; the prompt ignores it)

summary = {"dataset": str(D), "revision": (D / ".revision").read_text().strip() if (D / ".revision").exists() else None,
           "horizon": H, "drop_episodes": dict(drop), "frame_stats": dict(stats), "n_subtasks": len(subtasks),
           "n_traj": len(trajs), "traj_prompt_width": width, "splits": {},
           "target_rule": {f"{p} | {k} | {r}": n for (p, k, r), n in sorted(how.items())}}
for s in ("train", "holdout_old", "holdout_new"):
    m = rows_split == s
    out = {k: v[m] for k, v in cols.items()}
    # Row of frame t + H in this split file when it is in the same segment (and kept), else -1.
    n = int(m.sum())
    key = out["episode_index"].astype(np.int64) * 10_000_000 + out["t"]
    order = np.argsort(key)
    want = out["episode_index"].astype(np.int64) * 10_000_000 + out["t"] + H
    pos_ = np.searchsorted(key[order], want)
    pos_ = np.minimum(pos_, n - 1)
    hit = (key[order][pos_] == want) & (out["t"] + H < out["seg_end"])
    out[f"next_row_h{H}"] = np.where(hit, order[pos_], -1).astype(np.int64)
    np.savez(f"{args.out}_{s}.npz", **out, weight=np.ones(n), tasks=np.array(subtasks), subtasks=np.array(subtasks),
             traj_prompt_ids=traj_prompt_ids)
    np.save(f"{args.out}_{s}_target_alt.npy", alt_all[m])
    ep = np.unique(out["episode_index"])
    tv = np.isfinite(out["target_base"]).all(1)
    summary["splits"][s] = {
        "episodes": int(len(ep)), "samples": n,
        "fail_episodes": int(sum(1 for i in ep if eps[i]["success"] == "fail")),
        "target_given_frac": float(tv.mean()) if n else None,
        "next_row_frac": float((out[f"next_row_h{H}"] >= 0).mean()) if n else None,
        "subtask_prompts": int(len(np.unique(out["subtask_id"]))),
        "value_mean": float(out["value_terminal_st"].mean()) if n else None,
    }
json.dump(summary, open(f"{args.out}_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "target_rule"}, indent=1))
