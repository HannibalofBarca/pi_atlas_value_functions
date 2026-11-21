"""Value-function sample index for Pi-Atlas (pi05_atlas_value*): one sample per valid frame, with RECAP value targets.

Trajectories: each right-arm episode is one trajectory; each eggplant lap (its recorded per-subtask episodes, chained
in subtask_index order, see atlas_laps.py) is one trajectory. Frames: annotation.frame_valid runs (valid_windows.jsonl
valid_runs). Teammates' 5 excluded episodes give no samples (their frames still count in the lap's time); their 28
held-out episodes go to the holdout index.

Targets, both in [-1, 0]:
  value_terminal: reward -1 per step until success (all episodes succeed), Monte Carlo return normalized by the trajectory's
                  own length: -(T - 1 - t) / (T - 1), so every trajectory runs -1 -> 0 (was the task's longest train
                  trajectory T_max, whose start -(T - 1)/(T_max - 1) depends on a length one frame does not show).
  value_dense:    subtask progress -(subtasks remaining after the current + fraction of the current remaining) / N.
                  Subtasks: a lap's recorded episodes; a right-arm episode's FLORA segments (--segments). Overlaps take
                  the latest-started segment; a gap counts as not having started the next one; after the last: 0.
  value_dcost:    discounted subtask cost (--gamma, per frame): -(1/N) * sum over subtasks k not yet finished
                  (end_k > t) of (1 - gamma^(end_k - t)). Equals +1 per subtask completion discounted, minus 1/N per
                  remaining subtask: a far subtask costs ~1/N, a near one less; rises without jumps, 0 after the last.
traj_prompt_ids: per trajectory, its distinct prompt ids (-1 padded), for wrong-subtask negatives in the loader.
Task: right-arm: the recorded task; laps: LAP_PROMPT. Prompt (--prompt): "subtask" (default) gives
"<task>. Subtask: <current subtask>", the current subtask chosen as for value_dense (latest-started overlapping segment;
in a gap the next one; after the last segment the last one); "task" gives the task alone (the v1 runs).
Subtask labels: a lap episode's recorded task; a right-arm segment's FLORA "subtask".

--annotations DIR (lair-nyu/Pi-Atlas_Sanity_Check_Annotations, the v3 runs): right-arm subtasks are the hand-annotated
segments (runs of frames.parquet subtask_index; unannotated frames are a gap) instead of FLORA, and every sample gets
its spatial target: target_label_id (into target_labels; -1 = no target) and target_xyz (target_base, m; 0 when no
target). A frame has a target iff target_valid. Frames from maps with map_clean = false give no samples (their frames
still count in the trajectory's time). For wrong-subtask negatives: traj_prompt_label[traj, k] is the target label of
prompt traj_prompt_ids[traj, k] (majority over its frames) and wrong_xyz[i, k] that target's target_base at the frame
of that prompt's segments nearest in time to sample i (wrong_ok[i, k] false if it has no valid frame). target_status
(sidecar code, -1 none) is kept for observed-only analysis.

    python ickl/tools/atlas_value_index.py OUT_PREFIX --segments FLORA_PRED.jsonl [--prompt subtask|task]
    python ickl/tools/atlas_value_index.py OUT_PREFIX --annotations ANN_DIR
      -> OUT_PREFIX_{train,holdout}.npz (index, prompt_id, prompts, task_id, tasks, weight, value_terminal,
         value_dense, episode_index, traj_id, t, T), OUT_PREFIX_summary.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

D = Path("/scratch/as20424/projects/data/Pi-Atlas_Sanity_Check_Dataset")
TEAM = Path("/scratch/as20424/projects/icl_knowledge_insulation/atlas/teammates_subtask_summary.json")
LAP_PROMPT = "move the eggplant from the table in the living room to the basket in the workshop and back"

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--segments")
ap.add_argument("--annotations")
ap.add_argument("--prompt", choices=("subtask", "task"), default="subtask")
ap.add_argument("--gamma", type=float, default=0.995)
args = ap.parse_args()
assert (args.segments is None) != (args.annotations is None), "give exactly one of --segments / --annotations"

fps = json.load(open(D / "meta/info.json"))["fps"]
eps = sorted((json.loads(l) for l in open(D / "meta/episodes.jsonl")), key=lambda e: e["episode_index"])
length = {e["episode_index"]: e["length"] for e in eps}
row0 = dict(zip(length, np.concatenate([[0], np.cumsum([length[i] for i in sorted(length)])])))
windows = {w["episode_index"]: w for w in map(json.loads, open(D / "meta/conversion/valid_windows.jsonl"))}
team = json.load(open(TEAM))
excluded, holdout = set(team["excluded_episodes"]), set(team["holdout_episodes"])
if args.segments:
    segs = {r["episode_index"]: sorted(r["pred"], key=lambda s: s["t_start"]) for r in map(json.loads, open(args.segments))}
else:
    import pandas as pd

    ann = pd.read_parquet(Path(args.annotations) / "frames.parquet")
    assert len(ann) == sum(length.values()) and (ann["index"].to_numpy() == np.arange(len(ann))).all()
    TARGET_LABELS = sorted(set(ann["target_label"]) - {""})
    a_sub = ann["subtask"].to_numpy()
    a_sid = ann["subtask_index"].to_numpy()
    a_lab = np.array([TARGET_LABELS.index(x) if x else -1 for x in ann["target_label"]], dtype=np.int64)
    a_xyz = np.stack(ann["target_base"].to_numpy()).astype(np.float32)
    a_valid = ann["target_valid"].to_numpy() & np.isfinite(a_xyz).all(1)
    a_clean = ann["map_clean"].to_numpy()
    a_status = ann["target_status"].to_numpy().astype(np.int64)
    segs = {}  # right-arm episodes: runs of one annotated subtask, (start, end) in frames
    for e in eps:
        ep = e["episode_index"]
        r = row0[ep]
        sid = a_sid[r : r + length[ep]]
        cut = np.flatnonzero(np.diff(sid)) + 1
        segs[ep] = [{"t_start": a / fps, "t_end": b / fps, "f": (int(a), int(b)), "subtask": a_sub[r + a]}
                    for a, b in zip(np.r_[0, cut], np.r_[cut, len(sid)]) if sid[a] >= 0]

# Laps (as in atlas_laps.py).
by_src = {(e["source_dataset"], e["source_episode_index"]): e for e in eps}
laps = {}
for m in json.load(open(D / "meta/conversion/manifest.json"))["episodes"]:
    if "subtask_index" in m:
        e = by_src[(os.path.basename(m["source"]), m["episode_index"])]
        laps.setdefault((m["source"], m["cycle_lap"]), []).append((m["subtask_index"], e["episode_index"]))
in_lap = {ep for v in laps.values() for _, ep in v}

# Trajectories: (task, [(episode, frame offset in trajectory)], [(seg start, seg end) in trajectory frames],
# [subtask label per segment]).
trajs = []
ep_task = {e["episode_index"]: e["tasks"][0].strip() for e in eps}
for items in sorted(laps.values(), key=lambda v: min(i[1] for i in v)):
    off, parts, sub = 0, [], []
    for _, ep in sorted(items):
        parts.append((ep, off))
        sub.append((off, off + length[ep]))
        off += length[ep]
    trajs.append((LAP_PROMPT, parts, sub, [ep_task[ep] for _, ep in sorted(items)]))
for e in eps:
    ep = e["episode_index"]
    if ep in in_lap:
        continue
    assert ep in segs, f"right-arm episode {ep} has no FLORA segments"
    trajs.append((e["tasks"][0], [(ep, 0)], [s["f"] if "f" in s else (s["t_start"] * fps, s["t_end"] * fps) for s in segs[ep]],
                  [s["subtask"].strip() for s in segs[ep]]))


def current(x: float, sub) -> tuple[int, bool]:
    """(segment index, inside it): the latest-started segment containing x; else the next one to start (not inside);
    after the last segment: the last one (not inside)."""
    cur = [k for k, (a, b) in enumerate(sub) if a <= x < b]
    if cur:
        return max(cur, key=lambda k: sub[k][0]), True
    nxt = [k for k, (a, _) in enumerate(sub) if a > x]
    return (min(nxt), False) if nxt else (len(sub) - 1, False)


def dense(t: np.ndarray, sub) -> np.ndarray:
    n = len(sub)
    v = np.zeros(len(t))
    for i, x in enumerate(t):
        k, inside = current(x, sub)
        if inside:
            a, b = sub[k]
            v[i] = -((n - 1 - k) + (b - x) / (b - a)) / n
        else:  # before segment k starts, or after the last one ends (k = n - 1 with x >= its end: value 0)
            v[i] = -(n - k) / n if x < sub[k][0] else 0.0
    return v


def dcost(t: np.ndarray, sub) -> np.ndarray:
    ends = np.array([b for _, b in sub], dtype=np.float64)
    left = ends[None, :] - t[:, None]  # frames until each subtask finishes
    return -np.where(left > 0, 1 - args.gamma ** np.maximum(left, 0), 0).sum(1) / len(sub)


T_of = [sum(length[ep] for ep, _ in parts) for _, parts, _, _ in trajs]
tmax = {}
for (p, parts, _, _), T in zip(trajs, T_of):
    if not any(ep in holdout for ep, _ in parts):
        tmax[p] = max(tmax.get(p, 0), T)
tasks = sorted(tmax)
prompt_text = []  # per trajectory: the prompt string of each segment
for p, _, _, labels in trajs:
    prompt_text.append([f"{p}. Subtask: {lab}" if args.prompt == "subtask" else p for lab in labels])
prompts = sorted({s for pt in prompt_text for s in pt})
pid = {s: i for i, s in enumerate(prompts)}
width = max(len(set(pt)) for pt in prompt_text)
traj_prompt_ids = np.array([sorted({pid[s] for s in pt}) + [-1] * (width - len(set(pt))) for pt in prompt_text], dtype=np.int64)
keys = ["index", "prompt_id", "task_id", "value_terminal", "value_dense", "value_dcost", "episode_index", "traj_id", "t", "T"]
if args.annotations:
    keys += ["target_label_id", "target_xyz", "target_status", "wrong_xyz", "wrong_ok"]
    traj_prompt_label = np.full(traj_prompt_ids.shape, -1, dtype=np.int64)
out = {s: {k: [] for k in keys} for s in ("train", "holdout")}
traj_extra = {}
if args.annotations:
    for j, ((p, parts, sub, _), T) in enumerate(zip(trajs, T_of)):
        rows = np.concatenate([row0[ep] + np.arange(length[ep]) for ep, _ in parts])  # trajectory time -> global row
        seg_of = np.array([current(float(x), sub) for x in range(T)])
        seg_pid = np.array([pid[prompt_text[j][k]] for k in range(len(sub))])
        info = []
        for k, q in enumerate(traj_prompt_ids[j]):
            if q < 0:
                info.append((np.zeros(0, np.int64), None))
                continue
            in_q = np.isin(seg_of[:, 0], np.flatnonzero(seg_pid == q)) & (seg_of[:, 1] == 1)
            labs = a_lab[rows[in_q]]
            labs = labs[labs >= 0]
            traj_prompt_label[j, k] = np.bincount(labs).argmax() if len(labs) else -1
            tq = np.flatnonzero(in_q & a_valid[rows] & (a_lab[rows] == traj_prompt_label[j, k]))
            info.append((tq, a_xyz[rows[tq]]))
        traj_extra[j] = (rows, info)
for j, ((p, parts, sub, _), T) in enumerate(zip(trajs, T_of)):
    for ep, off in parts:
        if ep in excluded:
            continue
        f = np.concatenate([np.arange(a, b) for a, b in windows[ep]["valid_runs"]]).astype(np.int64)
        if args.annotations:
            f = f[a_clean[row0[ep] + f]]
            if not len(f):
                continue
        t = off + f
        o = out["holdout" if ep in holdout else "train"]
        o["index"].append(row0[ep] + f)
        o["prompt_id"].append(np.array([pid[prompt_text[j][current(float(x), sub)[0]]] for x in t], dtype=np.int64))
        o["task_id"].append(np.full(len(f), tasks.index(p)))
        o["value_terminal"].append(-(T - 1 - t) / max(T - 1, 1))
        o["value_dense"].append(dense(t.astype(np.float64), sub))
        o["value_dcost"].append(dcost(t.astype(np.float64), sub))
        o["episode_index"].append(np.full(len(f), ep))
        o["traj_id"].append(np.full(len(f), j))
        o["t"].append(t)
        o["T"].append(np.full(len(f), T))
        if args.annotations:
            g = row0[ep] + f
            ok = a_valid[g]
            o["target_label_id"].append(np.where(ok, a_lab[g], -1))
            o["target_xyz"].append(np.where(ok[:, None], np.nan_to_num(a_xyz[g]), 0).astype(np.float32))
            o["target_status"].append(np.where(ok, a_status[g], -1))
            wx = np.zeros((len(f), width, 3), np.float32)
            wok = np.zeros((len(f), width), bool)
            for k, (tq, xyz) in enumerate(traj_extra[j][1]):
                if len(tq):
                    near = np.clip(np.searchsorted(tq, t), 1, len(tq) - 1) if len(tq) > 1 else np.zeros(len(t), np.int64)
                    if len(tq) > 1:
                        near = np.where(np.abs(tq[near - 1] - t) <= np.abs(tq[near] - t), near - 1, near)
                    wx[:, k], wok[:, k] = xyz[near], True
            o["wrong_xyz"].append(wx)
            o["wrong_ok"].append(wok)

summary = {"lap_prompt": LAP_PROMPT, "segments": args.segments, "annotations": args.annotations, "prompt": args.prompt, "gamma": args.gamma, "tmax_frames": tmax,
           "trajectories": len(trajs), "prompts": len(prompts)}
for s, o in out.items():
    a = {k: np.concatenate(v) for k, v in o.items()}
    a["weight"] = np.full(len(a["index"]), 1.0 / len(a["index"]))
    extra = {"target_labels": np.array(TARGET_LABELS), "traj_prompt_label": traj_prompt_label} if args.annotations else {}
    np.savez(f"{args.out}_{s}.npz", prompts=np.array(prompts), tasks=np.array(tasks), traj_prompt_ids=traj_prompt_ids, **extra, **a)
    summary[s] = {
        "frames": int(len(a["index"])), "episodes": int(len(np.unique(a["episode_index"]))),
        "trajectories": int(len(np.unique(a["traj_id"]))),
        **{k: {"mean": round(float(a[k].mean()), 4), "min": round(float(a[k].min()), 4)} for k in ("value_terminal", "value_dense", "value_dcost")},
        "per_task_frames": {p: int((a["task_id"] == i).sum()) for i, p in enumerate(tasks)},
        "prompts_used": int(len(np.unique(a["prompt_id"]))),
    }
    if args.annotations:
        has = a["target_label_id"] >= 0
        summary[s]["target_frac"] = round(float(has.mean()), 4)
        summary[s]["target_label_frames"] = {l: int((a["target_label_id"] == i).sum()) for i, l in enumerate(TARGET_LABELS)}
        summary[s]["target_status_frames"] = {int(c): int((a["target_status"] == c).sum()) for c in np.unique(a["target_status"])}
        summary[s]["target_xyz_mean"] = a["target_xyz"][has].mean(0).round(4).tolist()
        summary[s]["target_xyz_std"] = a["target_xyz"][has].std(0).round(4).tolist()
json.dump(summary, open(f"{args.out}_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
