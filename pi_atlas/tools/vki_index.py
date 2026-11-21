"""Sample index for VKI (value knowledge insulation, models/pi_atlas_KI.py) on Pi-Atlas (default adityx23/Pi-Atlas-Full;
PI_ATLAS_ATLAS_REPO overrides).

One sample per frame whose 21-dim legacy state (auxiliary.state_21) is fully valid. Per sample: the task prompt, the
current subtask (the backbone's first target), the RECAP terminal value, and whether the 50-step FAST action chunk is
fully valid (else the FAST loss is masked for that sample).

Episodes: parquet present (an incomplete upload is skipped), success in {success, fail} (unknown dropped),
legacy_21_error null (the 21-dim layout is broken there).
Splits (episode level):
  holdout_old: the old Pi-Atlas 28 held-out episodes (old_to_new.json), for VKI vs the existing value2/value3 models.
  holdout_new: ~5% of each subtask prompt's episodes (>= 1 when the prompt has >= 10), seed 0, drawn only from episodes
               outside the old Pi-Atlas set (so the old models never trained on them).
  train:       the rest; the old 5 excluded episodes are dropped everywhere.
Value (RECAP terminal, per subtask episode, arXiv 2511.14759 Eq. 5 with no discount): reward -1 per step, 0 at the end
of a success; normalized by the episode's own length (not RECAP's per-prompt longest episode T_max, whose start value
-(T - 1)/(T_max - 1) depends on the episode length, which one frame does not show): v_t = -(T - 1 - t) / (T - 1), so
every success runs -1 -> 0 (= value_dense when N = 1). A failure is -1 throughout.
Value dense (v2 recipe, gamma 1): progress over the cycle lap, -((N - 1 - k) + (T - 1 - t) / (T - 1)) / N with N =
num_subtasks, k = subtask_index (outside a cycle N = 1, k = 0); 0 at the end of the lap's last subtask; failures -1.
Subtask: the episode's prompt; an annotated multi-segment episode (annotation.segments) takes the segment covering
the frame (else the last one started; before the first: the first).
Task: --tasks JSON {cycle: task sentence}; missing cycles fall back to the cycle id with "_"/"-" -> " " (placeholder
until the task labels arrive). Episodes outside a cycle use their own prompt as the task.
Trajectory (wrong-subtask negatives): a cycle lap (cycle_run_id, cycle_lap); an episode outside a cycle is its own.
traj_prompt_ids[traj] = its distinct subtask ids (-1 padded).
Validity: state_ok = annotation.state_valid on the 21 legacy state components; act_ok = annotation.action_valid on the
21 legacy action components; fast_ok[t] = act_ok on t..min(t + H - 1, T - 1).

    python pi_atlas/tools/vki_index.py OUT_PREFIX [--tasks TASKS.json] [--horizon 50]
      -> OUT_PREFIX_{train,holdout_old,holdout_new}.npz, OUT_PREFIX_summary.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

STORE = Path(os.environ["PI_ATLAS_STORE"])
D = Path(os.environ["HF_LEROBOT_HOME"]) / os.environ.get("PI_ATLAS_ATLAS_REPO", "adityx23/Pi-Atlas-Full")
OLD_MAP = Path(os.environ.get("PI_ATLAS_OLD_MAP", STORE / "atlas_full/old_to_new.json"))

STATE_21 = [f"left_joints.j{i}" for i in range(7)] + [f"right_joints.j{i}" for i in range(7)] + [
    "left_gripper", "right_gripper", "neck_deg.pan", "neck_deg.tilt", "enc_vel.vx", "enc_vel.vy", "enc_vel.wz"]
ACTION_21 = [f"left_joints_cmd.j{i}" for i in range(7)] + [f"right_joints_cmd.j{i}" for i in range(7)] + [
    "right_gripper_cmd", "cmd_vel.vx", "cmd_vel.vy", "cmd_vel.wz", "lift_cmd", "neck_cmd_deg.pan", "neck_cmd_deg.tilt"]

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tasks")
ap.add_argument("--horizon", type=int, default=50)
ap.add_argument("--holdout-frac", type=float, default=0.05)
args = ap.parse_args()

info = json.load(open(D / "meta/info.json"))
fps, cs = info["fps"], info["chunks_size"]
names = {k: info["features"][k]["names"] for k in ("observation.state", "action", "auxiliary.state_21", "auxiliary.action_21")}
# Sanity: the legacy layout is what we think it is (same order, mapped components exist).
assert len(names["auxiliary.state_21"]) == len(STATE_21) == 21 and len(names["auxiliary.action_21"]) == len(ACTION_21) == 21
s_idx = [names["observation.state"].index(n) for n in STATE_21]
a_idx = [names["action"].index(n) for n in ACTION_21]
task_map = json.load(open(args.tasks)) if args.tasks else {}

eps = [json.loads(l) for l in open(D / "meta/episodes.jsonl")]
present = [e for e in eps if (D / info["data_path"].format(episode_chunk=e["episode_index"] // cs,
                                                            episode_index=e["episode_index"])).exists()]
drop = {"unknown_success": 0, "legacy_21_error": 0, "old_excluded": 0, "missing_parquet": len(eps) - len(present)}
old = json.load(open(OLD_MAP))
old_split = {n: m["split"] for m in old.values() for n in m["new"]}
usable = []
for e in present:
    if e["success"] not in ("success", "fail"):
        drop["unknown_success"] += 1
    elif (e["legacy_21_error"] or "").startswith("ValueError"):  # other notes (repair overlays) are not errors
        drop["legacy_21_error"] += 1
    elif old_split.get(e["episode_index"]) == "excluded":
        drop["old_excluded"] += 1
    else:
        usable.append(e)

# Splits.
rng = np.random.default_rng(0)
split = {}
by_prompt = {}
for e in usable:
    i = e["episode_index"]
    if old_split.get(i) == "holdout":
        split[i] = "holdout_old"
    else:
        split[i] = "train"
        if i not in old_split:
            by_prompt.setdefault(e["tasks"][0], []).append(i)
for p, idx in sorted(by_prompt.items()):
    k = int(round(args.holdout_frac * len(idx)))
    if k == 0 and len(idx) >= 10:
        k = 1
    for i in rng.choice(sorted(idx), k, replace=False):
        split[int(i)] = "holdout_new"



def task_of(e):
    if e["cycle"]:
        return task_map.get(e["cycle"], e["cycle"].replace("_", " ").replace("-", " "))
    return e["tasks"][0]


tasks, subtasks = [], []
tid = lambda s: tasks.index(s) if s in tasks else (tasks.append(s) or len(tasks) - 1)  # noqa: E731
sid = lambda s: subtasks.index(s) if s in subtasks else (subtasks.append(s) or len(subtasks) - 1)  # noqa: E731
trajs = {}
cols = {k: [] for k in ("index", "episode_index", "t", "T", "task_id", "subtask_id", "value_terminal", "fast_ok",
                        "traj_id", "success", "value_dense")}
rows_split = []
H = args.horizon
stats = {"frames": 0, "state_invalid": 0, "fast_invalid": 0}
for e in usable:
    i, T, prompt = e["episode_index"], e["length"], e["tasks"][0]
    t = pq.read_table(D / info["data_path"].format(episode_chunk=i // cs, episode_index=i),
                      columns=["index", "frame_index", "annotation.state_valid", "annotation.action_valid"])
    assert len(t) == T and np.array_equal(t["frame_index"].to_numpy(), np.arange(T)), i
    sv = np.stack(t["annotation.state_valid"].to_numpy(zero_copy_only=False))[:, s_idx].all(1)
    av = np.stack(t["annotation.action_valid"].to_numpy(zero_copy_only=False))[:, a_idx].all(1)
    # fast_ok[t]: all of act_ok[t : t+H] (clipped at the episode end), via a running count of invalid frames.
    bad = np.concatenate([[0], np.cumsum(~av)])
    fast = (bad[np.minimum(np.arange(T) + H, T)] - bad[:T]) == 0
    stats["frames"] += T
    stats["state_invalid"] += int((~sv).sum())
    stats["fast_invalid"] += int((sv & ~fast).sum())
    # Subtask per frame.
    seg = (e.get("annotation") or {}).get("segments") or []
    frame_sub = np.full(T, sid(prompt))
    if len(seg) > 1:
        ms = np.arange(T) / fps * 1000
        starts = np.array([s["start_ms"] for s in seg])
        order = np.argsort(starts)
        k = np.searchsorted(starts[order], ms, side="right") - 1
        k = np.maximum(k, 0)
        frame_sub = np.array([sid(seg[order[j]]["label"]) for j in range(len(seg))])[k]
    # Value.
    if e["success"] == "success":
        v = -(T - 1 - np.arange(T)) / max(T - 1, 1)
    else:
        v = np.full(T, -1.0)
    # Dense (v2 recipe, gamma 1): progress over the cycle lap, -(subtasks left after this one + fraction of this one
    # left) / N, N = num_subtasks, this one = subtask_index; outside a cycle N = 1. A failed attempt is -1 throughout.
    if e["success"] == "success":
        n_sub, k_sub = (e["num_subtasks"], e["subtask_index"]) if e["cycle"] and e["num_subtasks"] else (1, 0)
        vd = -((n_sub - 1 - k_sub) + (T - 1 - np.arange(T)) / max(T - 1, 1)) / n_sub
    else:
        vd = np.full(T, -1.0)
    key = (e["cycle_run_id"], e["cycle_lap"]) if e["cycle"] and e["cycle_run_id"] else ("ep", i)
    traj = trajs.setdefault(key, (len(trajs), set()))
    traj[1].update(np.unique(frame_sub).tolist())
    keep = np.flatnonzero(sv)
    cols["index"].append(t["index"].to_numpy()[keep])
    cols["episode_index"].append(np.full(len(keep), i))
    cols["t"].append(keep)
    cols["T"].append(np.full(len(keep), T))
    cols["task_id"].append(np.full(len(keep), tid(task_of(e))))
    cols["subtask_id"].append(frame_sub[keep])
    cols["value_terminal"].append(v[keep].astype(np.float32))
    cols["value_dense"].append(vd[keep].astype(np.float32))
    cols["fast_ok"].append(fast[keep])
    cols["traj_id"].append(np.full(len(keep), traj[0]))
    cols["success"].append(np.full(len(keep), e["success"] == "success"))
    rows_split.append(np.full(len(keep), split[i]))

cols = {k: np.concatenate(v) for k, v in cols.items()}
rows_split = np.concatenate(rows_split)
width = max(len(s) for _, s in trajs.values())
traj_prompt_ids = np.full((len(trajs), width), -1, np.int64)
for _, (j, s) in trajs.items():
    traj_prompt_ids[j, : len(s)] = sorted(s)

summary = {"dataset": str(D), "horizon": H, "drop_episodes": drop, "frame_stats": stats, "tasks": tasks,
           "n_subtasks": len(subtasks), "task_map_given": sorted(task_map), "n_traj": len(trajs), "splits": {}}
for s in ("train", "holdout_old", "holdout_new"):
    m = rows_split == s
    out = {k: v[m] for k, v in cols.items()}
    np.savez(f"{args.out}_{s}.npz", **out, weight=np.ones(m.sum()), tasks=np.array(tasks),
             subtasks=np.array(subtasks), traj_prompt_ids=traj_prompt_ids)
    ep = np.unique(out["episode_index"])
    summary["splits"][s] = {
        "episodes": int(len(ep)), "samples": int(m.sum()),
        "fail_episodes": int(sum(1 for i in ep if eps[i]["success"] == "fail")),
        "fast_ok_frac": float(out["fast_ok"].mean()) if m.any() else None,
        "value_mean": float(out["value_terminal"].mean()) if m.any() else None,
        "value_dense_mean": float(out["value_dense"].mean()) if m.any() else None,
        "subtask_prompts": int(len(np.unique(out["subtask_id"]))),
    }
json.dump(summary, open(f"{args.out}_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
