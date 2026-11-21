"""Build the Pi-Atlas sample index for pi05_atlas (DataConfig.sample_index): which chunk starts to train on and the
subtask prompt for each.

Chunk starts: meta/conversion/valid_windows.jsonl valid_action_chunk_start_ranges (50-frame windows inside fresh
robot + ZED rows; half-open), or with --observed-only, the same windows clipped to observed_only_valid_runs (drops
inferred right-gripper rows). Episodes: the teammates' 5 excluded are dropped; their 28 held-out go to the holdout
index (subtask_summary.json of lair-nyu/pi05_sanity_subtasks-step14999).

Prompts (the subtask at the chunk start):
  - one-subtask episodes (the eggplant laps, one recorded episode per subtask): the episode's task string;
  - --segments JSONL ({"episode_index", "pred": [{"subtask", "t_start", "t_end"}]}, seconds), e.g. the reviewed FLORA
    subtasks for the multi-step right-arm episodes. Frames not covered by a segment are dropped (counted).
  - --map JSON {label: prompt} rewrites labels (exact match after strip/lower); unmapped labels pass through.
Weights: --balance none (uniform over chunk starts) or skill (teammates' scheme: each skill gets an equal share,
uniform within it; skill = leading verb of the prompt, see SKILLS; an unknown verb is an error).

    python ickl/tools/atlas_index.py OUT_PREFIX [--segments F] [--map F] [--balance none|skill] [--observed-only]
      -> OUT_PREFIX_train.npz, OUT_PREFIX_holdout.npz, OUT_PREFIX_summary.json
"""
import argparse
import collections
import json
from pathlib import Path
import re

import numpy as np

D = Path("/scratch/as20424/projects/data/Pi-Atlas_Sanity_Check_Dataset")
TEAM = Path("/scratch/as20424/projects/icl_knowledge_insulation/atlas/teammates_subtask_summary.json")
SKILLS = [("pick", r"pick( up)?\b"), ("place", r"(place|put)\b"), ("go to", r"(go|move|navigate|drive) (to|forward|back)\b")]

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--segments")
ap.add_argument("--map")
ap.add_argument("--balance", choices=["none", "skill"], default="none")
ap.add_argument("--observed-only", action="store_true")
args = ap.parse_args()

fps = json.load(open(D / "meta/info.json"))["fps"]
eps = sorted((json.loads(l) for l in open(D / "meta/episodes.jsonl")), key=lambda e: e["episode_index"])
assert [e["episode_index"] for e in eps] == list(range(len(eps)))
row0 = np.concatenate([[0], np.cumsum([e["length"] for e in eps])])  # global LeRobot row of each episode's frame 0
windows = {w["episode_index"]: w for w in map(json.loads, open(D / "meta/conversion/valid_windows.jsonl"))}
team = json.load(open(TEAM))
excluded, holdout = set(team["excluded_episodes"]), set(team["holdout_episodes"])
segments = {}
if args.segments:
    for r in map(json.loads, open(args.segments)):
        segments[r["episode_index"]] = r["pred"]
mapping = {k.strip().lower(): v for k, v in json.load(open(args.map)).items()} if args.map else {}


def prompt_of(label: str) -> str:
    return mapping.get(label.strip().lower(), label.strip())


def skill_of(prompt: str) -> str:
    for name, pat in SKILLS:
        if re.match(pat, prompt.strip().lower()):
            return name
    raise SystemExit(f"--balance skill: no skill for prompt {prompt!r}; extend SKILLS or --map it")


def starts(ep: int) -> np.ndarray:
    w = windows[ep]
    s = np.concatenate([np.arange(a, b) for a, b in w["valid_action_chunk_start_ranges"]] or [np.zeros(0, int)])
    if args.observed_only:  # the whole 50-frame window must lie in one observed-only run
        ok = np.zeros(w["frame_count"] + 1, bool)
        for a, b in w["observed_only_valid_runs"]:
            ok[a : max(a, b - w["window_size"] + 1)] = True
        s = s[ok[s]]
    return s.astype(np.int64)


prompts, pid = [], {}
rows = {"train": [], "holdout": []}
dropped = collections.Counter()
for e in eps:
    ep = e["episode_index"]
    if ep in excluded:
        dropped["excluded episode"] += 1
        continue
    s = starts(ep)
    if ep in segments:
        lab = np.full(len(s), -1)
        t = s / fps
        for seg in segments[ep]:
            p = prompt_of(seg["subtask"])
            k = pid.setdefault(p, len(pid))
            lab[(t >= seg["t_start"]) & (t < seg["t_end"]) & (lab < 0)] = k
        dropped["chunk starts outside every segment"] += int((lab < 0).sum())
        s, lab = s[lab >= 0], lab[lab >= 0]
    elif len(e["tasks"]) == 1 and e["tasks"][0].islower():  # recorded per-subtask episode (eggplant laps)
        lab = np.full(len(s), pid.setdefault(prompt_of(e["tasks"][0]), len(pid)))
    else:
        dropped["episodes without subtasks"] += 1
        continue
    rows["holdout" if ep in holdout else "train"].append((np.full(len(s), ep), row0[ep] + s, lab))

prompts = sorted(pid, key=pid.get)
summary = {"args": vars(args), "dropped": dict(dropped), "prompts": {}}
for split, parts in rows.items():
    ep_, idx, lab = (np.concatenate(x) for x in zip(*parts))
    if args.balance == "skill":
        sk = np.array([skill_of(prompts[k]) for k in lab])
        names, inv, cnt = np.unique(sk, return_inverse=True, return_counts=True)
        w = 1.0 / (len(names) * cnt[inv])
    else:
        w = np.full(len(idx), 1.0 / len(idx))
    np.savez(f"{args.out}_{split}.npz", index=idx, prompt_id=lab.astype(np.int32), prompts=np.array(prompts),
             weight=w, episode_index=ep_)
    for k, p in enumerate(prompts):
        m = lab == k
        if m.any():
            d = summary["prompts"].setdefault(p, {})
            d[f"{split}_episodes"] = int(len(np.unique(ep_[m])))
            d[f"{split}_chunk_starts"] = int(m.sum())
            d[f"{split}_sample_share"] = round(float(w[m].sum()), 4)
    summary[f"{split}_chunk_starts"] = int(len(idx))
    summary[f"{split}_episodes"] = int(len(np.unique(ep_)))
json.dump(summary, open(f"{args.out}_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "prompts"}, indent=1))
for p, d in sorted(summary["prompts"].items(), key=lambda kv: -kv[1].get("train_chunk_starts", 0)):
    print(f"{d.get('train_chunk_starts', 0):7d} {d.get('train_sample_share', 0):.3f}  {p}")
