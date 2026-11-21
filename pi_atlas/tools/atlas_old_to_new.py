"""Map the old Pi-Atlas_Sanity_Check_Dataset episodes (train / 28 holdout / 5 excluded, teammates_subtask_summary.json)
into a newer Pi-Atlas LeRobot dataset by source_episode_id. Metadata only (no parquet / video needed).

    PI_ATLAS_ATLAS_REPO=adityx23/Pi-Atlas-Full python pi_atlas/tools/atlas_old_to_new.py OUT_DIR
      -> OUT_DIR/old_to_new.json {old_episode: {split, source_episode_id, new: [...], task_old, task_new}}
"""
import json
import os
from pathlib import Path
import sys

STORE = Path(os.environ["PI_ATLAS_STORE"])
D = Path(os.environ["HF_LEROBOT_HOME"]) / os.environ.get("PI_ATLAS_ATLAS_REPO", "adityx23/Pi-Atlas-Full")
OLD = Path("/scratch/as20424/projects/data/Pi-Atlas_Sanity_Check_Dataset")
TEAM = STORE / "atlas/teammates_subtask_summary.json"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

eps = [json.loads(l) for l in open(D / "meta/episodes.jsonl")]
by_src = {}
for e in eps:
    by_src.setdefault(e["source_episode_id"], []).append(e["episode_index"])
team = json.load(open(TEAM))
hold, excl = set(team["holdout_episodes"]), set(team["excluded_episodes"])
mapping, counts = {}, {}
for o in map(json.loads, open(OLD / "meta/episodes.jsonl")):
    new = by_src.get(o["source_episode_id"], [])
    split = "holdout" if o["episode_index"] in hold else "excluded" if o["episode_index"] in excl else "train"
    mapping[o["episode_index"]] = {"split": split, "source_episode_id": o["source_episode_id"], "new": new,
                                   "task_old": o["tasks"][0], "task_new": [eps[j]["tasks"][0] for j in new]}
    c = counts.setdefault(split, {"old": 0, "matched": 0, "multi": 0})
    c["old"] += 1
    c["matched"] += bool(new)
    c["multi"] += len(new) > 1
json.dump(mapping, open(out / "old_to_new.json", "w"), indent=1)
print(json.dumps({"dataset": str(D), "counts": counts}, indent=1))
assert all(c["matched"] == c["old"] and c["multi"] == 0 for c in counts.values()), "unmatched / ambiguous old episodes"
