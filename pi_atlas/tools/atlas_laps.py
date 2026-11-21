"""Pi-Atlas_Sanity_Check_Dataset eggplant laps -> inputs for cvpr_annotations' flag_subtasks.py (Qwen step-3 flagger).

Each lap of the eggplant-to-workshop group was recorded as one episode per subtask (meta/conversion/manifest.json:
source, source episode index, cycle_lap, subtask_index). A lap becomes one "episode" whose subtasks are its recorded
episodes in subtask_index order, timed back to back by episode length (frames / fps). The lap id is its first dataset
episode_index; laps.jsonl maps it to every dataset episode in the lap.

    python pi_atlas/tools/atlas_laps.py OUT_DIR   -> OUT_DIR/{pred.jsonl, jobs.jsonl, tasks.json, laps.jsonl}
"""
import json
import os
import sys
from pathlib import Path

D = Path("/scratch/as20424/projects/data/Pi-Atlas_Sanity_Check_Dataset")
TASK = "eggplant workshop loop"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

fps = json.load(open(D / "meta/info.json"))["fps"]
eps = [json.loads(l) for l in open(D / "meta/episodes.jsonl")]
by_src = {(e["source_dataset"], e["source_episode_index"]): e for e in eps}
manifest = json.load(open(D / "meta/conversion/manifest.json"))

laps = {}
for m in manifest["episodes"]:
    if "subtask_index" not in m:
        continue
    e = by_src[(os.path.basename(m["source"]), m["episode_index"])]
    assert e["tasks"] == [m["task"]], (m, e)
    laps.setdefault((m["source"], m["cycle_lap"]), []).append((m["subtask_index"], e["episode_index"], m["task"], e["length"]))

pred, jobs, lap_rows = [], [], []
for (src, lap), items in sorted(laps.items(), key=lambda kv: min(i[1] for i in kv[1])):
    items.sort(key=lambda i: (i[0], i[1]))
    lap_id = min(i[1] for i in items)
    t, segs = 0.0, []
    for k, ep, task, length in items:
        segs.append({"subtask": task, "t_start": round(t, 3), "t_end": round(t + length / fps, 3)})
        t += length / fps
    pred.append({"episode_index": lap_id, "pred": segs})
    jobs.append({"episode_index": lap_id, "task": TASK})
    lap_rows.append({"lap_id": lap_id, "source": src, "cycle_lap": lap,
                     "episodes": [i[1] for i in items], "subtask_index": [i[0] for i in items]})

tasks = {TASK: {
    "task_name": "eggplant workshop loop (one lap = the recorded subtask episodes, in order)",
    "description": "a mobile bimanual robot repeats a loop: it picks up the eggplant at the table in the living room, "
                   "goes to the basket in the workshop, places the eggplant in the basket, picks it up from the basket, "
                   "goes back to the table in the living room and places the eggplant on the table",
    "hands": "not specified in the labels",
    "focus_objects": ["eggplant", "basket", "table"],
}}
for name, rows in (("pred.jsonl", pred), ("jobs.jsonl", jobs), ("laps.jsonl", lap_rows)):
    with open(out / name, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
json.dump(tasks, open(out / "tasks.json", "w"), indent=1)
print(f"{len(pred)} laps, {sum(len(p['pred']) for p in pred)} subtask episodes -> {out}")
