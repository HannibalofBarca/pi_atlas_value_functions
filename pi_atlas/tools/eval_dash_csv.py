"""Flatten eval_dash.py output + training_loss.json into the CSVs the eval page loads.
    python pi_atlas/tools/eval_dash_csv.py DASH_DIR INDEX_NPZ   (reads DASH_DIR/{dash,training_loss}.json, writes DASH_DIR/*.csv)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

d, index = Path(sys.argv[1]), sys.argv[2]
dash, loss = json.load(open(d / "dash.json")), json.load(open(d / "training_loss.json"))
tasks = [str(t) for t in np.load(index, allow_pickle=True)["tasks"]]


def write(name, rows):
    with open(d / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(name, len(rows))


write("metrics.csv", [{k: r[k] for k in ("cfg", "step", "split", "n", "n_episodes", "mae", "rmse", "pearson", "spearman",
                                          "ep_spearman_t")} for r in dash["metrics"]])
write("per_task.csv", [{k: r[k] for k in ("cfg", "step", "split", "task", "n", "mae", "rmse", "pearson", "spearman")}
                       for r in dash["per_task"]])
if dash["wrong"]:
    write("wrong.csv", dash["wrong"])
write("training_loss.csv", [{"run": r["run"], "step": r["step"], "loss": r["loss"], "grad_norm": r["grad_norm"]} for r in loss])
rows = []
for ep, c in dash["curves"].items():
    for model, p in c["models"].items():
        for i, t in enumerate(c["t"]):
            rows.append({"episode": int(ep), "traj_id": c["traj_id"], "task": tasks[c["task_id"]], "model": model,
                         "t": t, "target": c["target"][i], "target_wrong": c.get("target_wrong", [None] * len(c["t"]))[i],
                         "pred": p["clean"][i], "pred_wrong": p.get("wrong", [None] * len(c["t"]))[i]})
write("curves.csv", rows)
