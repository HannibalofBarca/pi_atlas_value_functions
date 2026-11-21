"""Export value-function results to JSON row files for the results dashboard.

    python ickl/tools/value_dash_data.py OUT_DIR
      -> OUT_DIR/holdout_metrics.json   one row per (checkpoint, scope): mae, rmse, pearson, spearman, n
         OUT_DIR/training_loss.json     one row per logged step per run: loss, grad_norm
         OUT_DIR/holdout_curves.json    per-frame target and prediction on the holdout trajectories, every 10th frame
         OUT_DIR/wrong_label.json       v2 only: clean vs wrong-subtask prediction on the same frames, per scope
Runs: v1 (pi05_atlas_value_<t>, task prompt, index atlas/value_*) and v2 (pi05_atlas_value2_<t>, task + subtask prompt,
5% wrong-subtask negatives, index atlas/value_v2s_*). Checkpoint label "<version> <target> @ <step>".
"""
import glob
import json
import os
import re
import sys

import numpy as np

S = "/scratch/as20424/projects/icl_knowledge_insulation"
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
SHORT = {"Place the Red Chili on the Plate using the right arm": "Chili on plate",
         "move the eggplant from the table in the living room to the basket in the workshop and back": "Eggplant lap"}
INDEX = {"v1": "atlas/value", "v2": "atlas/value_v2s"}


def auroc(pos, neg):
    """P(a clean-label prediction > a wrong-label prediction), ties count half."""
    allv = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(allv, kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, r)
    r = (sums / cnt)[inv]
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


evals = sorted(f for d in ("value_test", "value_v1_mid", "value_v1", "value_v2") for f in glob.glob(f"{S}/eval/{d}/*_holdout.json"))
metrics, curves, wrong = [], [], []
for f in evals:
    r = json.load(open(f))
    m = re.search(r"pi05_atlas_value(2?)_(dense|terminal|dcost)_(\d+)_holdout", f)
    ver, target, step = ("v2" if m.group(1) else "v1"), m.group(2), int(m.group(3))
    ckpt = f"{ver} {target} @ {step}"
    for scope, d in [("All held-out", r["overall"])] + [(SHORT.get(p, p), v) for p, v in r["per_prompt"].items()]:
        metrics.append({"checkpoint": ckpt, "version": ver, "target": target, "step": step, "scope": scope, "n": d["n"],
                        "mae": round(d["mae"], 4), "rmse": round(d["rmse"], 4), "pearson": round(d["pearson"], 4),
                        "spearman": round(d["spearman"], 4)})
    z = np.load(f.replace(".json", ".npz"))
    idx = json.load(open(f"{S}/{INDEX[ver]}_summary.json"))
    names = sorted(idx["tmax_frames"])  # task ids index this sorted list (atlas_value_index.py)
    # Trajectory length T of each frame (eval rows are the first rows of the holdout index, in order).
    T = np.load(f"{S}/{INDEX[ver]}_holdout.npz")["T"][: len(z["pred"])]
    task_id = z["task_id"] if "task_id" in z.files else z["prompt_id"]  # v1 evals: one prompt per task
    tmax = np.array([idx["tmax_frames"][names[int(k)]] for k in task_id])
    # Terminal: -(T-1-t)/(T_max-1) rescaled to -(T-1-t)/(T-1), the fraction of this trajectory left; others as is.
    scale = (tmax - 1) / (T - 1) if target == "terminal" else np.ones(len(T))
    fw = f.replace("_holdout.json", "_holdout_wrong.npz")
    zw = np.load(fw) if os.path.exists(fw) else None
    if zw is not None:
        assert len(zw["pred"]) == len(z["pred"]) and (zw["t"] == z["t"]).all()
        # The loader swaps a frame's prompt only when its trajectory has another prompt: keep those frames.
        tpi = np.load(f"{S}/{INDEX[ver]}_holdout.npz")["traj_prompt_ids"]
        sw = (tpi[z["traj_id"]] >= 0).sum(1) > 1
        for scope, sel in [("All held-out", sw)] + [(SHORT.get(names[k], names[k]), sw & (task_id == k)) for k in np.unique(task_id)]:
            if sel.sum() == 0:
                continue
            pc, pw = z["pred"][sel], zw["pred"][sel]
            wrong.append({"checkpoint": ckpt, "target": target, "step": step, "scope": scope, "n": int(sel.sum()),
                          "clean_mean": round(float(pc.mean()), 4), "wrong_mean": round(float(pw.mean()), 4),
                          "wrong_mae_to_minus1": round(float(np.abs(pw + 1).mean()), 4),
                          "frac_wrong_below_clean": round(float((pw < pc).mean()), 4),
                          "auroc": round(auroc(pc, pw), 4)})
    for j in np.unique(z["traj_id"]):
        sel = np.where(z["traj_id"] == j)[0]
        sel = sel[np.argsort(z["t"][sel])][::10]
        for i in sel:
            row = {"checkpoint": ckpt, "trajectory": int(j), "task": SHORT.get(names[int(task_id[i])]),
                   "episode": int(z["episode_index"][i]), "t_s": round(float(z["t"][i]) / 30, 2),
                   "target": round(float(z["target"][i]), 4), "pred": round(float(z["pred"][i]), 4),
                   "scale": round(float(scale[i]), 4),
                   "target_scaled": round(float(z["target"][i] * scale[i]), 4),
                   "pred_scaled": round(float(z["pred"][i] * scale[i]), 4)}
            if zw is not None:
                row["pred_wrong"] = round(float(zw["pred"][i]), 4)
            curves.append(row)

loss = []
for ver, cfg, tag in (("v1", "pi05_atlas_value", "v1"), ("v2", "pi05_atlas_value2", "v2")):
    for t in ("terminal", "dense", "dcost"):
        for L in sorted(glob.glob(f"{S}/logs/train_{cfg}_{t}_{tag}_*.log")):
            for line in open(L, errors="ignore"):
                m = re.search(r"Step (\d+): grad_norm=([0-9.]+), loss=([0-9.]+)", line)
                if m:
                    loss.append({"run": f"{ver} {t}", "version": ver, "target": t, "step": int(m.group(1)),
                                 "grad_norm": float(m.group(2)), "loss": float(m.group(3))})

for name, rows in (("holdout_metrics", metrics), ("training_loss", loss), ("holdout_curves", curves), ("wrong_label", wrong)):
    json.dump(rows, open(f"{out}/{name}.json", "w"))
    print(name, len(rows), os.path.getsize(f"{out}/{name}.json"))
