"""Collect eval_value.py outputs (OUT/<cfg>_<step>_<split>.{json,npz}) into one small JSON for the eval page.
    python pi_atlas/tools/eval_dash.py EVAL_DIR OUT_JSON
Per (cfg, step, split): overall metrics + mean per-EPISODE Spearman(pred, t) (a traj_id can hold several episodes,
one per subtask, each with t from 0; eval_value.py's per-traj number mixes them). For each <split>_wrong with a clean
pass: on frames whose label was changed (target differs from the clean pass), mean pred clean vs wrong, frac lower,
AUROC(clean > wrong). Curves: 6 holdout_new episodes (shared across models), downsampled to <=120 points.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
pat = re.compile(r"(.+)_(\d+)_(old|new)(_wrong)?$")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else float("nan")


def auroc(pos, neg):
    x = np.concatenate([pos, neg])
    rk = np.argsort(np.argsort(x)) + 1.0
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


runs = {}
for j in sorted(src.glob("*.json")):
    m = pat.match(j.stem)
    if m and j.with_suffix(".npz").exists():
        cfg, step, split = m.group(1), int(m.group(2)), m.group(3) + (m.group(4) or "")
        runs.setdefault((cfg, step), {})[split] = (json.load(open(j)), np.load(j.with_suffix(".npz")))

out = {"metrics": [], "per_task": [], "wrong": [], "curves": {}}
for (cfg, step), splits in sorted(runs.items()):
    for s, (r, z) in splits.items():
        eps = np.unique(z["episode_index"])
        ep_rho = [spearman(z["pred"][z["episode_index"] == e], z["t"][z["episode_index"] == e]) for e in eps]
        out["metrics"].append({"cfg": cfg, "step": step, "split": s, **r["overall"], "n_episodes": int(len(eps)),
                               "ep_spearman_t": float(np.nanmean(ep_rho))})
        for task, v in r["per_prompt"].items():
            out["per_task"].append({"cfg": cfg, "step": step, "split": s, "task": task, **v})
    for s in ("old", "new"):
        if s in splits and f"{s}_wrong" in splits:
            c, w = splits[s][1], splits[f"{s}_wrong"][1]
            assert (c["episode_index"] == w["episode_index"]).all() and (c["t"] == w["t"]).all()
            ch = c["target"] != w["target"]
            if ch.sum() == 0:
                continue
            pc, pw = c["pred"][ch], w["pred"][ch]
            out["wrong"].append({"cfg": cfg, "step": step, "split": s, "n_changed": int(ch.sum()), "n_total": int(len(ch)),
                                 "pred_clean": float(pc.mean()), "pred_wrong": float(pw.mean()),
                                 "target_clean": float(c["target"][ch].mean()), "target_wrong": float(w["target"][ch].mean()),
                                 "frac_lower": float((pw < pc).mean()), "auroc": auroc(pc, pw)})

# curves: 6 holdout_new episodes (>=200 frames, spread over start target), chosen once, shared by all models
news = [(k, v) for k, v in sorted(runs.items()) if "new" in v]
if news:
    z = news[0][1]["new"][1]
    eps, lens = np.unique(z["episode_index"], return_counts=True)
    eps = eps[lens >= 200]
    start = np.array([z["target"][z["episode_index"] == e][np.argmin(z["t"][z["episode_index"] == e])] for e in eps])
    pick = sorted({int(p) for p in eps[np.argsort(start)][np.linspace(0, len(eps) - 1, 6).astype(int)]}) if len(eps) else []
    tasks = json.load(open(src / "tasks.json")) if (src / "tasks.json").exists() else None
    for (cfg, step), splits in news:
        files = {k: splits[s][1] for k, s in (("clean", "new"), ("wrong", "new_wrong")) if s in splits}
        for e in pick:
            c = files["clean"]
            m = c["episode_index"] == e
            o = np.argsort(c["t"][m])
            idx = np.linspace(0, m.sum() - 1, min(120, m.sum())).astype(int)
            sel = lambda a: a[m][o][idx].round(4).tolist()
            d = out["curves"].setdefault(str(e), {"t": sel(c["t"].astype(float)), "target": sel(c["target"]),
                                                  "traj_id": int(c["traj_id"][m][0]), "task_id": int(c["task_id"][m][0]),
                                                  "models": {}})
            if "wrong" in files:
                d.setdefault("target_wrong", sel(files["wrong"]["target"]))
            d["models"][f"{cfg}@{step}"] = {k: sel(f["pred"]) for k, f in files.items()}
json.dump(out, open(dst, "w"))
print(json.dumps({"metrics": out["metrics"], "wrong": out["wrong"], "curves": list(out["curves"])}, indent=1))
