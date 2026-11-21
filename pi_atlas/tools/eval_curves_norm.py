"""Per-episode value-vs-time curves for the eval page, predictions rescaled per episode to [-1, 0].
    python pi_atlas/tools/eval_curves_norm.py EVAL_DIR INDEX_DIR OUT_JSON
For every holdout episode (old, new; clean subtask only) and every model in EVAL_DIR: the prediction over the episode
(sorted by t) is min-max rescaled to [-1, 0] using its 1st/99th percentile (so single-frame spikes don't set the
range), then clipped. The target (value_terminal) is min-max rescaled to [-1, 0] per episode too (a flat target, e.g. a
failure at -1, stays as is). Downsampled to <= 150 frames per episode.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

src, idx_dir, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
pat = re.compile(r"(.+)_(\d+)_(old|new)$")
order = ["pi05_atlas_KI_vla_ki", "pi05_atlas_KI_vla_noki", "pi05_recap_full_terminal", "pi05_recap_full_dense"]
out = []
for split in ("old", "new"):
    files = {}
    for f in sorted(src.glob(f"*_{split}.npz")):
        m = pat.match(f.stem)
        if m:
            files[m.group(1)] = np.load(f)
    if not files:
        continue
    z = np.load(idx_dir / f"vki_holdout_{split}.npz")
    tasks = [str(t) for t in z["tasks"]]
    ref = files.get("pi05_recap_full_terminal") or next(iter(files.values()))
    n = len(ref["pred"])
    ep_all, t_all = ref["episode_index"], ref["t"]
    for ep in np.unique(ep_all):
        m = np.flatnonzero(ep_all == ep)
        o = m[np.argsort(t_all[m])]
        sel = o[np.linspace(0, len(o) - 1, min(150, len(o))).astype(int)]
        tv = z["value_terminal"][:n]
        tlo, thi = tv[o].min(), tv[o].max()
        tn = (tv[sel] - tlo) / (thi - tlo) - 1 if thi - tlo > 1e-6 else tv[sel]
        e = {"split": split, "episode": int(ep), "traj_id": int(z["traj_id"][o[0]]), "task": tasks[int(z["task_id"][o[0]])],
             "T": int(z["T"][o[0]]), "t": t_all[sel].astype(int).tolist(),
             "target": np.round(tn, 4).tolist(), "pred": {}}
        for cfg in sorted(files, key=lambda c: order.index(c) if c in order else 99):
            f = files[cfg]
            assert (f["episode_index"] == ep_all).all() and (f["t"] == t_all).all(), cfg
            p = f["pred"][o]
            lo, hi = np.percentile(p, 1), np.percentile(p, 99)
            pn = np.clip((f["pred"][sel] - lo) / max(hi - lo, 1e-6), 0, 1) - 1
            e["pred"][cfg] = np.round(pn, 4).tolist()
        out.append(e)
json.dump({"episodes": out}, open(dst, "w"), separators=(",", ":"))
print(len(out), "episodes;", dst.stat().st_size // 1024, "KB")
