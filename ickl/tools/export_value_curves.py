"""Per-episode value-curve parameters from the VKI index, for the value-curve comparison page.

For every episode: split, subtask prompt, success, length T, and the parameters that reproduce its targets exactly:
  value_terminal(t) = clip(-(T-1-t)/(Tmax-1), -1, 0)          (failures: -1)
  value_dense(t)    = -((N-1-k) + (T-1-t)/(T-1)) / N           (failures: -1)
Tmax, N and k are recovered from the stored targets and checked against every stored frame.

    python ickl/tools/export_value_curves.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/scratch/as20424/projects/icl_knowledge_insulation/atlas_full")
eps = []
subtask_names = None
for split in ("train", "holdout_old", "holdout_new"):
    z = np.load(ROOT / f"vki_{split}.npz")
    subtask_names = [str(s) for s in z["subtasks"]]
    ei, t, T = z["episode_index"], z["t"], z["T"]
    vt, vd, sub, ok = z["value_terminal"], z["value_dense"], z["subtask_id"], z["success"]
    order = np.argsort(ei, kind="stable")
    bounds = np.flatnonzero(np.diff(ei[order])) + 1
    for g in np.split(order, bounds):
        e = int(ei[g[0]]); TT = int(T[g[0]]); succ = bool(ok[g[0]])
        sid = int(np.bincount(sub[g]).argmax())
        rec = {"ep": e, "split": split, "sub": sid, "T": TT, "ok": succ, "n": int(len(g))}
        if succ and TT > 1:
            tt = t[g].astype(np.float64)
            # Tmax from an unclipped terminal frame; N from the dense slope; k from the dense level.
            m = (vt[g] < -1e-6) & (vt[g] > -1 + 1e-6)  # unclipped frames only
            j = np.flatnonzero(m)[0] if m.any() else None
            tmax = int(round(1 + (TT - 1 - tt[j]) / -vt[g][j])) if j is not None else TT
            if len(g) >= 2:
                a, b = 0, len(g) - 1
                slope = (vd[g][b] - vd[g][a]) / max(tt[b] - tt[a], 1)
                N = int(round(1 / (slope * (TT - 1)))) if slope > 0 else 1
            else:
                N = 1
            k = int(round(N - 1 + N * vd[g][0] + (TT - 1 - tt[0]) / (TT - 1)))
            et = np.clip(-(TT - 1 - tt) / max(tmax - 1, 1), -1, 0)
            ed = -((N - 1 - k) + (TT - 1 - tt) / (TT - 1)) / N
            err = max(np.abs(et - vt[g]).max(), np.abs(ed - vd[g]).max())
            assert err < 2e-3, (split, e, err, tmax, N, k)
            rec.update(tmax=tmax, N=N, k=k)
        eps.append(rec)

out = {"subtasks": subtask_names, "episodes": eps}
Path(sys.argv[1]).write_text(json.dumps(out, separators=(",", ":")))
by = {}
for r in eps:
    by.setdefault(r["split"], [0, 0])[0 if r["ok"] else 1] += 1
print({s: {"success": a, "fail": b} for s, (a, b) in by.items()}, "->", sys.argv[1])
