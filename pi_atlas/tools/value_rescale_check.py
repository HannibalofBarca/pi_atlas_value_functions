"""Rescaled (per-episode [-1,0]) fit of terminal vs dense value models on holdout_new, plus each model's raw
prediction range per episode (rescaling divides by it, so a small range amplifies noise).
    python pi_atlas/tools/value_rescale_check.py STORE"""
import sys
import numpy as np
S = sys.argv[1]
z = np.load(f"{S}/atlas_full/vki_holdout_new.npz")
R = {c: np.load(f"{S}/eval/vki_full/{c}_new.npz") for c in
     ("pi05_recap_full_terminal_9999", "pi05_recap_full_dense_4000", "pi05_atlas_KI_vla_ki_9999")}
ref = R["pi05_recap_full_terminal_9999"]; n = len(ref["pred"])
ok = z["success"][:n]
print(f"{'model':32s} rescaled MAE  rescaled pearson  raw pred range (med)  raw target range (med)  "
      "rescaled MAE: small-range half / large-range half")
for c, f in R.items():
    maes, rs, prs, trs = [], [], [], []
    for ep in np.unique(ref["episode_index"]):
        m = np.flatnonzero(ref["episode_index"] == ep); m = m[np.argsort(ref["t"][m])]
        if not ok[m[0]] or len(m) < 50:
            continue
        p, y = f["pred"][m], f["target"][m]
        lo, hi = np.percentile(p, [1, 99]); pn = np.clip((p - lo) / max(hi - lo, 1e-6), 0, 1) - 1
        yn = (y - y.min()) / max(y.max() - y.min(), 1e-6) - 1
        maes.append(np.abs(pn - yn).mean()); rs.append(np.corrcoef(pn, yn)[0, 1]); prs.append(hi - lo); trs.append(y.max() - y.min())
    maes, prs = np.array(maes), np.array(prs); k = prs <= np.median(prs)
    print(f"{c:32s} {maes.mean():.3f}         {np.nanmean(rs):.3f}             {np.median(prs):.3f}                 "
          f"{np.median(trs):.3f}                  {maes[k].mean():.3f} / {maes[~k].mean():.3f}   (n={len(maes)})")
