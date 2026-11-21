"""Per task on holdout_new: episode start target, episode length vs train, and mean pred - target per model.
    python pi_atlas/tools/value_start_check.py STORE"""
import numpy as np, sys
S = sys.argv[1]
z = np.load(f"{S}/atlas_full/vki_holdout_new.npz"); tasks = [str(t) for t in z["tasks"]]
tr = np.load(f"{S}/atlas_full/vki_train.npz")
e = np.load(f"{S}/eval/vki_full/pi05_recap_full_terminal_9999_new.npz")
k = np.load(f"{S}/eval/vki_full/pi05_atlas_KI_vla_ki_9999_new.npz")
n = len(e["pred"]); tid = z["task_id"][:n]
print(f"{'task':34s} eps  start_target(min/med/max)  T(min/med/max) trainT(med)  bias_term  bias_ki")
for name in ("freezer", "get soda", "handoff", "microwave", "navigate counterclockwise", "living room to kitchen tool food", "table place pick"):
    j = tasks.index(name); m = tid == j
    eps = np.unique(z["episode_index"][:n][m])
    st, Ts = [], []
    for ep in eps:
        me = z["episode_index"][:n] == ep
        st.append(e["target"][me][np.argmin(z["t"][:n][me])]); Ts.append(z["T"][:n][me][0])
    mtr = tr["task_id"] == j
    trT = [tr["T"][mtr][tr["episode_index"][mtr] == q][0] for q in np.unique(tr["episode_index"][mtr])]
    print(f"{name:34s} {len(eps):3d}  {np.min(st):+.2f}/{np.median(st):+.2f}/{np.max(st):+.2f}            {min(Ts)}/{int(np.median(Ts))}/{max(Ts)}   {int(np.median(trT))}  "
          f"{(e['pred'][m]-e['target'][m]).mean():+.3f}  {(k['pred'][m]-k['target'][m]).mean():+.3f}")
