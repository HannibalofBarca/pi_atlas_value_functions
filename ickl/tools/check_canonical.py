"""Check the canonical-format config: shapes, inversion back to the recorded commands, and where our data falls
inside the teammates' quantile range (normalized values should mostly lie in [-1, 1]).
   ickl/slurm/submit.sh check-canonical -c 4 --mem=16G -t 0:30:00 -- $ICKL_VENV/bin/python ickl/tools/check_canonical.py
"""
import numpy as np
import openpi.training.config as _config
import openpi.training.data_loader as _dl
import openpi.transforms as _t
import openpi.policies.icl_policy as icl

cfg = _config.get_config("pi05_icl_sort_canonical")
dc = cfg.data.create(cfg.assets_dirs, cfg.model)
print("episodes", len(dc.episodes), "norm stats keys", {k: len(v.mean) for k, v in dc.norm_stats.items()})
ds = _dl.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
tds = _dl.TransformedDataset(ds, [*dc.repack_transforms.inputs, *dc.data_transforms.inputs])
norm = _t.Normalize(dc.norm_stats, use_quantiles=dc.use_quantile_norm)
H = cfg.model.action_horizon
rng = np.random.default_rng(0)
idx = [0, len(ds) - 1, *rng.integers(0, len(ds), 38).tolist()]
err, ns, na = 0.0, [], []
for n, i in enumerate(idx):
    raw, s = ds[int(i)], tds[int(i)]
    st, a = np.asarray(s["state"]), np.asarray(s["actions"])
    assert st.shape == (18,) and a.shape == (H, 20), (st.shape, a.shape)
    off = dc.repack_transforms.inputs[1].xyz_offsets[int(raw["episode_index"])]
    for j, arm in enumerate(("left", "right")):
        cmd = np.asarray(raw[f"action.{arm}_ee"], np.float64)
        fk = np.asarray(raw[f"observation.{arm}_ee"], np.float64)
        aa = a[:, 10 * j : 10 * j + 10]
        err = max(err, np.abs(fk[4:7] + aa[:, :3] - off[j] - cmd[:, 4:7]).max())
        r = icl.rot6d_to_rotmat(np.concatenate([aa[:, 3:6], aa[:, 6:9]], -1)).transpose(0, 2, 1)  # rows -> R
        err = max(err, np.abs(r - icl.quat_wxyz_to_rotmat(cmd[:, :4])).max())
        err = max(err, np.abs(aa[:, 9] - np.asarray(raw["action.gripper"])[:, j]).max())
        err = max(err, np.abs(st[9 * j : 9 * j + 3] - fk[4:7]).max())
    o = norm({"state": st, "actions": a})
    ns.append(o["state"]); na.append(o["actions"])
    if n == 0:
        print("state", np.round(st, 3)); print("actions[0]", np.round(a[0], 3)); print("actions[-1]", np.round(a[-1], 3))
ns, na = np.stack(ns), np.concatenate(na)
print(f"max inversion error {err:.2e}")
print("normalized state  frac outside [-1,1] per dim", np.round((np.abs(ns) > 1).mean(0), 2))
print("normalized action frac outside [-1,1] per dim", np.round((np.abs(na) > 1).mean(0), 2))
print("normalized action min/max", np.round(na.min(0), 2), np.round(na.max(0), 2))
assert err < 1e-4
print("OK")
