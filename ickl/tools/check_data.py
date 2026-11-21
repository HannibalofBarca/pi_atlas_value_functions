"""Sanity-check a train config's dataset: episode count, sample shapes, prompt, per-sample load time, and (for the
ICL EE config) that the delta actions / 6D state invert back to the recorded poses.
   ickl/slurm/submit.sh check-data -c 4 --mem=16G -t 0:30:00 -- $ICKL_VENV/bin/python ickl/tools/check_data.py pi05_icl_sort
"""
import sys, time
import numpy as np
import openpi.training.config as _config
import openpi.training.data_loader as _dl
import openpi.policies.icl_policy as icl

cfg = _config.get_config(sys.argv[1])
dc = cfg.data.create(cfg.assets_dirs, cfg.model)
print("episodes", len(dc.episodes), dc.episodes[:5], "...", dc.episodes[-3:])
ds = _dl.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
print("frames", len(ds))
tds = _dl.TransformedDataset(ds, [*dc.repack_transforms.inputs, *dc.data_transforms.inputs])
H = cfg.model.action_horizon
rng = np.random.default_rng(0)
idx = [0, len(ds) - 1, *rng.integers(0, len(ds), 18).tolist()]
t0 = time.time()
samples = [(int(i), tds[int(i)]) for i in idx]
print(f"{(time.time()-t0)/len(idx):.3f} s/sample (incl. 3-cam video decode)")

worst = {"rot": 0.0, "xyz": 0.0, "grip": 0.0, "state": 0.0}
for n, (i, s) in enumerate(samples):
    raw = ds[i]
    L, R, G = (np.asarray(raw[k], dtype=np.float64) for k in icl.ACTION_KEYS)
    assert L.shape == (H + 1, 7) and G.shape == (H + 1, 2), (L.shape, G.shape)
    a, st = np.asarray(s["actions"]), np.asarray(s["state"])
    assert a.shape == (H, icl.ACTION_DIM) and st.shape == (icl.STATE_DIM,), (a.shape, st.shape)
    ab = icl.delta_to_absolute(a, L[0], R[0])
    for name, seq in (("left", L), ("right", R)):
        worst["rot"] = max(worst["rot"], np.abs(ab[f"{name}_rot"] - icl.quat_wxyz_to_rotmat(seq[1:, :4])).max())
        worst["xyz"] = max(worst["xyz"], np.abs(ab[f"{name}_xyz"] - seq[1:, 4:7]).max())
    worst["grip"] = max(worst["grip"], np.abs(ab["gripper"] - G[1:]).max())
    exp_state = np.concatenate([icl.pose7_to_pose9(raw["observation.left_ee"]), icl.pose7_to_pose9(raw["observation.right_ee"]), G[0]])
    worst["state"] = max(worst["state"], np.abs(st - exp_state).max())
    if n < 2:
        print("raw ep", int(raw["episode_index"]), "frame", int(raw["frame_index"]), "prompt", repr(s["prompt"]))
        print({k: np.asarray(v).shape for k, v in s["image"].items()}, "state", st.shape, "actions", a.shape)
        print("state", np.round(st, 3))
        print("actions[0]", np.round(a[0], 4)); print("actions[-1]", np.round(a[-1], 4))
        if int(raw["frame_index"]) == 0:
            print("frame 0: ref == frame 0 command:", np.allclose(L[0], L[1]), "-> actions[0] pose delta", np.round(a[0, :9], 6))
print("max reconstruction error (float32 roundoff expected ~1e-6):", {k: f"{v:.2e}" for k, v in worst.items()})
assert max(worst.values()) < 1e-4, worst
print("OK")
