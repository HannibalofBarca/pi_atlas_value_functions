"""CPU dry run of the history and completion-time value runs (pi05_recap_sa_hist8_h30_bellman(_target),
pi05_recap_sa_pdone_td(_target), config.py) before GPU training.

Samples (real frame cache): history frames equal the cache at t - 15 * (16..1) of the same episode, masks False
exactly before the episode start (and with the base camera dropped), the cache covers each sampled episode; the
completion bin is min((seg_end - 1 - t) // 30, 30) on success, 30 on failure / a wrong subtask, and on every
agreement pair bin(t) == bin(t + 30) + 1 (or both 30), i.e. the shifted target is exact on the labels.
Loader: one real batch per config through the data loader (shapes; the Bellman batch holds 2B frames).
Model: dummy-Gemma variant of each config, batch 2 from that loader batch: loss finite, new parameters match the
weight loader's missing_regex, the shift target sums to 1, sample_actions' CDF is monotone.

    python pi_atlas/tools/check_value_hist_pdone.py [CFG ...]
"""
import dataclasses
import os
import re
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import flax.nnx as nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import torch

import openpi.training.config as _config
import openpi.training.data_loader as _dl

CFGS = sys.argv[1:] or ["pi05_recap_sa_hist8_h30_bellman", "pi05_recap_sa_hist8_h30_bellman_target",
                        "pi05_recap_sa_pdone_td", "pi05_recap_sa_pdone_td_target"]
N = 400


class Stub(torch.utils.data.Dataset):
    def __getitem__(self, i):
        img = np.full((3, 224, 224), 0.5, np.float32)
        return {**{f"observation.images.{c}": img.copy() for c in ("zed_left", "left_gripper", "right_gripper")},
                "auxiliary.state_21": np.zeros(21, np.float32), "auxiliary.action_21": np.zeros(21, np.float32)}

    def __len__(self):
        return 10**9


for name in CFGS:
    print(f"=== {name}", flush=True)
    cfg = _config.get_config(name)
    m = cfg.model
    dc = cfg.data.create(cfg.assets_dirs, m)
    print("  history", dc.history, "completion", dc.completion, "next_key", dc.next_key, "num_bins", m.num_bins)
    ds = _dl.VKIIndexDataset(Stub(), dc.sample_index, dc.wrong_label_p, dc.value_key, value_h_key=dc.value_h_key,
                             next_key=dc.next_key, fast_ok_key=dc.fast_ok_key, target_key=dc.target_key,
                             modality_dropout=dc.modality_dropout, history=dc.history, completion=dc.completion,
                             frame_cache=dc.frame_cache)
    z = np.load(dc.sample_index)
    ep, t, T, seg_end, succ = (z[k].astype(np.int64) for k in ("episode_index", "t", "T", "seg_end", "success"))
    rows = np.random.default_rng(0).choice(len(ds), N, replace=False)
    nneg = noff = 0
    for i in rows:
        raw = ds.get(int(i), allow_wrong=True)
        neg = bool(raw["negative"])
        nneg += neg
        if dc.history:
            n, s = dc.history
            fr = t[i] - s * np.arange(n, 0, -1)
            mm = np.load(f"{dc.frame_cache}/observation.images.zed_left/episode_{ep[i]:06d}.npy", mmap_mode="r")
            assert mm.shape[0] == T[i], (ep[i], mm.shape, T[i])
            off = "image_off" in raw and bool(raw["image_off"][0])
            noff += off
            assert raw["history"].shape == (n, 224, 224, 3) and raw["history"].dtype == np.uint8
            want = np.zeros(n, bool) if off else fr >= 0
            assert (raw["history_mask"] == want).all(), (i, raw["history_mask"], fr)
            for j in np.flatnonzero(want):
                assert (raw["history"][j] == mm[fr[j]]).all()
            assert not raw["history"][~want].any()
        if dc.completion:
            k, s = dc.completion
            want = k if (neg or not succ[i]) else min((seg_end[i] - 1 - t[i]) // s, k)
            assert float(raw["value"]) == want, (i, raw["value"], want)
    print(f"  {N} samples ok; negatives {nneg}, base camera off {noff}")
    if dc.completion:
        k, s = dc.completion
        nx = z[dc.next_key].astype(np.int64)
        lab = np.where(succ.astype(bool), np.minimum((seg_end - 1 - t) // s, k), k)
        p = np.flatnonzero(nx >= 0)
        assert (t[nx[p]] == t[p] + s).all() and (ep[nx[p]] == ep[p]).all()
        exp = np.where(lab[nx[p]] + 1 >= k, k, lab[nx[p]] + 1)
        assert (lab[p] == exp).all(), int((lab[p] != exp).sum())
        print(f"  {len(p)} agreement pairs: label(t) == shift(label(t + {s})) on all;",
              "label hist", np.bincount(lab, minlength=k + 1).tolist())

    # In-process loading (the loader's spawn workers would re-run this script).
    loader = _dl.create_data_loader(dataclasses.replace(cfg, num_workers=0), shuffle=True, num_batches=1,
                                    skip_norm_stats=False)
    obs, act = next(iter(loader))
    print("  batch", {k: getattr(v, "shape", None) for k, v in obs.to_dict().items() if k != "image"},
          "actions", act.shape, "history_mask mean", None if obs.history_mask is None else float(obs.history_mask.mean()))
    B = act.shape[0]
    assert obs.state.shape[0] == (2 * B if dc.next_key else B)
    if dc.history:
        assert obs.history.shape[1:] == (dc.history[0], 224, 224, 3) and obs.history.dtype == jnp.float32
        assert float(obs.history.min()) >= -1 and float(obs.history.max()) <= 1

    small = dataclasses.replace(m, paligemma_variant="dummy")
    model = small.create(jax.random.key(0))
    pick = np.r_[0, 1] if not dc.next_key else np.r_[0, 1, B, B + 1]
    o2 = jax.tree.map(lambda a: a[pick], obs)
    a2 = act[:2]
    loss = model.compute_loss(jax.random.key(1), o2, a2, train=True)
    assert loss.shape == (2, 1) and bool(jnp.isfinite(loss).all()), loss
    keys = ["/".join(map(str, k)) for k in flatten_dict(nnx.state(model, nnx.Param).to_pure_dict())]
    new = [k for k in keys if "value" in k or "target" in k]
    rx = re.compile(cfg.weight_loader.missing_regex)
    assert all(rx.fullmatch(p) for p in new if "target_" not in p), new
    print("  loss", np.asarray(loss).ravel().round(3).tolist(), "new params", new)
    cur = jax.tree.map(lambda a: a[:2], o2)
    out = model.sample_actions(jax.random.key(2), cur)
    if dc.completion:
        k = dc.completion[0]
        cdf = np.asarray(out[:, 0, :k])
        assert (np.diff(cdf, axis=-1) >= -1e-6).all() and (cdf <= 1 + 1e-5).all()
        q = np.asarray(jax.nn.softmax(model.logits(cur)[:, 0], -1))
        sh = np.concatenate([np.zeros_like(q[:, :1]), q[:, : k - 1], q[:, k - 1 :].sum(-1, keepdims=True)], -1)
        assert sh.shape == q.shape and np.allclose(sh.sum(-1), 1, atol=1e-5)
        print("  cdf", cdf[0, [0, 9, 29]].round(3).tolist())
    else:
        print("  values", np.asarray(out[:, 0, :2]).round(3).tolist())
print("ALL OK")
