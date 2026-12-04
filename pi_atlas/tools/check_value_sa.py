"""CPU dry run of the spatial-annotation value runs (pi05_recap_sa_*, config.py) before GPU training.

Stage "samples" (no videos needed): VKIIndexDataset over the real index with a stub LeRobot dataset (black images),
through the config's real transforms. Checks per config: prompt format (merged prompt alone; "{x y z}" only in _target
runs, only where the index has a target, rounded as Luca's target_prompt), the value slot, negatives (wrong subtask,
value -1, the wrong subtask's own target), modality dropout rates and image masks, the clean t + H agreement sample
(no dropout, no negative), and that no prompt is truncated.
Stage "loader" (videos or frame cache needed): one real batch per config through the data loader + random-init loss.

    python pi_atlas/tools/check_value_sa.py samples|loader [CFG ...]
"""
import collections
import dataclasses
import os
import re
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import torch

import openpi.training.config as _config
import openpi.training.data_loader as _dl
from openpi import transforms as _transforms

stage = sys.argv[1]
CFGS = sys.argv[2:] or ["pi05_recap_sa_term_st", "pi05_recap_sa_term_st_target", "pi05_recap_sa_term_st_h30_bellman",
                        "pi05_recap_sa_term_st_h30_bellman_target"]
N = 3000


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
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    spatial = dc.target_key is not None
    if stage == "loader":
        loader = _dl.create_data_loader(cfg, shuffle=True, num_batches=1, skip_norm_stats=False)
        obs, act = next(iter(loader))
        print("  batch", {k: getattr(v, "shape", None) for k, v in obs.to_dict().items() if k != "image"},
              "actions", act.shape, "masks", {k: np.asarray(v).mean() for k, v in obs.image_masks.items()})
        continue
    ds = _dl.VKIIndexDataset(Stub(), dc.sample_index, dc.wrong_label_p, dc.value_key, value_h_key=dc.value_h_key,
                             next_key=dc.next_key, fast_ok_key=dc.fast_ok_key, target_key=dc.target_key,
                             modality_dropout=dc.modality_dropout)
    tf = _transforms.compose([*dc.repack_transforms.inputs, *dc.data_transforms.inputs,
                              _transforms.Normalize(dc.norm_stats, use_quantiles=dc.use_quantile_norm),
                              *dc.model_transforms.inputs])
    tok = next(t for t in dc.model_transforms.inputs if hasattr(t, "prompt_format"))
    pg = tok._tok._tokenizer  # noqa: SLF001
    z = np.load(dc.sample_index)
    subs = [str(s) for s in z["subtasks"]]
    rng = np.random.default_rng(0)
    rows = rng.choice(len(ds), N, replace=False)
    c = collections.Counter()
    for i in rows:
        raw = ds.get(int(i), allow_wrong=True)
        out = tf(dict(raw))
        toks = out["tokenized_prompt"][out["tokenized_prompt_mask"]]
        text = pg.decode(toks.tolist())
        m = re.match(r"Task: (.*), State: [-\d ]+;\nAction: $", text)
        assert m, text
        prompt = m.group(1)
        has_t = bool(re.search(r" \{-?\d+\.\d\d -?\d+\.\d\d -?\d+\.\d\d\}$", prompt))
        sub = re.sub(r" \{[^}]*\}$", "", prompt)
        assert sub in subs, sub
        assert spatial or not has_t, prompt
        neg = bool(raw["negative"])
        c["neg"] += neg
        v = float(raw["value"])
        assert (v == -1.0) if neg else (v == float(z[dc.value_key][i])), (v, i)
        assert out["actions"].shape[-1] >= 4 and np.isclose(out["actions"][0, 0], v)
        if not neg:
            assert sub == subs[int(z["subtask_id"][i])]
        else:
            assert sub != subs[int(z["subtask_id"][i])]
        if spatial:
            off = raw["image_off"]
            masks = np.array([bool(out["image_mask"][k]) for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")])
            assert (masks == ~off).all()
            for j, cam in enumerate(("zed_left", "left_gripper", "right_gripper")):
                assert (np.asarray(raw[f"observation.images.{cam}"]).max() == 0) == off[j]
            mode = ("no_cams" if off.all() else "no_wrist_cams" if off[1:].all() and not off[0] else
                    "no_base_cam" if off[0] and not off[1:].any() else "target_or_full")
            c[mode] += 1
            given = np.isfinite(z["target_base"][i]).all()
            c["given_in_index"] += given
            c["target_in_prompt"] += has_t
            if has_t and not neg:
                xyz = [float(x) for x in re.search(r"\{(.*)\}$", prompt).group(1).split()]
                assert np.allclose(xyz, np.round(z["target_base"][i], 2), atol=0.006), (xyz, z["target_base"][i])
            if has_t and neg:
                c["neg_with_target"] += 1
        if dc.next_key:
            j = int(z[dc.next_key][i])
            if j >= 0:
                nxt = ds.get(j, allow_wrong=False)
                assert not bool(nxt["negative"])
                if spatial:
                    assert not nxt["image_off"].any()
                c["pairs"] += 1
        c["max_tokens"] = max(c["max_tokens"], int(out["tokenized_prompt_mask"].sum()))
    print(f"  {N} samples OK; max prompt tokens {c['max_tokens']} / {tok.max_len}; counts {dict(c)}")
    print("  example prompt:", prompt)
