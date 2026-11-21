"""CPU check of the v3 (spatial-target) value pipeline, pi05_atlas_value3_*.
  1. loader items: prompt = index prompt + ". Target: ..." matching target_label_id / target_xyz, "target" [x, y, z, 1];
     no target -> no suffix and target valid 0; the longest prompt is not truncated;
  2. wrong-subtask negatives (p = 1 and the config's p): value -1, subtask from the same trajectory, target label =
     traj_prompt_label of that subtask, position = wrong_xyz;
  3. model: real batch -> loss / predicted value; the target token changes the output when valid and is ignored when
     masked; pi05_base merge (missing keys = value head + target MLP only).

    PI_ATLAS_CHECK_CFG=pi05_atlas_value3_dense python pi_atlas/tools/check_atlas_value3.py
"""
import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import re

import flax.nnx as nnx
import flax.traverse_util as tu
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
import openpi.training.config as _config
import openpi.training.data_loader as _dl

cfg = _config.get_config(os.environ.get("PI_ATLAS_CHECK_CFG", "pi05_atlas_value3_dense"))
z = np.load(cfg.data.sample_index)
labels = [str(x) for x in z["target_labels"]]
prompts = [str(p) for p in z["prompts"]]
rng = np.random.default_rng(0)


class Stub:
    def __getitem__(self, i):
        return {}


def suffix(lab, xyz):
    return f". Target: {labels[lab]} at x {xyz[0]:.2f} y {xyz[1]:.2f} z {xyz[2]:.2f}"


# 1. clean items
ds = _dl.SampleIndexDataset(Stub(), cfg.data.sample_index, cfg.data.value_key, 0.0)
idx = np.r_[rng.choice(len(z["index"]), 3000, replace=False), np.flatnonzero(z["target_label_id"] < 0)[:50]]
for i in idx:
    it, lab = ds[int(i)], int(z["target_label_id"][i])
    if lab >= 0:
        assert it["prompt"] == prompts[z["prompt_id"][i]] + suffix(lab, z["target_xyz"][i]), it["prompt"]
        assert np.allclose(it["target"], [*z["target_xyz"][i], 1.0])
    else:
        assert it["prompt"] == prompts[z["prompt_id"][i]] and it["target"][3] == 0
    assert it["value"] == np.float32(z[cfg.data.value_key][i])
print(f"1. {len(idx)} clean items OK ({(z['target_label_id'][idx] < 0).sum()} without target); e.g. {ds[int(idx[0])]['prompt']!r}")

# 2. negatives
for p in (1.0, cfg.data.wrong_label_p):
    ds = _dl.SampleIndexDataset(Stub(), cfg.data.sample_index, cfg.data.value_key, p)
    swapped = 0
    for i in rng.choice(len(z["index"]), 3000, replace=False):
        it, j = ds[int(i)], z["traj_id"][i]
        base = it["prompt"].split(". Target: ")[0]
        if base == prompts[z["prompt_id"][i]]:
            continue
        swapped += 1
        assert it["value"] == -1.0
        k = list(z["traj_prompt_ids"][j]).index(prompts.index(base))
        lab = z["traj_prompt_label"][j, k]
        if lab >= 0 and z["wrong_ok"][i, k]:
            assert it["prompt"] == base + suffix(lab, z["wrong_xyz"][i, k]) and it["target"][3] == 1
        else:
            assert ". Target:" not in it["prompt"] and it["target"][3] == 0
    print(f"2. wrong_label_p={p}: swapped {swapped}/3000, targets consistent")

# 1b. longest prompt: token count
data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
tok = [t for t in data_config.model_transforms.inputs if type(t).__name__ == "TokenizePrompt"][0]
longest = max(prompts, key=len) + suffix(0, [-12.34, -12.34, -12.34])
toks, mask = tok.tokenizer.tokenize(longest, np.ones(32, np.float32) * 0.99)
print(f"1b. longest prompt uses {mask.sum()} of {len(mask)} tokens")
assert mask.sum() < len(mask), "prompt may be truncated"

# 3. model
loader = _dl.create_torch_data_loader(data_config, cfg.model, cfg.model.action_horizon, 4, shuffle=True, num_batches=1,
                                      num_workers=0, seed=0)
obs, act = next(iter(loader))
print("3. batch target", np.asarray(obs.target), "values", np.asarray(act[:, 0, 0]))
model = cfg.model.create(jax.random.key(0))
loss = model.compute_loss(jax.random.key(1), obs, act, train=True)
lg = model.logits(_model.preprocess_observation(None, obs))
print(f"   random-init loss {np.asarray(loss).ravel()} (log 201 = {np.log(201):.3f})")
moved = dataclasses.replace(obs, target=obs.target.at[:, :3].add(1.0))
d_valid = float(jnp.abs(model.logits(_model.preprocess_observation(None, moved)) - lg).max())
off = dataclasses.replace(obs, target=obs.target.at[:, 3].set(0.0))
off2 = dataclasses.replace(off, target=off.target.at[:, :3].add(1.0))
lo = model.logits(_model.preprocess_observation(None, off))
d_masked = float(jnp.abs(model.logits(_model.preprocess_observation(None, off2)) - lo).max())
print(f"   moving xyz by 1 m: max logit change {d_valid:.4g} (valid), {d_masked:.4g} (masked)")
assert d_valid > 0 and d_masked == 0
shape = nnx.state(model).to_pure_dict()
loaded = cfg.weight_loader.load(shape)
ref, got = tu.flatten_dict(shape, sep="/"), tu.flatten_dict(loaded, sep="/")
assert set(ref) == set(got) and all(ref[k].shape == got[k].shape for k in got)
fresh = sorted(k for k in got if np.array_equal(np.asarray(ref[k]), np.asarray(got[k])))  # kept their init
print(f"   weights: {len(got)} after merge; kept fresh init (not in pi05_base): {fresh}")
assert all(re.match(r"(value|target)", k) for k in fresh) and len(fresh) == 7
print("OK")
