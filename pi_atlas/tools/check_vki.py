"""CPU dry run of VKI (pi05_atlas_KI): data path, tokenization, model losses with pi05_base weights, the attention
cut between the value slot and the action tokens, and a gradient step on a tiny model.

  1. index items: task / subtask / value / fast_ok match the index; negatives (p = 1 and the config's p) swap to
     another subtask of the same trajectory with value -1.
  2. tokenization over 400 real samples: prefix fits prefix_len, postfix length distribution, truncation rate, loss
     masks (subtask / value / action), value in actions[0, 0]; one sample decoded.
  3. real model (pi05_base merged; fresh: value token + head only), real batch of 2: finite losses; token NLL of the
     subtask and of the FAST tokens separately (pi05_base was trained with both, so they should be far below
     log(257152) = 12.46); the value-token embedding changes the value but not the action-token NLL; changing the
     action tokens does not change the value.
  4. tiny model (gemma "dummy"): jax.grad of the loss is finite and reaches the value head, value token, embeddings.

    JAX_PLATFORMS=cpu python pi_atlas/tools/check_vki.py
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
import openpi.models.pi_atlas_KI as pi_atlas_KI
import openpi.training.config as _config
import openpi.training.data_loader as _dl

cfg = _config.get_config("pi05_atlas_KI")
z = np.load(cfg.data.sample_index)
tasks, subtasks = [str(t) for t in z["tasks"]], [str(s) for s in z["subtasks"]]
rng = np.random.default_rng(0)


class Stub:
    def __getitem__(self, i):
        return {}


# 1. index items + negatives
ds = _dl.VKIIndexDataset(Stub(), cfg.data.sample_index, 0.0)
for i in rng.choice(len(z["index"]), 3000, replace=False):
    it = ds[int(i)]
    assert it["task"] == tasks[z["task_id"][i]] and it["subtask"] == subtasks[z["subtask_id"][i]]
    assert it["value"] == z["value_terminal"][i] and it["fast_ok"] == z["fast_ok"][i] and not it["negative"]
print("1. 3000 clean items match the index")
for p in (1.0, cfg.data.wrong_label_p):
    ds = _dl.VKIIndexDataset(Stub(), cfg.data.sample_index, p)
    neg = 0
    for i in rng.choice(len(z["index"]), 3000, replace=False):
        it = ds[int(i)]
        if it["negative"]:
            neg += 1
            row = z["traj_prompt_ids"][z["traj_id"][i]]
            assert it["value"] == -1.0 and it["subtask"] != subtasks[z["subtask_id"][i]]
            assert subtasks.index(it["subtask"]) in row
        else:
            assert it["subtask"] == subtasks[z["subtask_id"][i]]
    print(f"   wrong_label_p={p}: {neg}/3000 negatives, all from the same trajectory with value -1")

# 2. tokenization on real samples (full pipeline incl. frame cache / video, no model)
data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
assert data_config.norm_stats is not None, "norm stats missing"
dataset = _dl.transform_dataset(_dl.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model),
                                data_config)
P, L = cfg.model.prefix_len, cfg.model.max_token_len
post, trunc, pre, n_neg = [], 0, [], 0
for i in rng.choice(len(dataset), 400, replace=False):
    it = dataset[int(i)]
    tok, m, ar, lm = (np.asarray(it[k]) for k in ("tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask",
                                                  "token_loss_mask"))
    assert tok.shape == (L,) and (tok == pi_atlas_KI.VALUE_ID).sum() == 1
    v = int(np.flatnonzero(tok == pi_atlas_KI.VALUE_ID)[0])
    assert v >= P and not lm[v] and ar[P:][m[P:]].all() and not ar[:P].any()
    pre.append(int(m[:P].sum()))
    post.append(int(m[P:].sum()))
    trunc += bool(it["fast_truncated"])
    assert np.asarray(it["actions"]).shape == (cfg.model.action_horizon, cfg.model.action_dim)
    assert np.isfinite(np.asarray(it["state"])).all()
post, pre = np.array(post), np.array(pre)
print(f"2. 400 samples: prefix tokens max {pre.max()} / {P}; postfix tokens p50 {np.median(post):.0f} p99 "
      f"{np.percentile(post, 99):.0f} max {post.max()} / {L - P}; action tokens dropped (truncated) {trunc}/400")
tk = data_config.model_transforms.inputs[1]._tok._paligemma_tokenizer  # noqa: SLF001
it = dataset[0]
tok, m, lm = np.asarray(it["tokenized_prompt"]), np.asarray(it["tokenized_prompt_mask"]), np.asarray(it["token_loss_mask"])
v = int(np.flatnonzero(tok == pi_atlas_KI.VALUE_ID)[0])
print("   e.g. prefix:", repr(tk.decode(tok[:P][m[:P]].tolist())))
print("        subtask:", repr(tk.decode(tok[P:v].tolist())), "| value target", float(np.asarray(it["actions"])[0, 0]),
      "| action tokens", int(m[v + 1 :].sum()), "loss on", int(lm[v + 1 :].sum()))

# 3. real model on a real batch of 2
loader = _dl.create_torch_data_loader(data_config, cfg.model, cfg.model.action_horizon, 2, shuffle=True, num_batches=1,
                                      num_workers=0, seed=0)
obs, act = next(iter(loader))
model = cfg.model.create(jax.random.key(0))
shape = nnx.state(model).to_pure_dict()
loaded = cfg.weight_loader.load(shape)
ref, got = tu.flatten_dict(shape, sep="/"), tu.flatten_dict(loaded, sep="/")
assert set(ref) == set(got) and all(ref[k].shape == got[k].shape for k in got)
fresh = sorted(k for k in got if np.array_equal(np.asarray(ref[k]), np.asarray(got[k])))
print(f"3. weights: {len(got)} after merge; kept fresh init: {fresh}")
assert all(re.match(r"value", k) for k in fresh) and len(fresh) == 3
graphdef, state = nnx.split(model)
state.replace_by_pure_dict(loaded)
model = nnx.merge(graphdef, state)
pobs = _model.preprocess_observation(None, obs)
t = model.losses(pobs, act)
tok = np.asarray(pobs.tokenized_prompt)
vpos = np.argmax(tok == pi_atlas_KI.VALUE_ID, 1)
per = np.asarray(t["token_nll_all"])  # [b, L - P] at target positions P..L-1
for b in range(tok.shape[0]):
    s = slice(0, vpos[b] - P)
    a = slice(vpos[b] - P + 1, None)
    ls, la = np.asarray(pobs.token_loss_mask)[b, P:][s], np.asarray(pobs.token_loss_mask)[b, P:][a]
    print(f"   sample {b}: subtask NLL/token {per[b, s][ls].mean() if ls.any() else float('nan'):.3f} "
          f"({ls.sum()} tok), action NLL/token {per[b, a][la].mean() if la.any() else float('nan'):.3f} ({la.sum()} tok), "
          f"value NLL {float(t['value_nll'][b]):.3f} (log 201 = {np.log(201):.3f}), target {float(act[b, 0, 0]):.3f}")
assert np.isfinite(np.asarray(t["token_nll"])).all() and np.isfinite(np.asarray(t["value_nll"])).all()
loss = model.compute_loss(jax.random.key(1), obs, act, train=True)
print(f"   compute_loss {np.asarray(loss).ravel()}")
# Diagnostic: the same FAST tokens in plain pi0.5 format (prefix + "Action: " FAST "|" EOS, no subtask, no value
# slot), to see what pi05_base itself assigns them.
plain_tok, plain_m, plain_ar, plain_l = (np.array(x) for x in (pobs.tokenized_prompt, pobs.tokenized_prompt_mask,
                                                               pobs.token_ar_mask, pobs.token_loss_mask))
for b in range(tok.shape[0]):
    end = P + int(np.asarray(pobs.tokenized_prompt_mask)[b, P:].sum())
    act_t = tok[b, vpos[b] + 1 : end]
    n = len(act_t)
    plain_tok[b, P:] = 0
    plain_tok[b, P : P + n] = act_t
    plain_m[b, P:] = False
    plain_m[b, P : P + n] = True
    plain_ar[b, P:] = 0
    plain_ar[b, P : P + n] = 1
    plain_l[b, P:] = False
    plain_l[b, P : P + n] = True
plain = dataclasses.replace(pobs, tokenized_prompt=jnp.asarray(plain_tok), tokenized_prompt_mask=jnp.asarray(plain_m),
                            token_ar_mask=jnp.asarray(plain_ar), token_loss_mask=jnp.asarray(plain_l))
tp = np.asarray(model.losses(plain, act)["token_nll_all"])
n_act_str = len(tk.encode("Action: "))
for b in range(tok.shape[0]):
    n = int(plain_l[b, P:].sum())
    if n == 0:
        continue
    print(f"   plain pi0.5 format, sample {b}: 'Action: ' NLL {np.round(tp[b, :n_act_str], 2).tolist()}, FAST NLL/token "
          f"{tp[b, n_act_str : n - 2].mean():.3f} ({n - 2 - n_act_str} tok); in VKI layout FAST NLL/token "
          f"{per[b, vpos[b] - P + 1 + n_act_str : vpos[b] - P + 1 + n - 2].mean():.3f}")
# Attention cut: value token embedding -> value changes, action-token NLL does not.
orig_vt = model.value_token.value
model.value_token.value = orig_vt + 1.0
t2 = model.losses(pobs, act)
d_val = float(jnp.abs(t2["value"] - t["value"]).max())
d_act = max(float(np.abs(np.asarray(t2["token_nll_all"])[b, vpos[b] - P + 2 :] - per[b, vpos[b] - P + 2 :]).max())
            for b in range(tok.shape[0]))
d_sub = max(float(np.abs(np.asarray(t2["token_nll_all"])[b, : vpos[b] - P] - per[b, : vpos[b] - P]).max())
            for b in range(tok.shape[0]))
model.value_token.value = orig_vt  # exact restore ((v + 1) - 1 != v in floating point)
print(f"   value token +1: value change {d_val:.4g}, action-token NLL change {d_act:.3g}, subtask NLL change {d_sub:.3g}")
assert d_val > 0 and d_act < 1e-3 and d_sub < 1e-3
# Changing the action tokens (after the value slot) leaves the value unchanged.
after = (np.arange(L)[None] > vpos[:, None]) & np.asarray(pobs.tokenized_prompt_mask)
scr = np.where(after, (tok + 17) % 250000, tok)
t3 = model.losses(dataclasses.replace(pobs, tokenized_prompt=jnp.asarray(scr)), act)
d_val3 = float(jnp.abs(t3["value"] - t["value"]).max())
print(f"   scrambled action tokens: value change {d_val3:.3g}")
assert d_val3 < 1e-3

# 4. gradient on a tiny model
tiny = pi_atlas_KI.PiVKIConfig(paligemma_variant="dummy").create(jax.random.key(0))
gd, st = nnx.split(tiny)


def f(st):
    return jnp.mean(nnx.merge(gd, st).compute_loss(jax.random.key(1), obs, act, train=True))


g = jax.grad(f)(st)
flat = tu.flatten_dict(g.to_pure_dict(), sep="/")
norms = {k: float(jnp.linalg.norm(jnp.asarray(v).astype(jnp.float32))) for k, v in flat.items()}
assert all(np.isfinite(n) for n in norms.values())
for k in ("value_token", "value_head/kernel", "PaliGemma/llm/embedder/input_embedding"):
    print(f"4. grad norm {k}: {norms[k]:.4g}")
    assert norms[k] > 0
print("OK")
