"""CPU dry run of the Pi-Atlas-Full comparison configs: pi05_atlas_KI_vla_ki, pi05_atlas_KI_vla_noki, pi05_recap_full.

  1. data: VLA samples carry the normalized 21-dim chunk in actions[:, :21], zeros up to 32 except the value target
     at actions[0, -1]; RECAP samples carry "<task>. Subtask: <subtask>" in the prompt and the value at actions[0, 0].
  2. VLA model with pi05_base merged (fresh: value token + head only), real batch of 2: finite token / value / flow
     losses; isolation: the value-token embedding changes the value but not the subtask / FAST NLL nor the expert's
     velocity; scrambling the FAST tokens changes neither the value nor the expert's velocity.
  3. knowledge insulation, real weights: the gradient of the flow loss w.r.t. the input images (they reach the expert
     only through the backbone) is exactly 0 with ki_stop_gradient=True and nonzero with False; the token loss reaches
     the images in both.
  4. RECAP (pi_value) on a real batch: finite loss, prompt decoded.

    JAX_PLATFORMS=cpu python pi_atlas/tools/check_vki_vla.py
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
import openpi.models.pi_atlas_KI_vla as pi_atlas_KI_vla
import openpi.training.config as _config
import openpi.training.data_loader as _dl


def batch(cfg, n=2, seed=0):
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    assert dc.norm_stats is not None, "norm stats missing"
    loader = _dl.create_torch_data_loader(dc, cfg.model, cfg.model.action_horizon, n, shuffle=True, num_batches=1,
                                          num_workers=0, seed=seed)
    return dc, next(iter(loader))


def load(cfg, model):
    shape = nnx.state(model).to_pure_dict()
    loaded = cfg.weight_loader.load(shape)
    ref, got = tu.flatten_dict(shape, sep="/"), tu.flatten_dict(loaded, sep="/")
    assert set(ref) == set(got) and all(ref[k].shape == got[k].shape for k in got)
    fresh = sorted(k for k in got if np.array_equal(np.asarray(ref[k]), np.asarray(got[k])))
    gd, st = nnx.split(model)
    st.replace_by_pure_dict(loaded)
    return nnx.merge(gd, st), fresh


# 1 + 2: VLA (KI config; the two VLA configs differ only in the stop-gradient)
cfg = _config.get_config("pi05_atlas_KI_vla_ki")
dc, (obs, act) = batch(cfg)
a = np.asarray(act)
assert a.shape == (2, cfg.model.action_horizon, cfg.model.action_dim)
assert np.all(a[:, :, 21:-1] == 0) and np.all(a[:, 1:, -1] == 0), "padding columns must be zero except the value"
print(f"1. VLA actions {a.shape}: value targets {a[:, 0, -1]}, chunk |max| {np.abs(a[:, :, :21]).max():.2f}")
model, fresh = load(cfg, cfg.model.create(jax.random.key(0)))
print(f"2. weights: kept fresh init {fresh}")
assert all(re.match(r"value", k) for k in fresh) and len(fresh) == 3
pobs = _model.preprocess_observation(None, obs)
rng = jax.random.key(1)
t = model.losses(rng, pobs, act)
for k in ("token_nll", "value_nll", "flow"):
    assert np.isfinite(np.asarray(t[k])).all(), k
print(f"   token NLL {np.asarray(t['token_nll'])}, value NLL {np.asarray(t['value_nll'])}, flow MSE "
      f"{np.asarray(t['flow'])} (flow_ok {np.asarray(t['flow_ok'])})")
P = cfg.model.prefix_len
tok = np.asarray(pobs.tokenized_prompt)
vpos = np.argmax(tok == pi_atlas_KI.VALUE_ID, 1)


def velocity(m, o):
    b = o.tokenized_prompt.shape[0]
    noise = jax.random.normal(jax.random.key(7), (b, cfg.model.action_horizon, cfg.model.action_dim))
    _, act_out, _ = m._forward(o, noise, jnp.full((b,), 0.5))  # noqa: SLF001
    return np.asarray(m.action_out_proj(act_out))


v0 = velocity(model, pobs)
orig = model.value_token.value
model.value_token.value = orig + 1.0
t2 = model.losses(rng, pobs, act)
v2 = velocity(model, pobs)
model.value_token.value = orig
per, per2 = np.asarray(t["token_nll_all"]), np.asarray(t2["token_nll_all"])
d_sub = max(np.abs(per2[b, : vpos[b] - P] - per[b, : vpos[b] - P]).max() for b in range(2))
d_act = max(np.abs(per2[b, vpos[b] - P + 2 :] - per[b, vpos[b] - P + 2 :]).max() for b in range(2))
print(f"   value token +1: value change {float(jnp.abs(t2['value'] - t['value']).max()):.4g}, subtask NLL {d_sub:.3g}, "
      f"FAST NLL {d_act:.3g}, expert velocity {np.abs(v2 - v0).max():.3g}")
assert d_sub == 0 and d_act == 0 and np.abs(v2 - v0).max() == 0
L = tok.shape[1]
after = (np.arange(L)[None] > vpos[:, None]) & np.asarray(pobs.tokenized_prompt_mask)
scr = dataclasses.replace(pobs, tokenized_prompt=jnp.asarray(np.where(after, (tok + 17) % 250000, tok)))
t3 = model.losses(rng, scr, act)
v3 = velocity(model, scr)
print(f"   scrambled FAST tokens: value change {float(jnp.abs(t3['value'] - t['value']).max()):.3g}, expert velocity "
      f"{np.abs(v3 - v0).max():.3g}")
assert float(jnp.abs(t3["value"] - t["value"]).max()) == 0 and np.abs(v3 - v0).max() == 0

# 3: knowledge insulation, real pi05_base weights, one sample. The images reach the action expert only through the
# backbone, so d(flow loss)/d(images) is exactly 0 with the stop-gradient and nonzero without it; the token loss
# reaches the images in both. (A random tiny model is useless here: its expert's attention to the prefix saturates
# to exactly 0.)
one = jax.tree.map(lambda x: x[:1], pobs)
one_act = act[:1]
for name in ("pi05_atlas_KI_vla_ki", "pi05_atlas_KI_vla_noki"):
    c = _config.get_config(name)
    m = model if name == "pi05_atlas_KI_vla_ki" else load(c, c.model.create(jax.random.key(0)))[0]

    def part(images, key, m=m):
        return jnp.mean(m.losses(rng, dataclasses.replace(one, images=images), one_act)[key])

    gn = lambda g: float(sum(jnp.sum(jnp.square(v.astype(jnp.float32))) for v in jax.tree.leaves(g)) ** 0.5)  # noqa: E731
    fb, tb = gn(jax.grad(part)(one.images, "flow")), gn(jax.grad(part)(one.images, "token_nll"))
    print(f"3. {name}: |d flow / d images| {fb:.4g}, |d tokens / d images| {tb:.4g}")
    assert tb > 0 and ((fb == 0) if c.model.ki_stop_gradient else (fb > 0))
    del m

# 4: RECAP
rcfg = _config.get_config(os.environ.get("PI_ATLAS_CHECK_RECAP", "pi05_recap_full_dense"))
rdc, (robs, ract) = batch(rcfg)
tk = rdc.model_transforms.inputs[1]._tok._tokenizer  # noqa: SLF001
r = np.asarray(robs.tokenized_prompt)[0][np.asarray(robs.tokenized_prompt_mask)[0]]
print(f"4. RECAP prompt: {tk.decode(r.tolist())!r} | value targets {np.asarray(ract)[:, 0, 0]}")
assert "Subtask:" in tk.decode(r.tolist())
rm = rcfg.model.create(jax.random.key(0))
rl = rm.compute_loss(jax.random.key(1), robs, ract, train=True)
assert np.isfinite(np.asarray(rl)).all()
print(f"   random-init loss {np.asarray(rl).ravel()} (log 201 = {np.log(201):.3f})")
print("OK")
