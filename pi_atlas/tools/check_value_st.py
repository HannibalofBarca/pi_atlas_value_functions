"""CPU dry run of the per-subtask value runs (pi05_recap_term_st*, config.py) before GPU training.
Per config: one training batch through the real data loader (key audit of the value slot against the index), the
random-init PiValue loss on it (finite, per-sample, agreement term present only where the mask is on), and a check
that the agreement target carries no gradient. Then the eval write path (PI_ATLAS_EVAL_DRY) is run separately.

    python pi_atlas/tools/check_value_st.py [CFG ...]
"""
import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys

import jax
import jax.numpy as jnp
import numpy as np

import openpi.training.config as _config
import openpi.training.data_loader as _dl

CFGS = sys.argv[1:] or ["pi05_recap_term_st", "pi05_recap_term_st_h30", "pi05_recap_term_st_h30_bellman",
                        "pi05_recap_term_st_critic"]
B = 4
for name in CFGS:
    print(f"=== {name}", flush=True)
    cfg = _config.get_config(name)
    # Audit with clean labels (wrong-subtask negatives also switch the agreement off and set the targets to -1).
    dc = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), wrong_label_p=0.0)
    z = np.load(dc.sample_index)
    print(f"  index {dc.sample_index}: value_key={dc.value_key} value_h_key={dc.value_h_key} next_key={dc.next_key} "
          f"fast_ok_key={dc.fast_ok_key} action_seq={dc.action_sequence_keys} len={dc.action_sequence_len}")
    loader = _dl.create_torch_data_loader(dc, cfg.model, cfg.model.action_horizon, B, shuffle=False, num_batches=1,
                                          num_workers=0)
    # Batch of known rows: take dataset rows directly so the audit can index the npz (shuffle=False -> rows 0..B-1,
    # but row 0.. may all be one episode; also audit a spread of rows through the raw dataset).
    obs, act = next(iter(loader))
    act = np.asarray(act)
    n_obs = obs.state.shape[0]
    print(f"  batch: obs frames {n_obs} (B={B}), actions {act.shape}, prompt {obs.tokenized_prompt.shape}, "
          f"prompt tokens used {np.asarray(obs.tokenized_prompt_mask).sum(1).tolist()}")
    rows = np.arange(B)
    assert np.allclose(act[:, 0, 0], z[dc.value_key][rows]), "value slot [0] != index value"
    if dc.value_h_key:
        assert np.allclose(act[:, 0, 1], z[dc.value_h_key][rows]), "value slot [1] != index value_h"
    if dc.next_key:
        assert n_obs == 2 * B, "agreement batch must hold 2B frames"
        assert np.array_equal(act[:, 0, 2] > 0.5, z[dc.next_key][rows] >= 0), \
            f"agree mask {act[:, 0, 2]} != next_row >= 0 {z[dc.next_key][rows]}"
        st = np.asarray(obs.state)
        print(f"  agree {act[:, 0, 2].tolist()}; |state(t+30) - state(t)| per pair "
              f"{np.abs(st[B:] - st[:B]).sum(1).round(3).tolist()}")
    else:
        assert n_obs == B
    if dc.action_sequence_len:
        assert np.array_equal(act[:, 0, 3] > 0.5, ~z[dc.fast_ok_key][rows]), "drop flag != not fast_ok_30"
    # Token lengths over a spread of rows (critic: FAST chunk must fit max_token_len).
    ds = _dl.transform_dataset(_dl.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model), dc)
    spread = np.linspace(0, len(z["index"]) - 1, 40).astype(int)
    lens = [int(np.asarray(ds[int(i)]["tokenized_prompt_mask"]).sum()) for i in spread]
    print(f"  prompt tokens over 40 rows: min {min(lens)} max {max(lens)} / max_token_len {cfg.model.max_token_len}")
    # Value slot vs index on the spread rows (catches keys dropped by the repack transform).
    slots = np.stack([np.asarray(ds[int(i)]["actions"])[0, :4] for i in spread])
    assert np.allclose(slots[:, 0], z[dc.value_key][spread]), "spread: value slot != index"
    if dc.value_h_key:
        assert np.allclose(slots[:, 1], z[dc.value_h_key][spread]), "spread: value_h slot != index"
        print(f"  spread rows with value_h != value: {int((~np.isclose(slots[:, 0], slots[:, 1])).sum())}/40")
    if dc.next_key:
        assert np.array_equal(slots[:, 2] > 0.5, z[dc.next_key][spread] >= 0), "spread: agree != next_row >= 0"
        print(f"  spread agree on: {int((slots[:, 2] > 0.5).sum())}/40")
    if dc.action_sequence_len:
        drops = [float(np.asarray(ds[int(i)]["actions"])[0, 3]) for i in spread]
        print(f"  critic drop over 40 rows: {sum(drops):.0f} (index not fast_ok_30: {int((~z[dc.fast_ok_key][spread]).sum())})")
    # Model loss on the batch (random init; one model at a time to bound CPU memory).
    model = cfg.model.create(jax.random.key(0))
    loss = np.asarray(model.compute_loss(jax.random.key(1), obs, jnp.asarray(act), train=True))
    print(f"  random-init loss per sample {loss.ravel().round(3).tolist()} "
          f"(log 201 = {np.log(201):.3f}; x{cfg.model.n_value_heads + (1 if cfg.model.agree_w else 0)} terms expected)")
    assert loss.shape == (B, 1) and np.isfinite(loss).all()
    if cfg.model.agree_w:
        no_agree = act.copy()
        no_agree[:, 0, 2] = 0
        l0 = np.asarray(model.compute_loss(jax.random.key(1), obs, jnp.asarray(no_agree), train=True))
        d = (loss - l0).ravel()
        print(f"  agreement term per sample {d.round(3).tolist()} (0 where agree = 0)")
        assert np.all((d > 0) == (act[:, 0, 2] > 0.5))
        # No gradient through the target: perturbing the t + 30 frames' images changes the loss value but the
        # gradient w.r.t. those images is exactly 0.
        def f(img_next):
            imgs = {k: v.at[B:].set(img_next[k]) for k, v in obs.images.items()}
            o = dataclasses.replace(obs, images=imgs)
            return model.compute_loss(jax.random.key(1), o, jnp.asarray(act), train=False).sum()

        g = jax.grad(f)({k: v[B:] for k, v in obs.images.items()})
        gmax = max(float(jnp.abs(v).max()) for v in g.values())
        print(f"  max |d loss / d image(t+30)| = {gmax} (must be 0)")
        assert gmax == 0.0
    if cfg.model.n_value_heads == 2:
        p = np.asarray(model.value_probs(jax.tree.map(lambda x: x[:B], obs) if cfg.model.agree_w else obs))
        print(f"  value_probs {p.shape}, sums {p.sum(-1).round(4).ravel().tolist()}")
        assert p.shape == (B, 2, 201)
    del model
print("ALL OK")
