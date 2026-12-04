"""RECAP-style separate value function (pi*0.6, arXiv 2511.14759): a VLM reads the observation (images + prompt with
the discretized state, pi05 tokenization) and predicts a distribution over 201 bins of the normalized return in
[-1, 0]; trained with cross-entropy on the Monte Carlo return.

Backbone: the PaliGemma part (SigLIP + Gemma 2B) of pi05_base, no action expert. A learned value token is appended
after the prefix; it attends to the whole prefix (the prefix does not attend to it) and its final hidden state goes
through a linear head to the 201 logits.

v3 (target_dim > 0): a spatial-target token, MLP(normalized target xyz) (Linear-GELU-Linear to the Gemma width), sits
between the prompt and the value token as part of the prefix; it is masked out for samples without a valid target.
The target's label and coordinates are also written in the prompt (data_loader.SampleIndexDataset).

Data contract (see data_loader / atlas_policy): the value target travels in the `actions` slot, shape [b, 1, action_dim]
with the target at [..., 0, 0]. sample_actions returns the expected value in the same slot.
"""

import dataclasses

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
from openpi.models.pi0 import make_attn_mask
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class PiValueConfig(pi0_config.Pi0Config):
    pi05: bool = True
    action_horizon: int = 1
    num_bins: int = 201
    v_min: float = -1.0
    v_max: float = 0.0
    # Spatial target token (v3): > 0 adds MLP(normalized target xyz) as one token between the prompt and the value
    # token, masked out when the observation's target is not valid (obs.target = [x, y, z, valid]). target_mean /
    # target_std normalize xyz (train-split statistics of target_base).
    target_dim: int = 0
    target_mean: tuple[float, ...] = ()
    target_std: tuple[float, ...] = ()
    target_hidden: int = 1024
    # Future value (vki_st_index.py): 2 adds a second value token + 201-bin head predicting the value H frames ahead
    # (target in actions[:, 0, 1]); the first head is unchanged.
    n_value_heads: int = 1
    # Bellman agreement (needs n_value_heads = 2 and data next_key): + agree_w * CE(future head at t, stop-gradient
    # current-head distribution at frame t + H), on samples with actions[:, 0, 2] = 1. The batch then holds 2B frames:
    # t (first B) and t + H (last B, data_loader.PairedNextDataset).
    agree_w: float = 0.0
    # History: > 0 prepends this many past base-camera frames (t - hist_stride * (hist_frames..1), oldest first,
    # Observation.history) to the prefix. Each goes through SigLIP under stop-gradient, is average-pooled
    # hist_pool x hist_pool (256 -> 64 tokens at 2), and gets a learned per-slot embedding (value_hist_pos).
    hist_frames: int = 0
    hist_stride: int = 15
    hist_pool: int = 2
    # Completion-time classifier: > 0 replaces the value with a distribution over completion_bins + 1 bins of the
    # time left in the subtask segment, bin k = [k, k + 1) * completion_stride frames, bin K = not within K strides
    # (later, failure, or a wrong subtask); num_bins must be completion_bins + 1. P(complete by t + (k + 1) * stride)
    # = cumsum(p)[k] is monotone by construction. With agree_w > 0 (n_value_heads 1): + agree_w * CE(p_t,
    # sg(shift(p_{t + H}))) on pairs whose t + H frame (H = completion_stride) is in the same segment -- the
    # temporal-consistency target of Maystre & Russo (NeurIPS 2022): T_t = 1 + T_{t+H}, so shift puts p_{t+H}(k) in
    # bin k + 1 and folds its last two bins into K.
    completion_bins: int = 0
    completion_stride: int = 30

    @override
    def create(self, rng: at.KeyArrayLike) -> "PiValue":
        return PiValue(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1):
        obs, act = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            if self.target_dim:
                obs = dataclasses.replace(obs, target=jax.ShapeDtypeStruct([batch_size, self.target_dim + 1], jnp.float32))
            if self.hist_frames:
                h, w, c = next(iter(obs.images.values())).shape[1:]
                obs = dataclasses.replace(
                    obs, history=jax.ShapeDtypeStruct([batch_size, self.hist_frames, h, w, c], jnp.float32),
                    history_mask=jax.ShapeDtypeStruct([batch_size, self.hist_frames], jnp.bool_))
        return obs, act


class PiValue(_model.BaseModel):
    def __init__(self, config: PiValueConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        pg = _gemma.get_config(config.paligemma_variant)
        llm = nnx_bridge.ToNNX(_gemma.Module(configs=[pg], embed_dtype=config.dtype, adarms=False))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(num_classes=pg.width, variant="So400m/14", pool_type="none", scan=True, dtype_mm=config.dtype)
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        # Same names as Pi0, so pi05_base's PaliGemma weights load as is.
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.value_token = nnx.Param(jax.random.normal(rngs.params(), (1, 1, pg.width)) * 0.02)
        self.value_head = nnx.Linear(pg.width, config.num_bins, rngs=rngs)
        self.n_value_heads, self.agree_w = config.n_value_heads, config.agree_w
        self.completion_bins = config.completion_bins
        if self.completion_bins:
            assert config.num_bins == self.completion_bins + 1 and self.n_value_heads == 1
        else:
            assert self.n_value_heads in (1, 2) and (self.agree_w == 0 or self.n_value_heads == 2)
        self.hist_frames, self.hist_pool = config.hist_frames, config.hist_pool
        if self.hist_frames:
            self.value_hist_pos = nnx.Param(jax.random.normal(rngs.params(), (self.hist_frames, 1, pg.width)) * 0.02)
        if self.n_value_heads == 2:
            self.value_token_h = nnx.Param(jax.random.normal(rngs.params(), (1, 1, pg.width)) * 0.02)
            self.value_head_h = nnx.Linear(pg.width, config.num_bins, rngs=rngs)
        self.v_min, self.v_max, self.num_bins = config.v_min, config.v_max, config.num_bins
        self.target_dim = config.target_dim
        if config.target_dim:
            assert len(config.target_mean) == len(config.target_std) == config.target_dim
            self.target_norm = (tuple(config.target_mean), tuple(config.target_std))
            self.target_in = nnx.Linear(config.target_dim, config.target_hidden, rngs=rngs)
            self.target_out = nnx.Linear(config.target_hidden, pg.width, rngs=rngs)
        self.deterministic = True

    def _tokens(self, obs: _model.Observation):
        tokens, input_mask, ar_mask = [], [], []
        if self.hist_frames:
            b, n = obs.history.shape[:2]
            ht, _ = self.PaliGemma.img(obs.history.reshape(b * n, *obs.history.shape[2:]), train=False)
            ht = jax.lax.stop_gradient(ht)  # [b n, 256, w]
            g, p = int(round(ht.shape[1] ** 0.5)), self.hist_pool
            ht = einops.reduce(ht, "(b n) (gh ph gw pw) w -> b n (gh gw) w", "mean", b=b, gh=g // p, ph=p, gw=g // p, pw=p)
            ht = ht + self.value_hist_pos.value[None].astype(ht.dtype)
            tokens.append(ht.reshape(b, -1, ht.shape[-1]))
            input_mask.append(einops.repeat(obs.history_mask, "b n -> b (n s)", s=ht.shape[2]))
            ar_mask += [False] * (n * ht.shape[2])
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]
        prompt = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
        tokens.append(prompt)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask += [False] * prompt.shape[1]
        b = prompt.shape[0]
        if self.target_dim:
            mean, std = (jnp.array(v, jnp.float32) for v in self.target_norm)
            xyz = (obs.target[:, : self.target_dim] - mean) / std
            tgt = self.target_out(jax.nn.gelu(self.target_in(xyz)))
            tokens.append(tgt[:, None, :].astype(prompt.dtype))
            input_mask.append(obs.target[:, self.target_dim :] > 0.5)
            ar_mask += [False]  # part of the prefix
        tokens.append(jnp.broadcast_to(self.value_token.value, (b, 1, prompt.shape[-1])).astype(prompt.dtype))
        input_mask.append(jnp.ones((b, 1), jnp.bool_))
        ar_mask += [True]  # the value token sees the prefix; the prefix does not see it
        if self.n_value_heads == 2:  # the future-value token: sees the prefix and the value token
            tokens.append(jnp.broadcast_to(self.value_token_h.value, (b, 1, prompt.shape[-1])).astype(prompt.dtype))
            input_mask.append(jnp.ones((b, 1), jnp.bool_))
            ar_mask += [True]
        return jnp.concatenate(tokens, 1), jnp.concatenate(input_mask, 1), jnp.array(ar_mask)

    def logits(self, obs: _model.Observation) -> at.Float[at.Array, "b h n"]:
        """Value logits per head: [b, n_value_heads, num_bins] (head 0: now; head 1: H frames ahead)."""
        tokens, input_mask, ar_mask = self._tokens(obs)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (out,), _ = self.PaliGemma.llm([tokens], mask=attn_mask, positions=positions)
        k = self.n_value_heads
        heads = [self.value_head] + ([self.value_head_h] if k == 2 else [])
        return jnp.stack([h(out[:, i - k]) for i, h in enumerate(heads)], 1).astype(jnp.float32)

    def target_bins(self, value: at.Float[at.Array, " b"]) -> at.Int[at.Array, " b"]:
        x = (jnp.clip(value, self.v_min, self.v_max) - self.v_min) / (self.v_max - self.v_min)
        return jnp.round(x * (self.num_bins - 1)).astype(jnp.int32)

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        """Value slot (atlas_baseline_policy.TokenizeValuePrompt): actions[:, 0, :4] = [target now, target H frames
        ahead, agreement mask, drop]. Columns 1-3 are 0 where a tokenizer does not write them. Loss per sample = (1 - drop) * (CE(head 0, now) [+ CE(head 1, ahead)]
        [+ agree_w * mask * CE(head 1 at t, sg(softmax(head 0 at t + H)))])."""
        b = actions.shape[0]
        observation = _model.preprocess_observation(rng, observation, train=train)
        if self.agree_w:
            cur = jax.tree.map(lambda x: x[:b], observation)
            nxt = jax.tree.map(lambda x: x[b:], observation)
        else:
            cur = observation
        logp = jax.nn.log_softmax(self.logits(cur), axis=-1)  # [b, h, n]
        if self.completion_bins:  # actions[:, 0, 0] = the completion-time bin (data_loader.VKIIndexDataset)
            k = self.completion_bins
            label = jnp.clip(jnp.round(actions[:, 0, 0]), 0, k).astype(jnp.int32)
            loss = -jnp.take_along_axis(logp[:, 0], label[:, None], axis=-1)[:, 0]
            if self.agree_w:
                q = jax.lax.stop_gradient(jax.nn.softmax(self.logits(nxt)[:, 0], axis=-1))  # p at t + H
                q = jnp.concatenate([jnp.zeros_like(q[:, :1]), q[:, : k - 1], q[:, k - 1 :].sum(-1, keepdims=True)], -1)
                loss += self.agree_w * actions[:, 0, 2] * -jnp.sum(q * logp[:, 0], axis=-1)
            return loss[:, None]
        loss =-jnp.take_along_axis(logp[:, 0], self.target_bins(actions[:, 0, 0])[:, None], axis=-1)[:, 0]
        if self.n_value_heads == 2:
            loss += -jnp.take_along_axis(logp[:, 1], self.target_bins(actions[:, 0, 1])[:, None], axis=-1)[:, 0]
        if self.agree_w:
            q = jax.lax.stop_gradient(jax.nn.softmax(self.logits(nxt)[:, 0], axis=-1))  # current head at t + H
            loss += self.agree_w * actions[:, 0, 2] * -jnp.sum(q * logp[:, 1], axis=-1)
        keep = 1.0 - actions[:, 0, 3] if actions.shape[-1] > 3 else 1.0
        return (keep * loss)[:, None]  # [b, 1]

    def value_probs(self, observation: _model.Observation) -> at.Float[at.Array, "b h n"]:
        """Per-head value distribution over the num_bins bin centers (linspace(v_min, v_max, num_bins))."""
        observation = _model.preprocess_observation(None, observation, train=False)
        return jax.nn.softmax(self.logits(observation), axis=-1)

    @override
    def sample_actions(self, rng: at.KeyArrayLike, observation: _model.Observation, **kwargs) -> _model.Actions:
        """Expected value per head in actions[:, 0, :n_value_heads] (head 0, the current value, at [:, 0, 0])."""
        p = self.value_probs(observation)
        if self.completion_bins:  # P(complete by t + (k + 1) * stride), k < K, in actions[:, 0, :K]
            cdf = jnp.cumsum(p[:, 0, : self.completion_bins], axis=-1)
            return jnp.zeros((p.shape[0], self.action_horizon, self.action_dim)).at[:, 0, : cdf.shape[1]].set(cdf)
        v =jnp.sum(p * jnp.linspace(self.v_min, self.v_max, self.num_bins), axis=-1)  # [b, h]
        return jnp.zeros((v.shape[0], self.action_horizon, self.action_dim)).at[:, 0, : v.shape[1]].set(v)
