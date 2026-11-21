"""VKI: value knowledge insulation. The pi0.5 VLM backbone (PaliGemma of pi05_base, no action expert) trained, KI-style,
on discrete targets only (Driess et al. 2025, arXiv 2505.23705): after the prefix it predicts the current subtask
(text tokens), then the value (the RECAP value token + 201-bin head of pi_value.py), then the FAST-tokenized action
chunk, all with cross-entropy, one forward pass.

Sequence (tokenizer: atlas_baseline_policy.TokenizeVKI):
    [images] [left pad to prefix_len | BOS "Task: <task>, State: <discretized state>;\n"]   prefix, bidirectional
    ["Subtask: <subtask>;\n"] [VALUE] ["Action: " FAST tokens "|" EOS] [pad]               postfix, causal
VALUE is a placeholder id (VALUE_ID) whose embedding is replaced by the learned value token; its final hidden state
goes through the value head. The action tokens after it do not attend to it (as KI keeps the FAST tokens and the
continuous actions from attending to each other), so the value and the FAST chunk are predicted from the same context
(observation + subtask) and neither sees the other.

Losses per sample: mean token NLL over the subtask + action tokens (token_loss_mask; VALUE is never a token target, and
the first action token, predicted from the value slot's hidden state, carries no loss)
+ value_loss_weight * value bin NLL. The action expert (flow matching, stop-gradient into the backbone) is future work;
with the KI stop-gradient it would not change this backbone's training.

Data contract: the value target travels in the `actions` slot at [..., 0, 0] (like pi_value.py); the action chunk
itself only enters through the FAST tokens.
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

# Last PaliGemma vocab id (<seg127>): FAST maps into [vocab - 129 - 2047, vocab - 129] and text never produces it.
VALUE_ID = 257151


@dataclasses.dataclass(frozen=True)
class PiVKIConfig(pi0_config.Pi0Config):
    pi05: bool = True
    action_horizon: int = 50
    max_token_len: int = 512
    # The prefix (BOS + task + state) is padded to this length, so the postfix starts at a fixed position and only
    # the postfix is decoded to vocab logits.
    prefix_len: int = 128
    num_bins: int = 201
    v_min: float = -1.0
    v_max: float = 0.0
    value_loss_weight: float = 1.0
    # Vocab logits are computed in rematerialized chunks of this many positions (a full [b, L, 257k] f32 tensor would
    # not fit).
    logit_chunk: int = 64

    @override
    def create(self, rng: at.KeyArrayLike) -> "PiVKI":
        return PiVKI(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1):
        obs, act = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            obs = dataclasses.replace(
                obs,
                token_ar_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                token_loss_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
            )
        return obs, act


class PiVKI(_model.BaseModel):
    def __init__(self, config: PiVKIConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        pg = _gemma.get_config(config.paligemma_variant)
        llm = nnx_bridge.ToNNX(_gemma.Module(configs=[pg], embed_dtype=config.dtype, adarms=False))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(num_classes=pg.width, variant="So400m/14", pool_type="none", scan=True, dtype_mm=config.dtype)
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        # Same names as Pi0 / PiValue, so pi05_base's PaliGemma weights load as is.
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.value_token = nnx.Param(jax.random.normal(rngs.params(), (1, 1, pg.width)) * 0.02)
        self.value_head = nnx.Linear(pg.width, config.num_bins, rngs=rngs)
        self.v_min, self.v_max, self.num_bins = config.v_min, config.v_max, config.num_bins
        self.prefix_len, self.value_w, self.chunk = config.prefix_len, config.value_loss_weight, config.logit_chunk
        self.deterministic = True

    def _hidden(self, obs: _model.Observation):
        """Final hidden states of the text positions [b, L, d] and the value-slot mask [b, L]."""
        tokens, input_mask, ar_mask = [], [], []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask.append(jnp.zeros(input_mask[-1].shape, jnp.int32))
        n_img = sum(t.shape[1] for t in tokens)
        is_val = obs.tokenized_prompt == VALUE_ID
        text = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
        text = jnp.where(is_val[..., None], self.value_token.value.astype(text.dtype), text)
        tokens.append(text)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask.append(obs.token_ar_mask.astype(jnp.int32))
        x, input_mask, ar_mask = (jnp.concatenate(v, 1) for v in (tokens, input_mask, ar_mask))
        attn = make_attn_mask(input_mask, ar_mask)
        # Tokens after the value slot (the action) do not attend to it.
        val_all = jnp.concatenate([jnp.zeros((x.shape[0], n_img), jnp.bool_), is_val], 1)
        after = (jnp.cumsum(val_all, 1) - val_all) > 0
        attn = attn & ~(after[:, :, None] & val_all[:, None, :])
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (out,), _ = self.PaliGemma.llm([x], mask=attn, positions=positions)
        return out[:, n_img:], is_val

    def _token_nll(self, h: at.Array, tgt: at.Array) -> at.Array:
        """NLL of tgt [b, n] under the tied-embedding vocab logits of h [b, n, d], in rematerialized chunks."""
        table = nnx.state(self.PaliGemma.llm)["embedder"]["input_embedding"].value
        b, n, d = h.shape
        c = self.chunk
        pad = (-n) % c
        h = jnp.pad(h, ((0, 0), (0, pad), (0, 0))).reshape(b, -1, c, d).swapaxes(0, 1)
        t = jnp.pad(tgt, ((0, 0), (0, pad))).reshape(b, -1, c).swapaxes(0, 1)

        @jax.checkpoint
        def one(args):
            hc, tc = args
            logits = jnp.dot(hc, table.T.astype(hc.dtype)).astype(jnp.float32)
            return jax.nn.logsumexp(logits, -1) - jnp.take_along_axis(logits, tc[..., None], -1)[..., 0]

        nll = jax.lax.map(one, (h, t))  # [chunks, b, c]
        return nll.swapaxes(0, 1).reshape(b, -1)[:, :n]

    def _value_logits(self, out: at.Array, is_val: at.Array) -> at.Array:
        h = jnp.sum(out * is_val[..., None].astype(out.dtype), axis=1)  # exactly one value slot per sample
        return self.value_head(h).astype(jnp.float32)

    def target_bins(self, value: at.Float[at.Array, " b"]) -> at.Int[at.Array, " b"]:
        x = (jnp.clip(value, self.v_min, self.v_max) - self.v_min) / (self.v_max - self.v_min)
        return jnp.round(x * (self.num_bins - 1)).astype(jnp.int32)

    def losses(self, observation: _model.Observation, actions: _model.Actions) -> dict[str, at.Array]:
        """Per-sample loss terms (no preprocessing): token_nll (mean over masked targets), value_nll, n_tokens."""
        out, is_val = self._hidden(observation)
        p = self.prefix_len
        # Position j predicts token j + 1; only the postfix (targets from p on) is decoded.
        tgt = observation.tokenized_prompt[:, p:]
        mask = observation.token_loss_mask[:, p:] & (tgt != VALUE_ID)
        nll = self._token_nll(out[:, p - 1 : -1], tgt)
        n_tok = jnp.sum(mask, -1)
        token_nll = jnp.sum(nll * mask, -1) / jnp.clip(n_tok, 1)
        logp = jax.nn.log_softmax(self._value_logits(out, is_val), axis=-1)
        value_nll = -jnp.take_along_axis(logp, self.target_bins(actions[:, 0, 0])[:, None], axis=-1)[:, 0]
        return {"token_nll": token_nll, "value_nll": value_nll, "n_tokens": n_tok, "token_nll_all": nll * mask,
                "value": jnp.sum(jnp.exp(logp) * jnp.linspace(self.v_min, self.v_max, self.num_bins), -1)}

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        observation = _model.preprocess_observation(rng, observation, train=train)
        terms = self.losses(observation, actions)
        return (terms["token_nll"] + self.value_w * terms["value_nll"])[:, None]

    @override
    def sample_actions(self, rng: at.KeyArrayLike, observation: _model.Observation, **kwargs) -> _model.Actions:
        """Expected value given the (teacher-forced) subtask in the tokenized prompt, in actions[..., 0, 0]."""
        observation = _model.preprocess_observation(None, observation, train=False)
        out, is_val = self._hidden(observation)
        p = jax.nn.softmax(self._value_logits(out, is_val), axis=-1)
        v = jnp.sum(p * jnp.linspace(self.v_min, self.v_max, self.num_bins), axis=-1)
        return jnp.zeros((v.shape[0], self.action_horizon, self.action_dim)).at[:, 0, 0].set(v)
