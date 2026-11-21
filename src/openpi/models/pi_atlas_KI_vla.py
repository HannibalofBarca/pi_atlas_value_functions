"""VKI-VLA: pi0.5 (PaliGemma backbone + flow-matching action expert, pi05_base) whose backbone also predicts, as
outputs, the current subtask (text tokens), the value (the RECAP value token + 201-bin head of pi_value.py) and the
FAST-tokenized action chunk; the action expert predicts the continuous chunk with flow matching, as in pi0.5.

Knowledge insulation (Driess et al. 2025, arXiv 2505.23705) is a switch, ki_stop_gradient:
  True  (KI):    the action expert reads the backbone's keys/values through stop_gradient (gemma.Attention), so the
                 flow-matching loss trains only the expert; the backbone learns from its token losses + value.
  False (no KI): same model and losses, gradients from the flow loss also flow into the backbone ("joint training").

Sequence (tokens from atlas_baseline_policy.TokenizeVKIKeepActions; backbone part identical to pi_atlas_KI.py):
    [images] [left pad | BOS "Task: <task>, State: <state>;\n"]  ["Subtask: <subtask>;\n"] [VALUE] ["Action: " FAST "|" EOS]
    + action expert: [noisy action chunk, H tokens] (adaRMS time conditioning, pi0.5)
Attention: the backbone is causal over its postfix; the FAST tokens do not attend to the VALUE slot; the action expert
attends to the images, the prefix and the subtask only (not the VALUE slot, not the FAST tokens) -- what it would see
at inference after the subtask is generated -- and its positions continue right after the subtask.

Loss per sample = mean token NLL (subtask + FAST tokens) + value_loss_weight * value NLL
                 + flow_loss_weight * flow-matching MSE (masked when the sample has no action-token loss: invalid
                 action chunk or a wrong-subtask negative).
Data contract: actions [b, H, action_dim] = normalized chunk in the first 21 dims, the value target at [:, 0, -1]
(ValueIntoLastActionColumn); that column is zeroed before the flow loss.
"""

import dataclasses

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
from openpi.models.pi_atlas_KI import VALUE_ID
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class PiVKIVLAConfig(pi0_config.Pi0Config):
    pi05: bool = True
    action_horizon: int = 50
    max_token_len: int = 512
    prefix_len: int = 128
    num_bins: int = 201
    v_min: float = -1.0
    v_max: float = 0.0
    value_loss_weight: float = 1.0
    flow_loss_weight: float = 1.0
    ki_stop_gradient: bool = True
    logit_chunk: int = 64

    @override
    def create(self, rng: at.KeyArrayLike) -> "PiVKIVLA":
        return PiVKIVLA(self, rngs=nnx.Rngs(rng))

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


class PiVKIVLA(pi0.Pi0):
    def __init__(self, config: PiVKIVLAConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        width = _gemma.get_config(config.paligemma_variant).width
        self.value_token = nnx.Param(jax.random.normal(rngs.params(), (1, 1, width)) * 0.02)
        self.value_head = nnx.Linear(width, config.num_bins, rngs=rngs)
        self.v_min, self.v_max, self.num_bins = config.v_min, config.v_max, config.num_bins
        self.prefix_len, self.chunk = config.prefix_len, config.logit_chunk
        self.value_w, self.flow_w = config.value_loss_weight, config.flow_loss_weight

    def _prefix(self, obs: _model.Observation):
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
        return (*(jnp.concatenate(v, 1) for v in (tokens, input_mask, ar_mask)), n_img, is_val)

    def _forward(self, obs: _model.Observation, x_t, time):
        """Joint forward. Returns the backbone's text hidden states [b, L, d], the expert's outputs [b, H, d_e] and
        the text value-slot mask [b, L]."""
        p_tok, p_mask, p_ar, n_img, is_val = self._prefix(obs)
        s_tok, s_mask, s_ar, adarms = self.embed_suffix(obs, x_t, time)
        b, t0, s = p_tok.shape[0], p_tok.shape[1], s_tok.shape[1]
        input_mask = jnp.concatenate([p_mask, s_mask], 1)
        ar = jnp.concatenate([p_ar, jnp.broadcast_to(s_ar.astype(jnp.int32), (b, s))], 1)
        attn = pi0.make_attn_mask(input_mask, ar)
        val_p = jnp.concatenate([jnp.zeros((b, n_img), jnp.bool_), is_val], 1)  # [b, t0]
        seen = jnp.cumsum(val_p, 1)
        before_val = seen == 0  # images, prefix, subtask
        after_val = (seen - val_p) > 0  # tokens after the VALUE slot (the FAST action)
        # Backbone rows after the VALUE slot do not attend to it.
        cut = after_val[:, :, None] & val_p[:, None, :]
        attn = attn.at[:, :t0, :t0].set(attn[:, :t0, :t0] & ~cut)
        # Expert rows attend to images / prefix / subtask (and each other), not to the VALUE slot or the FAST tokens.
        allowed = jnp.concatenate([before_val, jnp.ones((b, s), jnp.bool_)], 1)
        attn = attn.at[:, t0:, :].set(attn[:, t0:, :] & allowed[:, None, :])
        p_pos = jnp.cumsum(p_mask, 1) - 1
        n_ctx = jnp.sum(p_mask & before_val, 1)
        s_pos = n_ctx[:, None] + jnp.cumsum(s_mask, 1) - 1
        (p_out, s_out), _ = self.PaliGemma.llm(
            [p_tok, s_tok], mask=attn, positions=jnp.concatenate([p_pos, s_pos], 1), adarms_cond=[None, adarms]
        )
        return p_out[:, n_img:], s_out[:, -self.action_horizon :], is_val

    def _token_nll(self, h, tgt):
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

        return jax.lax.map(one, (h, t)).swapaxes(0, 1).reshape(b, -1)[:, :n]

    def target_bins(self, value):
        x = (jnp.clip(value, self.v_min, self.v_max) - self.v_min) / (self.v_max - self.v_min)
        return jnp.round(x * (self.num_bins - 1)).astype(jnp.int32)

    def losses(self, rng, observation: _model.Observation, actions: _model.Actions) -> dict[str, at.Array]:
        noise_rng, time_rng = jax.random.split(rng)
        value_target = actions[:, 0, -1]
        act = actions.at[:, :, -1].set(0.0)
        noise = jax.random.normal(noise_rng, act.shape)
        time = jax.random.beta(time_rng, 1.5, 1, act.shape[:1]) * 0.999 + 0.001
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * act
        u_t = noise - act
        text_out, act_out, is_val = self._forward(observation, x_t, time)
        p = self.prefix_len
        tgt = observation.tokenized_prompt[:, p:]
        mask = observation.token_loss_mask[:, p:] & (tgt != VALUE_ID)
        nll = self._token_nll(text_out[:, p - 1 : -1], tgt)
        n_tok = jnp.sum(mask, -1)
        token_nll = jnp.sum(nll * mask, -1) / jnp.clip(n_tok, 1)
        h_val = jnp.sum(text_out * is_val[..., None].astype(text_out.dtype), 1)
        logp = jax.nn.log_softmax(self.value_head(h_val).astype(jnp.float32), -1)
        value_nll = -jnp.take_along_axis(logp, self.target_bins(value_target)[:, None], -1)[:, 0]
        after_val = (jnp.cumsum(is_val, 1) - is_val) > 0
        flow_ok = jnp.any(observation.token_loss_mask & after_val, axis=1)
        v_t = self.action_out_proj(act_out)
        flow = jnp.mean(jnp.square(v_t - u_t), axis=(-1, -2))
        return {"token_nll": token_nll, "value_nll": value_nll, "flow": flow, "flow_ok": flow_ok,
                "n_tokens": n_tok, "token_nll_all": nll * mask,
                "value": jnp.sum(jnp.exp(logp) * jnp.linspace(self.v_min, self.v_max, self.num_bins), -1)}

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        pre_rng, rng = jax.random.split(rng)
        observation = _model.preprocess_observation(pre_rng, observation, train=train)
        t = self.losses(rng, observation, actions)
        loss = t["token_nll"] + self.value_w * t["value_nll"] + self.flow_w * jnp.where(t["flow_ok"], t["flow"], 0.0)
        return loss[:, None]

    @override
    def sample_actions(self, rng: at.KeyArrayLike, observation: _model.Observation, **kwargs) -> _model.Actions:
        """Expected value given the (teacher-forced) subtask, in actions[..., 0, 0] (value evaluation)."""
        observation = _model.preprocess_observation(None, observation, train=False)
        b = observation.tokenized_prompt.shape[0]
        x = jnp.zeros((b, self.action_horizon, self.action_dim))
        text_out, _, is_val = self._forward(observation, x, jnp.ones((b,)))
        h_val = jnp.sum(text_out * is_val[..., None].astype(text_out.dtype), 1)
        p = jax.nn.softmax(self.value_head(h_val).astype(jnp.float32), -1)
        v = jnp.sum(p * jnp.linspace(self.v_min, self.v_max, self.num_bins), -1)
        return jnp.zeros((b, self.action_horizon, self.action_dim)).at[:, 0, 0].set(v)
