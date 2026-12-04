"""YOR robot, adityx23/pi-atlas-pi0.5-baseline-dataset, for VKI (models/pi_atlas_KI.py).

- images: base_0_rgb = zed_left, left/right wrist = left/right_gripper (all frames present: image masks true).
- state: auxiliary.state_21, the earlier Pi-Atlas 21-dim layout (joints 7+7, grippers 2, neck 2, base vel 3).
- actions: 50-step chunks of auxiliary.action_21 (joints 7+7, right gripper, base vel 3, lift dir, neck 2), only as
  FAST tokens.
- per sample from the VKI index (data_loader.VKIIndexDataset): task, subtask, value, fast_ok, negative.
"""

import dataclasses
import logging

import einops
import numpy as np

from openpi import transforms
from openpi.models import pi_atlas_KI
from openpi.models import tokenizer as _tokenizer

CAMERAS = {"base_0_rgb": "zed_left", "left_wrist_0_rgb": "left_gripper", "right_wrist_0_rgb": "right_gripper"}
STATE_KEY, ACTION_KEY = "auxiliary.state_21", "auxiliary.action_21"
SAMPLE_KEYS = ("task", "subtask", "value", "fast_ok", "negative")
# Optional per-sample keys (data_loader.VKIIndexDataset with value_h_key / next_key); repacked only when present.
OPTIONAL_SAMPLE_KEYS = ("value_h", "agree", "target", "history", "history_mask")


def repack_keys(extra: tuple[str, ...] = ()) -> dict[str, str]:
    keys = {"observation/state": STATE_KEY, "actions": ACTION_KEY, **{k: k for k in SAMPLE_KEYS + tuple(extra)}}
    for cam in CAMERAS.values():
        keys[f"observation/{cam}"] = f"observation.images.{cam}"
    return keys


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class VKIInputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        out = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {k: _parse_image(data[f"observation/{cam}"]) for k, cam in CAMERAS.items()},
            "image_mask": {k: np.True_ for k in CAMERAS},
        }
        if "image_off" in data:
            # Modality dropout (data_loader.MDROP_MODES): a masked camera is black and not attended (image_mask False).
            # image_off is in the order of CAMERAS.
            off = np.asarray(data["image_off"], bool)
            out["image_mask"] = {k: np.bool_(not off[j]) for j, k in enumerate(CAMERAS)}
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], dtype=np.float32)
        for k in SAMPLE_KEYS + OPTIONAL_SAMPLE_KEYS:
            if k in data:
                out[k] = data[k]
        return out


@dataclasses.dataclass(frozen=True)
class TokenizeVKI(transforms.DataTransformFn):
    """After normalization: tokens = prefix (padded to prefix_len) + postfix (see pi_atlas_KI.py), and the value target
    moved into the actions slot ([horizon, 21] zeros with [0, 0] = value; PadStatesAndActions pads the width).
    Loss masks: subtask tokens unless `negative`; action tokens ("Action: " FAST "|" EOS) unless `negative` or not
    `fast_ok`. A postfix longer than its budget drops the action tokens (counted in `fast_truncated`)."""

    max_len: int
    prefix_len: int
    fast_tokenizer_path: str = "physical-intelligence/fast"

    def __post_init__(self):
        tok = _tokenizer.FASTTokenizer(self.max_len, self.fast_tokenizer_path)
        object.__setattr__(self, "_tok", tok)

    def __call__(self, data: dict) -> dict:
        tok = self._tok
        pg = tok._paligemma_tokenizer  # noqa: SLF001
        as_str = lambda x: x if isinstance(x, str) else str(np.asarray(x).item())  # noqa: E731
        task, subtask = as_str(data.pop("task")), as_str(data.pop("subtask"))
        negative = bool(np.asarray(data.pop("negative", False)))
        fast_ok = bool(np.asarray(data.pop("fast_ok", True)))
        state = np.asarray(data["state"])
        disc = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        clean = lambda s: s.strip().replace("_", " ").replace("\n", " ")  # noqa: E731
        prefix = pg.encode(f"Task: {clean(task)}, State: {' '.join(map(str, disc))};\n", add_bos=True)
        if len(prefix) > self.prefix_len:
            raise ValueError(f"prefix {len(prefix)} tokens > prefix_len {self.prefix_len}: {task!r}")
        sub = pg.encode(f"Subtask: {clean(subtask)};\n")
        act = []
        if "actions" in data:
            fast = tok._act_tokens_to_paligemma_tokens(tok._fast_tokenizer(np.asarray(data["actions"])[None])[0])  # noqa: SLF001
            act = pg.encode("Action: ") + fast.tolist() + pg.encode("|", add_eos=True)
        budget = self.max_len - self.prefix_len
        truncated = len(sub) + 1 + len(act) > budget
        if truncated:
            logging.warning(f"VKI postfix {len(sub) + 1 + len(act)} > {budget} tokens; action tokens dropped")
            act = []
        if len(sub) + 1 > budget:
            raise ValueError(f"subtask does not fit: {subtask!r}")
        post = sub + [pi_atlas_KI.VALUE_ID] + act
        n_pad_pre, n_pad_post = self.prefix_len - len(prefix), budget - len(post)
        # The prefix is LEFT-padded: position prefix_len - 1 is its last real token, which predicts the first postfix
        # token (a pad there would attend to nothing and see everything, the value slot included).
        tokens = [0] * n_pad_pre + prefix + post + [0] * n_pad_post
        mask = [False] * n_pad_pre + [True] * len(prefix) + [True] * len(post) + [False] * n_pad_post
        ar = [0] * self.prefix_len + [1] * len(post) + [0] * n_pad_post
        loss_sub, loss_act = not negative, (not negative) and fast_ok and bool(act)
        # No loss on the value slot, nor on the first action token: it is predicted from the value slot's hidden state.
        act_loss = [False] + [loss_act] * (len(act) - 1) if act else []
        loss = [False] * self.prefix_len + [loss_sub] * len(sub) + [False] + act_loss + [False] * n_pad_post
        out = {**data, "tokenized_prompt": np.asarray(tokens, np.int32), "tokenized_prompt_mask": np.asarray(mask),
               "token_ar_mask": np.asarray(ar, np.int32), "token_loss_mask": np.asarray(loss),
               "fast_truncated": np.bool_(truncated)}
        if "value" in data:
            horizon = np.asarray(data["actions"]).shape[0] if "actions" in data else 1
            out["actions"] = np.zeros((horizon, 1), np.float32)
            out["actions"][0, 0] = np.float32(np.asarray(out.pop("value")))
        return out


@dataclasses.dataclass(frozen=True)
class TokenizeVKIKeepActions(TokenizeVKI):
    """TokenizeVKI for the VLA (pi_atlas_KI_vla.py): the normalized action chunk stays in `actions` (the flow-matching
    target) and the value target is kept as `value`, moved into the actions' last (padding) column by
    ValueIntoLastActionColumn after PadStatesAndActions."""

    def __call__(self, data: dict) -> dict:
        value = data.pop("value", None)
        out = super().__call__(data)
        if value is not None:
            out["value"] = np.float32(np.asarray(value))
        return out


@dataclasses.dataclass(frozen=True)
class ValueIntoLastActionColumn(transforms.DataTransformFn):
    """After PadStatesAndActions: actions[0, -1] = value (the padded width leaves that column unused by the robot's 21
    dims; pi_atlas_KI_vla.py reads the value there and zeroes the column before the flow-matching loss)."""

    robot_action_dim: int = 21

    def __call__(self, data: dict) -> dict:
        if "value" not in data:
            return data
        data = dict(data)
        actions = np.array(data["actions"], dtype=np.float32)
        assert actions.shape[-1] > self.robot_action_dim, "no padding column left for the value"
        actions[0, -1] = np.float32(data.pop("value"))
        data["actions"] = actions
        return data


@dataclasses.dataclass(frozen=True)
class TokenizeValuePrompt(transforms.DataTransformFn):
    """RECAP-style separate value function (pi_value.py, v2 recipe) on the VKI samples: pi0.5 prompt
    "Task: <task>. Subtask: <subtask>, State: <discretized state>;\\nAction: " (PaligemmaTokenizer), and the value target
    in the actions slot ([1, 1]; PadStatesAndActions pads the width). A `negative` sample (wrong subtask) already
    carries value -1 from the dataset."""

    max_len: int
    # Critic (Q(s, a_chunk)): the normalized action chunk in `actions` is appended as FAST tokens + "|" after the
    # prompt's "Action: "; samples whose chunk is not fully valid (fast_ok False) get loss weight 0.
    critic: bool = False
    fast_tokenizer_path: str = "physical-intelligence/fast"
    # "task_subtask": "<task>. Subtask: <subtask>"; "subtask": "<subtask>", plus " {x y z}" (Luca's target_prompt: base
    # frame, m, 2 dp) when the sample has a finite "target".
    prompt_format: str = "task_subtask"

    def __post_init__(self):
        assert self.prompt_format in ("task_subtask", "subtask"), self.prompt_format
        object.__setattr__(self, "_tok", _tokenizer.PaligemmaTokenizer(self.max_len))
        if self.critic:
            object.__setattr__(self, "_fast", _tokenizer.FASTTokenizer(self.max_len, self.fast_tokenizer_path))

    def __call__(self, data: dict) -> dict:
        as_str = lambda x: x if isinstance(x, str) else str(np.asarray(x).item())  # noqa: E731
        task, subtask = as_str(data.pop("task")), as_str(data.pop("subtask"))
        data.pop("negative", None)
        fast_ok = bool(np.asarray(data.pop("fast_ok", True)))
        target = data.pop("target", None)
        if self.prompt_format == "subtask":
            prompt = subtask
            if target is not None and np.isfinite(np.asarray(target)).all():
                x, y, z = (round(float(v), 2) + 0.0 for v in np.asarray(target))  # + 0.0: no "-0.00"
                prompt = f"{subtask} {{{x:.2f} {y:.2f} {z:.2f}}}"
        else:
            prompt = f"{task}. Subtask: {subtask}"
        if self.critic:
            tokens, mask, fits = self._critic_tokens(prompt, np.asarray(data["state"]), np.asarray(data["actions"]))
            fast_ok = fast_ok and fits
        else:
            tokens, mask = self._tok.tokenize(prompt, np.asarray(data["state"]))
        out = {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": mask}
        # Value slot [1, 4]: current target, target H frames ahead (= current if none), Bellman-agreement mask, drop
        # (critic: chunk not fully valid -> 1, no loss). PadStatesAndActions pads the width.
        value = np.float32(np.asarray(out.pop("value")))
        value_h = np.float32(np.asarray(out.pop("value_h", value)))
        agree = np.float32(bool(np.asarray(out.pop("agree", False))))
        drop = np.float32(self.critic and not fast_ok)
        out["actions"] = np.array([[value, value_h, agree, drop]], np.float32)
        return out

    def _critic_tokens(self, prompt: str, state: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        pg = self._fast._paligemma_tokenizer  # noqa: SLF001
        disc = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        clean = prompt.strip().replace("_", " ").replace("\n", " ")
        tokens = pg.encode(f"Task: {clean}, State: {' '.join(map(str, disc))};\nAction: ", add_bos=True)
        fast = self._fast._act_tokens_to_paligemma_tokens(self._fast._fast_tokenizer(actions[None])[0])  # noqa: SLF001
        full = tokens + fast.tolist() + pg.encode("|")
        fits = len(full) <= self.max_len
        if not fits:  # drop the action tokens; the sample gets loss weight 0
            logging.warning(f"critic prompt {len(full)} tokens > max_token_len {self.max_len}; sample masked")
        tokens = full if fits else tokens[: self.max_len]
        n = len(tokens)
        return (np.asarray(tokens + [0] * (self.max_len - n)), np.asarray([True] * n + [False] * (self.max_len - n)),
                fits)
