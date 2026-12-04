from collections.abc import Iterator, Sequence
import logging
import multiprocessing
import os
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import json
import pathlib
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


NEXT_OBS_KEYS = ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask")


class PairedNextDataset(Dataset):
    """Bellman agreement (pi_value agree_w > 0): each transformed sample i also carries, under "next", the transformed
    observation of its frame t + H (VKIIndexDataset.next_row, clean subtask). Rows without one reuse frame t itself
    with item["agree"] = False, so the batch stays rectangular; DataLoaderImpl appends the next observations to the
    batch (2B frames) and the model splits them off."""

    def __init__(self, dataset: TransformedDataset):
        self._ds = dataset
        self._vki = dataset._dataset  # noqa: SLF001
        assert isinstance(self._vki, VKIIndexDataset) and self._vki.next_row is not None

    def __getitem__(self, index: SupportsIndex) -> dict:
        i = index.__index__()
        item = self._ds[i]
        j = int(self._vki.next_row[i])
        nxt = self._ds._transform(self._vki.get(j if j >= 0 else i, allow_wrong=False))  # noqa: SLF001
        return {**item, "next": {k: nxt[k] for k in NEXT_OBS_KEYS + ("history", "history_mask") if k in nxt}}

    def __len__(self) -> int:
        return len(self._ds)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        episodes=list(data_config.episodes) if data_config.episodes is not None else None,
        video_backend=data_config.video_backend,
        **({"tolerance_s": data_config.tolerance_s} if data_config.tolerance_s is not None else {}),
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(data_config.action_sequence_start, data_config.action_sequence_len or action_horizon)]
            for key in data_config.action_sequence_keys
        }
        or None,
    )
    if data_config.frame_cache:
        dataset._query_videos = CachedFrames(data_config.frame_cache, dataset_meta.fps)

    if data_config.episodes is not None:
        # The pinned lerobot builds episode_data_index with one entry per *selected* episode but indexes it by the
        # absolute episode_index in __getitem__. Rebuild it at full length so absolute indices map to subset rows.
        sel = list(dataset.episodes)
        frm = torch.zeros(dataset_meta.total_episodes, dtype=torch.long)
        to = torch.zeros(dataset_meta.total_episodes, dtype=torch.long)
        frm[sel] = dataset.episode_data_index["from"]
        to[sel] = dataset.episode_data_index["to"]
        dataset.episode_data_index = {"from": frm, "to": to}

    if data_config.sample_index:
        # The index holds global LeRobot rows: an episode subset is only allowed when it is a prefix 0..n-1 (then
        # subset rows equal global rows), e.g. an upload missing its last episodes.
        if data_config.episodes is not None and list(data_config.episodes) != list(range(len(data_config.episodes))):
            raise ValueError("sample_index holds global LeRobot rows; episodes must be None or a prefix 0..n-1.")
        if data_config.vki:
            return VKIIndexDataset(dataset, data_config.sample_index, data_config.wrong_label_p,
                                   data_config.value_key or "value_terminal", value_h_key=data_config.value_h_key,
                                   next_key=data_config.next_key, fast_ok_key=data_config.fast_ok_key,
                                   target_key=data_config.target_key, modality_dropout=data_config.modality_dropout,
                                   modality_dropout_goto=data_config.modality_dropout_goto,
                                   goto_skills=data_config.goto_skills,
                                   history=data_config.history, completion=data_config.completion,
                                   frame_cache=data_config.frame_cache)
        return SampleIndexDataset(dataset, data_config.sample_index, data_config.value_key, data_config.wrong_label_p)

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


class CachedFrames:
    """Stands in for LeRobotDataset._query_videos: reads the current frame of each camera from the frame cache
    (uint8 HWC, already 224x224). Memmaps open lazily per worker."""

    def __init__(self, root: str, fps: int):
        self._root, self._fps, self._open = root, fps, {}

    def __getstate__(self):
        return {"_root": self._root, "_fps": self._fps, "_open": {}}

    def __call__(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict:
        out = {}
        for key, ts in query_timestamps.items():
            # A camera without a cache directory is not used by the policy (e.g. zed_right for VKI): leave it out.
            if not os.path.isdir(f"{self._root}/{key}"):
                continue
            if len(ts) != 1:
                raise NotImplementedError("frame cache serves the current frame only")
            if (key, ep_idx) not in self._open:
                self._open[(key, ep_idx)] = np.load(f"{self._root}/{key}/episode_{ep_idx:06d}.npy", mmap_mode="r")
            out[key] = np.array(self._open[(key, ep_idx)][int(round(ts[0] * self._fps))])
        return out


class SampleIndexDataset(Dataset):
    """The rows listed in a sample index (.npz from pi_atlas/tools/atlas_index.py), each with its own prompt."""

    def __init__(self, dataset: Dataset, path: str, value_key: str | None = None, wrong_label_p: float = 0.0):
        z = np.load(path, allow_pickle=False)
        self._value = None if value_key is None else z[value_key].astype(np.float32)
        self._dataset = dataset
        self._index = z["index"].astype(np.int64)
        self._prompt_id = z["prompt_id"].astype(np.int64)
        self._prompts = [str(p) for p in z["prompts"]]
        self.weights = z["weight"].astype(np.float64)
        assert len(self._index) == len(self._prompt_id) == len(self.weights)
        # Wrong-subtask negatives (value function only): with probability wrong_label_p the prompt becomes another
        # subtask prompt of the same trajectory (traj_prompt_ids[traj_id], -1 padded) and the target -1 (failure).
        # Frames whose trajectory has a single distinct prompt are never swapped. The draw is seeded by the worker's
        # torch seed (new each epoch) and the sample index.
        self._wrong_p = wrong_label_p
        if wrong_label_p > 0:
            assert self._value is not None, "wrong_label_p needs value_key"
            self._traj_id = z["traj_id"].astype(np.int64)
            self._traj_prompts = z["traj_prompt_ids"].astype(np.int64)
        # Spatial targets (atlas_value_index.py --annotations): the prompt gets ". Target: <label> at x X y Y z Z"
        # (target_base, m, 2 decimals) and the item a "target" [x, y, z, valid] for the model's target token; no
        # target: neither (valid 0). A wrong-subtask negative takes that subtask's target (label traj_prompt_label,
        # position wrong_xyz at the nearest frame of its segments).
        self._targets = "target_xyz" in z
        if self._targets:
            self._labels = [str(x) for x in z["target_labels"]]
            self._tlab = z["target_label_id"].astype(np.int64)
            self._txyz = z["target_xyz"].astype(np.float32)
            if wrong_label_p > 0:
                self._traj_plab = z["traj_prompt_label"].astype(np.int64)
                self._wxyz = z["wrong_xyz"].astype(np.float32)
                self._wok = z["wrong_ok"].astype(bool)

    def __getitem__(self, index: SupportsIndex) -> dict:
        i = index.__index__()
        pid, value = int(self._prompt_id[i]), None if self._value is None else self._value[i]
        if self._targets:
            lab, xyz = int(self._tlab[i]), self._txyz[i]
        if self._wrong_p > 0:
            rng = np.random.default_rng([torch.initial_seed() % 2**32, i])
            if rng.random() < self._wrong_p:
                row = self._traj_prompts[self._traj_id[i]]
                cand = [k for k, p in enumerate(row) if p >= 0 and p != pid]
                if cand:
                    k = int(rng.choice(cand))
                    pid, value = int(row[k]), np.float32(-1.0)
                    if self._targets:
                        ok = self._wok[i, k] and self._traj_plab[self._traj_id[i], k] >= 0
                        lab, xyz = (int(self._traj_plab[self._traj_id[i], k]), self._wxyz[i, k]) if ok else (-1, None)
        prompt = self._prompts[pid]
        item = {**self._dataset[int(self._index[i])]}
        if self._targets:
            if lab >= 0:
                prompt += f". Target: {self._labels[lab]} at x {xyz[0]:.2f} y {xyz[1]:.2f} z {xyz[2]:.2f}"
                item["target"] = np.array([*xyz, 1.0], dtype=np.float32)
            else:
                item["target"] = np.zeros(4, dtype=np.float32)
        item["prompt"] = prompt
        if value is not None:
            item["value"] = value
        return item

    def __len__(self) -> int:
        return len(self._index)


# Luca's modality dropout (pi-atlas modality_dropout.py, mdrop_v1): mode -> (drop the target, cameras masked).
MDROP_CAMERAS = ("zed_left", "left_gripper", "right_gripper")  # base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb
MDROP_MODES = {
    "full": (False, ()),
    "no_target": (True, ()),
    "no_base_cam": (False, ("zed_left",)),
    "no_wrist_cams": (False, ("left_gripper", "right_gripper")),
    "no_cams": (False, MDROP_CAMERAS),
}


class VKIIndexDataset(Dataset):
    """The rows of a VKI index (pi_atlas/tools/vki_index.py), each with its task, current subtask, RECAP value target and
    whether its FAST action chunk is fully valid. With probability wrong_label_p the subtask is swapped for another
    subtask of the same trajectory (traj_prompt_ids[traj_id]) and the value target set to -1; such a sample is marked
    `negative` (its subtask and action token losses are masked in the tokenizer). The draw is seeded by the worker's
    torch seed (new each epoch) and the sample index; trajectories with a single subtask are never swapped."""

    def __init__(self, dataset: Dataset, path: str, wrong_label_p: float = 0.0, value_key: str = "value_terminal", *,
                 value_h_key: str | None = None, next_key: str | None = None, fast_ok_key: str = "fast_ok",
                 target_key: str | None = None, modality_dropout: tuple[tuple[str, float], ...] | None = None,
                 modality_dropout_goto: tuple[tuple[str, float], ...] | None = None,
                 goto_skills: tuple[str, ...] = ("go to", "move", "explore"),
                 history: tuple[int, int] | None = None, completion: tuple[int, int] | None = None,
                 frame_cache: str | None = None):
        z = np.load(path, allow_pickle=False)
        # History (pi_value hist_frames): the base camera at frames t - stride * (n..1) of the same episode, oldest
        # first, from the frame cache (uint8 224x224); frames before the episode start are black with mask False.
        self._hist, self._hist_root, self._hist_open = history, frame_cache, {}
        # Completion (pi_value completion_bins K, stride s): "value" = the bin of the frames left in the segment,
        # min((seg_end - 1 - t) // s, K), on success; K ("not within K * s frames") on failure or a wrong subtask.
        self._completion = completion
        if history or completion:
            self._ep, self._t = z["episode_index"].astype(np.int64), z["t"].astype(np.int64)
        if completion:
            k, s = completion
            left = z["seg_end"].astype(np.int64) - 1 - self._t
            assert (left >= 0).all()
            self._bin = np.where(z["success"].astype(bool), np.minimum(left // s, k), k).astype(np.float32)
        # Spatial target (spatial_index.py): (N, 3) base frame, NaN = not given; a negative's from <path>_target_alt.npy
        # (N, traj_prompt width, 3), slot = the wrong subtask's position in traj_prompt_ids[traj_id].
        self._target = z[target_key].astype(np.float32) if target_key else None
        self._target_alt = np.load(path.removesuffix(".npz") + "_target_alt.npy", mmap_mode="r") if target_key else None
        self._mdrop = None
        if modality_dropout:
            modes, w = zip(*modality_dropout)
            assert set(modes) <= set(MDROP_MODES), modes
            self._mdrop = (list(modes), np.asarray(w, np.float64) / np.sum(w))
        # Go-to subtasks (the prompt's skill in goto_skills, meta/tasks.jsonl of the LeRobot dataset) may use their own
        # table over the same modes; it is chosen by the prompt the sample shows (a negative: the wrong subtask's).
        self._mdrop_goto, self._goto_sid = None, frozenset()
        if modality_dropout_goto:
            assert self._mdrop is not None, "modality_dropout_goto needs modality_dropout (the manipulation table)"
            gw = dict(modality_dropout_goto)
            assert set(gw) <= set(MDROP_MODES), gw
            self._mdrop_goto = np.asarray([gw.get(m, 0.0) for m in self._mdrop[0]], np.float64)
            assert abs(self._mdrop_goto.sum() - sum(gw.values())) < 1e-9, "goto table has modes the main table lacks"
            self._mdrop_goto /= self._mdrop_goto.sum()
            root = pathlib.Path(dataset.root)
            skill = {}
            for line in open(root / "meta" / "tasks.jsonl"):
                rec = json.loads(line)
                skill[rec["task"]] = rec.get("skill")
            subtasks = [str(t) for t in z["subtasks"]]
            missing = [t for t in subtasks if t not in skill]
            assert not missing, f"subtasks without a skill in tasks.jsonl: {missing[:5]}"
            self._goto_sid = frozenset(j for j, t in enumerate(subtasks) if skill[t] in goto_skills)
        self._dataset = dataset
        self._index = z["index"].astype(np.int64)
        self._task_id, self._sub_id = z["task_id"].astype(np.int64), z["subtask_id"].astype(np.int64)
        self._tasks, self._subtasks = [str(t) for t in z["tasks"]], [str(s) for s in z["subtasks"]]
        self._value = z[value_key].astype(np.float32)
        # Optional (vki_st_index.py): value H frames ahead ("value_h"), and the row of frame t + H ("next_row").
        self._value_h = z[value_h_key].astype(np.float32) if value_h_key else None
        self.next_row = z[next_key].astype(np.int64) if next_key else None
        self._fast_ok = z[fast_ok_key].astype(bool)
        self._traj_id, self._traj_prompts = z["traj_id"].astype(np.int64), z["traj_prompt_ids"].astype(np.int64)
        self.weights = z["weight"].astype(np.float64)
        self._wrong_p = wrong_label_p

    def __getitem__(self, index: SupportsIndex) -> dict:
        return self.get(index.__index__(), allow_wrong=True)

    def get(self, i: int, *, allow_wrong: bool) -> dict:
        """Sample i; allow_wrong=False never swaps the subtask (the clean t + H frame of a Bellman-agreement pair)."""
        sid, value, negative = int(self._sub_id[i]), self._value[i], False
        target = self._target[i] if self._target is not None else None
        value_h = self._value_h[i] if self._value_h is not None else None
        if self._wrong_p > 0 and allow_wrong:
            rng = np.random.default_rng([torch.initial_seed() % 2**32, i])
            if rng.random() < self._wrong_p:
                cand = [p for p in self._traj_prompts[self._traj_id[i]] if p >= 0 and p != sid]
                if cand:
                    sid, value, value_h, negative = int(rng.choice(cand)), np.float32(-1.0), np.float32(-1.0), True
                    if target is not None:
                        slot = int(np.flatnonzero(self._traj_prompts[self._traj_id[i]] == sid)[0])
                        target = np.asarray(self._target_alt[i, slot], np.float32)
        item = {**self._dataset[int(self._index[i])]}
        if self._mdrop is not None:
            # Luca's modality dropout (one mode per sample; never on the clean t + H sample of an agreement pair).
            mode = "full"
            if allow_wrong:
                w = self._mdrop_goto if sid in self._goto_sid else self._mdrop[1]
                mode = self._mdrop[0][np.random.default_rng([torch.initial_seed() % 2**32, i, 1]).choice(
                    len(self._mdrop[0]), p=w)]
            drop_target, off = MDROP_MODES[mode]
            if drop_target and target is not None:
                target = np.full(3, np.nan, np.float32)
            for cam in off:
                key = f"observation.images.{cam}"
                item[key] = item[key] * 0
            item["image_off"] = np.array([c in off for c in MDROP_CAMERAS], bool)
        if self._hist is not None:
            n, s = self._hist
            ep, t = int(self._ep[i]), int(self._t[i])
            frames = t - s * np.arange(n, 0, -1)
            ok = frames >= 0
            key = "observation.images.zed_left"
            if (key, ep) not in self._hist_open:
                if len(self._hist_open) > 64:
                    self._hist_open.clear()
                self._hist_open[(key, ep)] = np.load(f"{self._hist_root}/{key}/episode_{ep:06d}.npy", mmap_mode="r")
            mm = self._hist_open[(key, ep)]
            hist = np.zeros((n, *mm.shape[1:]), np.uint8)
            if ok.any():
                hist[ok] = mm[frames[ok]]
            if self._mdrop is not None and item["image_off"][0]:  # base camera dropped: its history too
                hist[:], ok[:] = 0, False
            item["history"], item["history_mask"] = hist, ok
        if self._completion is not None:
            value = np.float32(self._completion[0]) if negative else self._bin[i]
        if target is not None:
            item["target"] = np.asarray(target, np.float32)
        item.update(task=self._tasks[self._task_id[i]], subtask=self._subtasks[sid], value=np.float32(value),
                    fast_ok=np.bool_(self._fast_ok[i]), negative=np.bool_(negative))
        if value_h is not None:
            item["value_h"] = np.float32(value_h)
        if self.next_row is not None:
            # Agreement only for a clean sample whose t + H frame is in the same subtask segment.
            item["agree"] = np.bool_(self.next_row[i] >= 0 and not negative)
        return item

    def __len__(self) -> int:
        return len(self._index)


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    weights = dataset.weights if isinstance(dataset, (SampleIndexDataset, VKIIndexDataset)) else None
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)
    if data_config.next_key:
        dataset = PairedNextDataset(dataset)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()
    if weights is not None and shuffle:
        if sampler is not None:
            raise NotImplementedError("sample_index weights with DistributedSampler")
        # One epoch = len(dataset) draws with replacement, proportional to the index weights.
        generator = torch.Generator()
        generator.manual_seed(seed)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(weights), num_samples=len(weights), replacement=True, generator=generator
        )

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            nxt = batch.pop("next", None)
            obs = _model.Observation.from_dict(batch)
            if nxt is not None:
                # Bellman-agreement pairs: frames t (first B) then t + H (last B); actions stay [B, ...].
                nobs = _model.Observation.from_dict(nxt)
                obs = jax.tree.map(lambda a, b: jnp.concatenate([a, b], 0), obs, nobs)
            yield obs, batch["actions"]
