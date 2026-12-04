"""Value / completion-time curves of a trained pi_value model on the cached eval-comparison rollouts
(pi_atlas/tools/rollout_cache.py): every video frame inside a subtask segment, through the model's own training
transforms (repack -> VKIInputs -> Normalize -> ResizeImages -> TokenizeValuePrompt), with no modality dropout.

    python pi_atlas/tools/eval_rollouts_value.py CFG CKPT_STEP_DIR CACHE_DIR GROUP OUT_DIR
      -> OUT_DIR/<GROUP>/<CFG>_<step>.npz

Inputs per frame: the three cameras, state_21 (planner systems: the commanded action proxy, the unknown left gripper
set to its training mean), prompt = the segment's training-vocabulary subtask, plus " {x y z}" for spatial configs where
the rollout logged a target (pi_atlas only; elsewhere the prompt has no target, as in the no_target dropout mode).
History configs: the base camera at t - hist_stride / 30 * (n..1) s (the latest frame at or before that time; masked
before the attempt start), i.e. the training spacing in seconds (rollout video is ~10 fps vs 30 at training).

npz rows (one per scored frame): att (index into atts), frame, time (s since attempt start), seg, owner (1 = teleop).
Value models: value (expected, head 0), value_mode, probs [n, 201] float16; two heads add value_h, probs_h.
Completion models: probs [n, K + 1] float16 (bin k = done within [k, k + 1) strides; K = not within K strides),
stride_s. Plus atts (attempt ids), cfg, ckpt.

PI_ATLAS_EVAL_DRY=1: CPU dry run on 2 batches, no model (uniform probs), full write path.
"""
import dataclasses
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch

import openpi.models.model as _model
import openpi.models.pi_value as _pi_value
import openpi.training.config as _config
import openpi.training.data_loader as _dl
from openpi.policies import atlas_baseline_policy as _abp

CAMS = ("zed_left", "left_gripper", "right_gripper")


class RolloutFrames(torch.utils.data.Dataset):
    def __init__(self, cache: Path, group: str, cfg, left_gripper_mean: float):
        self.atts = [a["id"] for a in json.load(open(cache / group / "attempts.json")) if a["cached"]]
        self.dirs = [cache / group / a for a in self.atts]
        self.meta = [dict(np.load(d / "meta.npz")) for d in self.dirs]
        self.segs = [json.load(open(d / "segments.json")) for d in self.dirs]
        rows = []
        for i, m in enumerate(self.meta):
            f = np.flatnonzero(m["seg"] >= 0)
            rows.append(np.stack([np.full(len(f), i), f], 1))
        self.rows = np.concatenate(rows).astype(np.int64)
        self.spatial = bool(cfg.data.target_key)
        self.hist = (cfg.model.hist_frames, cfg.model.hist_stride / 30.0) if cfg.model.hist_frames else None
        self.extra = {k: v for k, v in (("value_h", np.float32(0)), ("agree", np.bool_(False)))
                      if (k == "value_h" and cfg.data.value_h_key) or (k == "agree" and cfg.data.next_key)}
        self.lg = np.float32(left_gripper_mean)
        self._mm = {}

    def cam(self, i, c):
        if (i, c) not in self._mm:
            if len(self._mm) > 48:
                self._mm.clear()
            self._mm[(i, c)] = np.load(self.dirs[i] / f"{c}.npy", mmap_mode="r")
        return self._mm[(i, c)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i, f = (int(x) for x in self.rows[k])
        m = self.meta[i]
        seg = self.segs[i][int(m["seg"][f])]
        state = m["state"][f].copy()
        if np.isnan(state[14]):
            state[14] = self.lg
        item = {_abp.STATE_KEY: np.nan_to_num(state), _abp.ACTION_KEY: np.zeros(21, np.float32),
                "task": seg["task"], "subtask": seg["subtask"], "value": np.float32(0), "fast_ok": np.bool_(True),
                "negative": np.bool_(False), **self.extra}
        for c in CAMS:
            item[f"observation.images.{c}"] = np.asarray(self.cam(i, c)[f])
        if self.spatial:
            item["target"] = m["target"][f].astype(np.float32)  # NaN -> prompt without target
        if self.hist:
            n, dt = self.hist
            when = m["time"][f] - dt * np.arange(n, 0, -1)
            ok = when >= 0
            j = np.clip(np.searchsorted(m["time"], when, side="right") - 1, 0, None)
            h = np.asarray(self.cam(i, "zed_left")[j]).copy()
            h[~ok] = 0
            item["history"], item["history_mask"] = h, ok
        return item


class Padded(torch.utils.data.Dataset):
    """The rows, the last repeated to fill the final batch."""

    def __init__(self, raw, size):
        self.raw, self.size = raw, size

    def __len__(self):
        return self.size

    def __getitem__(self, k):
        return self.raw[min(k, len(self.raw) - 1)]


def main():
    cfg_name, ckpt, cache, group, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
    (out / group).mkdir(parents=True, exist_ok=True)
    cfg = _config.get_config(cfg_name)
    over = {"wrong_label_p": 0.0}
    if getattr(cfg.data, "modality_dropout", None):
        over["modality_dropout"] = None
        if getattr(cfg.data, "modality_dropout_goto", None):
            over["modality_dropout_goto"] = None
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, **over))
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    stats = data_config.norm_stats["state"]
    lg = float(np.asarray(stats.mean)[14])
    raw = RolloutFrames(cache, group, cfg, lg)
    n = len(raw)
    bs = 64
    dry = bool(os.environ.get("PI_ATLAS_EVAL_DRY"))
    nb = 2 if dry else (n + bs - 1) // bs
    pad = nb * bs - (min(n, 2 * bs) if dry else n)

    ds = _dl.transform_dataset(Padded(raw, nb * bs), data_config)
    loader = _dl.TorchDataLoader(ds, local_batch_size=bs, shuffle=False, num_batches=nb,
                                 num_workers=int(os.environ.get("PI_ATLAS_NUM_WORKERS", "8")))
    K = cfg.model.completion_bins
    nh = cfg.model.n_value_heads
    if dry:
        assert (ckpt / "params").is_dir(), ckpt
        nbins = K + 1 if K else cfg.model.num_bins
        predict = lambda obs: np.full((obs.state.shape[0], 1 if K else nh, nbins), 1 / nbins, np.float32)  # noqa: E731
    else:
        model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.bfloat16))
        predict = jax.jit(model.value_probs)
    preds = []
    for b, batch in enumerate(loader):
        obs = _model.Observation.from_dict(batch)
        preds.append(np.asarray(predict(obs), np.float32))
        if b % 50 == 0:
            print(f"batch {b}/{nb}", flush=True)
    probs = np.concatenate(preds)[: nb * bs - pad]
    rows = raw.rows[: len(probs)]
    m_time = np.array([raw.meta[i]["time"][f] for i, f in rows])
    m_seg = np.array([raw.meta[i]["seg"][f] for i, f in rows])
    m_own = np.array([raw.meta[i]["owner"][f] for i, f in rows])
    res = dict(att=rows[:, 0], frame=rows[:, 1], time=m_time, seg=m_seg, owner=m_own, atts=np.array(raw.atts),
               cfg=cfg_name, ckpt=str(ckpt))
    if K:
        p = probs[:, 0] / probs[:, 0].sum(-1, keepdims=True)
        res.update(probs=p.astype(np.float16), stride_s=np.float32(cfg.model.completion_stride / 30.0))
    else:
        centers = np.linspace(cfg.model.v_min, cfg.model.v_max, probs.shape[-1], dtype=np.float32)
        mean, mode = probs @ centers, centers[probs.argmax(-1)]
        res.update(value=mean[:, 0], value_mode=mode[:, 0], probs=probs[:, 0].astype(np.float16))
        if probs.shape[1] == 2:
            res.update(value_h=mean[:, 1], probs_h=probs[:, 1].astype(np.float16))
    dst = out / group / f"{cfg_name}_{ckpt.name}{'_DRY' if dry else ''}.npz"
    np.savez(dst, **res)
    print(f"wrote {dst}: {len(probs)} frames, {len(raw.atts)} attempts", flush=True)


if __name__ == "__main__":
    main()
