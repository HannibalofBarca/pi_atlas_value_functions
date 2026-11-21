"""CPU check of the Pi-Atlas value function pipeline.
  1. frame cache == the video pipeline (lerobot decode -> _parse_image -> resize_with_pad) on cached episodes;
  2. value targets: monotone in time within a trajectory segment, in [-1, 0], end values;
  3. pi05_atlas_value_dense: data loader batch -> PiValue loss and predicted value; pi05_base weights merge (all
     checkpoint keys present except the value head).

    PI_ATLAS_ATLAS_VALUE_INDEX=<prefix>_train.npz PI_ATLAS_ATLAS_FRAME_CACHE=<dir> python pi_atlas/tools/check_atlas_value.py
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import glob

import flax.traverse_util as tu
import jax
import numpy as np

import openpi.models.model as _model
from openpi.shared import image_tools
import openpi.training.config as _config
import openpi.training.data_loader as _dl
from openpi.policies.atlas_policy import _parse_image

cache = os.environ["PI_ATLAS_ATLAS_FRAME_CACHE"]
cfg = _config.get_config(os.environ.get("PI_ATLAS_CHECK_CFG", "pi05_atlas_value_dense"))

# 1. cache vs video
dc_video = cfg.data.create(cfg.assets_dirs, cfg.model)
import dataclasses

dc_video = dataclasses.replace(dc_video, frame_cache=None, sample_index=None, value_key=None)
video = _dl.create_torch_dataset(dc_video, 1, cfg.model)
cached = sorted(glob.glob(f"{cache}/observation.images.zed_left_color/episode_*.npy"))
rng = np.random.default_rng(0)
worst = 0
for f in cached[:2]:
    ep = int(f[-10:-4])
    a = video.episode_data_index["from"][ep].item()
    n = video.episode_data_index["to"][ep].item() - a
    for fr in rng.choice(n, 4, replace=False):
        item = video[a + int(fr)]
        for k in ("zed_left_color", "left_gripper_color", "right_gripper_color"):
            ref = np.asarray(image_tools.resize_with_pad(_parse_image(item[f"observation.images.{k}"]), 224, 224))
            got = np.load(f"{cache}/observation.images.{k}/episode_{ep:06d}.npy", mmap_mode="r")[fr]
            worst = max(worst, int(np.abs(ref.astype(int) - got.astype(int)).max()))
print(f"1. cache vs video on {min(2, len(cached))} episodes x 4 frames x 3 cams: max abs pixel diff {worst}")

# 2. targets
z = np.load(cfg.data.sample_index)
for k in [k for k in ("value_terminal", "value_dense", "value_dcost") if k in z.files]:
    v = z[k]
    assert v.min() >= -1 and v.max() <= 0, k
    bad = 0
    for j in np.unique(z["traj_id"])[:200]:
        m = z["traj_id"] == j
        o = np.argsort(z["t"][m])
        bad += int((np.diff(v[m][o]) < -1e-9).sum())
    print(f"2. {k}: range [{v.min():.3f}, {v.max():.3f}], mean {v.mean():.3f}, decreasing steps in 200 trajs: {bad}")

# 3. model
data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
loader = _dl.create_torch_data_loader(data_config, cfg.model, cfg.model.action_horizon, 2, shuffle=True, num_batches=1,
                                      num_workers=0, seed=0)
obs, act = next(iter(loader))
print("3. batch:", {k: v.shape for k, v in obs.images.items()}, "masks", {k: np.asarray(v) for k, v in obs.image_masks.items()},
      "actions", act.shape, "targets", np.asarray(act[:, 0, 0]))
print("   prompt tokens used", np.asarray(obs.tokenized_prompt_mask).sum(1), "of", obs.tokenized_prompt_mask.shape[1])
model = cfg.model.create(jax.random.key(0))
loss = model.compute_loss(jax.random.key(1), obs, act, train=True)
pred = model.sample_actions(jax.random.key(2), obs)[:, 0, 0]
print(f"   random-init loss {np.asarray(loss).ravel()} (log 201 = {np.log(201):.3f}), predicted {np.asarray(pred)}")
import flax.nnx as nnx

shape = nnx.state(model).to_pure_dict()
loaded = cfg.weight_loader.load(shape)
ref, got = tu.flatten_dict(shape, sep="/"), tu.flatten_dict(loaded, sep="/")
missing = sorted(set(ref) - set(got))
from_ckpt = [k for k in got if not k.startswith("value")]
print(f"   weights: {len(from_ckpt)} from pi05_base, missing from checkpoint: {missing}")
assert all(k.startswith("value") for k in missing)
assert all(ref[k].shape == got[k].shape for k in got)
print("OK")

# 4. wrong-subtask negatives (stub rows: prompt/value logic only)
if "traj_prompt_ids" in z.files:

    class Stub:
        def __getitem__(self, i):
            return {}

    prompts = [str(p) for p in z["prompts"]]
    for p in (1.0, cfg.data.wrong_label_p or 0.05):
        ds = _dl.SampleIndexDataset(Stub(), cfg.data.sample_index, cfg.data.value_key, p)
        idx = rng.choice(len(z["index"]), 4000, replace=False)
        swapped = same_task = 0
        for i in idx:
            it = ds[int(i)]
            if it["prompt"] != prompts[z["prompt_id"][i]]:
                swapped += 1
                assert it["value"] == -1.0
                pid = prompts.index(it["prompt"])
                assert pid in z["traj_prompt_ids"][z["traj_id"][i]], "wrong label from another trajectory"
                same_task += it["prompt"].split(". Subtask: ")[0] == prompts[z["prompt_id"][i]].split(". Subtask: ")[0]
            else:
                assert it["value"] == np.float32(z[cfg.data.value_key][i])
        print(f"4. wrong_label_p={p}: swapped {swapped}/4000, all same task: {same_task == swapped}")
    single = sum((r >= 0).sum() < 2 for r in z["traj_prompt_ids"])
    print(f"   trajectories with one distinct subtask (never swapped): {single}/{len(z['traj_prompt_ids'])}")
    print("OK negatives")
