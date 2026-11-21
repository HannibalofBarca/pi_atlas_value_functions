"""Check pi05_atlas end to end on CPU: sample index -> LeRobot rows (episode/frame/valid window), action chunk =
the next 50 rows of `action`, transforms + norm stats -> model inputs, per-sample load time.

    PI_ATLAS_ATLAS_INDEX=<prefix>_train.npz python pi_atlas/tools/check_atlas.py [N]
"""
import json
import os
import sys
import time

import numpy as np

import openpi.training.config as _config
import openpi.training.data_loader as _dl

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
cfg = _config.get_config("pi05_atlas")
data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
print("norm stats keys:", sorted(data_config.norm_stats), "dims:", {k: len(v.mean) for k, v in data_config.norm_stats.items()})
raw = _dl.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
z = np.load(data_config.sample_index)
print(f"index {data_config.sample_index}: {len(raw)} samples, {len(z['prompts'])} prompts, weights sum {z['weight'].sum():.4f}")

D = os.path.join(os.environ["HF_LEROBOT_HOME"], data_config.repo_id)
win = {w["episode_index"]: w for w in map(json.loads, open(f"{D}/meta/conversion/valid_windows.jsonl"))}
base = raw._dataset
rng = np.random.default_rng(0)
for i in rng.choice(len(raw), N, replace=False):
    item = raw[int(i)]
    ep, fr = int(item["episode_index"]), int(item["frame_index"])
    assert ep == int(z["episode_index"][i]) and int(item["index"]) == int(z["index"][i]), (i, ep, fr)
    assert any(a <= fr < b for a, b in win[ep]["valid_action_chunk_start_ranges"]), (ep, fr)
    a = item["action"].numpy()
    assert a.shape == (50, 21), a.shape
    # The chunk is rows t..t+49 of the same episode (valid window => no clamping at the episode end).
    later = base.hf_dataset[int(z["index"][i]) + 49]
    assert int(later["episode_index"]) == ep and np.allclose(a[-1], np.asarray(later["action"])), (ep, fr)
    assert bool(item["annotation.camera_valid.zed_left_color"]), (ep, fr)
print(f"{N} samples: episode/frame/window/chunk OK")

tf = _dl.transform_dataset(raw, data_config)
t0 = time.time()
for k, i in enumerate(rng.choice(len(raw), N, replace=False)):
    x = tf[int(i)]
    if k == 0:
        print({k_: (np.shape(v) if not isinstance(v, dict) else {kk: np.shape(vv) for kk, vv in v.items()})
               for k_, v in x.items()})
        print("prompt:", raw[int(i)]["prompt"])
        print("state range", float(x["state"].min()), float(x["state"].max()),
              "actions range", float(x["actions"].min()), float(x["actions"].max()))
print(f"{(time.time() - t0) / N:.2f} s/sample (1 worker, decode + transforms)")
