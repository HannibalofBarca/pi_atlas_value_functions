"""Infer the teammate's "canonical" state/action conventions by matching per-dim stats of candidate representations
(computed on our sort-task parquet) against lair-nyu/victr-norm-stats.
   ickl/slurm/submit.sh infer-canonical -c 4 --mem=16G -t 0:30:00 -- $ICKL_VENV/bin/python ickl/tools/infer_canonical.py <their norm_stats.json>
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from openpi.policies.icl_policy import quat_wxyz_to_rotmat

H = 50
theirs = json.load(open(sys.argv[1]))["norm_stats"]
root = os.path.join(os.environ["HF_LEROBOT_HOME"], "Hannibal52Barca/icl-dataset-end-effector-space/data")
files = sorted(glob.glob(f"{root}/chunk-*/episode_*.parquet"))
rng = np.random.default_rng(0)


def cols6(r):  # first two columns
    return np.concatenate([r[..., :, 0], r[..., :, 1]], -1)


def rows6(r):  # first two rows
    return np.concatenate([r[..., 0, :], r[..., 1, :]], -1)


acc = {}


def add(name, x):
    acc.setdefault(name, []).append(np.asarray(x, np.float64).reshape(-1, np.asarray(x).shape[-1]))


for f in files:
    df = pd.read_parquet(f)
    if not bool(df["success"].iloc[0]):
        continue
    T = len(df)
    get = lambda k: np.stack(df[k].to_numpy())  # noqa: E731
    obs = {a: get(f"observation.{a}_ee") for a in ("left", "right")}
    cmd = {a: get(f"action.{a}_ee") for a in ("left", "right")}
    grip = get("action.gripper")
    ts = rng.integers(0, T, 200)
    idx = np.clip(ts[:, None] + np.arange(H)[None], 0, T - 1)  # chunk t..t+H-1
    prev = np.clip(ts - 1, 0, T - 1)
    for a in ("left", "right"):
        Ro, Rc = quat_wxyz_to_rotmat(obs[a][:, :4]), quat_wxyz_to_rotmat(cmd[a][:, :4])
        po, pc = obs[a][:, 4:7], cmd[a][:, 4:7]
        add(f"state_xyz_fk_{a}", po[ts])
        add(f"state_xyz_cmd_{a}", pc[ts])
        add(f"state_rot_cols_fk_{a}", cols6(Ro[ts]))
        add(f"state_rot_rows_fk_{a}", rows6(Ro[ts]))
        add(f"act_rot_cols_cmd_{a}", cols6(Rc[idx]))
        add(f"act_rot_rows_cmd_{a}", rows6(Rc[idx]))
        add(f"act_rot_cols_fk_{a}", cols6(Ro[idx]))
        add(f"act_dxyz_cmd_minus_cmd_t_{a}", pc[idx] - pc[ts][:, None])
        add(f"act_dxyz_cmd_minus_cmd_tm1_{a}", pc[idx] - pc[prev][:, None])
        add(f"act_dxyz_cmd_minus_fk_t_{a}", pc[idx] - po[ts][:, None])
        add(f"act_dxyz_fk_minus_fk_t_{a}", po[idx] - po[ts][:, None])
        add(f"act_dxyz_anchored_cmd_minus_fk_t_{a}", pc[idx] + (po[0] - pc[0]) - po[ts][:, None])
        add(f"act_dxyz_step_{a}", pc[idx] - pc[np.clip(idx - 1, 0, T - 1)])
    add("grip", grip[idx])


def fmt(v):
    return "[" + " ".join(f"{x:+.3f}" for x in v) + "]"


print("THEIRS (20 tasks)")
for k in ("state", "actions"):
    for s in ("mean", "std"):
        print(f"  {k}.{s}", fmt(theirs[k][s]))
print("\nOURS candidates (sort successes): mean / std / q01 / q99")
for k, v in acc.items():
    x = np.concatenate(v)
    print(f"{k:40s} mean {fmt(x.mean(0))}\n{'':40s} std  {fmt(x.std(0))}\n{'':40s} q01 {fmt(np.quantile(x, .01, 0))} q99 {fmt(np.quantile(x, .99, 0))}")
