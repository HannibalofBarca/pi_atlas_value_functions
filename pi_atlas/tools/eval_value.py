"""Evaluate a trained Pi-Atlas value function on an index (default: the holdout split): predicted value (expectation over
the 201 bins) for every frame vs its target.

Writes OUT/<cfg>_<step>_<split>.npz (pred, target, traj_id, t, episode_index, prompt_id; for pi_value models also
pred_mode = most likely bin, probs = the 201-bin distribution (float16), and with a future head pred_h, pred_h_mode,
target_h, probs_h) and .json metrics (mean; overall_mode for the most likely value; overall_h for the future head):
overall and per prompt MAE / RMSE / Pearson / Spearman, per-trajectory Spearman (does the value rise with time /
progress), and OUT/<cfg>_<step>_<split>.png: predicted vs target over time for every holdout trajectory.

    python pi_atlas/tools/eval_value.py CFG CKPT_STEP_DIR INDEX_NPZ OUT_DIR [wrong]

Labels are clean (wrong_label_p = 0) whatever the config says. "wrong": every frame whose trajectory has another
subtask gets a wrong subtask (target -1), written as <split>_wrong; compare its pred with the clean pass.
"""
import dataclasses
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
import openpi.models.pi_value as _pi_value
import openpi.models.pi_atlas_KI_vla as _pi_atlas_KI_vla
import openpi.training.config as _config
import openpi.training.data_loader as _dl


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and np.std(ra) > 0 and np.std(rb) > 0 else float("nan")


def metrics(p, y):
    return {"n": int(len(p)), "mae": float(np.abs(p - y).mean()), "rmse": float(np.sqrt(((p - y) ** 2).mean())),
            "pearson": float(np.corrcoef(p, y)[0, 1]) if np.std(y) > 0 else float("nan"), "spearman": spearman(p, y)}


def main():
    cfg_name, ckpt, index, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    wrong = sys.argv[5:] == ["wrong"]
    out.mkdir(parents=True, exist_ok=True)
    cfg = _config.get_config(cfg_name)
    over = {"sample_index": index, "wrong_label_p": 1.0 if wrong else 0.0}
    if getattr(cfg.data, "modality_dropout", None):
        over["modality_dropout"] = None  # eval sees every input (target where given, all cameras)
        if getattr(cfg.data, "modality_dropout_goto", None):
            over["modality_dropout_goto"] = None  # no per-skill dropout either
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, **over))
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    z = np.load(index)
    bs = 64
    n = len(z["index"]) // bs * bs  # sequential pass, drop_last: the last < 64 frames are not scored
    dry = bool(os.environ.get("PI_ATLAS_EVAL_DRY"))  # CPU dry run: 2 batches, no model (pred = 0), full write path
    if dry:
        n = 2 * bs
    ds = _dl.transform_dataset(_dl.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model), data_config)
    loader = _dl.TorchDataLoader(ds, local_batch_size=bs, shuffle=False, num_batches=n // bs,
                                 num_workers=int(os.environ.get("PI_ATLAS_NUM_WORKERS", "8")))
    if dry:
        assert (ckpt / "params").is_dir(), ckpt
        nh = cfg.model.n_value_heads if isinstance(cfg.model, _pi_value.PiValueConfig) else 0
        predict = lambda obs: np.full((obs.state.shape[0], nh, 201), 1 / 201, np.float32) if nh else np.zeros(obs.state.shape[0], np.float32)  # noqa: E731
    else:
        model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.bfloat16))
        if hasattr(model, "value_probs"):  # pi_value: the full distribution per head [b, h, bins]
            predict = jax.jit(model.value_probs)
        else:
            predict = jax.jit(lambda obs: model.sample_actions(jax.random.key(0), obs)[:, 0, 0])
    # The VKI VLA keeps the value target in the actions' last (padding) column; the others in [0, 0].
    col = -1 if isinstance(cfg.model, _pi_atlas_KI_vla.PiVKIVLAConfig) else 0
    preds, targets, targets_h = [], [], []
    for i, batch in enumerate(loader):
        obs, act = _model.Observation.from_dict(batch), batch["actions"]
        preds.append(np.asarray(predict(obs)))
        targets.append(np.asarray(act[:, 0, col]))
        targets_h.append(np.asarray(act[:, 0, 1]))
        if i % 50 == 0:
            print(f"batch {i}/{n // bs}", flush=True)
    out_extra, res_extra = {}, {}
    if preds[0].ndim == 3:  # value distributions [n, h, bins]
        probs = np.concatenate(preds)
        centers = np.linspace(-1.0, 0.0, probs.shape[-1], dtype=np.float32)
        mean, mode = probs @ centers, centers[probs.argmax(-1)]
        pred = mean[:, 0]
        out_extra.update(pred_mode=mode[:, 0], probs=probs[:, 0].astype(np.float16))
        if probs.shape[1] == 2:
            out_extra.update(pred_h=mean[:, 1], pred_h_mode=mode[:, 1], target_h=np.concatenate(targets_h),
                             probs_h=probs[:, 1].astype(np.float16))
    else:
        pred = np.concatenate(preds)
    target = np.concatenate(targets)
    z = {k: z[k][:n] if z[k].shape[:1] == (len(z["index"]),) else z[k] for k in z.files}
    if not wrong:
        assert np.allclose(target, z[cfg.data.value_key][:n], atol=1e-5), "loader order != index order"
    split = Path(index).stem.split("_")[-1] + ("_wrong" if wrong else "")
    stem = out / f"{cfg_name}_{ckpt.name}_{split}"
    # Per task: v2 indices carry task_id (prompts are task + subtask); v1 indices have one prompt per task.
    task_id = z["task_id"] if "task_id" in z else z["prompt_id"]
    prompt_id = z["prompt_id"] if "prompt_id" in z else z["subtask_id"]  # VKI indices: one prompt per subtask
    tasks = [str(p) for p in (z["tasks"] if "tasks" in z else z["prompts"])]
    np.savez(f"{stem}.npz", pred=pred, target=target, traj_id=z["traj_id"], t=z["t"], episode_index=z["episode_index"],
             prompt_id=prompt_id, task_id=task_id, **out_extra)
    if "pred_mode" in out_extra:
        res_extra["overall_mode"] = metrics(out_extra["pred_mode"], target)
    if "pred_h" in out_extra:
        res_extra["overall_h"] = metrics(out_extra["pred_h"], out_extra["target_h"])
        res_extra["overall_h_mode"] = metrics(out_extra["pred_h_mode"], out_extra["target_h"])
    per_traj = {int(j): spearman(pred[z["traj_id"] == j][np.argsort(z["t"][z["traj_id"] == j])],
                                 np.sort(z["t"][z["traj_id"] == j])) for j in np.unique(z["traj_id"])}
    res = {"cfg": cfg_name, "ckpt": str(ckpt), "index": index, "target": cfg.data.value_key,
           "overall": metrics(pred, target), **res_extra,
           "per_prompt": {tasks[k]: metrics(pred[task_id == k], target[task_id == k])
                          for k in np.unique(task_id)},
           "per_traj_spearman_pred_vs_time": per_traj,
           "mean_traj_spearman_pred_vs_time": float(np.nanmean(list(per_traj.values())))}
    json.dump(res, open(f"{stem}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_traj_spearman_pred_vs_time"}, indent=1))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib: skipping the plot")
        return

    trajs = np.unique(z["traj_id"])
    cols = 4
    fig, axes = plt.subplots((len(trajs) + cols - 1) // cols, cols, figsize=(4 * cols, 2.6 * ((len(trajs) + cols - 1) // cols)),
                             squeeze=False)
    for ax, j in zip(axes.ravel(), trajs):
        m = z["traj_id"] == j
        o = np.argsort(z["t"][m])
        ax.plot(z["t"][m][o] / 30, target[m][o], lw=1, label="target")
        ax.plot(z["t"][m][o] / 30, pred[m][o], lw=1, label="pred")
        ax.set_ylim(-1.05, 0.05)
        ax.set_title(f"traj {j} ({tasks[task_id[m][0]][:28]})", fontsize=7)
    for ax in axes.ravel()[len(trajs):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=110)
    print(f"wrote {stem}.{{npz,json,png}}")


if __name__ == "__main__":
    main()
