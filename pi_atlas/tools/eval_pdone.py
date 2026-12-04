"""Evaluate a completion-time value model (pi_value completion_bins > 0, e.g. pi05_recap_sa_pdone_td(_target)) on an
index: per frame the predicted distribution over K + 1 bins of the time left in the subtask segment (bin k = [k, k + 1)
strides, bin K = not within K strides: later, failure, or a wrong subtask) vs the label bin, and the CDF
P(done within k strides) = cumsum(p)[k - 1].

Writes OUT/<cfg>_<step>_<split>.npz (probs float16 [n, K + 1], label, left_s = true seconds left in the segment (NaN on
failure), success, traj_id, t, episode_index, prompt_id, task_id), .json metrics and .png (CDF curves per trajectory).

Clean pass:
  nll, acc, acc_pm1     cross-entropy, argmax == label, |argmax - label| <= 1.
  by_horizon[k s]       event = done within k s (label < k): base rate, mean P, Brier, AUROC, ECE (10 equal bins).
  time_to_go            frames done within K s: median predicted time (first k with CDF >= 0.5, else K) and the
                        expected time given done within K s, MAE vs the true seconds left.
  never_auroc           P(bin K) separating "not within K s" frames from the rest.
  failed_mean_p_done    mean P(done within K s) on failed-episode frames (should be ~0).
  segment_spearman      per success segment (>= 10 frames), Spearman(-E[time left], t), averaged: does the predicted
                        time left fall as the segment runs (E counts bin K as K + 0.5).
  per_prompt            nll, acc, Brier and AUROC at 10 s.
Wrong pass ("wrong": every frame whose trajectory has another subtask gets a wrong subtask, label K): nll, acc (= P of
predicting K as argmax) and mean P(done within k s).

    python pi_atlas/tools/eval_pdone.py CFG CKPT_STEP_DIR INDEX_NPZ OUT_DIR [wrong]

PI_ATLAS_EVAL_DRY=1: CPU dry run, 2 batches, no model (uniform probs), full write path.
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
import openpi.training.config as _config
import openpi.training.data_loader as _dl

HORIZONS = (1, 2, 5, 10, 20, 30)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and np.std(ra) > 0 and np.std(rb) > 0 else float("nan")


def auroc(score, pos):
    pos = pos.astype(bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    r = np.empty(len(score))
    s = score[order]
    # average ranks over ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p, y, nb=10):
    idx = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(nb) if (idx == b).any()))


def horizon_metrics(cdf, label, k):
    y = (label < k).astype(np.float64)
    p = cdf[:, k - 1].astype(np.float64)
    return {"base_rate": float(y.mean()), "mean_p": float(p.mean()), "brier": float(((p - y) ** 2).mean()),
            "auroc": auroc(p, y), "ece": ece(p, y)}


def main():
    cfg_name, ckpt, index, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    wrong = sys.argv[5:] == ["wrong"]
    out.mkdir(parents=True, exist_ok=True)
    cfg = _config.get_config(cfg_name)
    K, stride = cfg.model.completion_bins, cfg.model.completion_stride
    assert K > 0, f"{cfg_name} is not a completion-time model"
    over = {"sample_index": index, "wrong_label_p": 1.0 if wrong else 0.0}
    if getattr(cfg.data, "modality_dropout", None):
        over["modality_dropout"] = None  # eval sees every input
        if getattr(cfg.data, "modality_dropout_goto", None):
            over["modality_dropout_goto"] = None  # no per-skill dropout either
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, **over))
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    z = np.load(index)
    bs = 64
    n = len(z["index"]) // bs * bs  # sequential pass, drop_last
    dry = bool(os.environ.get("PI_ATLAS_EVAL_DRY"))
    if dry:
        n = 2 * bs
    ds = _dl.transform_dataset(_dl.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model), data_config)
    loader = _dl.TorchDataLoader(ds, local_batch_size=bs, shuffle=False, num_batches=n // bs,
                                 num_workers=int(os.environ.get("PI_ATLAS_NUM_WORKERS", "8")))
    if dry:
        assert (ckpt / "params").is_dir(), ckpt
        predict = lambda obs: np.full((obs.state.shape[0], 1, K + 1), 1 / (K + 1), np.float32)  # noqa: E731
    else:
        model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.bfloat16))
        predict = jax.jit(model.value_probs)
    preds, labels = [], []
    for i, batch in enumerate(loader):
        obs, act = _model.Observation.from_dict(batch), batch["actions"]
        preds.append(np.asarray(predict(obs))[:, 0])
        labels.append(np.asarray(act[:, 0, 0]))
        if i % 50 == 0:
            print(f"batch {i}/{n // bs}", flush=True)
    probs = np.concatenate(preds).astype(np.float64)
    probs /= probs.sum(-1, keepdims=True)
    label = np.rint(np.concatenate(labels)).astype(np.int64)
    z = {k: z[k][:n] if z[k].shape[:1] == (len(z["index"]),) else z[k] for k in z.files}
    succ = z["success"].astype(bool)
    left = z["seg_end"].astype(np.int64) - 1 - z["t"].astype(np.int64)
    if not wrong:
        want = np.where(succ, np.minimum(left // stride, K), K)
        assert (label == want).all(), "loader order != index order"
    else:
        assert set(np.unique(label)) <= set(range(K + 1))
    left_s = np.where(succ, left / 30.0, np.nan)
    split = Path(index).stem.split("_")[-1] + ("_wrong" if wrong else "")
    stem = out / f"{cfg_name}_{ckpt.name}_{split}"
    task_id = z["task_id"]
    prompt_id = z["subtask_id"]
    tasks = [str(p) for p in z["tasks"]]
    np.savez(f"{stem}.npz", probs=probs.astype(np.float16), label=label, left_s=left_s, success=succ,
             traj_id=z["traj_id"], t=z["t"], episode_index=z["episode_index"], prompt_id=prompt_id, task_id=task_id)

    cdf = np.cumsum(probs[:, :K], -1)
    nll = -np.log(np.maximum(probs[np.arange(n), label], 1e-12))
    am = probs.argmax(-1)
    res = {"cfg": cfg_name, "ckpt": str(ckpt), "index": index, "bins": K, "stride_frames": stride, "n": int(n),
           "nll": float(nll.mean()), "acc": float((am == label).mean()),
           "acc_pm1": float((np.abs(am - label) <= 1).mean())}
    if wrong:
        res["mean_p_done_within"] = {f"{k}s": float(cdf[:, k - 1].mean()) for k in HORIZONS}
        res["frac_wrong_prompt"] = float((label == K).mean())
    else:
        res["by_horizon"] = {f"{k}s": horizon_metrics(cdf, label, k) for k in HORIZONS}
        d = label < K
        med = np.where(cdf[d] >= 0.5, np.arange(1, K + 1), K + 1).min(-1).astype(np.float64)  # first k with CDF >= .5
        med = np.minimum(med, K)
        cond = (probs[d, :K] * (np.arange(K) + 0.5)).sum(-1) / np.maximum(probs[d, :K].sum(-1), 1e-12)
        true_s = np.minimum(left_s[d], K)
        res["time_to_go"] = {"n": int(d.sum()), "median_mae_s": float(np.abs(med - true_s).mean()),
                             "expected_given_done_mae_s": float(np.abs(cond - true_s).mean()),
                             "median_spearman": spearman(med, true_s)}
        res["never_auroc"] = auroc(probs[:, K], label == K)
        res["failed_mean_p_done"] = float(cdf[~succ, K - 1].mean()) if (~succ).any() else None
        etl = (probs * np.r_[np.arange(K) + 0.5, K + 0.5]).sum(-1)
        seg = np.stack([z["episode_index"], z["seg_end"]], 1)
        rhos = []
        for key in np.unique(seg[succ], axis=0):
            m = succ & (seg[:, 0] == key[0]) & (seg[:, 1] == key[1])
            if m.sum() >= 10:
                rhos.append(spearman(-etl[m], z["t"][m]))
        res["segment_spearman"] = {"n_segments": len(rhos), "mean": float(np.nanmean(rhos)) if rhos else None}
        res["per_prompt"] = {}
        for k in np.unique(task_id):
            m = task_id == k
            h = horizon_metrics(cdf[m], label[m], 10)
            res["per_prompt"][tasks[k]] = {"n": int(m.sum()), "nll": float(nll[m].mean()),
                                           "acc": float((am[m] == label[m]).mean()), "brier_10s": h["brier"],
                                           "auroc_10s": h["auroc"]}
    json.dump(res, open(f"{stem}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_prompt"}, indent=1))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib: skipping the plot")
        return
    trajs = np.unique(z["traj_id"])
    cols = 4
    rows = (len(trajs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows), squeeze=False)
    for ax, j in zip(axes.ravel(), trajs):
        m = np.flatnonzero(z["traj_id"] == j)
        m = m[np.lexsort((z["t"][m], z["episode_index"][m]))]
        x = np.arange(len(m)) / 30
        for k, c in ((5, "C0"), (10, "C1"), (30, "C2")):
            ax.plot(x, cdf[m, k - 1], lw=0.9, color=c, label=f"P(done ≤{k}s)")
            ax.plot(x, (label[m] < k).astype(float), lw=0.6, ls="--", color=c)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"traj {j} ({tasks[task_id[m[0]]][:28]})", fontsize=7)
    for ax in axes.ravel()[len(trajs):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=110)
    print(f"wrote {stem}.{{npz,json,png}}")


if __name__ == "__main__":
    main()
