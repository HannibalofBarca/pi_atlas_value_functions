"""Robometer (lerobot/Robometer-4B, zero-shot) progress / success on the cached eval-comparison rollouts
(rollout_cache.py), called as it would run online (rollout_calls.py): per subtask segment, a call at time t sees
8 base-camera frames evenly spaced from the segment start to the latest frame at or before t; its answer arrives at
t + L (L = measured single-call latency on this GPU); calls repeat every max(L, RBM_PERIOD) s.

    python pi_atlas/tools/eval_rollouts_robometer.py CACHE_DIR GROUP OUT_DIR [target]
      -> OUT_DIR/<GROUP>/robometer[_target].npz

"target" (pi_atlas only): the task text also gives the logged spatial target, "<subtask> (target at x, y, z m in the
robot base frame)". Rows (one per call): att, seg, t_call, t_done (s since the attempt start), frame (latest frame
used), progress (last frame's progress, clamped to [0, 1] as upstream), success (last frame's success probability),
progress_all / success_all [n, 8] (every input frame's, NaN-padded). Also latency (s), period, atts.
Frames: the cache's 224x224 zed_left (what the value models see).

Env: RBM_PERIOD (default 0.5 s), RBM_BATCH (default 16), RBM_DEVICE (default cuda), RBM_DRY=1 (dummy model, 2
segments: full write path), RBM_MAXSEG (> 0: only this many segments; smoke test, writes *_DRY).
Run in flora-rewarder-py312 with lmis-pusht's site-packages on PYTHONPATH (transformers + qwen-vl-utils + lerobot 0.6.1).
"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rollout_calls  # noqa: E402

PERIOD = float(os.environ.get("RBM_PERIOD", "0.5"))
BATCH = int(os.environ.get("RBM_BATCH", "16"))
DEV = os.environ.get("RBM_DEVICE", "cuda")
MAXSEG = int(os.environ.get("RBM_MAXSEG", "0"))
NF = 8


def main():
    cache, group, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    with_target = sys.argv[4:] == ["target"]
    dry = bool(os.environ.get("RBM_DRY"))
    (out / group).mkdir(parents=True, exist_ok=True)
    data = rollout_calls.load_group(cache, group)
    cams = {i: np.load(cache / group / a / "zed_left.npy", mmap_mode="r") for i, a, _, _ in data}
    if dry:
        def run_batch(samples):
            return [(np.linspace(0, 1, len(f)), np.full(len(f), 0.5)) for f, _ in samples]
    else:
        import torch
        from lerobot.rewards.robometer.modeling_robometer import (ROBOMETER_INPUT_KEYS, RobometerRewardModel,
                                                                    decode_progress_outputs)
        from lerobot.rewards.robometer.processor_robometer import RobometerEncoderProcessorStep

        model = RobometerRewardModel.from_pretrained("lerobot/Robometer-4B").to(DEV).eval()
        c = model.config
        proc = RobometerEncoderProcessorStep(base_model_id=c.base_model_id, image_key=c.image_key, task_key=c.task_key,
                                             max_frames=c.max_frames, use_multi_image=c.use_multi_image,
                                             use_per_frame_progress_token=c.use_per_frame_progress_token)

        def run_batch(samples):
            enc = proc.encode_samples(samples)
            inputs = {k: (v.to(DEV) if hasattr(v, "to") else v) for k, v in enc.items() if k in ROBOMETER_INPUT_KEYS}
            with torch.no_grad():
                pl, sl = model._compute_rbm_logits(inputs)  # noqa: SLF001
            d = decode_progress_outputs(pl, sl, is_discrete_mode=c.use_discrete_progress)
            if DEV == "cuda":
                torch.cuda.synchronize()
            return [(np.clip(np.asarray(p), 0, 1), np.asarray(s)) for p, s in zip(d["progress_pred"], d["success_probs"])]

    # Segments and their task text.
    jobs = []
    for i, a, m, segs in data:
        for s in segs:
            task = s["subtask_nl"]
            if with_target:
                tg = m["target"][m["seg"] == s["id"]]
                tg = tg[np.isfinite(tg).all(1)]
                if len(tg):
                    x, y, z = tg[0]
                    task = f"{task} (target at {x:.2f}, {y:.2f}, {z:.2f} m in the robot base frame)"
            jobs.append((i, s, task))
    if dry or MAXSEG:
        jobs = jobs[: MAXSEG or 2]

    def sample(i, first, f, task):
        idx = np.unique(np.linspace(first, f, NF).round().astype(int))
        return np.asarray(cams[i][idx]), task

    # Latency: single calls on full 8-frame inputs (the steady state), alone on the GPU.
    calib = []
    for i, s, task in jobs:
        for _, _, first, f in rollout_calls.schedule(data[i][2]["time"], s, 0.0, 2.0):
            if f - first >= NF:
                calib.append(sample(i, first, f, task))
        if len(calib) >= 9:
            break
    latency = 0.0 if dry else rollout_calls.calibrate(run_batch, calib or [sample(jobs[0][0], 0, 0, jobs[0][2])])
    print(f"{group}: single-call latency {latency:.3f} s, period {PERIOD} s", flush=True)

    calls = [(i, s["id"], tc, td, first, f, task) for i, s, task in jobs
             for tc, td, first, f in rollout_calls.schedule(data[i][2]["time"], s, latency, PERIOD)]
    print(f"{group}: {len(jobs)} segments, {len(calls)} calls", flush=True)
    rows = {k: [] for k in ("att", "seg", "t_call", "t_done", "frame", "progress", "success", "progress_all",
                            "success_all")}
    # One batch = calls with the same number of input frames (early calls of a segment have fewer than 8).
    nfr = lambda c: len(np.unique(np.linspace(c[4], c[5], NF).round()))  # noqa: E731
    calls.sort(key=nfr)
    batches = [g for n in sorted({nfr(c) for c in calls}) for g in (lambda cs: [cs[k:k + BATCH] for k in range(0, len(cs), BATCH)])([c for c in calls if nfr(c) == n])]
    for bi, chunk in enumerate(batches):
        b = sum(len(x) for x in batches[:bi])
        res = run_batch([sample(i, first, f, task) for i, _, _, _, first, f, task in chunk])
        for (i, sid, tc, td, first, f, task), (prog, succ) in zip(chunk, res):
            pa, sa = np.full(NF, np.nan, np.float32), np.full(NF, np.nan, np.float32)
            pa[: len(prog)], sa[: len(succ)] = prog, succ
            for k, v in (("att", i), ("seg", sid), ("t_call", tc), ("t_done", td), ("frame", f),
                         ("progress", float(prog[-1])), ("success", float(succ[-1])), ("progress_all", pa),
                         ("success_all", sa)):
                rows[k].append(v)
        if bi % 50 == 0:
            print(f"  {b + len(chunk)}/{len(calls)} calls", flush=True)
    dst = out / group / f"robometer{'_target' if with_target else ''}{'_DRY' if dry or MAXSEG else ''}.npz"
    np.savez(dst, **{k: np.asarray(v) for k, v in rows.items()}, atts=np.array([a for _, a, _, _ in data]),
             latency=np.float32(latency), period=np.float32(PERIOD))
    print(f"wrote {dst}: {len(rows['att'])} calls", flush=True)


if __name__ == "__main__":
    main()
