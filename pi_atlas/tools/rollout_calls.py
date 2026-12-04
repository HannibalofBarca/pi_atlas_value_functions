"""Online-style call schedule for slow detectors (Robometer, VLM judges) on the cached eval-comparison rollouts
(rollout_cache.py), shared by eval_rollouts_robometer.py and eval_rollouts_judge.py.

Deployment model (asynchronous to the robot): within a subtask segment the detector is called at time t on the frames
available at t (the latest frame at or before t); its answer is available at t + L, when the next call starts
(at most every `period` s). L is the detector's own single-call latency, measured on this GPU with nothing else
running (calibrate). Because the schedule then only depends on L, the calls are computed in batches for GPU
efficiency without changing which frames each call sees or when its answer arrives.
"""
import json
from pathlib import Path
import time

import numpy as np


def load_group(cache: Path, group: str):
    """[(attempt index, attempt id, meta dict, segments)] for the cached attempts of a group."""
    atts = [a["id"] for a in json.load(open(cache / group / "attempts.json")) if a["cached"]]
    return [(i, a, dict(np.load(cache / group / a / "meta.npz")), json.load(open(cache / group / a / "segments.json")))
            for i, a in enumerate(atts)]


def schedule(ft: np.ndarray, seg: dict, latency: float, period: float):
    """Calls for one segment: [(t_call, t_done, first frame of the segment, latest frame at t_call)]."""
    first = int(np.searchsorted(ft, seg["start"]))
    if first >= len(ft) or ft[first] >= seg["end"]:
        return []
    out, t = [], max(seg["start"], float(ft[first]))
    while t < seg["end"]:
        f = int(np.searchsorted(ft, t, side="right") - 1)
        out.append((t, t + latency, first, f))
        t += max(latency, period, 0.1)  # at most one call per video frame (~10 fps)
    return out


def calibrate(run_batch, samples, n: int = 8) -> float:
    """Median single-call latency (s) of run_batch([sample]) over n samples (after one warm-up call)."""
    run_batch(samples[:1])
    lat = []
    for s in samples[:n]:
        t0 = time.perf_counter()
        run_batch([s])
        lat.append(time.perf_counter() - t0)
    return float(np.median(lat))
