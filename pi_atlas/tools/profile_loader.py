"""Time a train config's data loader the way scripts/train.py builds it (CPU node, no GPU): first-batch latency and
steady-state samples/s. Exits 1 if the steady rate is under MIN_RATE samples/s (gates the GPU jobs).

    JAX_PLATFORMS=cpu python pi_atlas/tools/profile_loader.py CFG [BATCHES] [MIN_RATE]
"""
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import openpi.training.config as _config
import openpi.training.data_loader as _dl


def main():
    cfg = _config.get_config(sys.argv[1])
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    min_rate = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    print(f"{cfg.name}: batch {cfg.batch_size}, workers {cfg.num_workers}, cpus {os.sched_getaffinity(0).__len__()}", flush=True)
    t0 = time.time()
    loader = _dl.create_data_loader(cfg, shuffle=True, num_batches=nb + 1)
    print(f"loader built {time.time() - t0:.1f}s", flush=True)
    it = iter(loader)
    t1 = time.time()
    next(it)
    print(f"first batch {time.time() - t1:.1f}s", flush=True)
    times = []
    t = time.time()
    for i, _ in enumerate(it):
        now = time.time()
        times.append(now - t)
        t = now
        if i % 5 == 4:
            print(f"batch {i + 2}: {times[-1]:.2f}s", flush=True)
    steady = times[len(times) // 3 :]
    rate = cfg.batch_size * len(steady) / sum(steady)
    print(f"steady {sum(steady) / len(steady):.2f} s/batch = {rate:.1f} samples/s (min {min_rate})")
    sys.exit(0 if rate >= min_rate else 1)


if __name__ == "__main__":  # loader workers are spawned and re-import this module
    main()
