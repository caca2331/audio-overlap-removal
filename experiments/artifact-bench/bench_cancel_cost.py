"""Paired CPU/allocated-memory benchmark, with background-load accounting.

Run with --baseline pointing to a saved cancellation.py. Timings exclude
tracemalloc; memory is measured in separate calls. This does not time decode,
alignment, scanning, or GPU work. Requires psutil in the experiment runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from probe_center_gain import load_baseline  # noqa: E402

from audio_overlap_removal import cancellation as current  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    modules = {"baseline": load_baseline(args.baseline), "current": current}
    process = psutil.Process()
    idle = psutil.cpu_percent(interval=1)
    print(json.dumps({"idle_cpu_percent": idle, "logical_cpus": psutil.cpu_count()}), flush=True)
    sr = 48_000
    rng = np.random.default_rng(882)
    sources = scipy.signal.lfilter(
        [1], [1, -0.9], rng.standard_normal((int(args.seconds * sr), 3)), axis=0
    ).astype(np.float32)
    sources *= 0.1 / np.std(sources)
    mid, side, target = sources.T
    gain = np.ones(len(mid), dtype=np.float32)
    for case, taps in (("scalar", [1.0]), ("fir", [0.7, 0.15, -0.06])):
        mix_mid = target + scipy.signal.lfilter(taps, [1], mid).astype(np.float32)
        mix_side = scipy.signal.lfilter(taps, [1], side).astype(np.float32)

        def run(module):
            return module._complex_reference_cancel(
                mix_mid, mix_side, mid, side, gain,
                cleanup_strength=1.0, center_strength=1.0, sr=sr,
                center_cleanup_strength=1.0, silence_cleanup_strength=1.0,
            )

        baseline = run(modules["baseline"])
        candidate = run(current)
        np.testing.assert_array_equal(baseline[0], candidate[0])
        np.testing.assert_array_equal(baseline[1], candidate[1])
        assert baseline[2] == candidate[2]
        del baseline, candidate
        for repeat in range(args.repeats):
            # Alternating order reduces warm-cache and slowly changing load bias.
            labels = list(modules) if repeat % 2 == 0 else list(reversed(modules))
            for label in labels:
                gc.collect()
                psutil.cpu_percent()
                cpu_start = sum(process.cpu_times()[:2])
                start = time.perf_counter()
                run(modules[label])
                elapsed = time.perf_counter() - start
                system_cpu = psutil.cpu_percent()
                own_cpu = 100 * (sum(process.cpu_times()[:2]) - cpu_start) / elapsed
                print(json.dumps({
                    "case": case, "label": label, "repeat": repeat,
                    "elapsed_sec": elapsed, "system_cpu_percent": system_cpu,
                    "other_cpu_percent": max(0, system_cpu - own_cpu / psutil.cpu_count()),
                }), flush=True)
        for label, module in modules.items():
            gc.collect()
            tracemalloc.start()
            run(module)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(json.dumps({"case": case, "label": label, "peak_mib": peak / 2**20}), flush=True)


if __name__ == "__main__":
    main()
