"""Measure the relative-gain cap in the centered-media fallback.

This isolates transfer estimation with exact alignment and known foreground.
Use --baseline with a saved cancellation.py to compare before and after.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from audio_overlap_removal import cancellation as cancel  # noqa: E402


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("audio_overlap_removal._baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(seed=42, side_gain=0.25, mid_gain=0.8, exact_side=False):
    sr = 16_000
    frames = 12 * sr
    rng = np.random.default_rng(seed)

    def noise(level):
        audio = scipy.signal.lfilter([1], [1, -0.9], rng.standard_normal(frames))
        return (audio * (level / np.std(audio))).astype(np.float32)

    reference_mid = noise(0.2)
    # Dialogue lies in Mid; Side supplies independent ambience.
    reference_side = scipy.signal.sosfilt(
        scipy.signal.butter(4, 4_000, fs=sr, btype="highpass", output="sos"),
        noise(0.1),
    ).astype(np.float32)
    target = noise(0.2)
    mixture_mid = target + mid_gain * reference_mid
    mixture_side = side_gain * reference_side
    if not exact_side:
        mixture_side = mixture_side + noise(0.005)
    gain = np.full(frames, side_gain, dtype=np.float32)
    return sr, target, reference_mid, mixture_mid, mixture_side, reference_side, gain


def measure(module=cancel, center_strength=0.0, **kwargs):
    sr, target, reference_mid, mixture_mid, mixture_side, reference_side, gain = fixture(**kwargs)
    output, _, _ = module._complex_reference_cancel(
        mixture_mid, mixture_side, reference_mid, reference_side, gain,
        cleanup_strength=0.0, center_strength=center_strength, sr=sr,
    )
    sl = slice(sr, -sr)
    coefficients, *_ = np.linalg.lstsq(
        np.column_stack([target[sl], reference_mid[sl]]), output[sl], rcond=None
    )
    error = output[sl] - target[sl]
    return {
        "center_strength": center_strength,
        **kwargs,
        "foreground_gain_db": float(20 * np.log10(abs(coefficients[0]))),
        "media_leak_gain": float(coefficients[1]),
        "error_rms": float(np.sqrt(np.mean(error**2))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--exact-side", action="store_true")
    args = parser.parse_args()
    modules = {"current": cancel}
    if args.baseline:
        modules = {"baseline": load_baseline(args.baseline), **modules}
    for gain in (0.25, 0.52, 0.8):
        for center in (0.0, 0.5, 1.0):
            for label, module in modules.items():
                print(json.dumps({
                    "label": label,
                    **measure(module, center, side_gain=gain, exact_side=args.exact_side),
                }), flush=True)
