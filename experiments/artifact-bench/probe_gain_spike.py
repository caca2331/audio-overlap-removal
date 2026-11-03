"""Centered-reference leak under a gain envelope with a 0.5 s spike.

Pass a directory holding another audio_overlap_removal (an exported
baseline) as the only argument to measure that version instead.
quiet=False: the reference stays active under the spike (reviewer's fixture).
quiet=True: the reference drops 40 dB under the spike, which is where real
envelopes spike (noise estimates on a quiet reference).
"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import scipy.ndimage  # noqa: E402
import scipy.signal  # noqa: E402

from audio_overlap_removal.cancellation import _complex_reference_cancel  # noqa: E402

sr = 16_000
frames = 12 * sr


def run(peak, quiet):
    rng = np.random.default_rng(42)

    def noise(level):
        audio = scipy.signal.lfilter([1], [1, -0.9], rng.standard_normal(frames))
        return (audio * (level / np.std(audio))).astype(np.float32)

    reference_mid = noise(0.2)
    reference_side = scipy.signal.sosfilt(
        scipy.signal.butter(4, 4_000, fs=sr, btype="highpass", output="sos"), noise(0.1)
    ).astype(np.float32)
    target = noise(0.2)
    if quiet:
        envelope = np.ones(frames, dtype=np.float32)
        envelope[6 * sr : int(6.5 * sr)] = 0.01
        envelope = scipy.ndimage.gaussian_filter1d(envelope, 0.01 * sr)
        reference_mid *= envelope
        reference_side *= envelope
    mixture_mid = target + 0.8 * reference_mid
    mixture_side = 0.25 * reference_side + noise(0.005)
    gain = np.full(frames, 0.25, dtype=np.float32)
    gain[6 * sr : int(6.5 * sr)] = peak
    gain = scipy.ndimage.gaussian_filter1d(gain, 0.04 * sr).astype(np.float32)
    output, _, _ = _complex_reference_cancel(
        mixture_mid, mixture_side, reference_mid, reference_side, gain,
        cleanup_strength=0.0, center_strength=0.5, sr=sr,
    )
    sl = slice(sr, -sr)
    coef, *_ = np.linalg.lstsq(
        np.column_stack([target[sl], reference_mid[sl]]), output[sl], rcond=None
    )
    err = np.sqrt(np.mean((output[sl] - target[sl]) ** 2))
    return coef[1], err


for quiet in (False, True):
    for peak in (0.25, 1.0, 1.5):
        leak, err = run(peak, quiet)
        print(f"quiet={quiet!s:5} peak={peak:4.2f} leak={leak:.4f} err_rms={err:.4f}")
