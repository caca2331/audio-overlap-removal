"""In-memory DSP for reference cancellation."""

from __future__ import annotations

import numpy as np
import scipy.ndimage
import scipy.signal

from .alignment import _align_reference


def _estimate_gain_envelope(
    mixture_side: np.ndarray,
    reference_side: np.ndarray,
    sr: int,
    window_sec: float = 0.25,
    hop_sec: float = 0.05,
    min_correlation: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    window = max(32, int(round(window_sec * sr)))
    hop = max(16, int(round(hop_sec * sr)))
    centers = np.arange(0, len(mixture_side), hop)
    starts = np.maximum(0, centers - window // 2)
    ends = np.minimum(len(mixture_side), centers + window // 2)
    mixture64 = mixture_side.astype(np.float64, copy=False)
    reference64 = reference_side.astype(np.float64, copy=False)

    def rolling_dot(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        # Build each prefix sum in place so all overlapping window statistics
        # are computed in O(samples + windows), rather than one BLAS call per
        # 50 ms window.
        cumulative = np.empty(len(left) + 1, dtype=np.float64)
        cumulative[0] = 0.0
        np.multiply(left, right, out=cumulative[1:])
        np.cumsum(cumulative[1:], out=cumulative[1:])
        return cumulative[ends] - cumulative[starts]

    cross = rolling_dot(mixture64, reference64)
    ref_energy = rolling_dot(reference64, reference64)
    mix_energy = rolling_dot(mixture64, mixture64)
    gains = cross / (ref_energy + 1e-20)
    correlations = cross / np.sqrt(
        (mix_energy + 1e-20) * (ref_energy + 1e-20)
    )
    relative_levels = np.sqrt((mix_energy + 1e-20) / (ref_energy + 1e-20))

    gains = np.clip(gains, 0.0, 1.5)
    confident = correlations >= min_correlation
    typical_gain = (
        float(np.median(gains[confident]))
        if np.any(confident)
        else float(np.median(gains[gains > 0.0]))
        if np.any(gains > 0.0)
        else 0.0
    )
    # Do not interpolate straight through a real playback pause. A low-
    # correlation window with almost no mixture-side energy relative to the
    # active reference is evidence that the removable media is muted, not that
    # its gain is merely temporarily unobservable.
    paused = (
        ~confident
        & (typical_gain > 0.0)
        & (relative_levels <= max(0.03, 0.20 * typical_gain))
    )
    if np.count_nonzero(confident) >= 2:
        positions = np.arange(len(gains))
        gains = np.interp(positions, positions[confident], gains[confident])
    elif np.count_nonzero(confident) == 1:
        gains.fill(gains[confident][0])
    else:
        gains.fill(0.0)

    gains[paused] = 0.0
    if len(gains) >= 3:
        gains = scipy.signal.medfilt(gains, kernel_size=3)
        # A short soft edge avoids a click while preserving long zero-gain
        # pause interiors.
        gains = scipy.ndimage.gaussian_filter1d(gains, sigma=0.75, mode="nearest")
    sample_gain = np.interp(np.arange(len(mixture_side)), centers, gains)
    return sample_gain.astype(np.float32), correlations


_STFT_SIZE = 2_048
# With zero boundary padding, frame k is centred on sample k * _STFT_HOP.
_STFT_HOP = 512


def _stft(audio: np.ndarray, sr: int) -> np.ndarray:
    return scipy.signal.stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=_STFT_SIZE,
        noverlap=_STFT_SIZE - _STFT_HOP,
        boundary="zeros",
        padded=True,
    )[2]


def _istft(spectrum: np.ndarray, length: int, sr: int) -> np.ndarray:
    audio = scipy.signal.istft(
        spectrum,
        fs=sr,
        window="hann",
        nperseg=_STFT_SIZE,
        noverlap=_STFT_SIZE - _STFT_HOP,
        input_onesided=True,
        boundary=True,
    )[1]
    if len(audio) < length:
        audio = np.pad(audio, (0, length - len(audio)))
    return audio[:length].astype(np.float32)


_SIDE_BANDS_HZ = (
    ("0_1k", 0.0, 1_000.0),
    ("1k_4k", 1_000.0, 4_000.0),
    ("4k_8k", 4_000.0, 8_000.0),
    ("8k_up", 8_000.0, np.inf),
)


def _side_band_ratios(
    residual_stft: np.ndarray,
    mixture_stft: np.ndarray,
    sr: int,
) -> dict[str, float]:
    """Side residual per band: where the transfer model fails, not just how much.

    A high band that will not cancel points at codec damage in the stream, a
    low band that will not cancel points at the model itself; one broadband
    number cannot tell the two apart.
    """
    frequencies = np.fft.rfftfreq(_STFT_SIZE, d=1.0 / sr)
    residual_power = np.sum(_power(residual_stft), axis=1)
    mixture_power = np.sum(_power(mixture_stft), axis=1)
    ratios: dict[str, float] = {}
    for label, low, high in _SIDE_BANDS_HZ:
        band = (frequencies >= low) & (frequencies < high)
        ratios[f"side_residual_ratio_{label}"] = float(
            np.sqrt(
                np.sum(residual_power[band]) / (np.sum(mixture_power[band]) + 1e-20)
            )
        )
    return ratios


def _smooth_complex(spectrum: np.ndarray, sigma: tuple[float, float]) -> np.ndarray:
    return scipy.ndimage.gaussian_filter(spectrum, sigma)


def _power(spectrum: np.ndarray) -> np.ndarray:
    """|z|^2 without the complex magnitude's square root and its temporaries.

    The canceller streams a dozen 1025 x 3000 arrays per chunk; every pass it
    does not make is memory bandwidth the parallel workers get back.
    """
    power = np.square(spectrum.real)
    power += np.square(spectrum.imag)
    return power


def _smooth_power(spectrum: np.ndarray, sigma: tuple[float, float]) -> np.ndarray:
    return scipy.ndimage.gaussian_filter(_power(spectrum), sigma)


def _estimate_complex_transfer(
    mixture: np.ndarray,
    reference: np.ndarray,
    sigma: tuple[float, float],
    *,
    estimate_coherence: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    cross = _smooth_complex(mixture * np.conj(reference), sigma)
    reference_power = scipy.ndimage.gaussian_filter(_power(reference), sigma)
    regularizer = 0.01 * np.median(reference_power, axis=1, keepdims=True)
    transfer = cross / (reference_power + regularizer + 1e-14)
    transfer_magnitude = np.abs(transfer)
    transfer *= np.minimum(1.0, 1.5 / (transfer_magnitude + 1e-12))
    if not estimate_coherence:
        return transfer, None
    mixture_power = scipy.ndimage.gaussian_filter(_power(mixture), sigma)
    coherence = np.clip(
        _power(cross) / (reference_power * mixture_power + 1e-14),
        0.0,
        1.0,
    )
    return transfer, coherence


def _static_transfer(
    mixture: np.ndarray,
    reference: np.ndarray,
    sigma_bins: float = 2.0,
) -> np.ndarray:
    """One complex gain per bin for the whole chunk, read from Mid.

    Over a 30 s chunk the foreground is uncorrelated with the reference, so
    the least-squares gain converges on the reference's real colouration even
    though every frame of Mid carries speech. That is exactly what the
    per-frame Side estimate cannot deliver in bins where Side has no energy,
    and what a bare scalar gain gets wrong whenever the playback path has an
    EQ or a codec roll-off.

    Uncapped: the gain is relative to whatever scaled ``reference``, so only
    the caller knows what limit applies.
    """
    cross = np.sum(mixture * np.conj(reference), axis=1)
    power = np.sum(_power(reference), axis=1)
    regularizer = 0.01 * np.median(power)
    transfer = cross / (power + regularizer + 1e-14)
    transfer = scipy.ndimage.gaussian_filter1d(transfer, sigma_bins)
    return transfer[:, np.newaxis]


def _complex_reference_cancel(
    mixture_mid: np.ndarray,
    mixture_side: np.ndarray,
    reference_mid: np.ndarray,
    reference_side: np.ndarray,
    scalar_gain: np.ndarray,
    cleanup_strength: float,
    center_strength: float,
    sr: int,
    center_cleanup_strength: float = 0.0,
    silence_cleanup_strength: float = 0.0,
    cleanup_floor: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Cancel in the STFT domain; the dict carries the cleanup ratio and the
    per-band Side residual measured before cleanup."""
    scalar_side_error = np.sqrt(
        np.sum(
            np.square(
                mixture_side - scalar_gain * reference_side,
                dtype=np.float64,
            )
        )
        / (np.sum(np.square(mixture_side, dtype=np.float64)) + 1e-20)
    )
    if scalar_side_error < 0.10:
        # An exact or nearly exact digital mix needs no foreground-contaminated
        # Mid estimate. The time-domain envelope is more accurate than a
        # smoothed STFT transfer for this special case.
        output = mixture_mid - scalar_gain * reference_mid
        side_residual = mixture_side - scalar_gain * reference_side
        return (
            output.astype(np.float32),
            side_residual.astype(np.float32),
            {
                "cleanup_output_ratio": 1.0,
                **_side_band_ratios(_stft(side_residual, sr), _stft(mixture_side, sr), sr),
            },
        )

    mixture_mid_stft = _stft(mixture_mid, sr)
    mixture_side_stft = _stft(mixture_side, sr)
    reference_mid_stft = _stft(reference_mid, sr)
    reference_side_stft = _stft(reference_side, sr)

    # Estimate the spectral models only after ruling out scalar mixing.
    # Mid is contaminated by foreground speech; Side supplies its prior.
    mid_transfer, mid_coherence = _estimate_complex_transfer(
        mixture_mid_stft, reference_mid_stft, sigma=(1.0, 10.0)
    )
    side_transfer, _ = _estimate_complex_transfer(
        mixture_side_stft,
        reference_side_stft,
        sigma=(1.0, 5.0),
        estimate_coherence=False,
    )
    coherence_weight = np.clip((mid_coherence - 0.3) / 0.4, 0.0, 1.0)
    coherence_weight = scipy.ndimage.gaussian_filter(
        coherence_weight, sigma=(0.5, 1.0)
    )
    direct_mid_prediction = mid_transfer * reference_mid_stft
    side_mid_prediction = side_transfer * reference_mid_stft
    # The scalar envelope explains the level; the colouration left on top
    # of it is stationary within a chunk and is read once from Mid.
    scalar_mid_prediction = _stft(scalar_gain * reference_mid, sr)
    shape = _static_transfer(mixture_mid_stft, scalar_mid_prediction)
    # The shape is relative to the Side envelope, so the 1.5 limit belongs
    # on their product, frame by frame. Capping the shape alone holds a
    # centered voice at 1.5x a quiet Side; capping it by the envelope's peak
    # lets one noisy gain spike (common where the reference is quiet) clamp
    # the whole chunk.
    frame_gain = scalar_gain[
        np.minimum(
            np.arange(mixture_mid_stft.shape[1]) * _STFT_HOP,
            len(scalar_gain) - 1,
        )
    ]
    limit = np.abs(shape) * frame_gain[np.newaxis, :]
    limit += 1e-12
    np.divide(1.5, limit, out=limit)
    np.minimum(limit, 1.0, out=limit)
    scalar_mid_prediction *= shape
    scalar_mid_prediction *= limit
    del limit

    # A centered reference component (dialogue or singing) can have almost
    # no Side energy. In those bins Side cannot identify a complex
    # transfer, so fall back to the foreground-independent scalar envelope
    # instead of silently preserving the centered media voice.
    support_sigma = (1.5, 3.0)
    mid_reference_power = scipy.ndimage.gaussian_filter(
        _power(reference_mid_stft), support_sigma
    )
    side_reference_power = scipy.ndimage.gaussian_filter(
        _power(reference_side_stft), support_sigma
    )
    mid_reference_median = np.median(mid_reference_power, axis=1, keepdims=True)
    side_support = side_reference_power / (
        mid_reference_power + side_reference_power + 1e-14
    )
    side_weight = np.clip(side_support / 0.10, 0.0, 1.0)
    safe_mid_prediction = (
        side_weight * side_mid_prediction
        + (1.0 - side_weight) * scalar_mid_prediction
    )
    center_evidence = np.clip((0.10 - side_support) / 0.10, 0.0, 1.0)
    reference_activity = np.clip(
        mid_reference_power / (3.0 * mid_reference_median + 1e-14),
        0.0,
        1.0,
    )
    coherence_weight = np.maximum(
        coherence_weight,
        center_strength * center_evidence * reference_activity,
    )
    predicted_mid_stft = (
        coherence_weight * direct_mid_prediction
        + (1.0 - coherence_weight) * safe_mid_prediction
    )
    del direct_mid_prediction, side_mid_prediction, scalar_mid_prediction
    del safe_mid_prediction, mid_transfer, mid_coherence, coherence_weight

    predicted_side_stft = side_transfer * reference_side_stft
    del side_transfer, reference_mid_stft, reference_side_stft
    mid_residual_stft = mixture_mid_stft - predicted_mid_stft
    side_residual_stft = mixture_side_stft - predicted_side_stft
    del mixture_mid_stft
    # Measured before cleanup, which only touches Mid; the mixture Side STFT
    # is not needed after this.
    side_band_ratios = _side_band_ratios(side_residual_stft, mixture_side_stft, sr)
    del mixture_side_stft
    raw_residual_power = float(np.sum(_power(mid_residual_stft)))
    power_sigma = (1.5, 3.0)
    predicted_mid_power: np.ndarray | None = None

    if cleanup_strength > 0:
        side_artifact_power = _smooth_power(side_residual_stft, power_sigma)
        predicted_mid_power = _smooth_power(predicted_mid_stft, power_sigma)
        predicted_side_power = _smooth_power(predicted_side_stft, power_sigma)
        mid_side_ratio = np.clip(
            predicted_mid_power / (predicted_side_power + 1e-14),
            0.1,
            12.0,
        )
        estimated_artifact_power = side_artifact_power * mid_side_ratio
        mid_power = _smooth_power(mid_residual_stft, power_sigma)
        cleanup_gain = np.sqrt(
            np.clip(
                1.0 - cleanup_strength * estimated_artifact_power / (mid_power + 1e-14),
                cleanup_floor * cleanup_floor,
                1.0,
            )
        )
        cleanup_gain = scipy.ndimage.gaussian_filter(cleanup_gain, sigma=(0.7, 1.0))
        mid_residual_stft *= cleanup_gain

    if center_cleanup_strength > 0:
        # Phase/coloration errors can leave a recognizable "ghost" even after
        # complex subtraction. Side-derived cleanup cannot see a centered
        # reference voice, so attenuate only bins where the reference itself
        # is active and center-dominant. This intentionally trades a small
        # amount of double-talk transparency for less media-vocal residue.
        residual_power = _smooth_power(mid_residual_stft, power_sigma)
        if predicted_mid_power is None:
            predicted_mid_power = _smooth_power(predicted_mid_stft, power_sigma)
        center_aggression = np.clip(center_cleanup_strength - 1.0, 0.0, 1.0)
        activity_scale = 1.5 - 0.75 * center_aggression
        center_activity = np.clip(
            mid_reference_power / (activity_scale * mid_reference_median + 1e-14),
            0.0,
            1.0,
        )
        center_support_limit = 0.25 + 0.25 * center_aggression
        center_dominance = np.clip(
            (center_support_limit - side_support) / center_support_limit,
            0.0,
            1.0,
        )
        media_dominance = np.power(
            predicted_mid_power
            / (predicted_mid_power + residual_power + 1e-14),
            1.0 / (1.0 + center_aggression),
        )
        center_mask = center_activity * center_dominance * media_dominance
        center_gain = np.sqrt(
            np.clip(
                1.0 - center_cleanup_strength * center_mask,
                0.10,
                1.0,
            )
        )
        center_gain = scipy.ndimage.gaussian_filter(center_gain, sigma=(0.7, 1.0))
        mid_residual_stft *= center_gain

    if silence_cleanup_strength > 0:
        # Aggregate evidence across frequency before expanding the mask.
        # Unrelated foreground (host speech or host-side BGM) raises the
        # unexplained-energy ratio and protects the entire nearby time span.
        # When the mixture is well explained by the removable reference, the
        # remaining phase-incoherent ghost can be suppressed more aggressively.
        residual_power = _smooth_power(mid_residual_stft, power_sigma)
        if predicted_mid_power is None:
            predicted_mid_power = _smooth_power(predicted_mid_stft, power_sigma)
        frequencies = np.fft.rfftfreq(_STFT_SIZE, d=1.0 / sr)
        foreground_band = (frequencies >= 100.0) & (
            frequencies <= min(8_000.0, 0.48 * sr)
        )
        unexplained_frame = np.sum(residual_power[foreground_band], axis=0)
        explained_frame = np.sum(predicted_mid_power[foreground_band], axis=0)
        unexplained_ratio = unexplained_frame / (
            unexplained_frame + explained_frame + 1e-14
        )
        foreground_presence = np.clip((unexplained_ratio - 0.10) / 0.35, 0.0, 1.0)
        foreground_presence = scipy.ndimage.gaussian_filter1d(
            foreground_presence, sigma=3.0
        )
        foreground_presence = scipy.ndimage.maximum_filter1d(
            foreground_presence, size=21, mode="nearest"
        )
        foreground_absence = 1.0 - foreground_presence

        broad_activity = np.clip(
            mid_reference_power / (0.75 * mid_reference_median + 1e-14),
            0.0,
            1.0,
        )
        broad_center_dominance = np.clip((0.50 - side_support) / 0.50, 0.0, 1.0)
        media_dominance = np.sqrt(
            predicted_mid_power
            / (predicted_mid_power + residual_power + 1e-14)
        )
        silence_mask = (
            foreground_absence[np.newaxis, :]
            * broad_activity
            * broad_center_dominance
            * media_dominance
        )
        silence_gain = np.sqrt(
            np.clip(
                1.0 - silence_cleanup_strength * silence_mask,
                0.03,
                1.0,
            )
        )
        silence_gain = scipy.ndimage.gaussian_filter(silence_gain, sigma=(0.7, 1.0))
        mid_residual_stft *= silence_gain

    extra = {
        "cleanup_output_ratio": float(
            np.sqrt(np.sum(_power(mid_residual_stft)) / (raw_residual_power + 1e-20))
        ),
        **side_band_ratios,
    }
    output = _istft(mid_residual_stft, len(mixture_mid), sr)
    side_residual = _istft(side_residual_stft, len(mixture_side), sr)
    return output, side_residual, extra


def _format_output_channels(
    mid: np.ndarray,
    side: np.ndarray,
    output_channels: int,
) -> np.ndarray:
    if output_channels == 1:
        return mid.astype(np.float32, copy=False)
    if output_channels == 2:
        return np.column_stack([mid + side, mid - side]).astype(np.float32, copy=False)
    raise ValueError("output_channels must be 1 or 2.")


def _passthrough_channels(
    mixture: np.ndarray,
    output_channels: int,
) -> np.ndarray:
    if output_channels == 1:
        return (0.5 * (mixture[:, 0] + mixture[:, 1])).astype(np.float32, copy=False)
    if output_channels == 2:
        return mixture.astype(np.float32, copy=False)
    raise ValueError("output_channels must be 1 or 2.")


def _mono_reference_cancel(
    mixture_mid: np.ndarray,
    reference_mid: np.ndarray,
    scalar_gain: np.ndarray,
    cleanup_strength: float,
    center_strength: float,
    sr: int,
    center_cleanup_strength: float,
    silence_cleanup_strength: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Cancel without Side, preferring the foreground-safe scalar model."""
    scalar_output = mixture_mid - scalar_gain * reference_mid
    residual_stft = _stft(scalar_output, sr)
    reference_stft = _stft(reference_mid, sr)
    _, residual_coherence = _estimate_complex_transfer(
        residual_stft, reference_stft, sigma=(1.0, 10.0)
    )
    reference_power = np.abs(reference_stft) ** 2
    active = reference_power > np.median(reference_power, axis=1, keepdims=True)
    coherence_score = (
        float(np.median(residual_coherence[active])) if np.any(active) else 0.0
    )
    if coherence_score < 0.15:
        return scalar_output.astype(np.float32), {"cleanup_output_ratio": 1.0}

    # A coherent residual indicates EQ/FIR coloration that a scalar envelope
    # cannot represent. Reuse the complex path with Mid as its own control;
    # this is deliberately gated because it is more exposed to foreground
    # double-talk than the normal stereo Side-controlled route.
    output, _, extra = _complex_reference_cancel(
        mixture_mid,
        mixture_mid,
        reference_mid,
        reference_mid,
        scalar_gain,
        cleanup_strength,
        center_strength,
        sr,
        center_cleanup_strength,
        silence_cleanup_strength,
    )
    # The "Side" bands were measured on Mid here and would only mislead.
    return output, {"cleanup_output_ratio": extra["cleanup_output_ratio"]}


def _passthrough_diagnostics(reason: str, **extra: float) -> dict[str, float]:
    """Describe a chunk that is written unmodified inside a matched segment."""
    return {
        "alignment_score": 0.0,
        "aligned_start_samples": 0.0,
        "gain_p05": 0.0,
        "gain_median": 0.0,
        "gain_p95": 0.0,
        "side_corr_median": 0.0,
        "foreground_guard": 0.0,
        "side_residual_ratio": 1.0,
        "cleanup_output_ratio": 1.0,
        "control_reduction_db": 0.0,
        reason: 1.0,
        **extra,
    }


def _control_reduction_db(
    control_mixture: np.ndarray,
    control_reference: np.ndarray,
    gain: np.ndarray,
) -> float:
    """Measure how much energy the aligned reference actually removes.

    This is the cheap post-cancellation evidence that a match is real: it uses
    only the scalar envelope, no STFT, and unlike the correlation score it
    cannot be high while the subtraction itself achieves nothing.
    """
    mixture_energy = float(np.dot(control_mixture, control_mixture))
    if mixture_energy <= 1e-20:
        return 0.0
    residual = control_mixture - gain * control_reference
    residual_energy = float(np.dot(residual, residual))
    return 10.0 * float(np.log10((mixture_energy + 1e-20) / (residual_energy + 1e-20)))


def _cancel_chunk(
    mixture: np.ndarray,
    reference_search: np.ndarray,
    sr: int,
    cleanup_strength: float,
    center_strength: float = 0.5,
    center_cleanup_strength: float = 0.0,
    silence_cleanup_strength: float = 0.0,
    adaptive_time_warp: bool = True,
    mixture_channels: int = 2,
    reference_channels: int = 2,
    output_channels: int = 1,
    predicted_start: float | None = None,
    search_radius_sec: float = 0.25,
    predicted_rate: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    if mixture_channels not in (1, 2):
        raise ValueError("mixture_channels must be 1 or 2.")
    if reference_channels not in (1, 2):
        raise ValueError("reference_channels must be 1 or 2.")
    if output_channels not in (1, 2):
        raise ValueError("output_channels must be 1 or 2.")
    if mixture_channels == 1 and output_channels != 1:
        raise ValueError("A mono mixture cannot produce a stereo output.")

    mixture_mid = 0.5 * (mixture[:, 0] + mixture[:, 1])
    mixture_side = 0.5 * (mixture[:, 0] - mixture[:, 1])
    if len(reference_search) < len(mixture):
        # This occurs naturally when a discovered segment reaches beyond a
        # truncated reference. Treat it as a no-match region instead of passing
        # an empty/short vector into the alignment filters.
        return (
            _passthrough_channels(mixture, output_channels),
            _passthrough_diagnostics("insufficient_reference_passthrough"),
        )

    alignment_diagnostics: dict[str, float] = {}
    alignment = _align_reference(
        mixture,
        reference_search,
        sr,
        alignment_diagnostics,
        adaptive_time_warp,
        predicted_start=predicted_start,
        search_radius_sec=search_radius_sec,
        predicted_rate=predicted_rate,
    )
    if alignment.reference is None:
        # The decoded reference window does not span the aligned chunk. The
        # caller decides whether to re-decode wider or to pass the chunk
        # through; either way one chunk must not end the whole run.
        return (
            _passthrough_channels(mixture, output_channels),
            _passthrough_diagnostics(
                "coverage_passthrough",
                **alignment_diagnostics,
            ),
        )

    reference = alignment.reference
    alignment_score = alignment.score
    aligned_start = alignment.start
    reference_mid = 0.5 * (reference[:, 0] + reference[:, 1])
    reference_side = 0.5 * (reference[:, 0] - reference[:, 1])

    # Side is unavailable for mono inputs and exactly duplicated stereo
    # channels (common in dialogue-only media). In that case use
    # the common Mid signal as the cancellation control. For a stereo mixture,
    # preserve its original Side exactly: a mono removable source cannot
    # contribute spatial difference information.
    mono_route = (
        mixture_channels == 1
        or reference_channels == 1
        or not np.any(reference_side)
        or not np.any(mixture_side)
    )
    control_mixture = mixture_mid if mono_route else mixture_side
    control_reference = reference_mid if mono_route else reference_side
    gain, correlations = _estimate_gain_envelope(control_mixture, control_reference, sr)
    valid_corr = correlations[np.isfinite(correlations)]
    side_corr_median = float(np.median(valid_corr)) if len(valid_corr) else 0.0
    # A second, unrelated stereo source appears as double-talk in Side. Keep
    # reference subtraction active, but fade out all residual suppression so
    # host-side music is not mistaken for removable-media artifacts.
    foreground_guard = float(np.clip((side_corr_median - 0.20) / 0.20, 0.0, 1.0))
    if mono_route:
        output_mid, extra = _mono_reference_cancel(
            mixture_mid,
            reference_mid,
            gain,
            cleanup_strength * foreground_guard,
            center_strength,
            sr,
            center_cleanup_strength * foreground_guard,
            silence_cleanup_strength * foreground_guard,
        )
        modeled_side_residual = mixture_side
    else:
        output_mid, modeled_side_residual, extra = _complex_reference_cancel(
            mixture_mid,
            mixture_side,
            reference_mid,
            reference_side,
            gain,
            cleanup_strength * foreground_guard,
            center_strength,
            sr,
            center_cleanup_strength * foreground_guard,
            silence_cleanup_strength * foreground_guard,
        )
    side_residual = mixture_side if mono_route else modeled_side_residual
    output = _format_output_channels(output_mid, side_residual, output_channels)

    diagnostics = {
        "alignment_score": alignment_score,
        "aligned_start_samples": float(aligned_start),
        "gain_p05": float(np.percentile(gain, 5)),
        "gain_median": float(np.median(gain)),
        "gain_p95": float(np.percentile(gain, 95)),
        "side_corr_median": side_corr_median,
        "foreground_guard": foreground_guard,
        # On the Mid route the side_* keys hold Mid measurements or
        # placeholders; this says so instead of leaving it to inference.
        "mono_route": float(mono_route),
        "side_residual_ratio": (
            1.0
            if mono_route
            else float(
                np.sqrt(
                    np.mean(side_residual * side_residual)
                    / (np.mean(mixture_side * mixture_side) + 1e-20)
                )
            )
        ),
        **extra,
        "control_reduction_db": _control_reduction_db(
            control_mixture,
            control_reference,
            gain,
        ),
        **alignment_diagnostics,
    }
    return output, diagnostics
