import argparse
import contextlib
import importlib.util
import inspect
import io
import json
import logging
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import ANY, patch

import numpy as np
import scipy.ndimage
import scipy.signal
import soundfile as sf

from audio_overlap_removal import (
    AlignmentSegment,
    __version__,
    cancellation_profile,
    discover_alignment_segments,
    process_audio,
    remove_reference,
    scan_reference,
)
from audio_overlap_removal._subtitle import (
    _Cue,
    _format_srt,
    _load_subtitles,
    _parse_srt,
    _retime_cues,
    _srt_time,
)
from audio_overlap_removal._timemap import (
    _build_timemap,
    _MappedSegment,
    _monotone_knots,
    _ProcessedOutput,
    _TimeMap,
)
from audio_overlap_removal.alignment import (
    _align_reference,
    _best_scaled_match,
    _GlobalMatcher,
    _ReferenceAlignment,
)
from audio_overlap_removal.cancellation import (
    _cancel_chunk,
    _complex_reference_cancel,
    _estimate_complex_transfer,
    _estimate_gain_envelope,
)
from audio_overlap_removal.cli import _build_parser, _run_cli
from audio_overlap_removal.fingerprint import (
    FingerprintIndex,
    fingerprint_blocks,
)
from audio_overlap_removal.media import (
    FFMPEG_DIR_ENV,
    _atomic_soundfile,
    _audio_channel_count,
    _child_env,
    _decode_stereo,
    _iter_decode_mono_low,
    _output_settings,
    _paths_refer_to_same_file,
    _processing_channel_count,
    _run_media_command,
    _tool,
)
from audio_overlap_removal.models import (
    _clip_alignment_segments,
    _linear_residuals,
    _merge_passthrough_spans,
    _segment_to_dict,
)
from audio_overlap_removal.parallel import _bounded_ordered_map
from audio_overlap_removal.pipeline import (
    _accepts_cancellation,
    _fit_offset_trajectory,
)
from audio_overlap_removal.result import _anchor_report, _RunResult


def _warp_channels(reference: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Resample at fractional positions with a high-quality interpolator.

    Deliberately not the aligner's own interpolator: the tests compare the
    aligned reference against this truth, so the truth must not share its
    interpolation error.
    """
    oversample = 16
    upsampled = scipy.signal.resample_poly(reference, oversample, 1, axis=0)
    return np.column_stack(
        [
            scipy.ndimage.map_coordinates(
                upsampled[:, channel],
                [positions * oversample],
                order=3,
                mode="nearest",
            )
            for channel in range(reference.shape[1])
        ]
    ).astype(np.float32)


class AudioOverlapRemovalTests(unittest.TestCase):
    def test_atomic_output_preserves_existing_file_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "clean.wav")
            output.write_bytes(b"original")

            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                with _atomic_soundfile(
                    output,
                    samplerate=8_000,
                    channels=1,
                    format="WAV",
                    subtype="PCM_24",
                ) as sink:
                    sink.write(np.zeros(100, dtype=np.float32))
                    raise RuntimeError("synthetic failure")

            self.assertEqual(output.read_bytes(), b"original")
            self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_output_format_follows_extension(self) -> None:
        self.assertEqual(_output_settings(Path("clean.FLAC")), ("FLAC", "PCM_24"))
        self.assertEqual(_output_settings(Path("clean.wav")), ("WAV", "PCM_24"))
        with self.assertRaisesRegex(ValueError, "Unsupported output extension"):
            _output_settings(Path("clean.mp3"))

    def test_equivalent_paths_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            media = Path(directory, "input.wav")
            media.touch()
            equivalent = Path(directory, ".", "input.wav")
            self.assertTrue(_paths_refer_to_same_file(media, equivalent))

    def test_process_audio_rejects_an_input_as_output(self) -> None:
        with self.assertRaisesRegex(ValueError, "mixture input"):
            process_audio(
                "mixture.wav",
                "reference.wav",
                "mixture.wav",
                alignment_segments=[],
            )

    def test_process_audio_validates_chunk_option(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk_sec"):
            process_audio(
                "mixture.wav",
                "reference.wav",
                "output.flac",
                alignment_segments=[],
                chunk_sec=0.0,
            )

    def test_process_audio_rejects_non_finite_expert_controls(self) -> None:
        with patch(
            "audio_overlap_removal.pipeline._media_duration",
            return_value=1.0,
        ):
            for option in (
                "context_sec",
                "search_sec",
                "cleanup_strength",
                "center_cleanup_strength",
            ):
                with self.subTest(option=option), self.assertRaises(ValueError):
                    process_audio(
                        "mixture.wav",
                        "reference.wav",
                        "output.flac",
                        alignment_segments=[],
                        **{option: float("nan")},
                    )

    def test_cli_uses_start_and_end_as_media_range(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(
            [
                "mixture.wav",
                "reference.wav",
                "output.flac",
                "--start",
                "120",
                "--end",
                "360",
            ]
        )

        self.assertEqual(args.start, 120.0)
        self.assertEqual(args.end, 360.0)
        self.assertEqual(args.strength, 1.0)
        self.assertEqual(args.workers, 4)
        self.assertFalse(hasattr(args, "offset"))
        self.assertFalse(hasattr(args, "duration"))

    def test_clipped_segment_preserves_offset_slope(self) -> None:
        segment = AlignmentSegment(
            mixture_start=10.0,
            mixture_end=30.0,
            offset_sec=4.0,
            median_score=0.8,
            offset_slope=0.01,
        )

        clipped = _clip_alignment_segments([segment], 15.0, 20.0)

        self.assertEqual(len(clipped), 1)
        self.assertEqual(clipped[0].mixture_start, 15.0)
        self.assertEqual(clipped[0].mixture_end, 20.0)
        for timestamp in (15.0, 17.5, 20.0):
            self.assertAlmostEqual(
                clipped[0].offset_at(timestamp),
                segment.offset_at(timestamp),
            )

    def test_cli_forwards_media_range_to_high_level_api(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(
            [
                "mixture.wav",
                "reference.wav",
                "output.flac",
                "--start",
                "120",
                "--end",
                "360",
                "--no-log",
                "--no-result",
                "--no-segments-out",
                "--no-timemap",
            ]
        )
        segments = [AlignmentSegment(120.0, 360.0, 20.0, 0.9)]
        with (
            patch(
                "audio_overlap_removal.cli.scan_reference",
                return_value=segments,
            ) as scan,
            patch("audio_overlap_removal.cli.process_audio") as process,
        ):
            _run_cli(args)

        scan.assert_called_once_with(
            "mixture.wav",
            "reference.wav",
            start=120.0,
            end=360.0,
            workers=4,
            scan_mode="auto",
            _result=None,
        )
        process.assert_called_once_with(
            "mixture.wav",
            "reference.wav",
            "output.flac",
            alignment_segments=segments,
            chunk_sec=30.0,
            search_sec=0.25,
            strength=1.0,
            cleanup_strength=None,
            center_strength=None,
            center_cleanup_strength=None,
            silence_cleanup_strength=None,
            adaptive_time_warp=True,
            momentum=True,
            output_start=0.0,
            output_end=None,
            sr=48_000,
            workers=4,
            _result=None,
            _processed=ANY,
        )

    def test_cli_scan_only_writes_segments_and_skips_processing(self) -> None:
        parser = _build_parser()
        segment = AlignmentSegment(
            120.0,
            360.0,
            20.0,
            0.9,
            anchor_times=(120.0, 240.0),
            anchor_offsets=(20.0, 20.5),
        )
        with tempfile.TemporaryDirectory() as directory:
            segments_path = str(Path(directory, "segments.json"))
            args = parser.parse_args(
                [
                    "mixture.wav",
                    "reference.wav",
                    "--scan-only",
                    "--segments-out",
                    segments_path,
                    "--no-log",
                    "--no-result",
                    "--no-timemap",
                ]
            )
            with (
                patch(
                    "audio_overlap_removal.cli.scan_reference",
                    return_value=[segment],
                ),
                patch("audio_overlap_removal.cli.process_audio") as process,
            ):
                _run_cli(args)
            process.assert_not_called()

            reload_args = parser.parse_args(
                [
                    "mixture.wav",
                    "reference.wav",
                    "output.flac",
                    "--segments",
                    segments_path,
                    "--no-log",
                    "--no-result",
                    "--no-timemap",
                ]
            )
            with (
                patch("audio_overlap_removal.cli.scan_reference") as scan,
                patch("audio_overlap_removal.cli.process_audio") as process,
            ):
                _run_cli(reload_args)

        scan.assert_not_called()
        # A round trip through the file must preserve the anchor trajectory,
        # not just the headline offset.
        self.assertEqual(process.call_args.kwargs["alignment_segments"], [segment])

    def test_cli_requires_an_output_path_unless_scanning_only(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["mixture.wav", "reference.wav"])

        with self.assertRaisesRegex(ValueError, "output path is required"):
            _run_cli(args)

    def test_scan_reference_limits_discovery_and_clips_segments(self) -> None:
        discovered = [AlignmentSegment(100.0, 400.0, 20.0, 0.9)]
        with (
            patch(
                "audio_overlap_removal.pipeline._media_duration",
                return_value=600.0,
            ),
            patch(
                "audio_overlap_removal.pipeline.discover_alignment_segments",
                return_value=discovered,
            ) as discover,
        ):
            segments = scan_reference(
                "mixture.wav",
                "reference.wav",
                start=120.0,
                end=360.0,
            )

        discover.assert_called_once_with(
            "mixture.wav",
            "reference.wav",
            workers=4,
            mixture_start_sec=120.0,
            mixture_duration_sec=240.0,
            reference_duration_sec=600.0,
            scan_mode="auto",
            _result=None,
        )
        self.assertEqual(segments[0].mixture_start, 120.0)
        self.assertEqual(segments[0].mixture_end, 360.0)

    def test_scan_reference_rejects_media_over_24_hours(self) -> None:
        with patch(
            "audio_overlap_removal.pipeline._media_duration",
            side_effect=(24.0 * 60.0 * 60.0 + 1.0, 60.0),
        ):
            with self.assertRaisesRegex(ValueError, "24-hour"):
                scan_reference("mixture.wav", "reference.wav")

    def test_remove_reference_composes_scan_and_processing(self) -> None:
        segments = [AlignmentSegment(120.0, 360.0, 20.0, 0.9)]
        with (
            patch(
                "audio_overlap_removal.pipeline.scan_reference",
                return_value=segments,
            ) as scan,
            patch("audio_overlap_removal.pipeline.process_audio") as process,
        ):
            returned = remove_reference(
                "mixture.wav",
                "reference.wav",
                "output.flac",
                start=120.0,
                end=360.0,
                strength=1.0,
                workers=2,
            )

        self.assertIs(returned, segments)
        scan.assert_called_once_with(
            "mixture.wav",
            "reference.wav",
            start=120.0,
            end=360.0,
            workers=2,
            scan_mode="auto",
            _result=None,
        )
        self.assertEqual(process.call_args.kwargs["alignment_segments"], segments)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "FFmpeg is required for the decode integration test.",
    )
    def test_ffmpeg_decode_accepts_multichannel_input(self) -> None:
        sr = 8_000
        frames = sr // 4
        time_axis = np.arange(frames, dtype=np.float32) / sr
        channels = np.column_stack(
            [
                0.05 * np.sin(2 * np.pi * frequency * time_axis)
                for frequency in (110, 220, 330, 440, 550, 660)
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "surround.wav")
            sf.write(source, channels, sr)

            self.assertEqual(_audio_channel_count(str(source)), 6)
            self.assertEqual(_processing_channel_count(6), 2)
            decoded = _decode_stereo(str(source), 0.0, frames / sr, sr)

        self.assertEqual(decoded.ndim, 2)
        self.assertEqual(decoded.shape[1], 2)
        self.assertGreaterEqual(len(decoded), frames - 1)

    @unittest.skipUnless(
        shutil.which("ffmpeg"),
        "FFmpeg is required for the streaming decode integration test.",
    )
    def test_streaming_low_rate_decode_yields_bounded_blocks(self) -> None:
        sr = 8_000
        frames = 2_003
        time_axis = np.arange(frames, dtype=np.float32) / sr
        audio = 0.1 * np.sin(2.0 * np.pi * 440.0 * time_axis)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "mono.wav")
            sf.write(source, audio, sr, subtype="FLOAT")
            blocks = list(
                _iter_decode_mono_low(
                    str(source),
                    sr,
                    block_frames=137,
                )
            )

        self.assertTrue(blocks)
        self.assertTrue(all(len(block) <= 137 for block in blocks))
        np.testing.assert_allclose(
            np.concatenate(blocks),
            audio,
            atol=2e-6,
            rtol=0.0,
        )

    @unittest.skipUnless(
        shutil.which("ffmpeg"),
        "FFmpeg is required for the streaming error integration test.",
    )
    def test_streaming_decode_reports_invalid_media(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "invalid.wav")
            source.write_bytes(b"not audio")
            with self.assertRaisesRegex(RuntimeError, "ffmpeg failed"):
                list(_iter_decode_mono_low(str(source), 1_000))

    def test_fingerprint_index_returns_media_id_and_compact_candidates(self) -> None:
        sr = 500
        rng = np.random.default_rng(405)
        first = rng.standard_normal(30 * sr).astype(np.float32)
        second = rng.standard_normal(30 * sr).astype(np.float32)
        first_track = fingerprint_blocks(
            [first],
            "first",
            sr=sr,
            query_sec=2.0,
        )
        second_track = fingerprint_blocks(
            [second],
            "second",
            sr=sr,
            query_sec=2.0,
        )
        index = FingerprintIndex([first_track, second_track])

        candidate = index.query(second_track.features[20], candidates=4)[0]

        self.assertEqual(candidate.media_id, "second")
        self.assertAlmostEqual(candidate.time_sec, second_track.times[20])
        self.assertGreater(candidate.score, 0.999)
        # The scan is allowed to grow into the memory the cancellation phase
        # already needs, but not past it: the two run in sequence, so anything
        # under that ceiling costs nothing, and anything over it raises the
        # peak for every job. Two tracks are indexed, hence the halving.
        bytes_per_window = index.memory_bytes / index.entry_count
        estimated_24_hour_index = bytes_per_window * (24 * 60 * 60 / 0.25)
        self.assertLess(estimated_24_hour_index, 1.7 * 1000**3)

    def test_scan_mode_overrides_the_length_based_choice(self) -> None:
        for scan_mode, expected in (
            ("correlation", "full"),
            ("fingerprint", "indexed"),
        ):
            with self.subTest(scan_mode=scan_mode):
                with (
                    patch(
                        "audio_overlap_removal.alignment."
                        "_discover_full_alignment_segments",
                        return_value=[],
                    ) as full,
                    patch(
                        "audio_overlap_removal.alignment."
                        "_discover_indexed_alignment_segments",
                        return_value=[],
                    ) as indexed,
                ):
                    # Durations that would otherwise select the other path.
                    discover_alignment_segments(
                        "mixture.wav",
                        "reference.wav",
                        mixture_duration_sec=(
                            60.0 if scan_mode == "fingerprint" else 40.0 * 3600.0
                        ),
                        reference_duration_sec=60.0,
                        scan_mode=scan_mode,
                    )
                chosen = full if expected == "full" else indexed
                other = indexed if expected == "full" else full
                self.assertEqual(chosen.call_count, 1)
                self.assertEqual(other.call_count, 0)

    def test_unknown_scan_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "scan_mode"):
            discover_alignment_segments(
                "mixture.wav", "reference.wav", scan_mode="magic"
            )

    def test_alignment_strategy_preserves_short_file_fft_path(self) -> None:
        with (
            patch(
                "audio_overlap_removal.alignment._discover_full_alignment_segments",
                return_value=[],
            ) as full,
            patch(
                "audio_overlap_removal.alignment._discover_indexed_alignment_segments",
                return_value=[],
            ) as indexed,
        ):
            discover_alignment_segments(
                "mixture",
                "reference",
                mixture_duration_sec=4.0 * 60.0 * 60.0,
                reference_duration_sec=4.0 * 60.0 * 60.0,
            )

        full.assert_called_once()
        indexed.assert_not_called()

    def test_alignment_strategy_indexes_media_over_four_hours(self) -> None:
        with (
            patch(
                "audio_overlap_removal.alignment._discover_full_alignment_segments",
                return_value=[],
            ) as full,
            patch(
                "audio_overlap_removal.alignment._discover_indexed_alignment_segments",
                return_value=[],
            ) as indexed,
        ):
            discover_alignment_segments(
                "mixture",
                "reference",
                mixture_duration_sec=4.0 * 60.0 * 60.0 + 1.0,
                reference_duration_sec=60.0,
            )

        indexed.assert_called_once()
        full.assert_not_called()

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "FFmpeg is required for the output integration test.",
    )
    def test_wav_output_is_really_wav_and_preserves_mono(self) -> None:
        sr = 8_000
        frames = sr // 4
        time_axis = np.arange(frames, dtype=np.float32) / sr
        audio = 0.1 * np.sin(2 * np.pi * 220 * time_axis)
        with tempfile.TemporaryDirectory() as directory:
            mixture = Path(directory, "mixture.wav")
            reference = Path(directory, "reference.wav")
            output = Path(directory, "clean.wav")
            sf.write(mixture, audio, sr)
            sf.write(reference, audio, sr)

            process_audio(
                str(mixture),
                str(reference),
                str(output),
                alignment_segments=[],
                chunk_sec=frames / sr,
                sr=sr,
            )
            info = sf.info(output)

        self.assertEqual(info.format, "WAV")
        self.assertEqual(info.channels, 1)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "FFmpeg is required for the range output integration test.",
    )
    def test_only_matched_range_is_changed_in_complete_output(self) -> None:
        sr = 8_000
        frames = sr
        time_axis = np.arange(frames, dtype=np.float32) / sr
        audio = 0.1 * np.sin(2 * np.pi * 220 * time_axis)
        diagnostics = {
            "alignment_score": 1.0,
            "aligned_start_samples": 0.0,
            "gain_p05": 1.0,
            "gain_median": 1.0,
            "gain_p95": 1.0,
            "side_corr_median": 1.0,
            "foreground_guard": 1.0,
            "side_residual_ratio": 0.0,
            "cleanup_output_ratio": 0.0,
        }

        def cancel_to_silence(mixture, *args, **kwargs):
            return np.zeros(len(mixture), dtype=np.float32), diagnostics.copy()

        with tempfile.TemporaryDirectory() as directory:
            mixture = Path(directory, "mixture.wav")
            reference = Path(directory, "reference.wav")
            output = Path(directory, "clean.wav")
            sf.write(mixture, audio, sr)
            sf.write(reference, audio, sr)

            with patch(
                "audio_overlap_removal.pipeline._cancel_chunk",
                side_effect=cancel_to_silence,
            ):
                process_audio(
                    str(mixture),
                    str(reference),
                    str(output),
                    alignment_segments=[AlignmentSegment(0.25, 0.50, 0.0, 1.0)],
                    chunk_sec=1.0,
                    sr=sr,
                )
            source_audio, _ = sf.read(mixture, dtype="float32")
            output_audio, _ = sf.read(output, dtype="float32")

        np.testing.assert_allclose(
            output_audio[: int(0.25 * sr)],
            source_audio[: int(0.25 * sr)],
            atol=2e-6,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            output_audio[int(0.50 * sr) :],
            source_audio[int(0.50 * sr) :],
            atol=2e-6,
            rtol=0.0,
        )
        self.assertLess(
            float(np.max(np.abs(output_audio[int(0.30 * sr) : int(0.45 * sr)]))),
            2e-6,
        )

    def test_bounded_parallel_map_runs_concurrently_in_input_order(
        self,
    ) -> None:
        barrier = threading.Barrier(3)

        def work(value: int) -> int:
            barrier.wait(timeout=2.0)
            return value * value

        output = list(_bounded_ordered_map(work, [3, 2, 1], workers=3))

        self.assertEqual(output, [9, 4, 1])

    def test_global_matcher_reuses_reference_without_changing_result(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        reference = rng.standard_normal(12_000).astype(np.float32)
        query = reference[4_321:5_321] + (0.02 * rng.standard_normal(1_000)).astype(
            np.float32
        )

        expected_index, expected_score = _best_scaled_match(reference, query)
        matcher = _GlobalMatcher(reference, max_query_frames=1_010)
        actual_index, actual_score = matcher.best_scaled_match(query)

        self.assertEqual(actual_index, expected_index)
        self.assertAlmostEqual(actual_score, expected_score, places=10)

    def test_strength_profile_has_stable_landmarks_and_open_upper_range(
        self,
    ) -> None:
        conservative = cancellation_profile(0.0)
        v8 = cancellation_profile(1.0)
        beyond_v9 = cancellation_profile(2.5)

        self.assertEqual(conservative.cleanup_strength, 0.0)
        self.assertEqual(conservative.center_strength, 0.5)
        self.assertEqual(v8.cleanup_strength, 1.0)
        self.assertEqual(v8.center_strength, 1.0)
        self.assertEqual(v8.center_cleanup_strength, 1.0)
        self.assertEqual(beyond_v9.cleanup_strength, 1.0)
        self.assertEqual(beyond_v9.center_cleanup_strength, 2.5)
        with self.assertRaises(ValueError):
            cancellation_profile(-0.01)

    def test_gain_envelope_detects_pause_instead_of_interpolating_it(
        self,
    ) -> None:
        sr = 8_000
        frames = 4 * sr
        rng = np.random.default_rng(101)
        reference = scipy.signal.lfilter(
            [1.0], [1.0, -0.85], rng.standard_normal(frames)
        ).astype(np.float32)
        gain = np.full(frames, 0.7, dtype=np.float32)
        gain[sr : 2 * sr] = 0.0
        mixture = gain * reference

        estimated, _ = _estimate_gain_envelope(mixture, reference, sr)

        self.assertGreater(float(np.median(estimated[: sr // 2])), 0.65)
        self.assertLess(
            float(np.median(estimated[int(1.2 * sr) : int(1.8 * sr)])),
            0.02,
        )
        self.assertGreater(float(np.median(estimated[3 * sr :])), 0.65)

    def test_gain_envelope_correlations_match_direct_windows(self) -> None:
        sr = 2_000
        rng = np.random.default_rng(102)
        reference = rng.standard_normal(3 * sr).astype(np.float32)
        mixture = (0.6 * reference + 0.2 * rng.standard_normal(3 * sr)).astype(
            np.float32
        )

        _, correlations = _estimate_gain_envelope(mixture, reference, sr)

        window = int(round(0.25 * sr))
        hop = int(round(0.05 * sr))
        expected = []
        for center in np.arange(0, len(mixture), hop):
            start = max(0, center - window // 2)
            end = min(len(mixture), center + window // 2)
            mix = mixture[start:end].astype(np.float64)
            ref = reference[start:end].astype(np.float64)
            cross = np.dot(mix, ref)
            expected.append(
                cross
                / np.sqrt(
                    (np.dot(mix, mix) + 1e-20)
                    * (np.dot(ref, ref) + 1e-20)
                )
            )

        np.testing.assert_allclose(correlations, expected, rtol=1e-10, atol=1e-12)

    def test_local_time_warp_tracks_small_speed_jitter(self) -> None:
        sr = 8_000
        frames = 6 * sr
        pad = sr // 2
        rng = np.random.default_rng(202)
        reference = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.88],
            rng.standard_normal((frames + 2 * pad + 128, 2)),
            axis=0,
        ).astype(np.float32)
        sample = np.arange(frames, dtype=np.float64)
        source_positions = (
            pad
            + sample
            + 0.0006 * sample
            + 3.0 * np.sin(2 * np.pi * sample / (2.5 * sr))
        )
        warped = _warp_channels(reference, source_positions)
        foreground = (0.02 * np.sin(2 * np.pi * 190 * sample / sr)).astype(np.float32)
        mixture = warped + foreground[:, np.newaxis]

        alignment = _align_reference(mixture, reference, sr)
        aligned = alignment.reference
        relative_error = np.sqrt(np.mean((aligned - warped) ** 2) / np.mean(warped**2))

        self.assertTrue(alignment.covered)
        self.assertGreater(alignment.score, 0.7)
        self.assertLess(relative_error, 0.12)

    def test_long_anchors_measure_steady_rate_drift_at_its_own_rate(self) -> None:
        sr = 8_000
        frames = 8 * sr
        pad = sr // 2
        rng = np.random.default_rng(212)
        reference = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.88],
            rng.standard_normal((frames + 2 * pad + 512, 2)),
            axis=0,
        ).astype(np.float32)
        sample = np.arange(frames, dtype=np.float64)
        source_positions = pad + 1.005 * sample
        warped = _warp_channels(reference, source_positions)
        foreground = (
            0.04
            * scipy.signal.lfilter([1.0], [1.0, -0.70], rng.standard_normal(frames))
        ).astype(np.float32)
        mixture = warped + foreground[:, np.newaxis]

        # Without a rate prior the anchors have to discover the 0.5% speed
        # difference themselves; with the right prior they measure at that
        # rate from the start. Both must land on the same accurate warp, and
        # the short 16 ms path, tried because of the drift, has nothing to
        # add to a straight line and must be rejected by validation.
        for predicted_rate in (1.0, 1.005):
            diagnostics: dict[str, float] = {}
            aligned = _align_reference(
                mixture,
                reference,
                sr,
                diagnostics,
                predicted_rate=predicted_rate,
            ).reference
            relative_error = np.sqrt(
                np.mean((aligned - warped) ** 2) / np.mean(warped**2)
            )
            self.assertAlmostEqual(diagnostics["anchor_rate"], 1.005, delta=2e-4)
            self.assertLess(diagnostics["long_anchor_jitter_samples"], 1.0)
            self.assertEqual(diagnostics["short_warp_accepted"], 0.0)
            self.assertLess(relative_error, 0.05)

        # A rate prior that is off by more than an anchor's worth of drift is
        # corrected rather than trusted.
        diagnostics = {}
        _align_reference(mixture, reference, sr, diagnostics, predicted_rate=1.002)
        self.assertAlmostEqual(diagnostics["anchor_rate"], 1.005, delta=2e-4)

    def test_adaptive_short_anchors_bound_fast_jitter(self) -> None:
        sr = 8_000
        frames = 8 * sr
        pad = sr // 2
        rng = np.random.default_rng(213)
        reference = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.88],
            rng.standard_normal((frames + 2 * pad + 512, 2)),
            axis=0,
        ).astype(np.float32)
        sample = np.arange(frames, dtype=np.float64)
        source_positions = (
            pad + 1.0006 * sample + 3.0 * np.sin(2 * np.pi * sample / (0.25 * sr))
        )
        warped = _warp_channels(reference, source_positions)
        foreground = (
            0.04
            * scipy.signal.lfilter([1.0], [1.0, -0.70], rng.standard_normal(frames))
        ).astype(np.float32)
        diagnostics: dict[str, float] = {}

        aligned = _align_reference(
            warped + foreground[:, np.newaxis],
            reference,
            sr,
            diagnostics,
        ).reference
        relative_error = np.sqrt(np.mean((aligned - warped) ** 2) / np.mean(warped**2))

        self.assertEqual(diagnostics["short_warp_considered"], 1.0)
        self.assertEqual(diagnostics["short_warp_accepted"], 1.0)
        self.assertLess(relative_error, 0.15)

        extreme_positions = (
            pad + 1.0006 * sample + 30.0 * np.sin(2 * np.pi * sample / (0.25 * sr))
        )
        extreme = _warp_channels(reference, extreme_positions)
        extreme_diagnostics: dict[str, float] = {}
        _align_reference(
            extreme + foreground[:, np.newaxis],
            reference,
            sr,
            extreme_diagnostics,
        )
        self.assertEqual(extreme_diagnostics["short_warp_accepted"], 0.0)

    def test_segment_discovery_reacquires_after_pause_and_replay(
        self,
    ) -> None:
        sr = 500
        rng = np.random.default_rng(303)
        # The mixture is deliberately longer than the reference so replay
        # recovery cannot rely on the initial offset-derived end time.
        reference = rng.standard_normal(12 * sr).astype(np.float32)
        mixture = (0.01 * rng.standard_normal(24 * sr)).astype(np.float32)

        def copy_region(
            mixture_start: float,
            mixture_end: float,
            reference_start: float,
        ) -> None:
            count = int(round((mixture_end - mixture_start) * sr))
            mix_start = int(round(mixture_start * sr))
            ref_start = int(round(reference_start * sr))
            mixture[mix_start : mix_start + count] += reference[
                ref_start : ref_start + count
            ]

        copy_region(2.0, 8.0, 0.0)
        copy_region(10.0, 16.0, 6.0)
        copy_region(16.0, 22.0, 2.0)

        def decode(
            path: str,
            requested_sr: int,
            start_sec: float,
            duration_sec: float | None,
        ) -> np.ndarray:
            self.assertEqual(requested_sr, sr)
            self.assertEqual(start_sec, 0.0)
            self.assertIsNone(duration_sec)
            return mixture.copy() if path == "mixture" else reference.copy()

        def discover(workers: int):
            with patch(
                "audio_overlap_removal.alignment._decode_mono_low",
                side_effect=decode,
            ):
                return discover_alignment_segments(
                    "mixture",
                    "reference",
                    align_sr=sr,
                    global_step_sec=1.0,
                    query_sec=1.0,
                    local_step_sec=0.5,
                    local_search_sec=0.10,
                    min_score=0.50,
                    reacquire_after_sec=0.5,
                    reacquire_interval_sec=0.5,
                    workers=workers,
                )

        segments = discover(1)
        parallel_segments = discover(4)

        offsets = [segment.offset_sec for segment in segments]
        self.assertTrue(any(abs(value - 2.0) < 0.15 for value in offsets))
        self.assertTrue(any(abs(value - 4.0) < 0.15 for value in offsets))
        self.assertTrue(any(abs(value - 14.0) < 0.15 for value in offsets))
        self.assertEqual(parallel_segments, segments)

    def test_reacquired_segments_start_where_the_replay_starts(self) -> None:
        """A slow reacquisition must not shorten the segment it recovers.

        With ``reacquire_after_sec`` at 3 s the global search fires only 3 s
        after the tracker is lost; the skipped local steps are walked back
        from the recovered offset so each replayed span starts at its true
        start, and a replay shorter than the reacquisition delay still forms
        a segment.
        """
        sr = 500
        rng = np.random.default_rng(303)
        reference = rng.standard_normal(12 * sr).astype(np.float32)
        mixture = (0.01 * rng.standard_normal(30 * sr)).astype(np.float32)

        def copy_region(start: float, end: float, reference_start: float) -> None:
            count = int(round((end - start) * sr))
            mix_start = int(round(start * sr))
            ref_start = int(round(reference_start * sr))
            mixture[mix_start : mix_start + count] += reference[
                ref_start : ref_start + count
            ]

        copy_region(2.0, 8.0, 0.0)
        copy_region(10.0, 16.0, 6.0)
        # A 4 s replay: shorter than reacquisition delay plus two steps.
        copy_region(19.0, 23.0, 2.0)

        def decode(path, requested_sr, start_sec, duration_sec):
            return mixture.copy() if path == "mixture" else reference.copy()

        with patch(
            "audio_overlap_removal.alignment._decode_mono_low", side_effect=decode
        ):
            segments = discover_alignment_segments(
                "mixture",
                "reference",
                align_sr=sr,
                global_step_sec=1.0,
                query_sec=1.0,
                local_step_sec=0.5,
                local_search_sec=0.10,
                min_score=0.50,
                reacquire_after_sec=3.0,
                reacquire_interval_sec=1.0,
                workers=1,
            )

        by_offset = {round(segment.offset_sec): segment for segment in segments}
        self.assertEqual(sorted(by_offset), [2, 4, 17])
        self.assertLess(abs(by_offset[4].mixture_start - 10.0), 0.6)
        self.assertLess(abs(by_offset[17].mixture_start - 19.0), 0.6)

    def test_indexed_reacquisition_backfills_the_skipped_steps(self) -> None:
        sr = 500
        rng = np.random.default_rng(406)
        reference = rng.standard_normal(24 * sr).astype(np.float32)
        mixture = (0.05 * rng.standard_normal(30 * sr)).astype(np.float32)

        def copy_region(start: float, end: float, reference_start: float) -> None:
            frames = int(round((end - start) * sr))
            mixture_index = int(round(start * sr))
            reference_index = int(round(reference_start * sr))
            mixture[mixture_index : mixture_index + frames] += reference[
                reference_index : reference_index + frames
            ]

        copy_region(2.0, 8.0, 0.0)
        copy_region(12.0, 20.0, 4.0)
        reference_track = fingerprint_blocks(
            [reference], "reference", sr=sr, query_sec=2.0
        )
        mixture_track = fingerprint_blocks([mixture], "mixture", sr=sr, query_sec=2.0)

        def build_track(path: str, media_id: str, **kwargs):
            return reference_track if media_id == "reference" else mixture_track

        with patch(
            "audio_overlap_removal.alignment.fingerprint_media",
            side_effect=build_track,
        ):
            segments = discover_alignment_segments(
                "mixture",
                "reference",
                align_sr=sr,
                global_step_sec=1.0,
                query_sec=2.0,
                local_step_sec=0.5,
                local_search_sec=0.30,
                min_score=0.18,
                reacquire_after_sec=3.0,
                reacquire_interval_sec=1.0,
                workers=1,
                mixture_duration_sec=30.0,
                reference_duration_sec=24.0,
                max_in_memory_sec=0.0,
            )

        replay = [segment for segment in segments if abs(segment.offset_sec - 8.0) < 0.3]
        self.assertEqual(len(replay), 1)
        # Two-second fingerprint windows place a start to within about a step.
        self.assertLess(abs(replay[0].mixture_start - 12.0), 1.2)

    def test_indexed_discovery_reacquires_after_pause_and_replay(self) -> None:
        sr = 500
        rng = np.random.default_rng(406)
        reference = rng.standard_normal(24 * sr).astype(np.float32)
        mixture = (0.05 * rng.standard_normal(30 * sr)).astype(np.float32)

        def copy_region(
            mixture_start: float,
            mixture_end: float,
            reference_start: float,
        ) -> None:
            frames = int(round((mixture_end - mixture_start) * sr))
            mixture_index = int(round(mixture_start * sr))
            reference_index = int(round(reference_start * sr))
            mixture[mixture_index : mixture_index + frames] += reference[
                reference_index : reference_index + frames
            ]

        copy_region(2.0, 8.0, 0.0)
        copy_region(10.0, 16.0, 6.0)
        copy_region(16.0, 22.0, 2.0)
        reference_track = fingerprint_blocks(
            [reference],
            "reference",
            sr=sr,
            query_sec=2.0,
        )
        mixture_track = fingerprint_blocks(
            [mixture],
            "mixture",
            sr=sr,
            query_sec=2.0,
        )

        def build_track(path: str, media_id: str, **kwargs):
            self.assertEqual(kwargs["sr"], sr)
            return reference_track if media_id == "reference" else mixture_track

        def discover(workers: int) -> list[AlignmentSegment]:
            with patch(
                "audio_overlap_removal.alignment.fingerprint_media",
                side_effect=build_track,
            ):
                return discover_alignment_segments(
                    "mixture",
                    "reference",
                    align_sr=sr,
                    global_step_sec=1.0,
                    query_sec=2.0,
                    local_step_sec=0.5,
                    local_search_sec=0.30,
                    min_score=0.18,
                    reacquire_after_sec=0.5,
                    reacquire_interval_sec=0.5,
                    workers=workers,
                    mixture_duration_sec=30.0,
                    reference_duration_sec=24.0,
                    max_in_memory_sec=0.0,
                )

        segments = discover(1)
        parallel_segments = discover(4)
        offsets = [segment.offset_sec for segment in segments]

        self.assertTrue(any(abs(value - 2.0) < 0.30 for value in offsets))
        self.assertTrue(any(abs(value - 4.0) < 0.30 for value in offsets))
        self.assertTrue(any(abs(value - 14.0) < 0.30 for value in offsets))
        self.assertEqual(parallel_segments, segments)

    def test_indexed_discovery_rejects_unrelated_media(self) -> None:
        sr = 500
        rng = np.random.default_rng(407)
        reference_track = fingerprint_blocks(
            [rng.standard_normal(60 * sr).astype(np.float32)],
            "reference",
            sr=sr,
            query_sec=2.0,
        )
        mixture_track = fingerprint_blocks(
            [rng.standard_normal(60 * sr).astype(np.float32)],
            "mixture",
            sr=sr,
            query_sec=2.0,
        )

        def build_track(path: str, media_id: str, **kwargs):
            return reference_track if media_id == "reference" else mixture_track

        with patch(
            "audio_overlap_removal.alignment.fingerprint_media",
            side_effect=build_track,
        ):
            segments = discover_alignment_segments(
                "mixture",
                "reference",
                align_sr=sr,
                global_step_sec=1.0,
                query_sec=2.0,
                local_step_sec=0.5,
                workers=2,
                mixture_duration_sec=60.0,
                reference_duration_sec=60.0,
                max_in_memory_sec=0.0,
            )

        self.assertEqual(segments, [])

    def test_compact_long_media_smoke_matches_fft_across_state_changes(
        self,
    ) -> None:
        """Force both strategies on 96 seconds that model hours of state changes."""
        sr = 500
        reference_seconds = 70
        mixture_seconds = 96
        rng = np.random.default_rng(600)

        reference_time = np.arange(reference_seconds * sr) / sr
        reference = scipy.signal.sosfilt(
            scipy.signal.butter(
                4,
                [50.0, 210.0],
                btype="bandpass",
                fs=sr,
                output="sos",
            ),
            rng.standard_normal(len(reference_time)),
        )
        reference += 0.35 * np.sin(
            2.0
            * np.pi
            * (80.0 + 18.0 * np.sin(2.0 * np.pi * 0.017 * reference_time))
            * reference_time
        )
        reference *= 0.65 + 0.35 * np.square(
            np.sin(2.0 * np.pi * 0.11 * reference_time)
        )
        for transient_time in np.arange(1.0, reference_seconds, 3.7):
            index = int(round(transient_time * sr))
            frames = min(25, len(reference) - index)
            reference[index : index + frames] += 2.0 * scipy.signal.windows.hann(frames)
        reference = (reference / np.std(reference)).astype(np.float32)

        mixture_time = np.arange(mixture_seconds * sr) / sr
        foreground = (
            0.18
            * np.sin(
                2.0
                * np.pi
                * (115.0 + 22.0 * np.sin(2.0 * np.pi * 0.7 * mixture_time))
                * mixture_time
            )
            * (0.4 + 0.6 * np.square(np.sin(2.0 * np.pi * 2.3 * mixture_time)))
        )
        mixture = (foreground + 0.04 * rng.standard_normal(len(mixture_time))).astype(
            np.float32
        )
        colored_reference = scipy.signal.sosfilt(
            scipy.signal.butter(
                2,
                170.0,
                btype="lowpass",
                fs=sr,
                output="sos",
            ),
            reference,
        ).astype(np.float32)

        def add_reference(
            mixture_start: float,
            mixture_end: float,
            reference_start: float,
        ) -> None:
            frames = int(round((mixture_end - mixture_start) * sr))
            mixture_index = int(round(mixture_start * sr))
            reference_index = int(round(reference_start * sr))
            time_axis = np.arange(frames) / sr
            dynamic_gain = 0.5 * (0.75 + 0.25 * np.sin(2.0 * np.pi * 0.09 * time_axis))
            mixture[mixture_index : mixture_index + frames] += (
                dynamic_gain
                * colored_reference[reference_index : reference_index + frames]
            )

        # Continuous playback, a pause/resume, then a backwards replay.
        add_reference(5.0, 25.0, 0.0)
        add_reference(32.0, 52.0, 20.0)
        add_reference(58.0, 78.0, 5.0)

        def decode(path: str, requested_sr: int, start_sec, duration_sec):
            self.assertEqual(requested_sr, sr)
            return mixture.copy() if path == "mixture" else reference.copy()

        common_options = {
            "align_sr": sr,
            "global_step_sec": 2.0,
            "query_sec": 2.0,
            "local_step_sec": 0.5,
            "local_search_sec": 0.30,
            "reacquire_after_sec": 1.0,
            "reacquire_interval_sec": 1.0,
            "workers": 2,
            "mixture_duration_sec": float(mixture_seconds),
            "reference_duration_sec": float(reference_seconds),
        }
        with patch(
            "audio_overlap_removal.alignment._decode_mono_low",
            side_effect=decode,
        ):
            fft_segments = discover_alignment_segments(
                "mixture",
                "reference",
                min_score=0.25,
                max_in_memory_sec=10_000.0,
                **common_options,
            )

        reference_track = fingerprint_blocks(
            [reference],
            "reference",
            sr=sr,
            query_sec=2.0,
        )
        mixture_track = fingerprint_blocks(
            [mixture],
            "mixture",
            sr=sr,
            query_sec=2.0,
        )

        def build_track(path: str, media_id: str, **kwargs):
            return reference_track if media_id == "reference" else mixture_track

        with patch(
            "audio_overlap_removal.alignment.fingerprint_media",
            side_effect=build_track,
        ):
            indexed_segments = discover_alignment_segments(
                "mixture",
                "reference",
                min_score=0.18,
                max_in_memory_sec=0.0,
                **common_options,
            )

        expected_offsets = (5.0, 12.0, 53.0)
        self.assertEqual(len(fft_segments), len(expected_offsets))
        self.assertEqual(len(indexed_segments), len(expected_offsets))
        for expected, fft_segment, indexed_segment in zip(
            expected_offsets,
            fft_segments,
            indexed_segments,
        ):
            self.assertAlmostEqual(fft_segment.offset_sec, expected, delta=0.30)
            self.assertAlmostEqual(indexed_segment.offset_sec, expected, delta=0.30)
            self.assertAlmostEqual(
                indexed_segment.offset_sec,
                fft_segment.offset_sec,
                delta=0.30,
            )

        for active_time in (10.0, 40.0, 65.0):
            self.assertTrue(
                any(
                    segment.mixture_start <= active_time < segment.mixture_end
                    for segment in indexed_segments
                )
            )
        for passthrough_time in (28.0, 55.0, 85.0):
            self.assertFalse(
                any(
                    segment.mixture_start <= passthrough_time < segment.mixture_end
                    for segment in indexed_segments
                )
            )

    def test_segment_discovery_preserves_absolute_scan_timestamps(
        self,
    ) -> None:
        sr = 500
        rng = np.random.default_rng(304)
        reference = rng.standard_normal(8 * sr).astype(np.float32)
        mixture = reference.copy()

        def decode(
            path: str,
            requested_sr: int,
            start_sec: float,
            duration_sec: float | None,
        ) -> np.ndarray:
            self.assertEqual(requested_sr, sr)
            if path == "mixture":
                self.assertEqual(start_sec, 100.0)
                self.assertEqual(duration_sec, 9.0)
                return mixture.copy()
            self.assertEqual(start_sec, 0.0)
            self.assertIsNone(duration_sec)
            return reference.copy()

        with patch(
            "audio_overlap_removal.alignment._decode_mono_low",
            side_effect=decode,
        ):
            segments = discover_alignment_segments(
                "mixture",
                "reference",
                align_sr=sr,
                global_step_sec=1.0,
                query_sec=1.0,
                local_step_sec=0.5,
                min_score=0.5,
                mixture_start_sec=100.0,
                mixture_duration_sec=8.0,
                workers=2,
            )

        self.assertTrue(segments)
        self.assertGreaterEqual(segments[0].mixture_start, 100.0)
        self.assertAlmostEqual(segments[0].offset_sec, 100.0, places=2)

    def test_small_balance_and_volume_changes_preserve_center_target(
        self,
    ) -> None:
        sr = 8_000
        frames = 4 * sr
        time = np.arange(frames) / sr
        rng = np.random.default_rng(404)
        reference_mid = scipy.signal.lfilter(
            [1.0], [1.0, -0.90], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_mid *= 0.30 / np.std(reference_mid)
        reference_side = scipy.signal.lfilter(
            [1.0], [1.0, -0.75], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_side *= 0.12 / np.std(reference_side)
        reference = np.column_stack(
            [
                reference_mid + reference_side,
                reference_mid - reference_side,
            ]
        ).astype(np.float32)
        target = (
            0.15
            * np.sin(2 * np.pi * (160 + 10 * np.sin(2 * np.pi * 0.2 * time)) * time)
        ).astype(np.float32)
        common_gain = 0.65 * (1.0 + 0.05 * np.sin(2 * np.pi * 0.4 * time))
        balance = 0.04 * np.sin(2 * np.pi * 0.23 * time)
        left_gain = common_gain * (1.0 + balance)
        right_gain = common_gain * (1.0 - balance)
        mixture = np.column_stack(
            [
                target + left_gain * reference[:, 0],
                target + right_gain * reference[:, 1],
            ]
        ).astype(np.float32)
        pad = np.zeros((sr // 4, 2), dtype=np.float32)

        output, diagnostics = _cancel_chunk(
            mixture,
            np.vstack([pad, reference, pad]),
            sr,
            cleanup_strength=0.0,
        )
        relative_error = np.sqrt(np.mean((output - target) ** 2) / np.mean(target**2))

        self.assertGreater(diagnostics["alignment_score"], 0.9)
        self.assertLess(relative_error, 0.05)

    def test_truncated_reference_is_passed_through(self) -> None:
        sr = 8_000
        rng = np.random.default_rng(505)
        mixture = rng.standard_normal((2 * sr, 2)).astype(np.float32)
        short_reference = rng.standard_normal((sr, 2)).astype(np.float32)

        output, diagnostics = _cancel_chunk(
            mixture,
            short_reference,
            sr,
            cleanup_strength=1.0,
            center_strength=1.0,
            center_cleanup_strength=2.0,
            silence_cleanup_strength=1.0,
        )

        expected = 0.5 * (mixture[:, 0] + mixture[:, 1])
        np.testing.assert_array_equal(output, expected)
        self.assertEqual(diagnostics["alignment_score"], 0.0)
        self.assertEqual(diagnostics["insufficient_reference_passthrough"], 1.0)

        stereo_output, _ = _cancel_chunk(
            mixture,
            short_reference,
            sr,
            cleanup_strength=1.0,
            center_strength=1.0,
            center_cleanup_strength=2.0,
            silence_cleanup_strength=1.0,
            mixture_channels=2,
            reference_channels=2,
            output_channels=2,
        )
        np.testing.assert_array_equal(stereo_output, mixture)

    def test_complex_transfer_reconstructs_known_filter(self) -> None:
        rng = np.random.default_rng(11)
        reference = (
            rng.standard_normal((64, 200)) + 1j * rng.standard_normal((64, 200))
        ).astype(np.complex64)
        expected_transfer = 0.42 * np.exp(0.35j)
        mixture = expected_transfer * reference

        transfer, coherence = _estimate_complex_transfer(
            mixture, reference, sigma=(1.0, 5.0)
        )
        transfer_only, omitted_coherence = _estimate_complex_transfer(
            mixture,
            reference,
            sigma=(1.0, 5.0),
            estimate_coherence=False,
        )
        reconstruction = transfer * reference
        relative_error = np.sqrt(
            np.mean(np.abs(mixture - reconstruction) ** 2)
            / np.mean(np.abs(mixture) ** 2)
        )

        self.assertLess(relative_error, 0.02)
        self.assertGreater(float(np.median(coherence)), 0.98)
        np.testing.assert_array_equal(transfer_only, transfer)
        self.assertIsNone(omitted_coherence)

    def test_stereo_side_control_recovers_centered_target(self) -> None:
        sr = 16_000
        duration = 4
        frames = sr * duration
        rng = np.random.default_rng(7)
        time = np.arange(frames) / sr

        reference = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.94],
            rng.standard_normal((frames, 2)),
            axis=0,
        ).astype(np.float32)
        reference /= np.max(np.abs(reference))
        target = (
            0.12
            * np.sin(2 * np.pi * (170 + 20 * np.sin(2 * np.pi * 0.3 * time)) * time)
            * (np.sin(2 * np.pi * 2.1 * time) > 0)
        ).astype(np.float32)
        gain = (0.25 + 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.17 * time)) ** 2).astype(
            np.float32
        )
        mixture = np.column_stack(
            [
                target + gain * reference[:, 0],
                target + gain * reference[:, 1],
            ]
        ).astype(np.float32)
        pad = np.zeros((int(0.2 * sr), 2), dtype=np.float32)
        reference_search = np.vstack([pad, reference, pad])

        output, diagnostics = _cancel_chunk(
            mixture, reference_search, sr, cleanup_strength=0.0
        )

        relative_error = np.sqrt(np.mean((target - output) ** 2) / np.mean(target**2))
        self.assertEqual(len(output), len(target))
        self.assertGreater(diagnostics["alignment_score"], 0.8)
        self.assertLess(relative_error, 0.02)

        host_mid = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.85],
            rng.standard_normal(frames),
        ).astype(np.float32)
        host_side = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.80],
            rng.standard_normal(frames),
        ).astype(np.float32)
        host_mid *= 0.15 / np.std(host_mid)
        host_side *= 0.50 / np.std(host_side)
        host_bgm = np.column_stack([host_mid + host_side, host_mid - host_side])
        mixture_with_bgm = mixture + host_bgm
        raw_with_bgm, _ = _cancel_chunk(
            mixture_with_bgm,
            reference_search,
            sr,
            cleanup_strength=0.0,
            center_strength=1.0,
        )
        guarded_with_bgm, bgm_diagnostics = _cancel_chunk(
            mixture_with_bgm,
            reference_search,
            sr,
            cleanup_strength=1.0,
            center_strength=1.0,
            center_cleanup_strength=1.0,
            silence_cleanup_strength=1.0,
        )
        guard_difference = np.sqrt(
            np.mean((guarded_with_bgm - raw_with_bgm) ** 2) / np.mean(raw_with_bgm**2)
        )
        self.assertLess(bgm_diagnostics["foreground_guard"], 0.15)
        self.assertLess(guard_difference, 0.01)

    def test_center_prior_reduces_colored_center_reference(self) -> None:
        sr = 16_000
        frames = 4 * sr
        time = np.arange(frames) / sr
        rng = np.random.default_rng(42)

        center_reference = (
            0.3
            * np.sin(2 * np.pi * (220 + 20 * np.sin(2 * np.pi * 0.7 * time)) * time)
            * (0.4 + 0.6 * (np.sin(2 * np.pi * 2.3 * time) > 0))
        ).astype(np.float32)
        mid_bed = scipy.signal.lfilter(
            [1.0], [1.0, -0.8], rng.standard_normal(frames)
        ).astype(np.float32)
        mid_bed *= 0.03 / np.std(mid_bed)
        reference_mid = center_reference + mid_bed

        reference_side = scipy.signal.lfilter(
            [1.0], [1.0, -0.7], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_side *= 0.08 / np.std(reference_side)
        target = (
            0.25
            * np.sin(2 * np.pi * (173 + 13 * np.sin(2 * np.pi * 0.31 * time)) * time)
        ).astype(np.float32)

        mixture_mid = target + scipy.signal.lfilter(
            [0.7, 0.18, -0.06], [1.0], reference_mid
        ).astype(np.float32)
        mixture_side = scipy.signal.lfilter([0.52, 0.02], [1.0], reference_side).astype(
            np.float32
        )
        mixture_side += (0.03 * rng.standard_normal(frames)).astype(np.float32)
        scalar_gain = np.full(frames, 0.52, dtype=np.float32)

        conservative, _, _ = _complex_reference_cancel(
            mixture_mid,
            mixture_side,
            reference_mid,
            reference_side,
            scalar_gain,
            cleanup_strength=0.0,
            center_strength=0.0,
            sr=sr,
        )
        balanced, _, _ = _complex_reference_cancel(
            mixture_mid,
            mixture_side,
            reference_mid,
            reference_side,
            scalar_gain,
            cleanup_strength=0.0,
            center_strength=0.5,
            sr=sr,
        )
        conservative_error = np.sqrt(
            np.mean((conservative - target) ** 2) / np.mean(target**2)
        )
        balanced_error = np.sqrt(np.mean((balanced - target) ** 2) / np.mean(target**2))

        # Side carries none of the centred reference, so its per-frame
        # transfer cannot explain the colouration; the chunk-level static
        # shape read from Mid must, even with the centre prior switched off,
        # and switching it on must not undo that.
        self.assertLess(conservative_error, 0.07)
        self.assertLess(balanced_error, 0.10)

        protected, _, _ = _complex_reference_cancel(
            mixture_mid,
            mixture_side,
            reference_mid,
            reference_side,
            scalar_gain,
            cleanup_strength=1.0,
            center_strength=1.0,
            sr=sr,
            center_cleanup_strength=1.0,
            silence_cleanup_strength=0.0,
        )
        foreground_guarded, _, _ = _complex_reference_cancel(
            mixture_mid,
            mixture_side,
            reference_mid,
            reference_side,
            scalar_gain,
            cleanup_strength=1.0,
            center_strength=1.0,
            sr=sr,
            center_cleanup_strength=1.0,
            silence_cleanup_strength=1.0,
        )
        guard_delta = np.sqrt(
            np.mean((foreground_guarded - protected) ** 2) / np.mean(protected**2)
        )
        self.assertLess(guard_delta, 0.01)

    def test_filtered_path_does_not_take_scalar_fast_path(self) -> None:
        sr = 16_000
        frames = 4 * sr
        rng = np.random.default_rng(606)
        reference_mid = scipy.signal.lfilter(
            [1.0], [1.0, -0.91], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_side = scipy.signal.lfilter(
            [1.0], [1.0, -0.73], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_mid *= 0.20 / np.std(reference_mid)
        reference_side *= 0.10 / np.std(reference_side)
        target = scipy.signal.lfilter(
            [1.0], [1.0, -0.82], rng.standard_normal(frames)
        ).astype(np.float32)
        target *= 0.08 / np.std(target)
        path = [0.62, 0.18, -0.08, 0.04]
        mixture_mid = target + scipy.signal.lfilter(path, [1.0], reference_mid)
        mixture_side = scipy.signal.lfilter(path, [1.0], reference_side)
        scalar_gain = np.full(frames, 0.62, dtype=np.float32)

        output, _, _ = _complex_reference_cancel(
            mixture_mid,
            mixture_side,
            reference_mid,
            reference_side,
            scalar_gain,
            cleanup_strength=0.0,
            center_strength=0.5,
            sr=sr,
        )
        scalar_output = mixture_mid - scalar_gain * reference_mid
        complex_error = np.sqrt(np.mean((output - target) ** 2))
        scalar_error = np.sqrt(np.mean((scalar_output - target) ** 2))

        self.assertLess(complex_error, 0.50 * scalar_error)

    def test_centered_media_gain_is_not_capped_by_quiet_side(self) -> None:
        sr = 16_000
        frames = 12 * sr
        rng = np.random.default_rng(42)

        def noise(level):
            audio = scipy.signal.lfilter([1], [1, -0.9], rng.standard_normal(frames))
            return (audio * (level / np.std(audio))).astype(np.float32)

        reference_mid = noise(0.2)
        reference_side = scipy.signal.sosfilt(
            scipy.signal.butter(4, 4_000, fs=sr, btype="highpass", output="sos"),
            noise(0.1),
        ).astype(np.float32)
        target = noise(0.2)
        # Real envelopes spike to the 1.5 clip where the reference is quiet
        # and the gain estimate is noise; that spike must not cap the rest.
        quiet = slice(6 * sr, int(6.5 * sr))
        spiked_reference_mid = reference_mid.copy()
        spiked_reference_side = reference_side.copy()
        spiked_reference_mid[quiet] *= 0.01
        spiked_reference_side[quiet] *= 0.01
        spiked_gain = np.full(frames, 0.25, dtype=np.float32)
        spiked_gain[quiet] = 1.5
        cases = {
            "steady": (reference_mid, reference_side, np.full(frames, 0.25, dtype=np.float32)),
            "spike": (spiked_reference_mid, spiked_reference_side, spiked_gain),
        }
        side_noise = noise(0.005)
        for case, (ref_mid, ref_side, gain) in cases.items():
            mixture_mid = target + 0.8 * ref_mid
            mixture_side = 0.25 * ref_side + side_noise
            for center_strength in (0.0, 0.5, 1.0):
                with self.subTest(case=case, center_strength=center_strength):
                    output, _, _ = _complex_reference_cancel(
                        mixture_mid, mixture_side, ref_mid, ref_side, gain,
                        cleanup_strength=0.0, center_strength=center_strength, sr=sr,
                    )
                    basis = np.column_stack([target[sr:-sr], ref_mid[sr:-sr]])
                    coefficients, *_ = np.linalg.lstsq(basis, output[sr:-sr], rcond=None)
                    # The media's Mid gain is 0.8, not bounded by 1.5 * 0.25.
                    self.assertLess(abs(coefficients[1]), 0.04)
                    self.assertGreater(coefficients[0], 0.95)
                    error = output[sr:-sr] - target[sr:-sr]
                    self.assertLess(np.sqrt(np.mean(error**2)), 0.03)

    def test_dual_mono_reference_uses_mid_control_and_preserves_host_side(self) -> None:
        sr = 8_000
        rng = np.random.default_rng(817)
        reference_mid = (0.1 * rng.standard_normal(4 * sr)).astype(np.float32)
        target_mid = (0.02 * rng.standard_normal(4 * sr)).astype(np.float32)
        target_side = (0.01 * rng.standard_normal(4 * sr)).astype(np.float32)
        reference = np.column_stack([reference_mid, reference_mid])
        mixture_mid = target_mid + 0.6 * reference_mid
        reference_search = np.pad(reference, ((sr // 4, sr // 4), (0, 0)))
        for side_scale in (0.0, 1.0):
            with self.subTest(side_scale=side_scale):
                side = side_scale * target_side
                mixture = np.column_stack([mixture_mid + side, mixture_mid - side])
                output, diagnostics = _cancel_chunk(
                    mixture, reference_search, sr, cleanup_strength=0.0,
                    output_channels=2, predicted_start=sr // 4,
                )
                self.assertEqual(diagnostics["mono_route"], 1.0)
                output_mid = 0.5 * (output[:, 0] + output[:, 1])
                self.assertLess(np.std(output_mid - target_mid), 0.1 * np.std(0.6 * reference_mid))
                np.testing.assert_allclose(
                    0.5 * (output[:, 0] - output[:, 1]),
                    0.5 * (mixture[:, 0] - mixture[:, 1]), atol=1e-8,
                )

        # A real stereo reference keeps the Side route and says so.
        reference_side = (0.05 * rng.standard_normal(4 * sr)).astype(np.float32)
        stereo_reference = np.column_stack(
            [reference_mid + reference_side, reference_mid - reference_side]
        )
        stereo_mixture = np.column_stack(
            [
                mixture_mid + 0.6 * reference_side + target_side,
                mixture_mid - 0.6 * reference_side - target_side,
            ]
        )
        _, diagnostics = _cancel_chunk(
            stereo_mixture,
            np.pad(stereo_reference, ((sr // 4, sr // 4), (0, 0))),
            sr, cleanup_strength=0.0, output_channels=2, predicted_start=sr // 4,
        )
        self.assertEqual(diagnostics["mono_route"], 0.0)

    def test_stereo_output_downmix_matches_mono_output(self) -> None:
        sr = 8_000
        frames = 4 * sr
        rng = np.random.default_rng(707)
        reference = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.82],
            rng.standard_normal((frames, 2)),
            axis=0,
        ).astype(np.float32)
        reference *= 0.16 / np.std(reference)
        target_mid = scipy.signal.lfilter(
            [1.0], [1.0, -0.88], rng.standard_normal(frames)
        ).astype(np.float32)
        target_side = scipy.signal.lfilter(
            [1.0], [1.0, -0.70], rng.standard_normal(frames)
        ).astype(np.float32)
        target_mid *= 0.06 / np.std(target_mid)
        target_side *= 0.03 / np.std(target_side)
        target = np.column_stack([target_mid + target_side, target_mid - target_side])
        mixture = target + 0.55 * reference
        pad = np.zeros((sr // 4, 2), dtype=np.float32)
        reference_search = np.vstack([pad, reference, pad])

        mono, _ = _cancel_chunk(
            mixture,
            reference_search,
            sr,
            cleanup_strength=0.0,
            mixture_channels=2,
            reference_channels=2,
            output_channels=1,
        )
        stereo, _ = _cancel_chunk(
            mixture,
            reference_search,
            sr,
            cleanup_strength=0.0,
            mixture_channels=2,
            reference_channels=2,
            output_channels=2,
        )

        self.assertEqual(stereo.shape, (frames, 2))
        np.testing.assert_allclose(stereo.mean(axis=1), mono, atol=2e-7, rtol=0.0)

    def test_mono_reference_preserves_stereo_mixture_side(self) -> None:
        sr = 8_000
        frames = 4 * sr
        rng = np.random.default_rng(808)
        reference_mono = scipy.signal.lfilter(
            [1.0], [1.0, -0.84], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_mono *= 0.18 / np.std(reference_mono)
        reference = np.column_stack([reference_mono, reference_mono])
        target_mid = scipy.signal.lfilter(
            [1.0], [1.0, -0.90], rng.standard_normal(frames)
        ).astype(np.float32)
        target_side = scipy.signal.lfilter(
            [1.0], [1.0, -0.65], rng.standard_normal(frames)
        ).astype(np.float32)
        target_mid *= 0.05 / np.std(target_mid)
        target_side *= 0.04 / np.std(target_side)
        mixture = np.column_stack(
            [
                target_mid + target_side + 0.6 * reference_mono,
                target_mid - target_side + 0.6 * reference_mono,
            ]
        ).astype(np.float32)
        pad = np.zeros((sr // 4, 2), dtype=np.float32)

        output, _ = _cancel_chunk(
            mixture,
            np.vstack([pad, reference, pad]),
            sr,
            cleanup_strength=0.0,
            mixture_channels=2,
            reference_channels=1,
            output_channels=2,
        )

        output_mid = output.mean(axis=1)
        output_side = 0.5 * (output[:, 0] - output[:, 1])
        relative_mid_error = np.sqrt(
            np.mean((output_mid - target_mid) ** 2) / np.mean(target_mid**2)
        )
        np.testing.assert_allclose(output_side, target_side, atol=2e-7, rtol=0.0)
        self.assertLess(relative_mid_error, 0.10)

    def test_mono_mixture_routes_cancel_both_reference_layouts(self) -> None:
        sr = 8_000
        frames = 4 * sr
        rng = np.random.default_rng(909)
        reference_mid = scipy.signal.lfilter(
            [1.0], [1.0, -0.86], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_side = scipy.signal.lfilter(
            [1.0], [1.0, -0.72], rng.standard_normal(frames)
        ).astype(np.float32)
        reference_mid *= 0.18 / np.std(reference_mid)
        reference_side *= 0.08 / np.std(reference_side)
        stereo_reference = np.column_stack(
            [
                reference_mid + reference_side,
                reference_mid - reference_side,
            ]
        )
        mono_reference = np.column_stack([reference_mid, reference_mid])
        target = scipy.signal.lfilter(
            [1.0], [1.0, -0.91], rng.standard_normal(frames)
        ).astype(np.float32)
        target *= 0.04 / np.std(target)
        mixture_mono = target + 0.58 * reference_mid
        decoded_mixture = np.column_stack([mixture_mono, mixture_mono])
        pad = np.zeros((sr // 4, 2), dtype=np.float32)

        for reference, reference_channels in (
            (mono_reference, 1),
            (stereo_reference, 2),
        ):
            with self.subTest(reference_channels=reference_channels):
                output, _ = _cancel_chunk(
                    decoded_mixture,
                    np.vstack([pad, reference, pad]),
                    sr,
                    cleanup_strength=0.0,
                    mixture_channels=1,
                    reference_channels=reference_channels,
                    output_channels=1,
                )
                relative_error = np.sqrt(
                    np.mean((output - target) ** 2) / np.mean(target**2)
                )
                self.assertEqual(output.ndim, 1)
                self.assertLess(relative_error, 0.10)


def _write_drifting_fixture(
    directory: Path,
    sr: int,
    true_offset: float,
) -> tuple[str, str, np.ndarray, np.ndarray]:
    """Write a mixture whose matched span carries a known reference offset."""
    rng = np.random.default_rng(1234)
    reference = scipy.signal.lfilter(
        [1.0],
        [1.0, -0.85],
        rng.standard_normal((30 * sr, 2)),
        axis=0,
    ).astype(np.float32)
    # Keep peaks well inside full scale: the 24-bit output would otherwise
    # clip and stop being a bit-exact copy of a passed-through chunk.
    reference *= 0.12 / np.std(reference)
    frames = 24 * sr
    time = np.arange(frames) / sr
    target = (0.05 * np.sin(2.0 * np.pi * 180.0 * time)).astype(np.float32)
    mixture = np.column_stack([target, target])
    start = int(round(4.0 * sr))
    end = int(round(20.0 * sr))
    reference_start = int(round((4.0 - true_offset) * sr))
    mixture[start:end] += 0.8 * reference[
        reference_start : reference_start + (end - start)
    ]
    mixture_path = Path(directory, "mixture.wav")
    reference_path = Path(directory, "reference.wav")
    sf.write(mixture_path, mixture, sr, subtype="FLOAT")
    sf.write(reference_path, reference, sr, subtype="FLOAT")
    return str(mixture_path), str(reference_path), mixture, target


def _report_written_range(*_args: object, **kwargs: object) -> None:
    """Stand in for process_audio: report the range a real run would write."""
    processed = kwargs.get("_processed")
    if processed is not None:
        processed.written_start = kwargs.get("output_start", 0.0)
        processed.written_end = kwargs.get("output_end") or 10.0


class FFmpegDiscoveryTests(unittest.TestCase):
    """Resolution order for ffmpeg/ffprobe in packaged and source runs."""

    def setUp(self) -> None:
        _tool.cache_clear()
        self.addCleanup(_tool.cache_clear)
        environment = patch.dict(os.environ, {})
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(FFMPEG_DIR_ENV, None)

    @staticmethod
    def _create_tool(directory: Path) -> Path:
        executable = directory / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        executable.write_bytes(b"")
        executable.chmod(0o755)
        return executable

    def test_env_override_outranks_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executable = self._create_tool(Path(directory))
            os.environ[FFMPEG_DIR_ENV] = directory
            with patch(
                "audio_overlap_removal.media.shutil.which",
                return_value="/from/path/ffmpeg",
            ):
                self.assertEqual(_tool("ffmpeg"), str(executable))

    def test_path_outranks_guessed_install_locations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._create_tool(Path(directory))
            with (
                patch(
                    "audio_overlap_removal.media._fallback_tool_dirs",
                    return_value=[Path(directory)],
                ),
                patch(
                    "audio_overlap_removal.media.shutil.which",
                    return_value="/from/path/ffmpeg",
                ),
            ):
                self.assertEqual(_tool("ffmpeg"), "/from/path/ffmpeg")

    def test_guessed_install_location_is_used_when_path_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executable = self._create_tool(Path(directory))
            with (
                patch(
                    "audio_overlap_removal.media._fallback_tool_dirs",
                    return_value=[Path(directory, "missing"), Path(directory)],
                ),
                patch(
                    "audio_overlap_removal.media.shutil.which",
                    return_value=None,
                ),
            ):
                self.assertEqual(_tool("ffmpeg"), str(executable))

    def test_child_env_is_inherited_when_running_from_source(self) -> None:
        self.assertIsNone(_child_env())

    def test_frozen_child_env_drops_the_bundled_loader_path(self) -> None:
        os.environ["LD_LIBRARY_PATH"] = "/bundle/_internal"
        with patch(
            "audio_overlap_removal.media._frozen_dir", return_value=Path("/bundle")
        ):
            self.assertNotIn("LD_LIBRARY_PATH", _child_env())

    def test_frozen_child_env_restores_the_original_loader_path(self) -> None:
        os.environ["LD_LIBRARY_PATH"] = "/bundle/_internal"
        os.environ["LD_LIBRARY_PATH_ORIG"] = "/opt/mine/lib"
        with patch(
            "audio_overlap_removal.media._frozen_dir", return_value=Path("/bundle")
        ):
            env = _child_env()
        self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/mine/lib")
        self.assertNotIn("LD_LIBRARY_PATH_ORIG", env)

    def test_bare_name_is_returned_when_nothing_matches(self) -> None:
        with (
            patch(
                "audio_overlap_removal.media._fallback_tool_dirs",
                return_value=[],
            ),
            patch("audio_overlap_removal.media.shutil.which", return_value=None),
        ):
            expected = "ffprobe.exe" if os.name == "nt" else "ffprobe"
            self.assertEqual(_tool("ffprobe"), expected)


class ChunkOffsetMomentumTests(unittest.TestCase):
    def test_offset_trajectory_replaces_the_single_slope_model(self) -> None:
        segment = AlignmentSegment(
            mixture_start=0.0,
            mixture_end=100.0,
            offset_sec=5.0,
            median_score=0.9,
            offset_slope=0.0,
            anchor_times=(0.0, 50.0, 100.0),
            anchor_offsets=(5.0, 5.4, 5.2),
        )

        self.assertAlmostEqual(segment.offset_at(25.0), 5.2)
        self.assertAlmostEqual(segment.offset_at(75.0), 5.3)
        # The straight-line model would predict 5.0 everywhere, i.e. 400ms off
        # in the middle - far more than a chunk-local search buffer.
        self.assertAlmostEqual(segment.offset_at(50.0), 5.4)

        clipped = _clip_alignment_segments([segment], 40.0, 60.0)[0]
        for timestamp in (40.0, 50.0, 60.0):
            self.assertAlmostEqual(
                clipped.offset_at(timestamp),
                segment.offset_at(timestamp),
            )

    def test_discovery_keeps_the_anchor_trajectory(self) -> None:
        sr = 500
        rng = np.random.default_rng(3141)
        reference = rng.standard_normal(20 * sr).astype(np.float32)
        mixture = reference.copy()

        def decode(path, requested_sr, start_sec, duration_sec):
            return mixture.copy() if path == "mixture" else reference.copy()

        with patch(
            "audio_overlap_removal.alignment._decode_mono_low",
            side_effect=decode,
        ):
            segments = discover_alignment_segments(
                "mixture",
                "reference",
                align_sr=sr,
                global_step_sec=1.0,
                query_sec=1.0,
                local_step_sec=0.5,
                min_score=0.5,
                workers=1,
            )

        self.assertTrue(segments)
        self.assertGreater(len(segments[0].anchor_times), 3)
        self.assertEqual(
            len(segments[0].anchor_times),
            len(segments[0].anchor_offsets),
        )

    def test_prior_resolves_a_repeated_passage(self) -> None:
        sr = 8_000
        rng = np.random.default_rng(2718)
        passage = scipy.signal.lfilter(
            [1.0],
            [1.0, -0.88],
            rng.standard_normal((4 * sr, 2)),
            axis=0,
        ).astype(np.float32)
        passage *= 0.2 / np.std(passage)
        foreground = (
            0.3
            * scipy.signal.lfilter([1.0], [1.0, -0.7], rng.standard_normal(4 * sr))
        ).astype(np.float32)
        mixture = passage + foreground[:, np.newaxis]
        pad = np.zeros((sr, 2), dtype=np.float32)
        gap = (0.01 * rng.standard_normal((sr, 2))).astype(np.float32)
        # The decoy repeat carries the foreground too, so an unconstrained
        # search prefers it over the passage the chunk actually came from.
        reference_search = np.vstack([pad, passage, gap, mixture])
        true_start = len(pad)
        decoy_start = len(pad) + len(passage) + len(gap)

        unconstrained = _align_reference(mixture, reference_search, sr)
        guided = _align_reference(
            mixture,
            reference_search,
            sr,
            predicted_start=float(true_start),
            search_radius_sec=0.25,
        )

        self.assertAlmostEqual(unconstrained.start, decoy_start, delta=0.01 * sr)
        self.assertAlmostEqual(guided.start, true_start, delta=0.01 * sr)
        self.assertTrue(guided.covered)

    def test_uncovered_alignment_passes_through_instead_of_raising(self) -> None:
        sr = 8_000
        rng = np.random.default_rng(999)
        mixture = rng.standard_normal((sr, 2)).astype(np.float32)
        reference_search = rng.standard_normal((2 * sr, 2)).astype(np.float32)

        def uncovered(*args, **kwargs):
            diagnostics = args[3] if len(args) > 3 else kwargs.get("diagnostics")
            if diagnostics is not None:
                diagnostics["coverage_deficit_start_sec"] = 0.0
                diagnostics["coverage_deficit_end_sec"] = 0.4
            return _ReferenceAlignment(None, 0.9, 0, False)

        with patch(
            "audio_overlap_removal.cancellation._align_reference",
            side_effect=uncovered,
        ):
            output, diagnostics = _cancel_chunk(
                mixture,
                reference_search,
                sr,
                cleanup_strength=1.0,
            )

        np.testing.assert_array_equal(output, 0.5 * (mixture[:, 0] + mixture[:, 1]))
        self.assertEqual(diagnostics["coverage_passthrough"], 1.0)
        self.assertEqual(diagnostics["coverage_deficit_end_sec"], 0.4)

    def test_trajectory_fit_rejects_outliers_and_fills_gaps(self) -> None:
        fitted = _fit_offset_trajectory(
            [
                (0, 15.0, 1.0, 0.9),
                (1, 45.0, 1.1, 0.9),
                (2, 75.0, 1.2, 0.9),
                (3, 105.0, 9.9, 0.9),
                (4, 135.0, 1.4, 0.9),
                (5, 165.0, None, 0.0),
            ]
        )

        self.assertAlmostEqual(fitted[0].offset, 1.0)
        self.assertAlmostEqual(fitted[3].offset, 1.3)
        self.assertAlmostEqual(fitted[5].offset, 1.4)
        # The offset grows 0.1 s per 30 s: the reference plays 1/300 slower.
        self.assertAlmostEqual(fitted[2].rate, 1.0 - 0.1 / 30.0, places=6)
        self.assertTrue(fitted[0].confident)
        # A borrowed offset must not also lend its neighbours' confidence.
        self.assertFalse(fitted[3].confident)
        self.assertFalse(fitted[5].confident)

    def test_trajectory_fit_gives_up_without_confident_probes(self) -> None:
        self.assertEqual(
            _fit_offset_trajectory([(0, 15.0, 1.0, 0.1), (1, 45.0, None, 0.0)]),
            {},
        )

    def test_trajectory_interpolates_by_time_at_a_short_final_chunk(self) -> None:
        fitted = _fit_offset_trajectory(
            [(0, 15.0, 1.0, 0.9), (1, 45.0, None, 0.0), (2, 65.0, 1.5, 0.9)]
        )
        self.assertAlmostEqual(fitted[1].offset, 1.3)
        for item in fitted.values():
            self.assertAlmostEqual(item.rate, 0.99)
        self.assertFalse(fitted[1].confident)

    def test_cancellation_needs_two_of_three_votes(self) -> None:
        sr = 8_000
        quiet_but_removing = {
            "alignment_score": 0.05,
            "aligned_start_samples": 1_000.0,
            "control_reduction_db": 4.0,
        }
        nothing_removed = {
            "alignment_score": 0.05,
            "aligned_start_samples": 1_000.0,
            "control_reduction_db": 0.1,
        }
        strong_but_runaway = {
            "alignment_score": 0.90,
            "aligned_start_samples": 40_000.0,
            "control_reduction_db": 9.0,
        }

        # A low correlation score no longer vetoes a chunk on its own: the
        # momentum probe and the measured reduction can carry it.
        self.assertTrue(
            _accepts_cancellation(quiet_but_removing, 1_100.0, sr, 0.5, True)
        )
        self.assertFalse(
            _accepts_cancellation(quiet_but_removing, 1_100.0, sr, 0.5, False)
        )
        self.assertFalse(
            _accepts_cancellation(nothing_removed, 1_100.0, sr, 0.5, True)
        )
        # Landing far outside the predicted window is a veto, not one vote.
        self.assertFalse(
            _accepts_cancellation(strong_but_runaway, 1_100.0, sr, 0.5, True)
        )
        # An outright strong correlation is sufficient on its own.
        self.assertTrue(
            _accepts_cancellation(
                {**nothing_removed, "alignment_score": 0.90},
                1_100.0,
                sr,
                0.5,
                False,
            )
        )
        self.assertFalse(
            _accepts_cancellation(
                {**quiet_but_removing, "coverage_passthrough": 1.0},
                1_100.0,
                sr,
                0.5,
                True,
            )
        )

    def test_passthrough_spans_merge_when_contiguous(self) -> None:
        self.assertEqual(
            _merge_passthrough_spans([(0.0, 30.0), (30.0, 60.0), (90.0, 120.0)]),
            [(0.0, 60.0), (90.0, 120.0)],
        )


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"),
    "FFmpeg is required for the offset recovery integration tests.",
)
class OffsetRecoveryIntegrationTests(unittest.TestCase):
    sr = 8_000
    true_offset = 2.0
    matched = (4.0, 20.0)

    def run_pipeline(
        self,
        declared_offset: float,
        *,
        momentum: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with tempfile.TemporaryDirectory() as directory:
            mixture_path, reference_path, mixture, target = _write_drifting_fixture(
                Path(directory), self.sr, self.true_offset
            )
            output = Path(directory, "clean.wav")
            process_audio(
                mixture_path,
                reference_path,
                str(output),
                alignment_segments=[
                    AlignmentSegment(*self.matched, declared_offset, 0.9)
                ],
                chunk_sec=4.0,
                search_sec=0.25,
                strength=0.0,
                momentum=momentum,
                sr=self.sr,
                workers=2,
            )
            written, _ = sf.read(output, dtype="float32")
        return written, mixture, target

    def matched_slice(self, audio: np.ndarray) -> np.ndarray:
        start = int(round((self.matched[0] + 1.0) * self.sr))
        end = int(round((self.matched[1] - 1.0) * self.sr))
        return audio[start:end]

    def residual_ratio(self, written, mixture, target) -> float:
        """How much of the removable reference survives in the matched span."""
        stereo_target = np.column_stack([target, target])
        residual = self.matched_slice(written) - self.matched_slice(stereo_target)
        removable = self.matched_slice(mixture) - self.matched_slice(stereo_target)
        return float(np.sqrt(np.mean(residual**2) / np.mean(removable**2)))

    def assert_reference_removed(self, written, mixture, target) -> None:
        self.assertLess(self.residual_ratio(written, mixture, target), 0.25)

    def test_momentum_recovers_a_wrong_segment_offset(self) -> None:
        written, mixture, target = self.run_pipeline(
            self.true_offset + 0.8,
            momentum=True,
        )

        self.assert_reference_removed(written, mixture, target)

    def test_failed_offset_probes_fall_back_to_the_segment_prior(self) -> None:
        # First-pass reference decoding can fail even when a different,
        # native-rate window in the second pass is readable.
        with patch(
            "audio_overlap_removal.pipeline._decode_mono_low",
            side_effect=RuntimeError("simulated probe decode failure"),
        ), self.assertLogs("audio_overlap_removal.pipeline", level="WARNING"):
            written, mixture, target = self.run_pipeline(self.true_offset, momentum=True)
        self.assert_reference_removed(written, mixture, target)
        self.assertEqual(len(written), len(mixture))

    def test_widened_retry_recovers_without_momentum(self) -> None:
        written, mixture, target = self.run_pipeline(
            self.true_offset + 0.8,
            momentum=False,
        )

        self.assert_reference_removed(written, mixture, target)

    def test_output_range_writes_only_the_requested_span(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mixture_path, reference_path, mixture, target = _write_drifting_fixture(
                Path(directory), self.sr, self.true_offset
            )
            output = Path(directory, "clean.flac")
            result_path = Path(directory, "run-result.json")
            run_result = _RunResult(argv=None)
            process_audio(
                mixture_path,
                reference_path,
                str(output),
                alignment_segments=[
                    AlignmentSegment(*self.matched, self.true_offset, 0.9)
                ],
                chunk_sec=4.0,
                strength=0.0,
                output_start=self.matched[0],
                output_end=self.matched[1],
                sr=self.sr,
                workers=2,
                _result=run_result,
            )
            run_result.dump(result_path, "complete")
            written, _ = sf.read(output, dtype="float32")
            payload = json.loads(result_path.read_text(encoding="utf-8"))

        records = payload["chunks"]
        self.assertEqual(len(written), int(round(16.0 * self.sr)))
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["start_sec"], self.matched[0])
        self.assertEqual(records[-1]["end_sec"], self.matched[1])
        self.assertEqual({record["mode"] for record in records}, {"cancelled"})
        self.assertGreater(records[0]["control_reduction_db"], 1.0)
        self.assertEqual(payload["output"]["written_start_sec"], self.matched[0])
        self.assertEqual(payload["summary"]["chunks"]["cancelled"], 4)
        # Every cancelled chunk must say where in the reference it landed, and
        # the fixture puts that a known offset behind the mixture time.
        for record in records:
            self.assertEqual(record["segment"], 0)
            self.assertAlmostEqual(
                record["reference_start_sec"],
                record["start_sec"] - self.true_offset,
                delta=0.05,
            )

    def test_unrecoverable_offset_passes_through_the_whole_file(self) -> None:
        written, mixture, target = self.run_pipeline(
            self.true_offset + 8.0,
            momentum=True,
        )

        # No chunk may abort the run, and an unmatched chunk must reach the
        # output untouched rather than half-cancelled.
        self.assertEqual(len(written), len(mixture))
        self.assertGreater(self.residual_ratio(written, mixture, target), 0.99)
        np.testing.assert_allclose(written, mixture, atol=2e-6, rtol=0.0)


class ChunkSeamTests(unittest.TestCase):
    def test_cancelled_chunks_fade_into_each_other(self) -> None:
        """Two cancelled chunks meet through a fade, not a cut.

        The canceller is replaced by one that adds a different constant per
        chunk, so the seam between chunks is a known step; the writer must
        turn it into a linear ramp across the seam length.
        """
        sr = 8_000
        seconds = 6
        rng = np.random.default_rng(5)
        mixture = (0.05 * rng.standard_normal((seconds * sr, 2))).astype(np.float32)
        reference = (0.05 * rng.standard_normal((seconds * sr, 2))).astype(np.float32)
        levels: list[float] = []

        def fake_cancel(mixture_chunk, reference_search, sr_, *args, **kwargs):
            levels.append(0.01 * (len(levels) + 1))
            cleaned = 0.5 * (mixture_chunk[:, 0] + mixture_chunk[:, 1]) + levels[-1]
            return cleaned.astype(np.float32), {
                "alignment_score": 0.9,
                "aligned_start_samples": float(kwargs["predicted_start"]),
                "control_reduction_db": 6.0,
                "gain_p05": 0.5,
                "gain_median": 0.5,
                "gain_p95": 0.5,
                "side_corr_median": 0.5,
                "foreground_guard": 1.0,
                "side_residual_ratio": 0.5,
                "cleanup_output_ratio": 1.0,
            }

        with tempfile.TemporaryDirectory() as directory:
            mixture_path = Path(directory, "mixture.wav")
            reference_path = Path(directory, "reference.wav")
            output_path = Path(directory, "out.wav")
            sf.write(mixture_path, mixture[:, :1], sr, subtype="FLOAT")
            sf.write(reference_path, reference, sr, subtype="FLOAT")
            with patch("audio_overlap_removal.pipeline._cancel_chunk", fake_cancel):
                process_audio(
                    str(mixture_path),
                    str(reference_path),
                    str(output_path),
                    alignment_segments=[AlignmentSegment(0.0, float(seconds), 0.0, 0.9)],
                    chunk_sec=2.0,
                    momentum=False,
                    sr=sr,
                    workers=1,
                )
            written, _ = sf.read(output_path, dtype="float32")

        added = written - mixture[:, 0]
        self.assertEqual(len(levels), 3)
        # Inside a chunk the added constant is that chunk's own level.
        self.assertAlmostEqual(float(added[int(1.5 * sr)]), levels[0], places=5)
        self.assertAlmostEqual(float(added[int(3.5 * sr)]), levels[1], places=5)
        # Across the seam it ramps linearly over the fade length (100 ms).
        self.assertAlmostEqual(
            float(added[int(2.05 * sr)]), 0.5 * (levels[0] + levels[1]), delta=1e-3
        )
        self.assertAlmostEqual(float(added[int(2.15 * sr)]), levels[1], places=5)
        # No step anywhere inside the matched span, the segment edges included.
        self.assertLess(float(np.max(np.abs(np.diff(added)))), 1e-3)


class ChunkFailureTests(unittest.TestCase):
    def test_a_failing_chunk_passes_through_and_the_run_continues(self) -> None:
        sr = 8_000
        seconds = 6
        rng = np.random.default_rng(9)
        mixture = (0.05 * rng.standard_normal((seconds * sr, 2))).astype(np.float32)
        reference = (0.05 * rng.standard_normal((seconds * sr, 2))).astype(np.float32)
        calls: list[int] = []

        def failing_cancel(mixture_chunk, reference_search, sr_, *args, **kwargs):
            calls.append(len(calls))
            if len(calls) == 2:
                raise RuntimeError("ffmpeg failed with exit code 1: simulated")
            cleaned = 0.5 * (mixture_chunk[:, 0] + mixture_chunk[:, 1]) + 0.01
            return cleaned.astype(np.float32), {
                "alignment_score": 0.9,
                "aligned_start_samples": float(kwargs["predicted_start"]),
                "control_reduction_db": 6.0,
                "gain_p05": 0.5,
                "gain_median": 0.5,
                "gain_p95": 0.5,
                "side_corr_median": 0.5,
                "foreground_guard": 1.0,
                "side_residual_ratio": 0.5,
                "cleanup_output_ratio": 1.0,
            }

        with tempfile.TemporaryDirectory() as directory:
            mixture_path = Path(directory, "mixture.wav")
            reference_path = Path(directory, "reference.wav")
            output_path = Path(directory, "out.wav")
            sf.write(mixture_path, mixture[:, :1], sr, subtype="FLOAT")
            sf.write(reference_path, reference, sr, subtype="FLOAT")
            result = _RunResult(argv=None)
            with patch("audio_overlap_removal.pipeline._cancel_chunk", failing_cancel):
                process_audio(
                    str(mixture_path),
                    str(reference_path),
                    str(output_path),
                    alignment_segments=[AlignmentSegment(0.0, float(seconds), 0.0, 0.9)],
                    chunk_sec=2.0,
                    momentum=False,
                    sr=sr,
                    workers=1,
                    _result=result,
                )
            written, _ = sf.read(output_path, dtype="float32")
            result.dump(Path(directory, "result.json"), "complete")
            document = json.loads(Path(directory, "result.json").read_text("utf-8"))

        # The failing chunk (2-4 s) is the mixture, to 24-bit quantisation.
        np.testing.assert_allclose(
            written[int(2.1 * sr) : int(3.9 * sr)],
            mixture[int(2.1 * sr) : int(3.9 * sr), 0],
            atol=1e-6,
        )
        # Its neighbours were still cancelled.
        self.assertAlmostEqual(float(written[int(1.0 * sr)] - mixture[int(1.0 * sr), 0]), 0.01, places=5)
        self.assertAlmostEqual(float(written[int(5.0 * sr)] - mixture[int(5.0 * sr), 0]), 0.01, places=5)
        modes = [chunk["mode"] for chunk in document["chunks"]]
        self.assertEqual(modes, ["cancelled", "low-confidence", "cancelled"])
        self.assertEqual(document["chunks"][1]["error_passthrough"], 1.0)
        self.assertEqual(document["summary"]["passthrough_spans"], [[2.0, 4.0]])
        # Placeholder measurements of the failed chunk stay out of the summary.
        self.assertAlmostEqual(document["summary"]["alignment_score"]["min"], 0.9)
        self.assertTrue(any("passed through" in w for w in document["summary"]["warnings"]))


class DiagnosticOutputTests(unittest.TestCase):
    """The log and the result document, and where they land by default."""

    def tearDown(self) -> None:
        self._release_log_file()

    @staticmethod
    def _release_log_file() -> None:
        """Close the log handler so Windows can delete the temporary tree."""
        logger = logging.getLogger("audio_overlap_removal")
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        logger.addHandler(logging.NullHandler())

    def _parse(self, *arguments: str) -> argparse.Namespace:
        return _build_parser().parse_args(list(arguments))

    def _run_with_mocks(self, args: argparse.Namespace) -> None:
        segment = AlignmentSegment(0.0, 10.0, 1.0, 0.9)
        with (
            patch("audio_overlap_removal.cli.scan_reference", return_value=[segment]),
            patch(
                "audio_overlap_removal.cli.process_audio",
                side_effect=_report_written_range,
            ),
            patch("audio_overlap_removal.cli._audio_start_delay", return_value=0.0),
            patch("audio_overlap_removal.result._probe_media_info") as probe,
        ):
            probe.side_effect = lambda path, media_id: {
                "media_id": media_id,
                "path": path,
                "duration_sec": 10.0,
                "sample_rate": 48_000,
                "channels": 2,
                "size_bytes": 1,
            }
            try:
                _run_cli(args)
            finally:
                self._release_log_file()

    def test_companion_files_default_beside_the_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "clean.flac")
            self._run_with_mocks(
                self._parse("mixture.wav", "reference.wav", str(output))
            )

            self.assertTrue(Path(directory, "clean-log.txt").is_file())
            self.assertTrue(Path(directory, "clean-result.json").is_file())
            self.assertTrue(Path(directory, "clean-segments.json").is_file())
            self.assertTrue(Path(directory, "clean-timemap.json").is_file())
            # Subtitles are retimed only when given.
            self.assertFalse(Path(directory, "clean-subtitle.srt").exists())

    def test_scan_only_names_companions_after_the_mixture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mixture = Path(directory, "podcast.webm")
            self._run_with_mocks(
                self._parse(str(mixture), "reference.wav", "--scan-only")
            )

            result_path = Path(directory, "podcast-result.json")
            self.assertTrue(result_path.is_file())
            self.assertTrue(Path(directory, "podcast-segments.json").is_file())
            self.assertTrue(Path(directory, "podcast-timemap.json").is_file())
            payload = json.loads(result_path.read_text(encoding="utf-8"))

        # Nothing was cancelled, so the document must say so rather than
        # describing an output that does not exist.
        self.assertEqual(payload["status"], "scan-only")
        self.assertIsNone(payload["output"])
        self.assertEqual(payload["chunks"], [])
        self.assertEqual(len(payload["segments"]), 1)

    def test_each_companion_file_can_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "clean.flac")
            self._run_with_mocks(
                self._parse(
                    "mixture.wav",
                    "reference.wav",
                    str(output),
                    "--no-log",
                    "--no-result",
                    "--no-segments-out",
                    "--no-timemap",
                )
            )

            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_loaded_segments_are_not_written_back_out(self) -> None:
        segment = AlignmentSegment(0.0, 10.0, 1.0, 0.9)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "seg.json")
            source.write_text(json.dumps([_segment_to_dict(segment)]), encoding="utf-8")
            output = Path(directory, "clean.flac")
            self._run_with_mocks(
                self._parse(
                    "mixture.wav",
                    "reference.wav",
                    str(output),
                    "--segments",
                    str(source),
                    "--no-log",
                    "--no-result",
                )
            )
            self.assertFalse(Path(directory, "clean-segments.json").exists())

            # An explicit path still writes, even when the segments were read.
            explicit = Path(directory, "copy.json")
            self._run_with_mocks(
                self._parse(
                    "mixture.wav",
                    "reference.wav",
                    str(output),
                    "--segments",
                    str(source),
                    "--segments-out",
                    str(explicit),
                    "--no-log",
                    "--no-result",
                )
            )
            self.assertTrue(explicit.is_file())

    def test_quiet_console_does_not_silence_the_log_file(self) -> None:
        segment = AlignmentSegment(0.0, 10.0, 1.0, 0.9)

        def noisy(*_args: object, **_kwargs: object) -> None:
            logger = logging.getLogger("audio_overlap_removal.pipeline")
            logger.debug("chunk detail")
            logger.warning("visible warning")

        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory, "run.log")
            args = self._parse(
                "mixture.wav",
                "reference.wav",
                str(Path(directory, "clean.flac")),
                "--log",
                str(log_path),
                "--log-level",
                "debug",
                "--quiet",
                "--no-result",
                "--no-segments-out",
                "--no-timemap",
            )
            stream = io.StringIO()
            with (
                patch(
                    "audio_overlap_removal.cli.scan_reference", return_value=[segment]
                ),
                patch("audio_overlap_removal.cli.process_audio", side_effect=noisy),
                contextlib.redirect_stderr(stream),
            ):
                try:
                    _run_cli(args)
                finally:
                    self._release_log_file()
            written = log_path.read_text(encoding="utf-8")

        console = stream.getvalue()
        # --quiet is about the console alone: the file still gets everything.
        self.assertIn("visible warning", console)
        self.assertNotIn("chunk detail", console)
        self.assertIn("DEBUG", written)
        self.assertIn("chunk detail", written)

    def test_library_use_emits_nothing_without_a_handler(self) -> None:
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            logging.getLogger("audio_overlap_removal.pipeline").warning("unheard")

        self.assertEqual(stream.getvalue(), "")

    def test_result_is_written_after_a_failure(self) -> None:
        segment = AlignmentSegment(0.0, 10.0, 1.0, 0.9)
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory, "clean-result.json")
            args = self._parse(
                "mixture.wav",
                "reference.wav",
                str(Path(directory, "clean.flac")),
                "--no-log",
                "--no-segments-out",
                "--no-timemap",
            )
            with (
                patch(
                    "audio_overlap_removal.cli.scan_reference", return_value=[segment]
                ),
                patch(
                    "audio_overlap_removal.cli.process_audio",
                    side_effect=RuntimeError("decode died"),
                ),
                patch("audio_overlap_removal.result._probe_media_info") as probe,
            ):
                probe.side_effect = lambda path, media_id: {"media_id": media_id}
                with self.assertRaisesRegex(RuntimeError, "decode died"):
                    _run_cli(args)

            payload = json.loads(result_path.read_text(encoding="utf-8"))

        # A long run that died partway is exactly when the record matters.
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(len(payload["segments"]), 1)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "FFmpeg is required for the short-reference result test.",
    )
    def test_chunks_without_a_real_alignment_report_no_reference_time(self) -> None:
        sr = 8_000
        rng = np.random.default_rng(5)
        # A segment that claims more reference than the reference holds: the
        # tail chunks cannot be aligned, and must not report a timestamp
        # derived from the placeholder diagnostics.
        mixture_audio = (0.1 * rng.standard_normal(int(20.0 * sr))).astype(np.float32)
        reference_audio = mixture_audio[: int(5.0 * sr)].copy()

        with tempfile.TemporaryDirectory() as directory:
            mixture = Path(directory, "mixture.wav")
            reference = Path(directory, "reference.wav")
            sf.write(mixture, mixture_audio, sr)
            sf.write(reference, reference_audio, sr)
            run_result = _RunResult(argv=None)
            process_audio(
                str(mixture),
                str(reference),
                str(Path(directory, "clean.wav")),
                alignment_segments=[AlignmentSegment(0.0, 20.0, 0.0, 0.9)],
                chunk_sec=5.0,
                sr=sr,
                workers=1,
                _result=run_result,
            )
            result_path = Path(directory, "result.json")
            run_result.dump(result_path, "complete")
            payload = json.loads(result_path.read_text(encoding="utf-8"))

        modes = {chunk["mode"] for chunk in payload["chunks"]}
        self.assertNotEqual(modes, {"cancelled"}, "fixture never ran short")
        for chunk in payload["chunks"]:
            if chunk["mode"] == "cancelled":
                self.assertIsNotNone(chunk["reference_start_sec"])
            else:
                self.assertIsNone(chunk["reference_start_sec"])
        # The run must still cover the whole mixture.
        self.assertEqual(payload["summary"]["seconds"]["total"], 20.0)

    def test_anchor_residual_measures_departure_from_the_linear_model(self) -> None:
        # A curved trajectory: interpolating the anchors would report zero.
        times = tuple(float(index) for index in range(9))
        offsets = tuple(1.0 + 0.01 * (time - 4.0) ** 2 for time in times)
        segment = AlignmentSegment(
            0.0,
            8.0,
            1.0,
            0.9,
            anchor_times=times,
            anchor_offsets=offsets,
            anchor_scores=tuple(0.8 for _ in times),
        )

        report = _anchor_report(segment, "summary")

        self.assertGreater(report["residual_sec"]["rms"], 0.0)
        self.assertGreater(float(np.max(np.abs(_linear_residuals(segment)))), 0.0)

    def test_anchor_tiers_control_what_is_kept(self) -> None:
        times = tuple(float(index) for index in range(30))
        segment = AlignmentSegment(
            0.0,
            30.0,
            1.0,
            0.9,
            anchor_times=times,
            anchor_offsets=tuple(1.0 for _ in times),
            anchor_scores=tuple(0.5 + 0.01 * index for index in range(30)),
        )

        self.assertEqual(_anchor_report(segment, "none"), {"count": 30})
        summary = _anchor_report(segment, "summary")
        self.assertNotIn("times", summary)
        self.assertEqual(len(summary["weakest"]), 10)
        # The weakest are the lowest-scoring anchors, not the first ten.
        self.assertEqual(
            [entry["score"] for entry in summary["weakest"]],
            sorted(segment.anchor_scores)[:10],
        )
        full = _anchor_report(segment, "full")
        self.assertEqual(len(full["times"]), 30)
        self.assertEqual(len(full["scores"]), 30)


_HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
# Boundaries are found on the scan's step grid, and a segment's end sits one
# query past its last anchor, so neither is sharper than that step. Entries
# this close to a true boundary are not judged; the 2 s the design names is
# the floor when a scan step is finer.
_SCAN_STEP_SEC = inspect.signature(discover_alignment_segments).parameters[
    "local_step_sec"
].default
_BOUNDARY_MARGIN_SEC = max(2.0, 2.0 * _SCAN_STEP_SEC)


def _textured_noise(rng: np.random.Generator, seconds: float, sr: int) -> np.ndarray:
    """Noise with a slow envelope, so every stretch of it is unique."""
    frames = int(round(seconds * sr))
    tone = scipy.signal.lfilter([1.0], [1.0, -0.85], rng.standard_normal(frames))
    envelope = scipy.ndimage.gaussian_filter1d(
        np.abs(rng.standard_normal(frames)), 0.05 * sr
    )
    return (tone * envelope).astype(np.float32)


def _write_playback_fixture(
    directory: Path,
    sections: tuple[tuple[float, float, float], ...],
    *,
    sr: int = 8_000,
    reference_sec: float = 240.0,
    mixture_sec: float = 230.0,
    rate: float = 1.0,
) -> tuple[str, str]:
    """A mixture that plays reference spans ``(mixture_start, mixture_end,
    reference_start)`` over unrelated foreground noise, ``rate`` reference
    seconds per mixture second."""
    rng = np.random.default_rng(7)
    reference = _textured_noise(rng, reference_sec, sr)
    reference *= 0.1 / np.std(reference)
    mixture = _textured_noise(rng, mixture_sec, sr)
    mixture *= 0.02 / np.std(mixture)
    for mixture_start, mixture_end, reference_start in sections:
        first = int(round(mixture_start * sr))
        last = int(round(mixture_end * sr))
        positions = reference_start * sr + rate * np.arange(last - first)
        mixture[first:last] += 0.8 * np.interp(
            positions, np.arange(len(reference)), reference
        ).astype(np.float32)
    mixture_path = Path(directory, "mixture.wav")
    reference_path = Path(directory, "reference.wav")
    sf.write(mixture_path, mixture, sr, subtype="FLOAT")
    sf.write(reference_path, reference, sr, subtype="FLOAT")
    return str(mixture_path), str(reference_path)


def _read_srt(path: Path) -> list[tuple[float, float, str]]:
    return _parse_srt(path.read_text(encoding="utf-8"))


class TimeMapContractTests(unittest.TestCase):
    """The time map's shape, without decoding any media."""

    def test_segment_is_cut_to_the_written_range_with_interpolated_ends(self) -> None:
        segment = AlignmentSegment(
            100.0,
            200.0,
            50.0,
            0.8,
            anchor_times=(100.0, 140.0, 180.0, 200.0),
            anchor_offsets=(50.0, 50.2, 50.6, 50.6),
        )
        processed = _ProcessedOutput(written_start=120.0, written_end=190.0)
        timemap = _build_timemap([segment], reference_delay=0.0, processed=processed)

        self.assertEqual(timemap.axis, "output")
        self.assertEqual(timemap.origin_in_mixture, 120.0)
        (mapped,) = timemap.segments
        # Output seconds, never negative, and both cut ends sit on the
        # trajectory the processing used rather than on a constant.
        self.assertAlmostEqual(mapped.axis[0], 0.0)
        self.assertAlmostEqual(mapped.axis[-1], 70.0)
        self.assertAlmostEqual(mapped.reference[0], 120.0 - segment.offset_at(120.0))
        self.assertAlmostEqual(mapped.reference[-1], 190.0 - segment.offset_at(190.0))

    def test_segment_outside_the_written_range_is_left_out(self) -> None:
        segments = [
            AlignmentSegment(0.0, 50.0, 10.0, 0.9),
            AlignmentSegment(60.0, 90.0, 10.0, 0.9),
        ]
        processed = _ProcessedOutput(written_start=55.0, written_end=100.0)
        timemap = _build_timemap(segments, reference_delay=0.0, processed=processed)

        self.assertEqual(len(timemap.segments), 1)
        self.assertAlmostEqual(timemap.segments[0].axis[0], 5.0)

    def test_segment_without_anchors_has_two_knots(self) -> None:
        segment = AlignmentSegment(10.0, 70.0, 5.0, 0.9, offset_slope=0.001)
        timemap = _build_timemap([segment], reference_delay=0.0, processed=None)

        (mapped,) = timemap.segments
        np.testing.assert_allclose(mapped.axis, [10.0, 70.0])
        np.testing.assert_allclose(
            mapped.reference,
            [10.0 - segment.offset_at(10.0), 70.0 - segment.offset_at(70.0)],
        )

    def test_jittered_anchors_become_monotone_and_stay_on_the_truth(self) -> None:
        rng = np.random.default_rng(3)
        times = np.arange(0.0, 60.0, 0.002)
        # Speed 1.0004 plus measurement jitter larger than the anchor
        # spacing, so the reference time steps backwards again and again.
        true_offsets = 20.0 - 0.0004 * times
        offsets = true_offsets + rng.uniform(-0.002, 0.002, len(times))
        segment = AlignmentSegment(
            0.0,
            60.0,
            20.0,
            0.9,
            anchor_times=tuple(times),
            anchor_offsets=tuple(offsets),
        )
        reference_steps = np.diff(times - offsets)
        self.assertTrue(np.any(reference_steps <= 0.0))

        (mapped,) = _build_timemap(
            [segment], reference_delay=0.0, processed=None
        ).segments

        self.assertTrue(np.all(np.diff(mapped.axis) > 0.0))
        self.assertTrue(np.all(np.diff(mapped.reference) > 0.0))
        # Decimated well below one knot per anchor.
        self.assertLess(len(mapped.axis), len(times) // 10)
        probe = np.linspace(0.0, 60.0, 2_001)
        truth = probe - (20.0 - 0.0004 * probe)
        mapped_reference = np.interp(probe, mapped.axis, mapped.reference)
        self.assertLess(np.max(np.abs(mapped_reference - truth)), 0.005)

    def test_end_knot_survives_a_backward_step_at_the_end(self) -> None:
        # The last anchor's offset jumps so its reference time steps back:
        # the end knot still pins the segment's end, replacing the interior
        # knot it would duplicate after the running maximum.
        axis, reference = _monotone_knots(
            np.array([0.0, 10.0, 20.0, 30.0]), np.array([5.0, 15.0, 25.0, 24.0])
        )
        np.testing.assert_allclose(axis, [0.0, 10.0, 30.0])
        np.testing.assert_allclose(reference, [5.0, 15.0, 25.0])

    def test_segment_that_never_advances_is_left_out_with_a_warning(self) -> None:
        # Offset grows one-for-one with the mixture: the reference time never
        # moves, so the map could not be inverted.
        stuck = AlignmentSegment(
            10.0,
            40.0,
            0.0,
            0.9,
            anchor_times=(10.0, 20.0, 30.0, 40.0),
            anchor_offsets=(0.0, 10.0, 20.0, 30.0),
        )
        healthy = AlignmentSegment(50.0, 80.0, 5.0, 0.9)
        with self.assertLogs("audio_overlap_removal._timemap", "WARNING") as logs:
            timemap = _build_timemap(
                [stuck, healthy], reference_delay=0.0, processed=None
            )

        self.assertEqual(len(timemap.segments), 1)
        self.assertAlmostEqual(timemap.segments[0].axis[0], 50.0)
        self.assertIn("never advances", logs.output[0])

    def test_reference_delay_moves_the_reference_column_only(self) -> None:
        segment = AlignmentSegment(10.0, 70.0, 5.0, 0.9)
        plain = _build_timemap([segment], reference_delay=0.0, processed=None)
        delayed = _build_timemap([segment], reference_delay=0.5, processed=None)

        np.testing.assert_allclose(
            delayed.segments[0].reference, plain.segments[0].reference + 0.5
        )
        np.testing.assert_allclose(delayed.segments[0].axis, plain.segments[0].axis)

    def test_cancelled_spans_are_merged_per_segment_on_the_axis(self) -> None:
        segments = [
            AlignmentSegment(100.0, 160.0, 10.0, 0.9),
            AlignmentSegment(160.0, 220.0, 30.0, 0.9),
        ]
        processed = _ProcessedOutput(
            written_start=100.0,
            written_end=220.0,
            cancelled=[
                (100.0, 130.0),
                (130.0, 160.0),
                (160.0, 190.0),
                # 190-220 was low-confidence, so it is not listed.
            ],
        )
        timemap = _build_timemap(segments, reference_delay=0.0, processed=processed)

        # The first segment's two chunks read as one span; the touching
        # chunk of the next segment stays with its own segment.
        self.assertEqual(timemap.segments[0].cancelled, ((0.0, 60.0),))
        self.assertEqual(timemap.segments[1].cancelled, ((60.0, 90.0),))
        payload = timemap.to_payload()
        self.assertEqual(payload["schema"], "audio-overlap-removal/timemap@1")
        self.assertEqual(payload["segments"][0]["cancelled"], [[0.0, 60.0]])
        self.assertEqual(
            set(payload["segments"][0]["knots"]), {"axis", "reference"}
        )

    def test_scan_only_map_is_on_the_mixture_without_cancelled_spans(self) -> None:
        segment = AlignmentSegment(10.0, 70.0, 5.0, 0.9)
        payload = _build_timemap(
            [segment], reference_delay=0.0, processed=None
        ).to_payload()

        self.assertEqual(payload["axis"], "mixture")
        self.assertEqual(payload["origin_in_mixture"], 0.0)
        self.assertNotIn("cancelled", payload["segments"][0])


class SubtitleRetimeContractTests(unittest.TestCase):
    """Cue placement against a hand-made time map."""

    @staticmethod
    def _timemap(*segments: tuple[tuple[float, ...], tuple[float, ...]]) -> _TimeMap:
        return _TimeMap(
            axis="output",
            origin_in_mixture=0.0,
            segments=tuple(
                _MappedSegment(
                    median_score=0.9,
                    axis=np.asarray(axis, dtype=np.float64),
                    reference=np.asarray(reference, dtype=np.float64),
                    cancelled=(),
                )
                for axis, reference in segments
            ),
        )

    def test_cue_follows_its_start_segment_and_is_cut_at_its_end(self) -> None:
        timemap = self._timemap(((0.0, 100.0), (50.0, 150.0)))
        cues = [
            _Cue(40.0, 55.0, "starts before the segment"),
            _Cue(60.0, 62.0, "inside"),
            _Cue(148.0, 155.0, "runs past the end"),
            _Cue(150.0, 152.0, "starts at the end"),
        ]
        placed, unplaced = _retime_cues(cues, timemap)

        self.assertEqual(
            [(cue.start, cue.end, cue.text) for cue in placed],
            [(10.0, 12.0, "inside"), (98.0, 100.0, "runs past the end")],
        )
        self.assertEqual(unplaced, 2)

    def test_replayed_reference_yields_the_cue_in_each_segment_in_order(self) -> None:
        timemap = self._timemap(
            ((200.0, 260.0), (30.0, 90.0)),
            ((0.0, 100.0), (0.0, 100.0)),
        )
        placed, _ = _retime_cues([_Cue(40.0, 41.0, "again")], timemap)

        self.assertEqual([cue.start for cue in placed], [40.0, 210.0])

    def test_speed_change_stretches_the_cue(self) -> None:
        timemap = self._timemap(((0.0, 100.0), (0.0, 110.0)))
        (cue,), _ = _retime_cues([_Cue(11.0, 22.0, "slow")], timemap)

        self.assertAlmostEqual(cue.start, 10.0)
        self.assertAlmostEqual(cue.end, 20.0)

    def test_srt_is_numbered_and_millisecond_timed(self) -> None:
        text = _format_srt([_Cue(3661.2346, 3662.0, "a\nb")])
        self.assertEqual(text, "1\n01:01:01,235 --> 01:01:02,000\na\nb\n\n")

    def test_srt_reader_keeps_blank_lines_inside_a_cue(self) -> None:
        cues = _parse_srt(
            "1\n00:00:01,000 --> 00:00:02,000\nfirst\n\nstill first\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nsecond\n"
        )
        self.assertEqual(
            [text.strip() for _, _, text in cues],
            ["first\n\nstill first", "second"],
        )


@unittest.skipUnless(_HAS_FFMPEG, "FFmpeg is required to convert subtitles.")
class SubtitleReadingTests(unittest.TestCase):
    """What survives FFmpeg's conversion, matched to finesub's own reader."""

    def _load(self, name: str, content: bytes, **kwargs: str) -> list[_Cue]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, name)
            path.write_bytes(content)
            return _load_subtitles(str(path), **kwargs)

    def test_srt_keeps_its_tags_and_drops_blank_cues(self) -> None:
        cues = self._load(
            "in.srt",
            (
                "1\r\n00:00:01,000 --> 00:00:02,500\r\n<i>Hello</i> {\\an8}x\r\n\r\n"
                "2\r\n00:00:03,000 --> 00:00:04,000\r\n \r\n\r\n"
                "3\r\n00:00:05,000 --> 00:00:06,000\r\n二行目\r\n"
            ).encode("utf-8"),
        )
        self.assertEqual(
            [(cue.start, cue.end, cue.text) for cue in cues],
            [(1.0, 2.5, "<i>Hello</i> {\\an8}x"), (5.0, 6.0, "二行目")],
        )

    def test_ass_loses_overrides_and_styles_keeps_line_breaks(self) -> None:
        ass = "\n".join(
            [
                "[Script Info]",
                "ScriptType: v4.00+",
                "",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding",
                "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,"
                "&H00000000,0,1,0,0,100,100,0,0,1,2,2,2,10,10,10,1",
                "",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
                "MarginV, Effect, Text",
                "Dialogue: 0,0:00:01.00,0:00:02.50,Default,Bob,0,0,0,,"
                "{\\i1}Hi{\\i0} there\\Nline two",
                "Comment: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,not shown",
                "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,"
                "{\\fad(200,200)\\pos(10,10)}moved",
                # FFmpeg writes the alignment as SRT's {\an8}, and \N\N as an
                # empty line that would end the cue for an SRT reader.
                "Dialogue: 0,0:00:07.00,0:00:08.00,Default,,0,0,0,,"
                "{\\an8}top\\N\\Nafter a blank",
                "",
            ]
        )
        cues = self._load("in.ass", ass.encode("utf-8"))
        self.assertEqual(
            [(cue.start, cue.end, cue.text) for cue in cues],
            [
                (1.0, 2.5, "Hi there\nline two"),
                (5.0, 6.0, "moved"),
                (7.0, 8.0, "top\nafter a blank"),
            ],
        )
        for cue in cues:
            self.assertNotIn("\n\n", cue.text)

    def test_vtt_loses_its_markup(self) -> None:
        cues = self._load(
            "in.vtt",
            (
                "WEBVTT\n\n00:01.000 --> 00:02.500 align:start\n"
                "<v Bob>Hello <c.yellow>there</c> <i>it</i>\n"
            ).encode("utf-8"),
        )
        self.assertEqual([cue.text for cue in cues], ["Hello there it"])

    def test_byte_order_marks_are_honoured(self) -> None:
        body = "1\r\n00:00:01,000 --> 00:00:02,000\r\n你好\r\n"
        for encoding in ("utf-8-sig", "utf-16"):
            with self.subTest(encoding=encoding):
                cues = self._load("bom.srt", body.encode(encoding))
                self.assertEqual([cue.text for cue in cues], ["你好"])

    def test_legacy_encoding_fails_until_named(self) -> None:
        body = "".join(
            f"{index}\r\n00:00:{index:02d},000 --> 00:00:{index:02d},500\r\n"
            f"{text}\r\n\r\n"
            for index, text in enumerate(["ok", "ok", "你好"], start=1)
        ).encode("gbk")
        # One bad cue among good ones: FFmpeg alone would drop it and succeed.
        with self.assertRaisesRegex(ValueError, "--subtitle-charenc"):
            self._load("legacy.srt", body)
        cues = self._load("legacy.srt", body, charenc="GBK")
        self.assertEqual([cue.text for cue in cues], ["ok", "ok", "你好"])

    def test_wrong_encoding_fails_instead_of_dropping_cues(self) -> None:
        # 镕 is in GBK but not in GB2312: FFmpeg cannot recode that one cue,
        # drops it and still exits 0.
        body = "".join(
            f"{index}\r\n00:00:{index:02d},000 --> 00:00:{index:02d},500\r\n"
            f"{text}\r\n\r\n"
            for index, text in enumerate(["你好", "镕铁"], start=1)
        ).encode("gbk")
        with self.assertRaisesRegex(ValueError, "cannot be read as GB2312"):
            self._load("legacy.srt", body, charenc="GB2312")

    def test_subtitle_stream_inside_a_media_file_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory, "audio.wav")
            sf.write(audio, np.zeros(16_000, dtype=np.float32), 8_000)
            subtitle = Path(directory, "in.srt")
            subtitle.write_text(
                "1\n00:00:00,500 --> 00:00:01,500\nembedded\n", encoding="utf-8"
            )
            media = Path(directory, "movie.mkv")
            _run_media_command(
                [
                    _tool("ffmpeg"),
                    "-v",
                    "error",
                    "-i",
                    str(audio),
                    "-i",
                    str(subtitle),
                    "-map",
                    "0:a",
                    "-map",
                    "1:s",
                    "-c:a",
                    "flac",
                    "-c:s",
                    "srt",
                    str(media),
                ]
            )
            cues = _load_subtitles(str(media))

        self.assertEqual([(cue.start, cue.end, cue.text) for cue in cues],
                         [(0.5, 1.5, "embedded")])

    def test_image_subtitles_are_refused(self) -> None:
        probe = json.dumps({"streams": [{"codec_name": "hdmv_pgs_subtitle"}]})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "audio_overlap_removal.media._run_media_command",
                return_value=argparse.Namespace(stdout=probe),
            ),
        ):
            path = Path(directory, "movie.mkv")
            path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "only text subtitles"):
                _load_subtitles(str(path))

    def test_media_without_subtitles_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "plain.wav")
            sf.write(path, np.zeros(800, dtype=np.float32), 8_000)
            with self.assertRaisesRegex(ValueError, "No subtitle stream"):
                _load_subtitles(str(path))


class TimeOutputLifecycleTests(unittest.TestCase):
    """When the CLI writes the time map and the retimed subtitles."""

    def tearDown(self) -> None:
        DiagnosticOutputTests._release_log_file()

    def _run(
        self, directory: str, *extra: str, process_effect: object = None
    ) -> None:
        subtitle = Path(directory, "ref.srt")
        subtitle.write_text(
            "1\n00:00:10,000 --> 00:00:11,000\ninside\n\n"
            "2\n00:00:40,000 --> 00:00:41,000\noutside\n",
            encoding="utf-8",
        )
        args = _build_parser().parse_args(
            [
                "mixture.wav",
                "reference.wav",
                *extra,
                "--subtitle",
                str(subtitle),
                "--no-log",
                "--no-segments-out",
            ]
        )
        segment = AlignmentSegment(10.0, 30.0, 5.0, 0.9)
        cues = [_Cue(10.0, 11.0, "inside"), _Cue(40.0, 41.0, "outside")]
        with (
            patch("audio_overlap_removal.cli.scan_reference", return_value=[segment]),
            patch(
                "audio_overlap_removal.cli.process_audio",
                side_effect=process_effect,
            ),
            patch("audio_overlap_removal.cli._audio_start_delay", return_value=0.0),
            patch("audio_overlap_removal.cli._load_subtitles", return_value=cues),
            patch(
                "audio_overlap_removal.result._probe_media_info",
                side_effect=lambda path, media_id: {"media_id": media_id},
            ),
        ):
            try:
                _run_cli(args)
            finally:
                DiagnosticOutputTests._release_log_file()

    def test_failed_and_interrupted_runs_write_neither(self) -> None:
        for error in (RuntimeError("decode died"), KeyboardInterrupt()):
            with (
                self.subTest(error=type(error).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                output = Path(directory, "clean.flac")
                with self.assertRaises(type(error)):
                    self._run(directory, str(output), process_effect=error)

                self.assertFalse(Path(directory, "clean-timemap.json").exists())
                self.assertFalse(Path(directory, "clean-subtitle.srt").exists())
                result = json.loads(
                    Path(directory, "clean-result.json").read_text(encoding="utf-8")
                )
                self.assertIn(result["status"], ("failed", "interrupted"))

    def test_complete_run_writes_both_on_the_output_axis(self) -> None:
        def process(*_args: object, **kwargs: object) -> None:
            processed = kwargs["_processed"]
            processed.written_start = 8.0
            processed.written_end = 40.0
            processed.cancelled.extend([(10.0, 20.0), (20.0, 30.0)])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "clean.flac")
            # The cancelled spans do not depend on the run result.
            self._run(directory, str(output), "--no-result", process_effect=process)

            payload = json.loads(
                Path(directory, "clean-timemap.json").read_text(encoding="utf-8")
            )
            subtitles = _read_srt(Path(directory, "clean-subtitle.srt"))

        self.assertEqual(payload["axis"], "output")
        self.assertEqual(payload["origin_in_mixture"], 8.0)
        self.assertEqual(payload["segments"][0]["cancelled"], [[2.0, 22.0]])
        # Reference 10 s plays at mixture 15 s, output 7 s; reference 40 s is
        # beyond the segment's reference span (5-25 s).
        self.assertEqual(subtitles, [(7.0, 8.0, "inside")])

    def test_unreadable_subtitles_fail_before_the_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = _build_parser().parse_args(
                [
                    "mixture.wav",
                    "reference.wav",
                    str(Path(directory, "clean.flac")),
                    "--subtitle",
                    "bad.srt",
                    "--no-log",
                    "--no-result",
                ]
            )
            with (
                patch("audio_overlap_removal.cli.scan_reference") as scan,
                patch(
                    "audio_overlap_removal.cli._load_subtitles",
                    side_effect=ValueError("not UTF-8"),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "not UTF-8"):
                    _run_cli(args)
        scan.assert_not_called()

    def test_segments_from_a_file_still_get_both(self) -> None:
        def process(*_args: object, **kwargs: object) -> None:
            processed = kwargs["_processed"]
            processed.written_start = 0.0
            processed.written_end = 40.0

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "seg.json")
            source.write_text(
                json.dumps([_segment_to_dict(AlignmentSegment(10.0, 30.0, 5.0, 0.9))]),
                encoding="utf-8",
            )
            output = Path(directory, "clean.flac")
            self._run(
                directory,
                str(output),
                "--segments",
                str(source),
                "--no-result",
                process_effect=process,
            )
            self.assertTrue(Path(directory, "clean-timemap.json").is_file())
            subtitles = _read_srt(Path(directory, "clean-subtitle.srt"))

        self.assertEqual(subtitles, [(15.0, 16.0, "inside")])

    def test_scan_only_writes_both_on_the_mixture_axis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mixture = Path(directory, "mixture.wav")
            args = _build_parser().parse_args(
                [
                    str(mixture),
                    "reference.wav",
                    "--scan-only",
                    "--output-start",
                    "12",
                    "--no-log",
                    "--no-result",
                    "--no-segments-out",
                    "--subtitle",
                    "ref.srt",
                ]
            )
            segment = AlignmentSegment(10.0, 30.0, 5.0, 0.9)
            with (
                patch(
                    "audio_overlap_removal.cli.scan_reference", return_value=[segment]
                ),
                patch("audio_overlap_removal.cli._audio_start_delay", return_value=0.0),
                patch(
                    "audio_overlap_removal.cli._load_subtitles",
                    return_value=[_Cue(6.0, 7.0, "early"), _Cue(30.0, 31.0, "late")],
                ),
            ):
                try:
                    _run_cli(args)
                finally:
                    DiagnosticOutputTests._release_log_file()
            payload = json.loads(
                Path(directory, "mixture-timemap.json").read_text(encoding="utf-8")
            )
            subtitles = _read_srt(Path(directory, "mixture-subtitle.srt"))

        self.assertEqual(payload["axis"], "mixture")
        self.assertNotIn("cancelled", payload["segments"][0])
        # --output-start does not apply to a scan: the cue before 12 s stays.
        self.assertEqual(subtitles, [(11.0, 12.0, "early")])

    def test_subtitle_options_need_a_subtitle(self) -> None:
        for option in (("--subtitle-out", "x.srt"), ("--subtitle-charenc", "GBK")):
            with self.subTest(option=option[0]):
                args = _build_parser().parse_args(
                    ["mixture.wav", "reference.wav", "out.flac", *option]
                )
                with self.assertRaisesRegex(ValueError, "need --subtitle"):
                    _run_cli(args)

    @unittest.skipUnless(_HAS_FFMPEG, "FFmpeg is required for processing.")
    def test_processing_reports_what_it_cancelled_and_wrote(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mixture_path, reference_path, _, _ = _write_drifting_fixture(
                Path(directory), 8_000, 2.0
            )
            # The second segment's offset is 7 s wrong, beyond what momentum
            # and the widened retry search, so its chunks pass through.
            source = Path(directory, "seg.json")
            source.write_text(
                json.dumps(
                    [
                        _segment_to_dict(AlignmentSegment(4.0, 12.0, 2.0, 0.9)),
                        _segment_to_dict(AlignmentSegment(12.0, 20.0, 9.0, 0.4)),
                    ]
                ),
                encoding="utf-8",
            )
            subtitle = Path(directory, "ref.srt")
            subtitle.write_text(
                "1\n00:00:06,000 --> 00:00:07,000\ncue\n", encoding="utf-8"
            )
            args = _build_parser().parse_args(
                [
                    mixture_path,
                    reference_path,
                    str(Path(directory, "clean.wav")),
                    "--segments",
                    str(source),
                    "--chunk",
                    "4",
                    "--sample-rate",
                    "8000",
                    "--workers",
                    "2",
                    "--output-start",
                    "2",
                    "--output-end",
                    "23",
                    "--subtitle",
                    str(subtitle),
                    "--no-log",
                    "--no-result",
                ]
            )
            try:
                _run_cli(args)
            finally:
                DiagnosticOutputTests._release_log_file()
            payload = json.loads(
                Path(directory, "clean-timemap.json").read_text(encoding="utf-8")
            )
            subtitles = _read_srt(Path(directory, "clean-subtitle.srt"))

        self.assertEqual(payload["axis"], "output")
        self.assertEqual(payload["origin_in_mixture"], 2.0)
        self.assertEqual(
            [segment["cancelled"] for segment in payload["segments"]],
            [[[2.0, 10.0]], []],
        )
        # Reference 6 s: mixture 8 s in the first segment, and mixture 15 s
        # in the second, whose (wrong) offset the map reports as declared.
        self.assertEqual(
            subtitles, [(6.0, 7.0, "cue"), (13.0, 14.0, "cue")]
        )


@unittest.skipUnless(_HAS_FFMPEG, "FFmpeg is required for the scan.")
class SubtitleRetimeIntegrationTests(unittest.TestCase):
    """Scan synthetic playback and check retimed cues against the truth."""

    # (mixture_start, mixture_end, reference_start): a known offset, a pause
    # (80-95 s plays nothing), the playback resuming, and a replay of an
    # earlier stretch.
    sections = (
        (20.0, 80.0, 10.0),
        (95.0, 155.0, 70.0),
        (175.0, 215.0, 30.0),
    )

    def _truth(self, reference_time: float) -> list[tuple[float, float, float]]:
        """Each placement of a reference time as (mixture, section end, ref end)."""
        return [
            (
                mixture_start + reference_time - reference_start,
                mixture_end,
                reference_start + mixture_end - mixture_start,
            )
            for mixture_start, mixture_end, reference_start in self.sections
            if reference_start
            <= reference_time
            < reference_start + mixture_end - mixture_start
        ]

    def _near_a_boundary(self, reference_time: float) -> bool:
        return any(
            abs(reference_time - edge) < _BOUNDARY_MARGIN_SEC
            for mixture_start, mixture_end, reference_start in self.sections
            for edge in (reference_start, reference_start + mixture_end - mixture_start)
        )

    def test_cues_land_where_the_reference_played(self) -> None:
        cues = [
            _Cue(float(start), float(start) + 1.5, f"cue {start}")
            for start in np.arange(0.0, 238.0, 2.5)
        ]
        # Crosses the pause: cut at the end of the first playback; in the
        # replay it is cut at the replay's end.
        crossing = _Cue(50.0, 90.0, "crossing")
        with tempfile.TemporaryDirectory() as directory:
            mixture_path, reference_path = _write_playback_fixture(
                Path(directory), self.sections
            )
            for mode in ("correlation", "fingerprint"):
                with self.subTest(scan_mode=mode):
                    segments = scan_reference(
                        mixture_path, reference_path, scan_mode=mode, workers=2
                    )
                    timemap = _build_timemap(
                        segments, reference_delay=0.0, processed=None
                    )
                    placed, _ = _retime_cues([*cues, crossing], timemap)
                    self._check(cues, crossing, placed)

    def _check(self, cues: list[_Cue], crossing: _Cue, placed: list[_Cue]) -> None:
        starts = [cue.start for cue in placed]
        self.assertEqual(starts, sorted(starts))
        judged = 0
        for cue in cues:
            if self._near_a_boundary(cue.start):
                continue
            judged += 1
            got = [item for item in placed if item.text == cue.text]
            truth = self._truth(cue.start)
            # Never played: dropped. Replayed: once per playback.
            self.assertEqual(len(got), len(truth), cue.text)
            for item, (mixture_time, _, _) in zip(got, truth):
                self.assertLessEqual(abs(item.start - mixture_time), 0.02, cue.text)
                self.assertLessEqual(
                    abs(item.end - (mixture_time + 1.5)), 0.02, cue.text
                )
        self.assertGreater(judged, 30)

        got = [item for item in placed if item.text == crossing.text]
        truth = self._truth(crossing.start)
        self.assertEqual(len(got), len(truth))
        for item, (mixture_time, section_end, _) in zip(got, truth):
            self.assertLessEqual(abs(item.start - mixture_time), 0.02)
            # The cut follows the segment end the scan found, which is only
            # as sharp as the scan step.
            self.assertLessEqual(abs(item.end - section_end), _BOUNDARY_MARGIN_SEC)

    def test_steady_speed_change_is_followed(self) -> None:
        # 0.05% faster playback drifts 0.2 s over this section; a single
        # offset would put the far end that far off. The correlation scan
        # measures every anchor and so tracks it. (The fingerprint scan
        # keeps one offset until it drifts by about half a second; see the
        # README's known limitations.)
        rate = 1.0005
        mixture_start, mixture_end, reference_start = 30.0, 430.0, 20.0
        with tempfile.TemporaryDirectory() as directory:
            mixture_path, reference_path = _write_playback_fixture(
                Path(directory),
                ((mixture_start, mixture_end, reference_start),),
                sr=4_000,
                reference_sec=460.0,
                mixture_sec=460.0,
                rate=rate,
            )
            segments = scan_reference(
                mixture_path, reference_path, scan_mode="correlation", workers=2
            )
        timemap = _build_timemap(segments, reference_delay=0.0, processed=None)
        first = reference_start + _BOUNDARY_MARGIN_SEC
        last = reference_start + (mixture_end - mixture_start) * rate
        cues = [
            _Cue(float(start), float(start) + 2.0, f"cue {start}")
            for start in np.arange(first, last - _BOUNDARY_MARGIN_SEC - 2.0, 10.0)
        ]
        placed, unplaced = _retime_cues(cues, timemap)

        self.assertEqual(unplaced, 0)
        self.assertEqual(len(placed), len(cues))
        for cue, item in zip(cues, placed):
            truth = mixture_start + (cue.start - reference_start) / rate
            self.assertLessEqual(abs(item.start - truth), 0.02, cue.text)
            # The cue's length shrinks with the faster playback.
            self.assertLessEqual(abs(item.end - (truth + 2.0 / rate)), 0.02)

    def test_delayed_reference_audio_is_matched_on_the_container_clock(self) -> None:
        delay = 0.5
        sr = 8_000
        with tempfile.TemporaryDirectory() as directory:
            mixture_path, audio_path = _write_playback_fixture(
                Path(directory),
                ((20.0, 100.0, 10.0),),
                sr=sr,
                reference_sec=120.0,
                mixture_sec=120.0,
            )
            # A video stream from 0 and the audio half a second later, as an
            # MKV audio delay leaves it; subtitles count from the video.
            reference_path = Path(directory, "reference.mkv")
            _run_media_command(
                [
                    _tool("ffmpeg"),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=16x16:r=1:d=121",
                    "-itsoffset",
                    str(delay),
                    "-i",
                    audio_path,
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-c:v",
                    "mjpeg",
                    "-c:a",
                    "flac",
                    str(reference_path),
                ]
            )
            subtitle_path = Path(directory, "reference.srt")
            container_times = np.arange(25.0, 85.0, 5.0)
            subtitle_path.write_text(
                "".join(
                    f"{index}\n{_srt_time(time)} --> {_srt_time(time + 1.0)}\n"
                    f"cue {index}\n\n"
                    for index, time in enumerate(container_times, start=1)
                ),
                encoding="utf-8",
            )
            args = _build_parser().parse_args(
                [
                    mixture_path,
                    str(reference_path),
                    "--scan-only",
                    "--subtitle",
                    str(subtitle_path),
                    "--no-log",
                    "--no-result",
                    "--no-segments-out",
                ]
            )
            try:
                _run_cli(args)
            finally:
                DiagnosticOutputTests._release_log_file()
            placed = _read_srt(Path(directory, "mixture-subtitle.srt"))
            payload = json.loads(
                Path(directory, "mixture-timemap.json").read_text(encoding="utf-8")
            )

        self.assertEqual(payload["axis"], "mixture")
        self.assertEqual(len(placed), len(container_times))
        for (start, _, _), time in zip(placed, container_times):
            # Audio 10 s, container 10.5 s, plays at mixture 20 s.
            self.assertLessEqual(abs(start - (20.0 + time - delay - 10.0)), 0.02)


class PackagingBuildTests(unittest.TestCase):
    def test_archive_version_matches_package_version(self):
        # build.py names the release archive from the version; it once read a
        # literal that pyproject.toml no longer has, and only the tag build
        # noticed. Load it by path: "packaging" is also an installed library.
        path = Path(__file__).resolve().parent / "packaging" / "build.py"
        spec = importlib.util.spec_from_file_location("_packaging_build", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module._version(), __version__)


if __name__ == "__main__":
    unittest.main()
