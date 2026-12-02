"""The match as a time map: where each matched piece of the reference lands.

Every other output describes the match in AOR's own terms (an offset from the
mixture, interpolated over anchors, measured on the decoded reference). A
downstream program would have to copy those conventions to move anything
from the reference onto the output audio. The time map states the mapping
directly, on the output's own clock and the reference media's own clock.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .media import _atomic_write_text
from .models import AlignmentSegment, _clipped_trajectory, _merge_passthrough_spans

SCHEMA = "audio-overlap-removal/timemap@1"

# Subtitles need a tenth of a second; a long segment's anchors every few
# seconds would otherwise all be kept although nearly collinear.
_KNOT_TOLERANCE_SEC = 0.005
# Six decimals is a microsecond, far below anything the mapping can resolve,
# and keeps float noise such as 81.54099999999994 out of the file.
_DECIMALS = 6

logger = logging.getLogger(__name__)


@dataclass
class _ProcessedOutput:
    """What processing wrote, collected apart from the optional run result."""

    written_start: float | None = None
    written_end: float | None = None
    cancelled: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class _MappedSegment:
    median_score: float
    axis: np.ndarray
    reference: np.ndarray
    # None after --scan-only: nothing was cancelled, which is not the same as
    # an empty list of cancelled spans.
    cancelled: tuple[tuple[float, float], ...] | None

    def to_axis(self, reference_time: float) -> float:
        return float(np.interp(reference_time, self.reference, self.axis))


@dataclass(frozen=True)
class _TimeMap:
    axis: str
    origin_in_mixture: float
    segments: tuple[_MappedSegment, ...]

    def to_payload(self) -> dict:
        segments = []
        for segment in self.segments:
            entry: dict = {
                "axis_start": float(segment.axis[0]),
                "axis_end": float(segment.axis[-1]),
                "reference_start": float(segment.reference[0]),
                "reference_end": float(segment.reference[-1]),
                "median_score": segment.median_score,
                "knots": {
                    "axis": [float(value) for value in segment.axis],
                    "reference": [float(value) for value in segment.reference],
                },
            }
            if segment.cancelled is not None:
                entry["cancelled"] = [[start, end] for start, end in segment.cancelled]
            segments.append(entry)
        return {
            "schema": SCHEMA,
            "axis": self.axis,
            "origin_in_mixture": self.origin_in_mixture,
            "segments": segments,
        }


def _monotone_knots(
    axis: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Make both columns strictly increasing so either can be interpolated.

    Anchor jitter can step the reference time backwards. A running maximum
    flattens such a step and the flat points are dropped, except the last
    one: it pins where the segment ends, so it replaces the interior point it
    duplicates. None means the segment never advances through the reference.
    """
    reference = np.maximum.accumulate(reference)
    keep = [0]
    for index in range(1, len(axis)):
        if reference[index] > reference[keep[-1]] and axis[index] > axis[keep[-1]]:
            keep.append(index)
    last = len(axis) - 1
    if keep[-1] != last:
        if len(keep) == 1:
            return None
        keep[-1] = last
    return axis[keep], reference[keep]


def _simplify_knots(
    axis: np.ndarray, reference: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Drop knots the polyline can do without, within ``tolerance`` seconds.

    Ramer-Douglas-Peucker on the reference error at each dropped knot. Both
    endpoints always survive.
    """
    keep = np.zeros(len(axis), dtype=bool)
    keep[[0, -1]] = True
    pending = [(0, len(axis) - 1)]
    while pending:
        first, last = pending.pop()
        if last - first < 2:
            continue
        inner = slice(first + 1, last)
        chord = reference[first] + (reference[last] - reference[first]) * (
            (axis[inner] - axis[first]) / (axis[last] - axis[first])
        )
        error = np.abs(reference[inner] - chord)
        worst = int(np.argmax(error))
        if error[worst] > tolerance:
            split = first + 1 + worst
            keep[split] = True
            pending.extend(((first, split), (split, last)))
    return axis[keep], reference[keep]


def _segment_knots(
    segment: AlignmentSegment,
    start: float,
    end: float,
    origin: float,
    reference_delay: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Knots of one segment restricted to ``[start, end]`` mixture seconds."""
    if segment.anchor_times:
        times, offsets, _ = _clipped_trajectory(segment, start, end)
    else:
        # A hand-written segment is the straight line its two fields describe.
        times = (start, end)
        offsets = tuple(segment.offset_at(time) for time in times)
    mixture = np.asarray(times, dtype=np.float64)
    axis = np.round(mixture - origin, _DECIMALS)
    reference = np.round(
        mixture - np.asarray(offsets, dtype=np.float64) + reference_delay,
        _DECIMALS,
    )
    monotone = _monotone_knots(axis, reference)
    if monotone is None:
        return None
    return _simplify_knots(*monotone, _KNOT_TOLERANCE_SEC)


def _build_timemap(
    segments: list[AlignmentSegment],
    *,
    reference_delay: float,
    processed: _ProcessedOutput | None,
) -> _TimeMap:
    """Describe the segments on the output's clock, or the mixture's after a scan.

    ``reference_delay`` moves reference times from the decoded audio, which
    starts at the first audio sample, onto the media's own clock, which
    subtitles and players use.
    """
    if processed is None:
        axis_name, origin = "mixture", 0.0
        window = (-np.inf, np.inf)
    else:
        if processed.written_start is None or processed.written_end is None:
            raise RuntimeError("Processing did not report the written range.")
        axis_name, origin = "output", processed.written_start
        window = (processed.written_start, processed.written_end)

    mapped: list[_MappedSegment] = []
    for segment in sorted(segments, key=lambda item: item.mixture_start):
        start = max(window[0], segment.mixture_start)
        end = min(window[1], segment.mixture_end)
        if end <= start:
            continue
        knots = _segment_knots(segment, start, end, origin, reference_delay)
        if knots is None:
            logger.warning(
                "Segment C=%.1f-%.1fs never advances through the reference; "
                "left out of the time map.",
                segment.mixture_start,
                segment.mixture_end,
            )
            continue
        cancelled = None
        if processed is not None:
            # Chunks never straddle a segment boundary, but adjacent segments
            # do touch, so merging happens per segment, after the cut.
            pieces = [
                (
                    round(max(span_start, start) - origin, _DECIMALS),
                    round(min(span_end, end) - origin, _DECIMALS),
                )
                for span_start, span_end in processed.cancelled
                if min(span_end, end) > max(span_start, start)
            ]
            cancelled = tuple(_merge_passthrough_spans(sorted(pieces)))
        mapped.append(
            _MappedSegment(
                median_score=float(segment.median_score),
                axis=knots[0],
                reference=knots[1],
                cancelled=cancelled,
            )
        )
    return _TimeMap(axis=axis_name, origin_in_mixture=origin, segments=tuple(mapped))


def _write_timemap(path: Path, timemap: _TimeMap) -> None:
    _atomic_write_text(
        path, json.dumps(timemap.to_payload(), indent=2, allow_nan=False) + "\n"
    )
    logger.info(
        "Wrote the time map of %d segment(s) to %s.", len(timemap.segments), path
    )
