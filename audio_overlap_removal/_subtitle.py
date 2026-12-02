"""Move the reference media's subtitles onto the output through the time map."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from ._timemap import _TimeMap
from .media import _atomic_write_text, _subtitle_as_srt

logger = logging.getLogger(__name__)

_TIMING_RE = re.compile(
    r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]*>")
# FFmpeg writes an ASS alignment override in SRT's own {\an8} form.
_OVERRIDE_RE = re.compile(r"\{[^}]*\}")


@dataclass(frozen=True)
class _Cue:
    start: float
    end: float
    text: str


def _seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


def _parse_srt(text: str) -> list[tuple[float, float, str]]:
    """Read FFmpeg's SRT, whose cue text may itself contain blank lines."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    timings = [index for index, line in enumerate(lines) if _TIMING_RE.match(line)]
    cues = []
    for position, index in enumerate(timings):
        stop = timings[position + 1] if position + 1 < len(timings) else len(lines)
        # The next cue's counter sits on the line just above its timing.
        if position + 1 < len(timings) and lines[stop - 1].strip().isdigit():
            stop -= 1
        groups = _TIMING_RE.match(lines[index]).groups()
        cues.append(
            (
                _seconds(*groups[:4]),
                _seconds(*groups[4:]),
                "\n".join(lines[index + 1 : stop]).strip("\n"),
            )
        )
    return cues


def _clean_text(text: str, codec: str) -> str:
    """Keep what finesub's own reader would keep from the original file.

    An SRT keeps its tags as written. Every other format has its markup
    stripped: FFmpeg renders ASS overrides and styles, and what WebVTT markup
    it keeps, as SRT tags (and SRT's ``{\\anN}``) that were never in the
    source text. Blank lines go in every format: one inside a cue (an ASS
    ``\\N\\N``) would end the cue for an SRT reader, which then fails on the
    line after it, and a whitespace-only cue carries nothing.
    """
    if codec != "subrip":
        text = _OVERRIDE_RE.sub("", _TAG_RE.sub("", text))
    return "\n".join(line.rstrip() for line in text.split("\n") if line.strip())


def _load_subtitles(path: str, charenc: str | None = None) -> list[_Cue]:
    """Read every text cue of a subtitle file, or of a media's subtitle stream.

    Times stay as the file has them: on the reference media's own clock.
    """
    codec, srt = _subtitle_as_srt(path, charenc)
    cues = []
    for start, end, raw in _parse_srt(srt):
        text = _clean_text(raw, codec)
        if text:
            cues.append(_Cue(start, max(start, end), text))
    logger.info("Read %d subtitle cue(s) from %s (%s).", len(cues), path, codec)
    return cues


def _retime_cues(cues: list[_Cue], timemap: _TimeMap) -> tuple[list[_Cue], int]:
    """Return the cues on the time map's axis and how many found no segment.

    A cue moves with the segment whose reference span holds its start; its
    end is cut at that segment's end. Elsewhere it is unknown whether the
    media was playing at all. A reference span replayed in several segments
    yields the cue once in each.
    """
    placed: list[_Cue] = []
    unplaced = 0
    for cue in cues:
        hits = [
            segment
            for segment in timemap.segments
            if segment.reference[0] <= cue.start < segment.reference[-1]
        ]
        if not hits:
            unplaced += 1
        for segment in hits:
            placed.append(
                _Cue(
                    segment.to_axis(cue.start),
                    segment.to_axis(min(cue.end, float(segment.reference[-1]))),
                    cue.text,
                )
            )
    placed.sort(key=lambda cue: (cue.start, cue.end))
    return placed, unplaced


def _srt_time(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    whole, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d},{millis:03d}"


def _format_srt(cues: list[_Cue]) -> str:
    return "".join(
        f"{number}\n{_srt_time(cue.start)} --> {_srt_time(cue.end)}\n{cue.text}\n\n"
        for number, cue in enumerate(cues, start=1)
    )


def _write_subtitles(path: Path, cues: list[_Cue], timemap: _TimeMap) -> None:
    placed, unplaced = _retime_cues(cues, timemap)
    _atomic_write_text(path, _format_srt(placed))
    logger.info(
        "Wrote %d retimed subtitle cue(s) to %s; %d of %d cue(s) fell outside "
        "every matched segment and were dropped.",
        len(placed),
        path,
        unplaced,
        len(cues),
    )
