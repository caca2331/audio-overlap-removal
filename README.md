# Audio Overlap Removal

**English** | [简体中文](README.zh-CN.md)

Remove a known reference track from a mixture when the reference contains the
same source material but may follow a different timeline.

A typical use case is a livestream or screen recording:

- **C (mixture)**: presenter/streamer voice + game audio or BGM;
- **B (reference)**: a clean copy of the game audio or BGM;
- **A' (output)**: the result, with B removed while preserving the voice as
  much as possible.

This can be approximated as `C = A + B'`. B' contains the same material as B,
but may have undergone gain changes, lossy encoding, EQ, pauses, seeks,
replays, or slight playback-speed drift. The project first locates B within C
as a set of segments, then performs reference cancellation and protected
residual cleanup.

> This is not a general-purpose vocal or source separator. If the reference
> does not match the background in the mixture, low-confidence regions pass
> through unchanged; the algorithm cannot guess which sound should be removed.

## Features

- Automatically locates the reference track within the mixture;
- Reacquires after pauses, resumes, seeks, and replays;
- Tracks each segment's offset as a measured trajectory rather than one slope,
  and re-measures every chunk in a cheap low-rate pass before cancelling;
- Retries a chunk with a wider reference window instead of failing the run,
  and passes a chunk through unmodified if it fails outright;
- Measures its 250 ms alignment anchors at the playback rate the offset track
  implies and discards anchors that lock one period of the music away, so a
  steady speed difference or a playback EQ no longer costs cancellation;
- Uses 250 ms local time warping, with a validated 16 ms fine path when useful;
- Decodes and processes in chunks instead of loading full-rate media at once;
- Supports mono, stereo, and multichannel inputs downmixed by FFmpeg;
- Preserves the mixture's mono/stereo layout;
- Scans and processes in parallel while preserving single-threaded output order;
- Delegates input decoding to FFmpeg and writes 24-bit FLAC or WAV.

The installed `audio-overlap-removal` command is the recommended interface.
Python projects can also import the `audio_overlap_removal` package directly.

## Installation

### Standalone builds

Windows x64 and Apple Silicon macOS builds need no Python. Take the archive
for your platform from the
[latest release](https://github.com/caca2331/audio-overlap-removal/releases/latest),
unpack it, and run the `audio-overlap-removal` executable inside. FFmpeg is
still required — see [Locating FFmpeg](#locating-ffmpeg).

Linux and Intel macOS have no standalone build; install from source instead.

**macOS will call the program damaged on first launch.** It is not. The build
is signed, but notarizing it requires a paid Apple developer account, and
macOS reports anything downloaded without a notarization ticket this way.
Clear the quarantine flag once, on the unpacked directory:

```bash
xattr -dr com.apple.quarantine audio-overlap-removal-<version>-macos-arm64
```

Unpack the macOS archive with Finder or `ditto -x -k`. Some third-party
unarchivers cannot read it correctly.

### From source

Requirements:

- Python 3.10 or later;
- `ffmpeg` and `ffprobe` available on `PATH`;
- Mixture and reference files no longer than 24 hours each;
- Memory: 4 GB at the default `--workers 4`, whatever the input length. See
  [Performance guidance](#performance-guidance).

Create a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install -e .
```

Verify that the external decoders are available:

```bash
ffmpeg -version
ffprobe -version
```

### Locating FFmpeg

`PATH` is the normal answer, but it is not the only place that is searched.
`ffmpeg` and `ffprobe` are looked up in this order:

1. the directory named by the `AOR_FFMPEG_DIR` environment variable;
2. the directory holding the executable, and its `bin/` subdirectory
   (standalone builds only);
3. `PATH`;
4. common install locations, including `C:\Program Files\ffmpeg\bin`,
   `C:\ffmpeg\bin`, Chocolatey, Scoop and WinGet on Windows;
   `/opt/homebrew/bin`, `/usr/local/bin` and MacPorts on macOS;
   `/usr/local/bin`, `/snap/bin`, linuxbrew and `~/.local/bin` on Linux.

A configured `PATH` always wins over the guessed locations. Copying FFmpeg into
one of these directories means copying all of it: shared builds keep the codecs
in sibling `av*` libraries, and `ffmpeg` and `ffprobe` alone will not start.

Set `AOR_FFMPEG_DIR` when FFmpeg lives somewhere else entirely:

```bash
AOR_FFMPEG_DIR=/opt/ffmpeg/bin audio-overlap-removal mixture.webm reference.webm clean.flac
```

## Quick start

Scan and process the complete mixture:

```bash
audio-overlap-removal mixture.webm reference.webm clean.flac --strength 1
```

You can also run the module entry point from the source directory:

```bash
python -m audio_overlap_removal \
  mixture.webm reference.webm clean.flac \
  --strength 1
```

If the reference can only occur between 300 and 1200 seconds in the mixture,
limit scanning and processing to that range:

```bash
audio-overlap-removal \
  mixture.webm reference.webm clean.flac \
  --start 300 --end 1200 \
  --strength 1 --workers 4
```

`--start` and `--end` describe where the reference may occur on the mixture's
absolute timeline; they do not crop the output. The output always spans the
complete mixture. Content outside the range, unmatched content inside it, and
low-confidence regions all pass through unchanged. Only reliable matches are
reconstructed.

The output path must end in `.flac` or `.wav` and must differ from both input
paths.

**Start by listening at `--strength 1`.** Reduce it toward `0` if voice damage
is noticeable. If too much background remains, try `1.25–2`.

## Python API

Most callers only need the high-level `remove_reference()` function:

```python
from audio_overlap_removal import remove_reference

segments = remove_reference(
    "mixture.webm",
    "reference.webm",
    "clean.flac",
    start=300,
    end=1200,
    strength=1,
    workers=4,
)
```

The return value is a list of the `AlignmentSegment` objects that were actually
matched. The output still covers the complete mixture, and only those matched
regions are processed.

To separate scanning from processing:

```python
from audio_overlap_removal import process_audio, scan_reference

segments = scan_reference(
    "mixture.webm",
    "reference.webm",
    start=300,
    end=1200,
    workers=4,
)
process_audio(
    "mixture.webm",
    "reference.webm",
    "clean.wav",
    alignment_segments=segments,
    strength=1,
    workers=4,
)
```

`scan_reference()` only locates the reference; `process_audio()` only processes
the supplied matched regions. Names exported from the package root are the
stable public interface. Underscore-prefixed functions are internal and do not
carry compatibility guarantees.

The lower-level `fingerprint_media()`, `fingerprint_blocks()`, and
`FingerprintIndex` interfaces are also exported. Index candidates include a
`media_id` and a timestamp within that media, allowing multiple media files to
be indexed in memory. The current CLI builds a single-reference index and does
not persist a media library.

## Common options

| Option | Default | Description |
| --- | ---: | --- |
| `--start SECONDS` | `0` | Start of the range where the reference may occur |
| `--end SECONDS` | End of mixture | End of the range where the reference may occur |
| `--chunk SECONDS` | `30` | Processing chunk length |
| `--search SECONDS` | `0.25` | Reference search radius per chunk before a widened retry |
| `--workers N` | `4` | Number of parallel scanning/processing jobs |
| `--sample-rate HZ` | `48000` | Decode, processing, and output sample rate |
| `--strength VALUE` | `1` | Unified preservation/removal control |
| `--disable-adaptive-warp` | Off | Disable validated 16 ms fine time warping |
| `--disable-momentum` | Off | Skip the low-rate pass that measures each chunk's offset |

`--strength` has no hard upper limit:

| Value | Behavior |
| ---: | --- |
| `0` | Most conservative; protected reference cancellation only |
| `0–1` | Progressively adds residual and centered-media cleanup |
| `1` | Recommended starting point; balances removal and target protection |
| `1.25–2` | Favors media removal or ASR, with more risk to quiet speech |
| `>2` | Experimental; stronger cleanup with increasing damage risk |

`--cleanup-strength`, `--center-strength`, `--center-cleanup-strength`, and
`--silence-cleanup-strength` are expert overrides. Adjust `--strength` alone
first in most cases.

## Run log and result

Every run writes four companion files beside the output audio, so the common
invocation needs no extra options:

```text
clean.flac  →  clean-log.txt        Progress and diagnostics, flushed per line
               clean-result.json    Machine-readable record of the whole run
               clean-segments.json  Discovered segments, reusable with --segments
               clean-timemap.json   Where the reference plays in clean.flac (see below)
```

`--scan-only` writes no audio, so those files are named after the mixture
instead. `--segments` supplies the segments from a file, so no segment file is
written back out unless `--segments-out` names one.

| Option | Default | Description |
| --- | ---: | --- |
| `--log PATH` | `<output>-log.txt` | Where the log file goes |
| `--no-log` | Off | Write no log file; the console is unaffected |
| `--log-level LEVEL` | `info` | `debug`, `info`, `warning`, or `error`, for console and file alike |
| `--quiet` | Off | Warnings only on the console; the file still records everything |
| `--result PATH` | `<output>-result.json` | Where the run result goes |
| `--no-result` | Off | Write no run result |
| `--result-anchors TIER` | `summary` | `none`, `summary`, or `full` anchor detail |
| `--segments-out PATH` | `<output>-segments.json` | Where the discovered segments go |
| `--no-segments-out` | Off | Write no segment file |

Progress goes to stderr, leaving stdout free. To watch the detail live while
keeping the console readable:

```bash
audio-overlap-removal mixture.webm reference.webm clean.flac \
  --log-level debug --quiet
```

The result document records the settings that actually ran, both inputs, the
output, every matched segment with its reference-side span and anchor
statistics, one entry per chunk (mode, reference timestamp, alignment score,
gain, measured reduction), and a summary. It is written even when a run is
interrupted or fails, with `status` saying which. `--result-anchors full` adds
every anchor, which reaches several MB on long media. See
[`docs/diagnostics.md`](docs/diagnostics.md) for the schema.

## Time map and retimed subtitles

`clean-timemap.json` says where each matched span of the reference plays in
the output audio. It uses two clocks: the output's seconds, and the reference
media's own seconds, counted the way a player and the reference's subtitle
files count them (an MKV audio delay is accounted for). Each matched segment
carries a polyline of knots: a reference time `r` inside the segment plays at
`interp(r, knots.reference, knots.axis)`, and the reverse works the same way.
Each segment also records its `median_score`, left for you to threshold, and
`cancelled`, the output spans that were actually cancelled rather than passed
through at low confidence. After `--scan-only` the clock is the mixture's and
there is no `cancelled`. The schema is in
[`docs/diagnostics.md`](docs/diagnostics.md#9-时间映射与字幕调轴).

Give the reference's subtitles to get them on the output's clock:

```bash
audio-overlap-removal stream.webm show.mkv clean.flac --subtitle show.ja.srt
```

This writes `clean-subtitle.srt`. A cue moves with the matched segment whose
reference span holds its start and is cut at that segment's end. A cue that
starts outside every segment is dropped: there, nobody knows whether the
reference was playing at all. A stretch of the reference played twice yields
its cues twice. Only the times change. SRT text keeps its tags; ASS overrides
and styles and WebVTT markup are removed.

| Option | Default | Description |
| --- | ---: | --- |
| `--timemap PATH` | `<output>-timemap.json` | Where the time map goes |
| `--no-timemap` | Off | Write no time map |
| `--subtitle PATH` | None | Reference subtitles: SRT, VTT, ASS, or media with a text subtitle stream (the first is used) |
| `--subtitle-out PATH` | `<output>-subtitle.srt` | Where the retimed subtitles go |
| `--subtitle-charenc ENC` | None | Encoding of a subtitle file that is not UTF-8 and has no byte-order mark, such as `GBK` |

Both files are written only when the run completes, or after `--scan-only`:
an interrupted or failed run leaves no output audio to map onto. The
subtitles are read before the scan starts, so an unreadable file fails at
once. Image subtitles (PGS, VobSub) are refused. `--scan-only` ignores
`--output-start`/`--output-end`, as it always has, so its subtitles are timed
on the whole mixture.

## Formats and channel layouts

### Input

The first audio stream is decoded through FFmpeg, so supported inputs normally
include:

- WAV, FLAC, and AIFF;
- MP3 and AAC/M4A;
- Ogg Vorbis and Opus;
- WebM and common video containers with audio;
- Other non-DRM formats supported by the installed FFmpeg build.

Sample rates and sample formats are converted to a common representation, so
the two inputs do not need to match. Corrupt files, encrypted or DRM-protected
media, codecs absent from the installed FFmpeg build, and files without an
audio stream are unsupported. Decode failures retain FFmpeg's error details.

### Channels

| Original input | Internal processing and output |
| --- | --- |
| Mono mixture | Processed and written as mono |
| Stereo mixture | Mid/Side processing, written as stereo |
| Mixture with more than 2 channels | Downmixed by FFmpeg and written as stereo |
| Mono reference | Mono/Mid reference path |
| Stereo reference | Mid/Side reference path |
| Reference with more than 2 channels | Downmixed by FFmpeg and used as stereo |

When either decoded input has exactly identical left/right channels for a
chunk, that chunk uses the Mono/Mid control path even if its container says
stereo. The output channel count stays unchanged, and mixture Side is preserved.

Multichannel downmixing discards the original surround layout. If 5.1 or 7.1
must be preserved, split and route the channels yourself; the current algorithm
only models mono and stereo.

### Output

There is no separate `--format` option. The output extension selects the format:

- `.flac`: FLAC container with 24-bit PCM;
- `.wav`: WAV container with 24-bit PCM.

Cover art, video, chapters, and other input metadata are not copied. The program
creates a hidden `.part` file in the output directory while writing, then
atomically replaces the target after a successful close. Failed writes remove
the partial file. Scanning and decoding do not create other temporary files on
disk.

## How it works

1. **Low-rate global scan**: inputs up to four hours use full correlation
   search to preserve established behavior; longer inputs build a compact
   streaming fingerprint index;
2. **Segment tracking and reacquisition**: rate-limited global searches run
   after local tracking fails, handling pauses, seeks, and replays, and the
   steps skipped while waiting for a reacquisition are walked back from it,
   so a replay starts where it really started. Each segment keeps the anchor
   trajectory it was measured from, so a long segment is not reduced to a
   single offset and slope;
3. **Offset momentum**: before any cancellation, every matched chunk is probed
   at 4 kHz over a wide window. The measurements are median-filtered into a
   continuous track, so an ambiguous chunk inherits its neighbours' offset
   instead of guessing;
4. **Local time alignment**: the chunk-local search starts from that prediction
   rather than scanning the whole window. 250 ms anchors are measured at the
   playback rate the offset track implies, so a steady speed difference does
   not smear them, anchors that jump away from their neighbours are measured
   again next to the offset line or dropped, and the anchors then define a
   time warp, with denser candidate paths validated when needed;
5. **Mid/Side reference cancellation**: the Side channel, which is less
   affected by centered speech, estimates a complex transfer function while
   the reference Mid helps process centered media;
6. **Protected residual cleanup**: presenter speech and unrelated stereo
   content are detected to automatically reduce later suppression;
7. **Per-chunk verification**: the correlation score, the momentum probe, and
   the energy the subtraction actually removed vote on whether to keep the
   cancelled chunk. A chunk that fails is retried once with a wider reference
   window and only then passes through;
8. **Chunked output**: chunks are written in timeline order, consecutive
   cancelled chunks fade into each other across their shared context, and
   every low-confidence span is listed when the run finishes.

For deeper discussion of capabilities, boundaries, and experimental findings:

- [`docs/algorithm-review.md`](docs/algorithm-review.md)
- [`docs/real-world-goals.md`](docs/real-world-goals.md)

## Performance guidance

- Use `--start/--end` to reduce the scan range when the reference can only occur
  during part of the mixture;
- The complete mixture is still reconstructed, so narrowing the scan range
  does not shorten the output;
- Keep `--workers` at or below your CPU core count. Beyond that it stops
  getting faster and only costs more memory.

### Memory

Peak memory in GB is roughly

```
max(0.2 + 0.8 * workers, scan)
```

The scan term depends on which search runs — see [`--scan-mode`](#scan-mode):

| Scan | Memory (GB) | Time |
| --- | --- | --- |
| `correlation` | `0.6 * hours` | grows with the square of the length |
| `fingerprint` | `0.1 + 0.02 * hours` | grows with the length |

`--chunk` and `--sample-rate` scale the per-worker term proportionally.

At the default `--workers 4` the peak is **about 3.4 GB for any duration, so
4 GB is enough**: the cancellation phase sets it, and neither scan reaches
that far. Lower `--workers` first if memory is tight; past four it buys
little speed.

### Scan mode

`--scan-mode` chooses how the reference is located:

- `auto` (default) — correlation, switching to the index once either input
  runs longer than four hours;
- `correlation` — compares whole decoded waveforms. More sensitive to short
  matches, and the only path that sees a brief replay at a distant offset,
  but its cost grows quadratically: an hour takes about 90 seconds and three
  hours about 13 minutes;
- `fingerprint` — queries a streamed compact index. Roughly 30 times faster
  at a couple of hours and flat in memory, at some loss of sensitivity on
  short matches.

Force `fingerprint` when a long scan is the bottleneck and the reference
plays in long stretches. Force `correlation` when the mixture cuts between
distant parts of the reference and every short match matters.

## Tests

Run the complete regression suite:

```bash
python -m pytest test_audio_overlap_removal.py -q
```

Tests cover dynamic gain, pauses, seeks/replays, speed drift, short- and
long-media scan strategies, streaming FFmpeg decoding, multi-media fingerprint
IDs, mono/stereo routing, multichannel downmixing, WAV/FLAC selection, truncated
references, and deterministic parallel output order.

The long-media smoke test does not create multi-hour fixtures. Instead, a
96-second fixture compresses continuous playback, dynamic gain/EQ, pause and
resume, backward replay, and foreground-only regions, then forces an A/B
comparison between the FFT and fingerprint paths. The 24-hour capacity test
extrapolates from actual index bytes per window and asserts an upper bound.

## Known limitations

- The reference must derive from the same source as the target background;
  stylistic similarity is not enough;
- Heavy compression, remixes, complex dynamics processing, or large speed
  changes reduce matching and cancellation quality;
- The mono path has no safe Side control signal and is therefore more
  conservative than stereo;
- The case where both files are stereo but the background was downmixed to
  mono before mixing is not detected separately, unless the mixture's own
  left and right channels are exactly identical (see the channel table above);
- Aggressive cleanup may damage unrelated, strongly centered background audio;
- Only the first audio stream from each input is selected;
- Surround layouts and media metadata are not preserved;
- The time map follows the scan's anchors. The fingerprint scan (the `auto`
  choice above four hours) keeps one offset until it drifts by about half a
  second, so on speed-shifted media its map, and the retimed subtitles, can be
  off by up to that much.
- A reference whose audio stream starts later than its container (an MKV with
  delayed audio) is scanned on the audio stream's clock but cancelled on the
  container's, so the cancellation starts that delay away from the scanned
  offset. The per-chunk re-measure recovers up to about two seconds; a longer
  delay can leave such a reference uncancelled. Remux it with the delay
  removed first.

Low-confidence regions pass through unchanged to avoid incorrect cancellation.
If too much background remains, first verify that the reference content and
offset are correct, then increase `--strength` gradually.

## Project structure

```text
audio-overlap-removal/
├── audio_overlap_removal/
│   ├── alignment.py       # Reference scanning and timeline matching
│   ├── cancellation.py    # Signal alignment, cancellation, and cleanup
│   ├── fingerprint.py     # Streaming fingerprints and candidate index
│   ├── logging_setup.py   # Console and file logging for the CLI
│   ├── media.py           # FFmpeg decoding, probing, and atomic output
│   ├── models.py          # Public data models and strength profiles
│   ├── parallel.py        # Bounded, order-preserving parallel execution
│   ├── pipeline.py        # Independently callable high-level pipeline
│   ├── result.py          # The run result document
│   ├── _timemap.py        # The time map from the reference to the output
│   ├── _subtitle.py       # Subtitle retiming through the time map
│   ├── _version.py        # The single source of the package version
│   └── cli.py             # Command-line options and entry point
├── test_audio_overlap_removal.py  # Algorithm, API, and I/O regressions
├── CHANGELOG.md                   # User-facing changes per version
├── pyproject.toml                 # Package metadata, dependencies, and CLI
└── docs/                          # Goals, experiments, and algorithm review
```
