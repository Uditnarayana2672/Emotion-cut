#!/usr/bin/env python3
"""L1 - deterministic probe of the source video.

Reads media/input.mp4 with ffmpeg/ffprobe only (no ML, no network) and writes:
  out/probe.json  - the L1 contract from CLAUDE.md
  out/audio.wav   - 16 kHz mono PCM, consumed by L2 (ASR)

Contract (do not change this shape):
  {"duration":float,"fps":float,
   "shots":[{"start":float,"end":float}],
   "silences":[{"start":float,"end":float}],
   "energy":[{"t":float,"rms_db":float}],
   "motion":[{"t":float,"score":float}]}
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys

# --- tunables -------------------------------------------------------------
SCENE_THRESHOLD = 0.3      # scene score above this marks a shot boundary
MIN_SHOT_LEN = 0.25        # seconds; swallow boundaries that would make slivers
SILENCE_NOISE_DB = -30     # silencedetect noise floor
SILENCE_MIN_DUR = 0.4      # silencedetect minimum duration
WINDOW = 1.0               # seconds per energy/motion sample
SAMPLE_RATE = 16000        # out/audio.wav rate, also = samples per window
RMS_FLOOR_DB = -100.0      # stand-in for -inf so the JSON stays strict-valid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "media", "input.mp4")
OUT_DIR = os.path.join(ROOT, "out")
PROBE_JSON = os.path.join(OUT_DIR, "probe.json")
AUDIO_WAV = os.path.join(OUT_DIR, "audio.wav")


def die(msg):
    print("L1 ERROR: " + msg, file=sys.stderr)
    sys.exit(1)


def tool(name):
    path = shutil.which(name)
    if not path:
        die("%s not found on PATH. Install ffmpeg and reopen your shell." % name)
    return path


def run(cmd):
    """Run a command, capture both streams as text.

    ffmpeg's exit code is deliberately not checked: a filter-only pass with
    `-f null -` can exit non-zero while still having emitted everything we
    need on stdout/stderr. Callers validate the parsed result instead.
    """
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )


def parse_rate(value):
    """'30000/1001' -> 29.97. Returns None on 0/0 or junk."""
    if not value:
        return None
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            num, den = float(num), float(den)
        except ValueError:
            return None
        if den == 0:
            return None
        rate = num / den
    else:
        try:
            rate = float(value)
        except ValueError:
            return None
    return rate if rate > 0 else None


# --- probes ---------------------------------------------------------------

def probe_format(ffprobe):
    """duration (float seconds) and fps (float) via ffprobe."""
    proc = run([
        ffprobe, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,r_frame_rate,duration",
        "-show_entries", "format=duration",
        "-of", "json", INPUT,
    ])
    try:
        meta = json.loads(proc.stdout)
    except ValueError:
        die("ffprobe returned no parseable JSON:\n" + proc.stderr.strip())

    streams = meta.get("streams") or []
    if not streams:
        die("no video stream found in %s" % INPUT)
    stream = streams[0]

    duration = None
    for candidate in (meta.get("format", {}).get("duration"), stream.get("duration")):
        try:
            value = float(candidate)
        except (TypeError, ValueError):
            continue
        if value > 0:
            duration = value
            break
    if duration is None:
        die("could not determine duration of %s" % INPUT)

    fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate"))
    if fps is None:
        die("could not determine fps of %s" % INPUT)

    return duration, fps


def has_audio(ffprobe):
    proc = run([
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=index", "-of", "csv=p=0", INPUT,
    ])
    return bool(proc.stdout.strip())


def extract_audio(ffmpeg):
    """out/audio.wav at 16 kHz mono - Layer 2 reads this."""
    proc = run([
        ffmpeg, "-nostdin", "-y", "-v", "error",
        "-i", INPUT,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
        AUDIO_WAV,
    ])
    if not os.path.exists(AUDIO_WAV) or os.path.getsize(AUDIO_WAV) == 0:
        die("failed to write %s:\n%s" % (AUDIO_WAV, proc.stderr.strip()))


FRAME_RE = re.compile(r"^frame:\d+\s+pts:\S+\s+pts_time:(-?[\d.]+)")
SCENE_RE = re.compile(r"lavfi\.scene_score=(-?[\d.eE+]+)")
SHOWINFO_RE = re.compile(r"pts_time:(-?[\d.]+)")
RMS_RE = re.compile(r"lavfi\.astats\.Overall\.RMS_level=(-?[\w.+-]+)")


def scene_scores(ffmpeg):
    """Per-frame (time, scene_score) for every frame.

    One pass does both jobs: select='gte(scene,0)' forces ffmpeg to compute a
    scene score for each frame and lets them all through, then metadata=print
    dumps the score to stdout. Shots (score > threshold) and motion (mean per
    second) are both derived from this single list.

    Returns (scores, source) where source is "metadata" on the good path and
    "showinfo" when only above-threshold boundaries could be recovered.
    """
    proc = run([
        ffmpeg, "-nostdin", "-v", "error",
        "-i", INPUT,
        "-filter:v", "select='gte(scene,0)',metadata=print:file=-",
        "-an", "-f", "null", "-",
    ])

    scores = []
    now = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        frame = FRAME_RE.match(line)
        if frame:
            now = float(frame.group(1))
            continue
        scene = SCENE_RE.search(line)
        if scene and now is not None:
            try:
                scores.append((now, float(scene.group(1))))
            except ValueError:
                pass
            now = None

    if scores:
        return scores, "metadata"

    # Fallback: the plain showinfo recipe. Only frames above the threshold
    # survive the select, so this recovers shot boundaries but not motion.
    print("L1 WARN: metadata=print produced no scene scores; "
          "falling back to showinfo (motion will be empty)", file=sys.stderr)
    proc = run([
        ffmpeg, "-nostdin", "-i", INPUT,
        "-filter:v", "select='gt(scene,%s)',showinfo" % SCENE_THRESHOLD,
        "-an", "-f", "null", "-",
    ])
    fallback = []
    for line in proc.stderr.splitlines():
        if "showinfo" not in line:
            continue
        hit = SHOWINFO_RE.search(line)
        if hit:
            fallback.append((float(hit.group(1)), 1.0))
    return fallback, "showinfo"


def detect_silences(ffmpeg, duration):
    """silencedetect writes silence_start/silence_end pairs to stderr."""
    proc = run([
        ffmpeg, "-nostdin", "-i", INPUT,
        "-af", "silencedetect=noise=%ddB:d=%s" % (SILENCE_NOISE_DB, SILENCE_MIN_DUR),
        "-vn", "-f", "null", "-",
    ])

    silences = []
    start = None
    for line in proc.stderr.splitlines():
        if "silence_start:" in line:
            hit = re.search(r"silence_start:\s*(-?[\d.]+)", line)
            if hit:
                start = max(0.0, float(hit.group(1)))
        elif "silence_end:" in line:
            hit = re.search(r"silence_end:\s*(-?[\d.]+)", line)
            if hit and start is not None:
                end = min(duration, float(hit.group(1)))
                if end > start:
                    silences.append((start, end))
                start = None
    # A silence still open when the stream ends never gets a silence_end line.
    if start is not None and duration > start:
        silences.append((start, duration))
    return silences


def energy_windows(ffmpeg, duration):
    """RMS in dB per 1-second window, measured on out/audio.wav.

    asetnsamples cuts the stream into exactly-1-second frames (16000 samples
    at 16 kHz), astats with reset=1 recomputes per frame, ametadata prints it.
    """
    chain = (
        "asetnsamples=n=%d:p=0,"
        "astats=metadata=1:reset=1,"
        "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-"
    ) % SAMPLE_RATE
    proc = run([
        ffmpeg, "-nostdin", "-v", "error",
        "-i", AUDIO_WAV, "-af", chain, "-f", "null", "-",
    ])

    energy = []
    now = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        frame = FRAME_RE.match(line)
        if frame:
            now = float(frame.group(1))
            continue
        hit = RMS_RE.search(line)
        if hit and now is not None:
            try:
                db = float(hit.group(1))
                if math.isnan(db) or math.isinf(db):
                    db = RMS_FLOOR_DB
            except ValueError:
                db = RMS_FLOOR_DB          # "-inf" on a fully silent window
            energy.append({
                "t": round(now, 3),
                "rms_db": round(max(db, RMS_FLOOR_DB), 2),
            })
            now = None
    return energy


# --- derived series -------------------------------------------------------

def shots_from_scores(scores, duration):
    """Contiguous [start,end] segments split at every score > SCENE_THRESHOLD."""
    boundaries = []
    for t, score in scores:
        if score > SCENE_THRESHOLD and 0.0 < t < duration:
            if not boundaries or t - boundaries[-1] >= MIN_SHOT_LEN:
                boundaries.append(t)

    shots = []
    start = 0.0
    for cut in boundaries:
        if cut - start >= MIN_SHOT_LEN:
            shots.append({"start": round(start, 3), "end": round(cut, 3)})
            start = cut
    if duration - start > 0:
        shots.append({"start": round(start, 3), "end": round(duration, 3)})
    return shots


def motion_from_scores(scores, duration):
    """Mean scene score per 1-second window; windows with no frames read 0.0."""
    n = max(1, int(math.ceil(duration / WINDOW)))
    buckets = [[] for _ in range(n)]
    for t, score in scores:
        idx = int(t / WINDOW)
        if 0 <= idx < n:
            buckets[idx].append(score)
    return [
        {
            "t": round(i * WINDOW, 3),
            "score": round(sum(b) / len(b), 4) if b else 0.0,
        }
        for i, b in enumerate(buckets)
    ]


# --- contract check -------------------------------------------------------

def validate(probe):
    """Guard the L1 shape before anything downstream reads it."""
    errors = []

    for key in ("duration", "fps"):
        if not isinstance(probe.get(key), float) or probe[key] <= 0:
            errors.append("%s must be a positive float" % key)

    spans = {"shots": ("start", "end"), "silences": ("start", "end")}
    series = {"energy": ("t", "rms_db"), "motion": ("t", "score")}
    for key, fields in list(spans.items()) + list(series.items()):
        rows = probe.get(key)
        if not isinstance(rows, list):
            errors.append("%s must be a list" % key)
            continue
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append("%s[%d] must be an object" % (key, i))
                continue
            for field in fields:
                if not isinstance(row.get(field), float):
                    errors.append("%s[%d].%s must be a float" % (key, i, field))
            if key in spans and isinstance(row.get("start"), float) \
                    and isinstance(row.get("end"), float) \
                    and row["end"] <= row["start"]:
                errors.append("%s[%d] has end <= start" % (key, i))

    return errors


def main():
    ffmpeg, ffprobe = tool("ffmpeg"), tool("ffprobe")
    if not os.path.exists(INPUT):
        die("missing input video: %s" % INPUT)
    os.makedirs(OUT_DIR, exist_ok=True)

    duration, fps = probe_format(ffprobe)

    if has_audio(ffprobe):
        extract_audio(ffmpeg)
        silences = detect_silences(ffmpeg, duration)
        energy = energy_windows(ffmpeg, duration)
    else:
        print("L1 WARN: no audio stream; silences and energy will be empty, "
              "and out/audio.wav is not written", file=sys.stderr)
        silences, energy = [], []

    scores, source = scene_scores(ffmpeg)
    if not scores:
        print("L1 WARN: no scene scores recovered; treating the video as one shot",
              file=sys.stderr)

    probe = {
        "duration": round(float(duration), 3),
        "fps": round(float(fps), 3),
        "shots": shots_from_scores(scores, duration),
        "silences": [
            {"start": round(s, 3), "end": round(e, 3)} for s, e in silences
        ],
        "energy": energy,
        "motion": motion_from_scores(scores, duration) if source == "metadata" else [],
    }

    errors = validate(probe)
    if errors:
        die("probe.json failed contract validation:\n  " + "\n  ".join(errors[:10]))

    with open(PROBE_JSON, "w", encoding="utf-8") as fh:
        json.dump(probe, fh, indent=2)

    print("L1 duration=%.2fs shots=%d silences=%d" % (
        probe["duration"], len(probe["shots"]), len(probe["silences"])))


if __name__ == "__main__":
    main()
