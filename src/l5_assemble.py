#!/usr/bin/env python3
"""L5 - cut the short and explain it.

Reads  out/moments.json     (chosen moments)
       out/transcript.json  (caption text)
       out/features.json    (feature scores for why.json)
       out/probe.json       (fps, optional)
       media/input.mp4
Writes out/short.mp4
       out/why.json

Pipeline per moment: trim (re-encoded, never stream-copied - a stream copy
would snap each cut to the nearest keyframe and drift off the chosen times),
fit to the chosen orientation, burn captions. The finished segments are then
joined with the ffmpeg concat demuxer, which can stream-copy safely because
every segment was encoded with identical parameters.

Orientation (--orientation, default portrait):
  portrait   1080x1920, scale-to-cover then centre-crop (fills the frame,
             loses the sides of a 16:9 source)
  landscape  1920x1080, scale-to-fit then pad with black (keeps the whole
             frame, letterboxes anything that is not 16:9)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap

# --- encoding -------------------------------------------------------------
DEFAULT_FPS = 30.0
CRF = "20"
PRESET = "medium"
AUDIO_BITRATE = "128k"
AUDIO_RATE = "48000"

# --- output formats -------------------------------------------------------
# Caption metrics live here rather than as globals because they have to track
# the frame: a 64px font reads well over 1920px of height and looks oversized
# over 1080px, and the wrap width follows the frame's width.
#
# Captions are written as ASS, not SRT. libass renders an SRT against a default
# 384x288 script resolution, so a pixel-looking FontSize is silently multiplied
# by (height/288) and MarginV pushes the text off the top of the frame.
# Declaring PlayResX/PlayResY makes every style number here mean real pixels.
ORIENTATIONS = {
    "portrait": {
        "w": 1080, "h": 1920,
        "fit": "crop",          # scale to cover, then centre-crop
        "font_size": 64,
        "wrap": 28,             # characters per line
        "margin_h": 60,
        "margin_v": 220,
        "outline": 4,
        "shadow": 2,
    },
    "landscape": {
        "w": 1920, "h": 1080,
        "fit": "pad",           # scale to fit, then pad with black
        "font_size": 48,
        "wrap": 42,
        "margin_h": 80,
        "margin_v": 90,
        "outline": 3,
        "shadow": 2,
    },
}
DEFAULT_ORIENTATION = "portrait"

CAPTION_MAX_LINES = 3
MIN_CUE = 0.15                 # drop cues shorter than this
FONT_NAME = "Arial"

# Mirrors the L3 weights; each layer is a standalone script so they are not
# imported. silence_ratio is negative because it subtracts from the score.
WEIGHTS = {
    "speech_density": 0.30,
    "energy_peak": 0.25,
    "motion": 0.20,
    "silence_ratio": -0.30,
}
TOP_FEATURES = 3
MATCH_TOLERANCE = 0.05

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "out")
INPUT = os.path.join(ROOT, "media", "input.mp4")
MOMENTS_JSON = os.path.join(OUT_DIR, "moments.json")
TRANSCRIPT_JSON = os.path.join(OUT_DIR, "transcript.json")
FEATURES_JSON = os.path.join(OUT_DIR, "features.json")
PROBE_JSON = os.path.join(OUT_DIR, "probe.json")
SHORT_MP4 = os.path.join(OUT_DIR, "short.mp4")
WHY_JSON = os.path.join(OUT_DIR, "why.json")


def die(msg):
    print("L5 ERROR: " + msg, file=sys.stderr)
    sys.exit(1)


def tool(name):
    path = shutil.which(name)
    if not path:
        die("%s not found on PATH. Install ffmpeg and reopen your shell." % name)
    return path


def run(cmd, cwd=None):
    return subprocess.run(
        cmd, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, text=True, errors="replace",
    )


# --- captions -------------------------------------------------------------

def ass_time(seconds):
    """ASS uses H:MM:SS.cc - centiseconds, single-digit hour."""
    seconds = max(0.0, seconds)
    hours, rest = divmod(seconds, 3600.0)
    minutes, secs = divmod(rest, 60.0)
    whole = int(secs)
    centis = int(round((secs - whole) * 100.0))
    if centis == 100:                       # rounding carry
        whole, centis = whole + 1, 0
    return "%d:%02d:%02d.%02d" % (int(hours), int(minutes), whole, centis)


def wrap_caption(text, fmt):
    """Wrap to CAPTION_MAX_LINES, joined with the ASS hard break \\N.

    Braces are stripped because ASS treats {...} as an override block, so
    transcript text containing them could otherwise inject styling.
    """
    clean = " ".join(str(text).split()).replace("{", "(").replace("}", ")")
    lines = textwrap.wrap(clean, width=fmt["wrap"])
    if len(lines) > CAPTION_MAX_LINES:
        lines = lines[:CAPTION_MAX_LINES]
        lines[-1] = lines[-1].rstrip(" .,") + "..."
    return "\\N".join(lines)


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: %(w)d
PlayResY: %(h)d
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,%(font)s,%(size)d,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,%(outline)d,%(shadow)d,2,%(mh)d,%(mh)d,%(mv)d,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def build_ass(moment, segments, fmt):
    """ASS subtitle file for one moment, timed from that segment's own zero.

    Captions are burned per segment before concatenation, so every cue time is
    relative to the segment rather than to the finished timeline.
    """
    cues = []
    for seg in segments:
        start = max(float(seg["start"]), moment["start"])
        end = min(float(seg["end"]), moment["end"])
        if end - start < MIN_CUE:
            continue
        text = wrap_caption(seg.get("text", ""), fmt)
        if not text:
            continue
        cues.append((start - moment["start"], end - moment["start"], text))

    header = ASS_HEADER % {
        "w": fmt["w"], "h": fmt["h"], "font": FONT_NAME,
        "size": fmt["font_size"],
        "outline": fmt["outline"], "shadow": fmt["shadow"],
        "mh": fmt["margin_h"], "mv": fmt["margin_v"],
    }
    events = "".join(
        "Dialogue: 0,%s,%s,Caption,,0,0,0,,%s\n"
        % (ass_time(start), ass_time(end), text)
        for start, end, text in cues
    )
    return (header + events) if cues else "", len(cues)


# --- probing --------------------------------------------------------------

def source_has_audio(ffprobe, input_path):
    proc = run([
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=index", "-of", "csv=p=0", input_path,
    ])
    return bool(proc.stdout.strip())


def media_duration(ffprobe, path):
    proc = run([
        ffprobe, "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", path,
    ])
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def output_fps():
    if os.path.exists(PROBE_JSON):
        try:
            with open(PROBE_JSON, encoding="utf-8") as fh:
                fps = float(json.load(fh).get("fps", 0.0))
            if 1.0 <= fps <= 240.0:
                return fps
        except (ValueError, OSError, KeyError):
            pass
    return DEFAULT_FPS


# --- rendering ------------------------------------------------------------

def video_filter(ass_name, fmt):
    """Fit the frame to the chosen orientation, then burn captions.

    crop (portrait): force_original_aspect_ratio=increase scales the frame to
    cover the target on both axes, so the centre-crop never lands on a black
    bar - but the sides of a 16:9 source are discarded.

    pad (landscape): force_original_aspect_ratio=decrease scales the frame to
    fit inside the target, then pad centres it and fills the remainder with
    black. Nothing is cropped, so a source that is not 16:9 gets bars.

    Captions go last either way, so they are drawn at full output size and are
    never cropped or scaled with the picture.

    ass_name is a bare filename and ffmpeg runs with cwd set to the work
    directory: a Windows absolute path would need its drive colon escaped
    inside the filter graph, which is a well-known footgun.
    """
    width, height = fmt["w"], fmt["h"]
    if fmt["fit"] == "pad":
        chain = [
            "scale=%d:%d:force_original_aspect_ratio=decrease" % (width, height),
            "pad=%d:%d:(ow-iw)/2:(oh-ih)/2:black" % (width, height),
        ]
    else:
        chain = [
            "scale=%d:%d:force_original_aspect_ratio=increase" % (width, height),
            "crop=%d:%d" % (width, height),
        ]
    chain.append("setsar=1")
    if ass_name:
        chain.append("subtitles=%s" % ass_name)
    return ",".join(chain)


def render_segment(ffmpeg, index, moment, segments, has_audio, fps, work_dir,
                   fmt, input_path):
    """One re-encoded, reframed, captioned segment."""
    ass_text, cue_count = build_ass(moment, segments, fmt)
    ass_name = ""
    if ass_text:
        ass_name = "seg_%03d.ass" % index
        with open(os.path.join(work_dir, ass_name), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(ass_text)

    name = "seg_%03d.mp4" % index
    duration = moment["end"] - moment["start"]
    cmd = [
        ffmpeg, "-nostdin", "-y", "-v", "error",
        "-accurate_seek",
        "-ss", "%.6f" % moment["start"],
        "-t", "%.6f" % duration,
        "-i", input_path,
        "-vf", video_filter(ass_name, fmt),
        "-r", "%.6f" % fps,
        "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
        "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-level", "4.1",
        "-video_track_timescale", "90000",
    ]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", AUDIO_BITRATE,
                "-ar", AUDIO_RATE, "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", name]

    proc = run(cmd, cwd=work_dir)
    path = os.path.join(work_dir, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        die("ffmpeg failed rendering segment %d (%.2f-%.2fs):\n%s"
            % (index, moment["start"], moment["end"], proc.stderr.strip()))
    return name, cue_count


def concat_segments(ffmpeg, names, work_dir):
    """Join with the concat demuxer. Stream copy is safe here: every segment
    came out of the same encoder with the same parameters."""
    list_name = "concat.txt"
    with open(os.path.join(work_dir, list_name), "w",
              encoding="utf-8", newline="\n") as fh:
        for name in names:
            fh.write("file '%s'\n" % name)

    proc = run([
        ffmpeg, "-nostdin", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", list_name,
        "-c", "copy", "-movflags", "+faststart",
        SHORT_MP4,
    ], cwd=work_dir)
    if not os.path.exists(SHORT_MP4) or os.path.getsize(SHORT_MP4) == 0:
        die("concat demuxer failed:\n" + proc.stderr.strip())


# --- why.json -------------------------------------------------------------

def find_window(moment, windows):
    for win in windows:
        if abs(float(win["start"]) - moment["start"]) <= MATCH_TOLERANCE \
                and abs(float(win["end"]) - moment["end"]) <= MATCH_TOLERANCE:
            return win
    return None


def top_features(window):
    """The three features that moved this window's score the most.

    Ranked by absolute contribution, so a heavy silence penalty is reported
    rather than hidden behind smaller positive terms.
    """
    if window is None:
        return []
    scored = []
    for name, weight in WEIGHTS.items():
        value = float(window.get(name, 0.0))
        scored.append({
            "name": name,
            "value": round(value, 4),
            "weight": weight,
            "contribution": round(weight * value, 4),
        })
    scored.sort(key=lambda f: (-abs(f["contribution"]), f["name"]))
    return scored[:TOP_FEATURES]


def validate_why(document):
    errors = []
    moments = document.get("moments")
    if not isinstance(moments, list):
        return ["moments must be a list"]
    for i, moment in enumerate(moments):
        for field in ("start", "end", "score"):
            if not isinstance(moment.get(field), float):
                errors.append("moments[%d].%s must be a float" % (i, field))
        if not isinstance(moment.get("reason"), str) or not moment["reason"]:
            errors.append("moments[%d].reason must be a non-empty str" % i)
        features = moment.get("top_features")
        if not isinstance(features, list):
            errors.append("moments[%d].top_features must be a list" % i)
            continue
        if len(features) > TOP_FEATURES:
            errors.append("moments[%d].top_features has more than %d entries"
                          % (i, TOP_FEATURES))
        for j, feature in enumerate(features):
            if not isinstance(feature.get("name"), str):
                errors.append("moments[%d].top_features[%d].name must be a str" % (i, j))
            for field in ("value", "weight", "contribution"):
                if not isinstance(feature.get(field), float):
                    errors.append("moments[%d].top_features[%d].%s must be a float"
                                  % (i, j, field))
    return errors


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="L5 - assemble the short")
    parser.add_argument(
        "--orientation", choices=sorted(ORIENTATIONS), default=DEFAULT_ORIENTATION,
        help="portrait = 1080x1920 centre-crop (default); "
             "landscape = 1920x1080 padded, nothing cropped",
    )
    parser.add_argument(
        "--input", default=INPUT, metavar="PATH",
        help="source video (default: media/input.mp4)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    fmt = ORIENTATIONS[args.orientation]
    input_path = os.path.abspath(args.input)

    ffmpeg, ffprobe = tool("ffmpeg"), tool("ffprobe")
    if not os.path.exists(input_path):
        die("missing input video: %s" % input_path)
    for path in (MOMENTS_JSON, TRANSCRIPT_JSON, FEATURES_JSON):
        if not os.path.exists(path):
            die("missing %s - run the earlier layers first" % path)

    with open(MOMENTS_JSON, encoding="utf-8") as fh:
        selection = json.load(fh)
    with open(TRANSCRIPT_JSON, encoding="utf-8") as fh:
        segments = json.load(fh).get("segments", [])
    with open(FEATURES_JSON, encoding="utf-8") as fh:
        windows = json.load(fh).get("windows", [])

    moments = [
        {
            "start": float(m["start"]),
            "end": float(m["end"]),
            "reason": str(m["reason"]),
            "score": float(m["score"]),
        }
        for m in selection.get("moments", [])
    ]
    if not moments:
        die("moments.json contains no moments")
    moments.sort(key=lambda m: m["start"])

    has_audio = source_has_audio(ffprobe, input_path)
    if not has_audio:
        print("L5 note: source has no audio stream; rendering video-only",
              file=sys.stderr)
    fps = output_fps()

    work_dir = tempfile.mkdtemp(prefix="l5_assemble_")
    try:
        names, cues = [], 0
        for i, moment in enumerate(moments):
            name, cue_count = render_segment(
                ffmpeg, i, moment, segments, has_audio, fps, work_dir,
                fmt, input_path)
            names.append(name)
            cues += cue_count
            print("  segment %d/%d  %.2f-%.2fs (%.2fs, %d captions)"
                  % (i + 1, len(moments), moment["start"], moment["end"],
                     moment["end"] - moment["start"], cue_count))
        concat_segments(ffmpeg, names, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    planned = sum(m["end"] - m["start"] for m in moments)
    actual = media_duration(ffprobe, SHORT_MP4)
    if actual is not None and abs(actual - planned) > 1.0:
        print("L5 note: short is %.2fs but %.2fs was planned"
              % (actual, planned), file=sys.stderr)

    try:
        source_label = os.path.relpath(input_path, ROOT).replace("\\", "/")
    except ValueError:                  # different drive: keep the full path
        source_label = input_path.replace("\\", "/")

    why = {
        "source": source_label,
        "short": os.path.relpath(SHORT_MP4, ROOT).replace("\\", "/"),
        "orientation": args.orientation,
        "resolution": "%dx%d" % (fmt["w"], fmt["h"]),
        "duration": round(actual if actual is not None else planned, 3),
        # L4 records only whether it fell back, not which path won, so that is
        # all this reports. true = a local model was tried and rejected.
        "fallback": bool(selection.get("fallback", False)),
        "moments": [
            {
                "start": moment["start"],
                "end": moment["end"],
                "reason": moment["reason"],
                "score": moment["score"],
                "top_features": top_features(find_window(moment, windows)),
            }
            for moment in moments
        ],
    }

    errors = validate_why(why)
    if errors:
        die("why.json failed validation:\n  " + "\n  ".join(errors[:10]))

    with open(WHY_JSON, "w", encoding="utf-8") as fh:
        json.dump(why, fh, indent=2, ensure_ascii=False)

    print("L5 short.mp4 %s %dx%d %.2fs from %d moments, %d captions burned"
          % (args.orientation, fmt["w"], fmt["h"], why["duration"],
             len(moments), cues))


if __name__ == "__main__":
    main()
