#!/usr/bin/env python3
"""L2 - transcribe out/audio.wav with Qualcomm AI Hub Whisper.

Reads  out/audio.wav  (16 kHz mono, written by L1)
       out/probe.json (for duration + silences)
Writes out/transcript.json

Contract (do not change this shape):
  {"segments":[{"start":float,"end":float,"text":str}]}

Timing is authoritative from the window grid, never from Whisper: each segment's
start/end is derived from its window index. Whisper only supplies text.
"""

import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

# --- tunables -------------------------------------------------------------
WINDOW = 6.0               # seconds per transcription window (fixed grid)
SAMPLE_RATE = 16000        # must match out/audio.wav

# qai-hub-models 0.60.0 ships "whisper_base", not "whisper_base_en" - the
# English-only .en variants are no longer packaged. The pip extra
# [whisper_base_en] resolves to nothing, so the model requirements
# (transformers) must be installed explicitly.
MODEL_MODULE = "qai_hub_models.models.whisper_base"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "out")
AUDIO_WAV = os.path.join(OUT_DIR, "audio.wav")
PROBE_JSON = os.path.join(OUT_DIR, "probe.json")
TRANSCRIPT_JSON = os.path.join(OUT_DIR, "transcript.json")


def die(msg):
    print("L2 ERROR: " + msg, file=sys.stderr)
    sys.exit(1)


def tool(name):
    path = shutil.which(name)
    if not path:
        die("%s not found on PATH. Install ffmpeg and reopen your shell." % name)
    return path


# --- windowing ------------------------------------------------------------

def build_windows(duration, silences):
    """Fixed WINDOW-second grid over [0, duration).

    A window is dropped when it lies entirely inside a single silence span
    from probe.json - transcribing pure silence only produces hallucinated
    filler ("Thank you.", "you", subtitle credits) that would poison L3.
    """
    count = max(1, int(math.ceil(duration / WINDOW)))
    kept, skipped = [], 0
    for i in range(count):
        start = i * WINDOW
        end = min(start + WINDOW, duration)
        if end - start <= 0:
            continue
        if any(s <= start and end <= e for s, e in silences):
            skipped += 1
            continue
        kept.append((i, round(start, 3), round(end, 3)))
    return kept, skipped


def cut_window(ffmpeg, index, start, end, work_dir):
    """Slice one window out of out/audio.wav with ffmpeg."""
    path = os.path.join(work_dir, "win_%05d.wav" % index)
    proc = subprocess.run(
        [
            ffmpeg, "-nostdin", "-y", "-v", "error",
            "-ss", "%.6f" % start,
            "-t", "%.6f" % (end - start),
            "-i", AUDIO_WAV,
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
            path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        die("ffmpeg failed to cut window %d:\n%s" % (index, proc.stderr.strip()))
    return path


def read_wav(path):
    """16-bit mono PCM -> float32 in [-1, 1], which is what Whisper expects."""
    with wave.open(path, "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            die("%s is not 16-bit mono PCM" % path)
        if wav.getframerate() != SAMPLE_RATE:
            die("%s is %d Hz, expected %d" % (path, wav.getframerate(), SAMPLE_RATE))
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


# --- model ----------------------------------------------------------------

def load_app():
    """Build HfWhisperApp exactly as the packaged demo does.

      Model.from_pretrained() -> collection exposing .encoder / .decoder
      App(encoder, decoder, hf_model_id)
      app.transcribe(np.ndarray, sample_rate) -> str
    """
    try:
        module = importlib.import_module(MODEL_MODULE)
    except ImportError as exc:
        die(
            "cannot import %s (%s).\n"
            "  qai-hub-models 0.60.0 has no 'whisper_base_en' - use 'whisper_base'.\n"
            "  Its requirements are not pulled in by the bad extra; install with:\n"
            "    .venv\\Scripts\\python.exe -m pip install transformers==4.56.2"
            % (MODEL_MODULE, exc)
        )

    model = module.Model.from_pretrained()
    return module.App(
        model.encoder,
        model.decoder,
        module.Model.get_hf_whisper_version(),
    )


# --- contract check -------------------------------------------------------

def validate(transcript):
    errors = []
    segments = transcript.get("segments")
    if not isinstance(segments, list):
        return ["segments must be a list"]
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            errors.append("segments[%d] must be an object" % i)
            continue
        for field in ("start", "end"):
            if not isinstance(seg.get(field), float):
                errors.append("segments[%d].%s must be a float" % (i, field))
        if not isinstance(seg.get("text"), str):
            errors.append("segments[%d].text must be a str" % i)
        if isinstance(seg.get("start"), float) and isinstance(seg.get("end"), float) \
                and seg["end"] <= seg["start"]:
            errors.append("segments[%d] has end <= start" % i)
    return errors


def main():
    ffmpeg = tool("ffmpeg")
    for path in (AUDIO_WAV, PROBE_JSON):
        if not os.path.exists(path):
            die("missing %s - run src/l1_probe.py first" % path)

    with open(PROBE_JSON, encoding="utf-8") as fh:
        probe = json.load(fh)
    duration = float(probe["duration"])
    silences = [(float(s["start"]), float(s["end"])) for s in probe.get("silences", [])]

    windows, skipped = build_windows(duration, silences)
    print("L2 %d windows of %.0fs (%d skipped as silent), loading model..."
          % (len(windows), WINDOW, skipped))

    app = load_app()

    work_dir = tempfile.mkdtemp(prefix="l2_windows_")
    segments = []
    elapsed = 0.0
    try:
        for n, (index, start, end) in enumerate(windows, 1):
            path = cut_window(ffmpeg, index, start, end, work_dir)
            samples = read_wav(path)

            t0 = time.perf_counter()
            text = app.transcribe(samples, SAMPLE_RATE)
            elapsed += time.perf_counter() - t0

            text = (text or "").strip()
            print("  [%d/%d] %6.1f-%6.1fs  %s"
                  % (n, len(windows), start, end,
                     (text[:60] + "...") if len(text) > 63 else (text or "(empty)")))
            if text:
                # start/end come from the grid, not from Whisper.
                segments.append({"start": start, "end": end, "text": text})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    transcript = {"segments": segments}
    errors = validate(transcript)
    if errors:
        die("transcript.json failed contract validation:\n  " + "\n  ".join(errors[:10]))

    with open(TRANSCRIPT_JSON, "w", encoding="utf-8") as fh:
        json.dump(transcript, fh, indent=2, ensure_ascii=False)

    print("L2 segments=%d transcription_wall_clock=%.2fs (%.2fs/window)"
          % (len(segments), elapsed, elapsed / max(1, len(windows))))


if __name__ == "__main__":
    main()
