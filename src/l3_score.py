#!/usr/bin/env python3
"""L3 - score candidate windows.

Reads  out/probe.json      (duration, shots, silences, energy, motion)
       out/transcript.json (segments)
Writes out/features.json   sorted by score descending

Contract (do not change this shape):
  {"windows":[{"start":float,"end":float,"speech_density":float,
   "energy_peak":float,"motion":float,"silence_ratio":float,"score":float}]}

Note: novelty feeds the score but is not a contract field, so it is not
serialized. See NOVELTY_* below.
"""

import bisect
import json
import os
import sys

import numpy as np

# --- candidate grid -------------------------------------------------------
STEP = 3.0                      # window start step
LENGTHS = (8.0, 11.0, 14.0, 17.0, 20.0)   # candidate lengths, 8-20s
SNAP_TOLERANCE = 1.5            # snap an edge to a shot boundary within this

# Snapping moves each edge by up to SNAP_TOLERANCE, so a snapped window can
# drift up to 2*SNAP_TOLERANCE from its nominal length. Cut quality wins over
# exact length, so the drift is allowed and only absurd results are dropped.
MIN_KEEP = min(LENGTHS) - 2 * SNAP_TOLERANCE
MAX_KEEP = max(LENGTHS) + 2 * SNAP_TOLERANCE

# --- score ----------------------------------------------------------------
W_SPEECH = 0.30
W_ENERGY = 0.25
W_MOTION = 0.20
W_NOVELTY = 0.15
W_SILENCE = -0.30

NOVELTY_HIT = 1.0               # window contains an interior shot boundary
NOVELTY_MISS = 0.4              # window is one continuous shot

# Robust normalisation percentiles for the dB / scene-score distributions.
NORM_LO_PCT = 5.0
NORM_HI_PCT = 95.0

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "out")
PROBE_JSON = os.path.join(OUT_DIR, "probe.json")
TRANSCRIPT_JSON = os.path.join(OUT_DIR, "transcript.json")
FEATURES_JSON = os.path.join(OUT_DIR, "features.json")


def die(msg):
    print("L3 ERROR: " + msg, file=sys.stderr)
    sys.exit(1)


# --- interval helpers -----------------------------------------------------

def overlap(a_start, a_end, b_start, b_end):
    """Seconds two spans share."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def merge_spans(spans):
    """Union of possibly-overlapping spans, so overlap sums cannot double-count."""
    merged = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def covered_seconds(spans, start, end):
    """Seconds of [start,end] covered by a merged, sorted span list."""
    return sum(overlap(s, e, start, end) for s, e in spans)


def normaliser(values):
    """Map a raw distribution onto 0-1 using robust percentiles.

    Scene scores cluster near zero and RMS dB spans roughly -100..0, so a fixed
    range would leave motion and energy contributing almost nothing. Each video
    is normalised against its own spread instead.
    """
    if not values:
        return lambda _v: 0.0
    array = np.asarray(values, dtype=np.float64)
    lo = float(np.percentile(array, NORM_LO_PCT))
    hi = float(np.percentile(array, NORM_HI_PCT))
    if hi <= lo:
        return lambda _v: 0.0
    return lambda v: float(min(1.0, max(0.0, (v - lo) / (hi - lo))))


# --- snapping -------------------------------------------------------------

def shot_boundaries(shots, duration):
    """Every distinct shot edge, sorted. This is the snap target set."""
    points = {0.0, round(float(duration), 3)}
    for shot in shots:
        points.add(round(float(shot["start"]), 3))
        points.add(round(float(shot["end"]), 3))
    return sorted(points)


def snap(t, boundaries):
    """Nearest boundary within SNAP_TOLERANCE, else t unchanged.

    This is the step that makes cuts look like edits: a window edge landing
    mid-shot is pulled onto the real cut the editor already made.
    """
    if not boundaries:
        return t, False
    i = bisect.bisect_left(boundaries, t)
    best, best_gap = t, SNAP_TOLERANCE
    for j in (i - 1, i):
        if 0 <= j < len(boundaries):
            gap = abs(boundaries[j] - t)
            if gap <= best_gap:
                best, best_gap = boundaries[j], gap
    return best, best != t


def candidate_windows(duration, boundaries):
    """Sliding grid, snapped to shot boundaries, de-duplicated.

    Snapping collapses many nominal windows onto the same pair of real cuts,
    so identical spans are emitted once.
    """
    if duration <= min(LENGTHS):
        return [(0.0, round(float(duration), 3))], 0

    seen, windows, snapped = set(), [], 0
    start = 0.0
    while start < duration:
        for length in LENGTHS:
            end = start + length
            if end > duration:
                continue
            new_start, moved_a = snap(start, boundaries)
            new_end, moved_b = snap(end, boundaries)
            if moved_a or moved_b:
                snapped += 1
            new_start = max(0.0, new_start)
            new_end = min(float(duration), new_end)
            span = new_end - new_start
            if span < MIN_KEEP or span > MAX_KEEP:
                continue
            key = (round(new_start, 3), round(new_end, 3))
            if key in seen:
                continue
            seen.add(key)
            windows.append(key)
        start += STEP

    if not windows:
        windows = [(0.0, round(float(duration), 3))]
    return windows, snapped


# --- features -------------------------------------------------------------

def score_window(start, end, speech, silences, energy, motion,
                 norm_energy, norm_motion, boundaries):
    """The five features plus the weighted score."""
    length = end - start
    if length <= 0:
        return None

    speech_density = min(1.0, covered_seconds(speech, start, end) / length)
    silence_ratio = min(1.0, covered_seconds(silences, start, end) / length)

    in_window = [e["rms_db"] for e in energy if start <= e["t"] < end]
    energy_peak = norm_energy(max(in_window)) if in_window else 0.0

    scores = [m["score"] for m in motion if start <= m["t"] < end]
    motion_mean = norm_motion(sum(scores) / len(scores)) if scores else 0.0

    # Interior boundaries only. After snapping both edges usually sit on cuts,
    # so counting the edges would make novelty constant and the term dead.
    has_cut = any(start < b < end for b in boundaries)
    novelty = NOVELTY_HIT if has_cut else NOVELTY_MISS

    score = (
        W_SPEECH * speech_density
        + W_ENERGY * energy_peak
        + W_MOTION * motion_mean
        + W_NOVELTY * novelty
        + W_SILENCE * silence_ratio
    )

    # novelty is deliberately absent: it is not part of the L3 contract.
    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "speech_density": round(speech_density, 4),
        "energy_peak": round(energy_peak, 4),
        "motion": round(motion_mean, 4),
        "silence_ratio": round(silence_ratio, 4),
        "score": round(score, 4),
    }


# --- contract check -------------------------------------------------------

FIELDS = ("start", "end", "speech_density", "energy_peak", "motion",
          "silence_ratio", "score")
UNIT_FIELDS = ("speech_density", "energy_peak", "motion", "silence_ratio")


def validate(features):
    errors = []
    windows = features.get("windows")
    if not isinstance(windows, list):
        return ["windows must be a list"]
    for i, win in enumerate(windows):
        if not isinstance(win, dict):
            errors.append("windows[%d] must be an object" % i)
            continue
        if set(win) != set(FIELDS):
            errors.append("windows[%d] keys %s != contract %s"
                          % (i, sorted(win), sorted(FIELDS)))
        for field in FIELDS:
            if not isinstance(win.get(field), float):
                errors.append("windows[%d].%s must be a float" % (i, field))
        for field in UNIT_FIELDS:
            value = win.get(field)
            if isinstance(value, float) and not 0.0 <= value <= 1.0:
                errors.append("windows[%d].%s=%r outside 0-1" % (i, field, value))
        if isinstance(win.get("start"), float) and isinstance(win.get("end"), float) \
                and win["end"] <= win["start"]:
            errors.append("windows[%d] has end <= start" % i)
    for i in range(1, len(windows)):
        if isinstance(windows[i].get("score"), float) \
                and isinstance(windows[i - 1].get("score"), float) \
                and windows[i - 1]["score"] < windows[i]["score"]:
            errors.append("windows not sorted by score descending at %d" % i)
            break
    return errors


def main():
    for path in (PROBE_JSON, TRANSCRIPT_JSON):
        if not os.path.exists(path):
            die("missing %s - run the earlier layers first" % path)

    with open(PROBE_JSON, encoding="utf-8") as fh:
        probe = json.load(fh)
    with open(TRANSCRIPT_JSON, encoding="utf-8") as fh:
        transcript = json.load(fh)

    duration = float(probe["duration"])
    if duration <= 0:
        die("probe.json duration must be positive")

    energy = [
        {"t": float(e["t"]), "rms_db": float(e["rms_db"])}
        for e in probe.get("energy", [])
    ]
    motion = [
        {"t": float(m["t"]), "score": float(m["score"])}
        for m in probe.get("motion", [])
    ]
    silences = merge_spans(
        (float(s["start"]), float(s["end"])) for s in probe.get("silences", [])
    )
    speech = merge_spans(
        (float(s["start"]), float(s["end"]))
        for s in transcript.get("segments", [])
        if str(s.get("text", "")).strip()
    )

    norm_energy = normaliser([e["rms_db"] for e in energy])
    norm_motion = normaliser([m["score"] for m in motion])

    boundaries = shot_boundaries(probe.get("shots", []), duration)
    windows, snapped = candidate_windows(duration, boundaries)

    scored = [
        row for row in (
            score_window(s, e, speech, silences, energy, motion,
                         norm_energy, norm_motion, boundaries)
            for s, e in windows
        ) if row is not None
    ]
    scored.sort(key=lambda w: (-w["score"], w["start"]))

    features = {"windows": scored}
    errors = validate(features)
    if errors:
        die("features.json failed contract validation:\n  " + "\n  ".join(errors[:10]))

    with open(FEATURES_JSON, "w", encoding="utf-8") as fh:
        json.dump(features, fh, indent=2)

    best = scored[0] if scored else None
    print("L3 windows=%d (%d edges snapped, %d boundaries) top=%.4f @ %.2f-%.2fs"
          % (len(scored), snapped, len(boundaries),
             best["score"] if best else 0.0,
             best["start"] if best else 0.0,
             best["end"] if best else 0.0))


if __name__ == "__main__":
    main()
