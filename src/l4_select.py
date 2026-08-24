#!/usr/bin/env python3
"""L4 - pick the moments that make the short.

Reads  out/features.json    (windows, score-descending)
       out/transcript.json   (segment text)
Writes out/moments.json

Contract (do not change this shape):
  {"moments":[{"start":float,"end":float,"reason":str,"score":float}]}
plus a top-level "fallback" bool - see FALLBACK NOTE below.

Two paths:
  default  greedy top-scoring non-overlapping windows to 30-60s total.
           Fully deterministic, needs no AI, and is always the safety net.
  ollama   if a local model exists, it re-ranks the top 12 candidates for
           narrative flow. It only ever *chooses* among candidates that L3
           already produced; code validates every field and does the editing.
           Any parse/validation failure falls back to the default path.

Only metadata and transcript text are sent to the model. Never video or audio.

FALLBACK NOTE: "fallback" is a top-level sibling of "moments" and does not
change the moments shape L5 consumes. CLAUDE.md requires logging a fallback,
so it is recorded in the artifact rather than only on stderr.
  false = default path (by design, or no local model)
  true  = a local model was tried and its output was rejected
"""

import json
import os
import shutil
import subprocess
import sys

# --- selection ------------------------------------------------------------
TARGET_MIN = 30.0          # short must be at least this long
TARGET_MAX = 60.0          # ...and at most this
TOP_N_FOR_AI = 12          # candidates offered to the local model
AI_PICKS = 3               # "narrative-best 3"
OLLAMA_TIMEOUT = 120       # seconds before we give up and fall back
MATCH_TOLERANCE = 0.05     # a model-returned span must match a real candidate
REASON_MAX = 200           # trim over-long model prose

# Mirrors the L3 weights. Duplicated because each layer is a standalone script
# (CLAUDE.md: "Each layer is a standalone script"), not imported from l3_score.
W_SPEECH = 0.30
W_ENERGY = 0.25
W_MOTION = 0.20
W_SILENCE = 0.30

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "out")
FEATURES_JSON = os.path.join(OUT_DIR, "features.json")
TRANSCRIPT_JSON = os.path.join(OUT_DIR, "transcript.json")
MOMENTS_JSON = os.path.join(OUT_DIR, "moments.json")


def die(msg):
    print("L4 ERROR: " + msg, file=sys.stderr)
    sys.exit(1)


def note(msg):
    """One-line stderr breadcrumb. CLAUDE.md requires logging a fallback;
    stdout stays clean so run.py's timing output is unpolluted."""
    print("L4 note: " + msg, file=sys.stderr)


# --- helpers --------------------------------------------------------------

def overlaps(a, b):
    return not (a["end"] <= b["start"] or b["end"] <= a["start"])


def window_text(window, segments):
    """Transcript text overlapping a window, in order."""
    parts = [
        str(seg.get("text", "")).strip()
        for seg in segments
        if seg["end"] > window["start"] and seg["start"] < window["end"]
        and str(seg.get("text", "")).strip()
    ]
    return " ".join(parts)


# --- default path ---------------------------------------------------------

def greedy_select(windows):
    """Top-scoring non-overlapping windows until the total lands in range.

    windows arrives score-descending from L3. A candidate that would push the
    total past TARGET_MAX is skipped rather than ending the loop, so a shorter
    lower-ranked window can still complete the short.
    """
    chosen, total = [], 0.0
    for win in windows:
        if total >= TARGET_MIN:
            break
        length = win["end"] - win["start"]
        if total + length > TARGET_MAX:
            continue
        if any(overlaps(win, picked) for picked in chosen):
            continue
        chosen.append(win)
        total += length
    return chosen, total


def reason_for(window):
    """Templated reason naming the feature that contributed most to the score."""
    contributions = (
        ("speech", W_SPEECH * window["speech_density"]),
        ("energy", W_ENERGY * window["energy_peak"]),
        ("motion", W_MOTION * window["motion"]),
    )
    label, value = max(contributions, key=lambda pair: pair[1])

    if value <= 0.0:
        reason = "steady segment with no dominant signal"
    elif label == "speech":
        reason = "dense speech - %.0f%% of the window is spoken" % (
            100.0 * window["speech_density"])
    elif label == "energy":
        reason = "loud peak - audio energy %.2f of this video's range" % (
            window["energy_peak"])
    else:
        reason = "strong visual motion - %.2f of this video's range" % (
            window["motion"])

    if window["silence_ratio"] >= 0.25:
        reason += " (%.0f%% quiet)" % (100.0 * window["silence_ratio"])
    return reason


def default_moments(windows):
    chosen, total = greedy_select(windows)
    chosen.sort(key=lambda w: w["start"])          # chronological
    moments = [
        {
            "start": float(w["start"]),
            "end": float(w["end"]),
            "reason": reason_for(w),
            "score": float(w["score"]),
        }
        for w in chosen
    ]
    return moments, total


# --- optional ollama path -------------------------------------------------

def ollama_model():
    """First model name from `ollama list`, or None if unavailable."""
    if not shutil.which("ollama"):
        return None
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, errors="replace", timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.upper().startswith("NAME"):
            continue
        name = line.split()[0]
        if name:
            return name
    return None


def build_prompt(candidates):
    """Metadata and transcript only - no media of any kind leaves this process."""
    payload = json.dumps({"candidates": candidates}, indent=2, ensure_ascii=False)
    return (
        "You are selecting clips for a short highlight reel.\n"
        "Choose the %d candidates that tell the best narrative when played in\n"
        "chronological order.\n\n"
        "HARD RULES:\n"
        "- Reply with JSON only. No prose, no markdown fences.\n"
        "- Copy start and end EXACTLY from a candidate. Never invent times.\n"
        "- The %d picks must not overlap each other.\n"
        "- Their total duration must be between %.0f and %.0f seconds.\n"
        "- reason: one short sentence on why the moment earns its place.\n"
        "- score: copy the candidate's score.\n\n"
        "Reply with exactly this shape:\n"
        '{"moments":[{"start":0.0,"end":0.0,"reason":"...","score":0.0}]}\n\n'
        "CANDIDATES:\n%s\n"
        % (AI_PICKS, AI_PICKS, TARGET_MIN, TARGET_MAX, payload)
    )


def ask_ollama(model, prompt):
    """Run the local model. Returns raw text, or None on any failure."""
    try:
        proc = subprocess.run(
            ["ollama", "run", model],
            input=prompt,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, errors="replace", timeout=OLLAMA_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def extract_json(text):
    """Pull the outermost JSON object out of a chatty reply."""
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        return None


def validate_ai(payload, candidates):
    """Schema + integrity check. Returns (moments, None) or (None, reason).

    CLAUDE.md: "AI never controls state directly. AI emits JSON, code validates
    it, code does the editing." So the model may only *select* - every start,
    end and score is re-derived from the candidate it matched.
    """
    if not isinstance(payload, dict):
        return None, "reply is not an object"
    raw = payload.get("moments")
    if not isinstance(raw, list):
        return None, "moments is not a list"
    if len(raw) != AI_PICKS:
        return None, "expected %d moments, got %d" % (AI_PICKS, len(raw))

    by_span = {(round(c["start"], 3), round(c["end"], 3)): c for c in candidates}
    moments = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            return None, "moments[%d] is not an object" % i
        for field in ("start", "end", "score"):
            if not isinstance(item.get(field), (int, float)) \
                    or isinstance(item.get(field), bool):
                return None, "moments[%d].%s is not a number" % (i, field)
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None, "moments[%d].reason is not a non-empty string" % i

        match = None
        for (start, end), cand in by_span.items():
            if abs(start - float(item["start"])) <= MATCH_TOLERANCE \
                    and abs(end - float(item["end"])) <= MATCH_TOLERANCE:
                match = cand
                break
        if match is None:
            return None, "moments[%d] span %.3f-%.3f is not a candidate" % (
                i, float(item["start"]), float(item["end"]))

        moments.append({
            "start": float(match["start"]),        # authoritative, not the model's
            "end": float(match["end"]),
            "reason": reason.strip()[:REASON_MAX],
            "score": float(match["score"]),        # authoritative, not the model's
        })

    spans = {(m["start"], m["end"]) for m in moments}
    if len(spans) != AI_PICKS:
        return None, "duplicate spans selected"
    moments.sort(key=lambda m: m["start"])
    for a, b in zip(moments, moments[1:]):
        if overlaps(a, b):
            return None, "selected moments overlap"

    total = sum(m["end"] - m["start"] for m in moments)
    if not TARGET_MIN <= total <= TARGET_MAX:
        return None, "total %.2fs outside %.0f-%.0fs" % (total, TARGET_MIN, TARGET_MAX)

    return moments, None


def ai_moments(windows, segments):
    """(moments, None) on success, or (None, reason) to trigger the fallback."""
    model = ollama_model()
    if model is None:
        return None, None                    # not a failure: no model installed

    candidates = [
        {
            "i": i,
            "start": float(w["start"]),
            "end": float(w["end"]),
            "text": window_text(w, segments),
            "speech_density": float(w["speech_density"]),
            "energy_peak": float(w["energy_peak"]),
            "motion": float(w["motion"]),
            "silence_ratio": float(w["silence_ratio"]),
            "score": float(w["score"]),
        }
        for i, w in enumerate(windows[:TOP_N_FOR_AI])
    ]
    if len(candidates) < AI_PICKS:
        return None, "only %d candidates available" % len(candidates)

    note("asking local model %r to re-rank %d candidates" % (model, len(candidates)))
    reply = ask_ollama(model, build_prompt(candidates))
    if reply is None:
        return None, "ollama call failed or timed out"

    payload = extract_json(reply)
    if payload is None:
        return None, "reply was not parseable JSON"
    return validate_ai(payload, candidates)


# --- contract check -------------------------------------------------------

FIELDS = ("start", "end", "reason", "score")


def validate(document):
    errors = []
    if not isinstance(document.get("fallback"), bool):
        errors.append("fallback must be a bool")
    moments = document.get("moments")
    if not isinstance(moments, list):
        return errors + ["moments must be a list"]
    for i, moment in enumerate(moments):
        if not isinstance(moment, dict):
            errors.append("moments[%d] must be an object" % i)
            continue
        if set(moment) != set(FIELDS):
            errors.append("moments[%d] keys %s != contract %s"
                          % (i, sorted(moment), sorted(FIELDS)))
        for field in ("start", "end", "score"):
            if not isinstance(moment.get(field), float):
                errors.append("moments[%d].%s must be a float" % (i, field))
        if not isinstance(moment.get("reason"), str) or not moment.get("reason"):
            errors.append("moments[%d].reason must be a non-empty str" % i)
        if isinstance(moment.get("start"), float) \
                and isinstance(moment.get("end"), float) \
                and moment["end"] <= moment["start"]:
            errors.append("moments[%d] has end <= start" % i)
    for i in range(1, len(moments)):
        if moments[i - 1].get("start", 0) > moments[i].get("start", 0):
            errors.append("moments not in chronological order at %d" % i)
            break
    for i in range(1, len(moments)):
        if overlaps(moments[i - 1], moments[i]):
            errors.append("moments[%d] overlaps its predecessor" % i)
            break
    total = sum(m.get("end", 0.0) - m.get("start", 0.0) for m in moments)
    if total > TARGET_MAX:
        errors.append("total %.2fs exceeds %.0fs" % (total, TARGET_MAX))
    return errors


def main():
    for path in (FEATURES_JSON, TRANSCRIPT_JSON):
        if not os.path.exists(path):
            die("missing %s - run the earlier layers first" % path)

    with open(FEATURES_JSON, encoding="utf-8") as fh:
        windows = json.load(fh).get("windows", [])
    with open(TRANSCRIPT_JSON, encoding="utf-8") as fh:
        segments = json.load(fh).get("segments", [])

    if not windows:
        die("features.json has no windows")

    # L3 sorts by score, but never trust an upstream file's ordering.
    windows = sorted(windows, key=lambda w: (-float(w["score"]), float(w["start"])))

    moments, failure = ai_moments(windows, segments)
    fallback = False
    source = "default"
    if moments is not None:
        source = "ollama"
    else:
        if failure is not None:
            fallback = True                  # a model was tried and rejected
            note("local model output rejected (%s); using default path" % failure)
        moments, _ = default_moments(windows)

    total = sum(m["end"] - m["start"] for m in moments)
    document = {"moments": moments, "fallback": fallback}

    errors = validate(document)
    if errors:
        die("moments.json failed contract validation:\n  " + "\n  ".join(errors[:10]))
    if total < TARGET_MIN:
        note("only %.2fs of material selected (target %.0f-%.0fs); "
             "source video may be too short or too silent"
             % (total, TARGET_MIN, TARGET_MAX))

    with open(MOMENTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(document, fh, indent=2, ensure_ascii=False)

    print("L4 moments=%d total=%.2fs source=%s fallback=%s"
          % (len(moments), total, source, str(fallback).lower()))


if __name__ == "__main__":
    main()
