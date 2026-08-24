# EmotionCut — laptop prototype

Goal: input one long video, output one 30–60s short + a JSON explaining why those moments.

## Hard rules
- Python 3.10+. Only these deps: qai-hub-models, numpy, ffmpeg (subprocess).
- No cloud API calls. No new dependencies without asking.
- Each layer is a standalone script reading/writing JSON files. Never a single monolith.
- AI never controls state directly. AI emits JSON, code validates it, code does the editing.
- If a layer's output fails schema validation, fall back to the deterministic path and log it.

## Pipeline contracts (do not change these shapes)
L1 src/l1_probe.py  -> out/probe.json
  {"duration":float,"fps":float,
   "shots":[{"start":float,"end":float}],
   "silences":[{"start":float,"end":float}],
   "energy":[{"t":float,"rms_db":float}],
   "motion":[{"t":float,"score":float}]}

L2 src/l2_asr.py    -> out/transcript.json
  {"segments":[{"start":float,"end":float,"text":str}]}

L3 src/l3_score.py  -> out/features.json
  {"windows":[{"start":float,"end":float,"speech_density":float,
   "energy_peak":float,"motion":float,"silence_ratio":float,"score":float}]}

L4 src/l4_select.py -> out/moments.json
  {"moments":[{"start":float,"end":float,"reason":str,"score":float}]}

L5 src/l5_assemble.py -> out/short.mp4 + out/why.json

run.py executes L1..L5 in order and prints timing per layer.