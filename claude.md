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

## Setup (fresh clone)
Do these in order — the pins matter, see the comments in requirements.txt.

1. Prereqs: Python 3.10+, and ffmpeg+ffprobe on PATH.
   - Windows: `winget install Gyan.FFmpeg`, then reopen the terminal (a
     terminal opened before the install won't see the new PATH).
   - macOS: `brew install ffmpeg`. Linux: `apt install ffmpeg` (or your
     distro's package).
   - Verify: `ffmpeg -version` and `ffprobe -version` both print a version.

2. Create and activate a venv in the project root:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS/Linux
   ```

3. `pip install -r requirements.txt` — one shot, in order. Do NOT
   `pip install gradio` or `pip install transformers` separately afterward:
   requirements.txt pins versions specifically because gradio 6.x and
   transformers 4.56.2 require incompatible huggingface-hub ranges: a loose
   install of either package upgrades huggingface-hub and breaks the other's
   import at runtime.

4. Verify everything imports:
   ```
   python -c "import qai_hub_models, transformers, gradio; print('ok')"
   ```

5. Model: L2 (src/l2_asr.py) uses **Qualcomm AI Hub's Whisper-Base**
   (`qai_hub_models.models.whisper_base`), running locally on CPU via
   PyTorch. No AI Hub account, API key, or Snapdragon/QNN hardware needed —
   it's a plain local model. The first run downloads its weights from
   Hugging Face (one-time, needs internet; cached under the user's HF
   cache afterward). This is the only network access anywhere in the
   pipeline — everything else (L1, L3, L4's default path, L5) is fully
   offline, per the "no cloud API calls" rule above.

6. Run it — either:
   ```
   python run.py --input path\to\a\video.mp4 --orientation portrait
   ```
   or the browser UI (uploads a video, shows status per layer):
   ```
   python app_ui.py
   ```
   Output: out/short.mp4 (the finished clip) and out/why.json (why each
   moment was picked).

7. Optional, L4 only: if `ollama list` shows a local model, L4 will try an
   AI re-ranking pass over the candidates and silently fall back to the
   deterministic default (`"fallback": true` in moments.json) on any
   validation failure. Not required to run the pipeline — it works with
   zero AI installed.