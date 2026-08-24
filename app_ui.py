#!/usr/bin/env python3
"""Gradio front end for the EmotionCut pipeline.

No pipeline logic lives here. It imports LAYERS, layer_args, stage_input and
run_layer from run.py and drives the same five scripts the CLI drives, so the
UI and `python run.py` can never diverge.

    .venv\\Scripts\\python.exe app_ui.py
"""

import json
import os

import gradio as gr

import run as pipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
SHORT_MP4 = os.path.join(ROOT, "out", "short.mp4")
WHY_JSON = os.path.join(ROOT, "out", "why.json")

# Radio label -> the --orientation value L5 expects.
ORIENTATION_BY_LABEL = {
    "Landscape (16:9)": "landscape",
    "Portrait (9:16)": "portrait",
}
DEFAULT_LABEL = "Portrait (9:16)"

# What each layer is actually doing, for the status line.
STATUS = {
    "L1 probe": "Analyzing video...",
    "L2 asr": "Transcribing speech...",
    "L3 score": "Scoring moments...",
    "L4 select": "Selecting the best moments...",
    "L5 assemble": "Assembling short...",
}


def generate(video_path, orientation_label):
    """Run L1..L5, yielding (status, short video, why json) as each layer ends.

    A generator so the status box updates while the pipeline is still running;
    Gradio renders each yield as it arrives.
    """
    if not video_path:
        yield "Upload a video first.", None, None
        return

    orientation = ORIENTATION_BY_LABEL.get(orientation_label, "portrait")

    # Gradio hands us a temp path. stage_input puts it where L1 looks, because
    # L1's hardcoded media/input.mp4 is not ours to change.
    yield "Preparing upload...", None, None
    try:
        pipeline.stage_input(video_path)
    except (FileNotFoundError, OSError) as exc:
        yield "Could not read the uploaded file: %s" % exc, None, None
        return

    # Stale artifacts would let a failed run show the previous result.
    for path in (SHORT_MP4, WHY_JSON):
        try:
            os.remove(path)
        except OSError:
            pass

    total = len(pipeline.LAYERS)
    for i, (name, script) in enumerate(pipeline.LAYERS, 1):
        yield "[%d/%d] %s" % (i, total, STATUS.get(name, name)), None, None

        code, elapsed, output = pipeline.run_layer(
            name, script, pipeline.layer_args(script, orientation), capture=True)

        if code != 0:
            detail = (output or "").strip().splitlines()
            reason = detail[-1] if detail else "exit code %d" % code
            yield "Failed at %s - %s" % (name, reason), None, None
            return

    if not os.path.exists(SHORT_MP4):
        yield "Pipeline finished but out/short.mp4 is missing.", None, None
        return

    why = None
    if os.path.exists(WHY_JSON):
        try:
            with open(WHY_JSON, encoding="utf-8") as fh:
                why = json.load(fh)
        except (OSError, ValueError):
            why = None

    summary = "Done"
    if isinstance(why, dict):
        summary = "Done - %.1fs, %s, %d moments" % (
            why.get("duration", 0.0),
            why.get("resolution", orientation),
            len(why.get("moments", [])),
        )
    yield summary, SHORT_MP4, why


with gr.Blocks(title="EmotionCut") as demo:
    gr.Markdown("# EmotionCut\nTurn a long video into one short, and see why those moments.")

    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Upload your video")
            orientation = gr.Radio(
                ["Landscape (16:9)", "Portrait (9:16)"],
                label="Choose output format",
                value=DEFAULT_LABEL,
            )
            generate_btn = gr.Button("Generate Short", variant="primary")
            status = gr.Textbox(label="Status", interactive=False)
        with gr.Column():
            video_out = gr.Video(label="Your short")
            why_out = gr.JSON(label="Why these moments")

    generate_btn.click(
        fn=generate,
        inputs=[video_in, orientation],
        outputs=[status, video_out, why_out],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
