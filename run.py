#!/usr/bin/env python3
"""Run L1..L5 in order, print per-layer timing, exit non-zero on any failure.

Each layer is a standalone script that talks to the next one only through JSON
in out/, so this is deliberately a thin driver: it sequences, times, and
reports. It owns no pipeline logic of its own.

Layers run with this interpreter (sys.executable), so activating the venv is
not required - `.venv\\Scripts\\python.exe run.py` is enough.

    run.py                                  portrait, media/input.mp4
    run.py --orientation landscape          1920x1080, nothing cropped
    run.py --input "C:\\clips\\vlog.mp4"     any source path

app_ui.py imports LAYERS, layer_args, stage_input and run_layer from here so
the Gradio front end drives the exact same pipeline, rather than a copy of it.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

L1 = os.path.join("src", "l1_probe.py")
L2 = os.path.join("src", "l2_asr.py")
L3 = os.path.join("src", "l3_score.py")
L4 = os.path.join("src", "l4_select.py")
L5 = os.path.join("src", "l5_assemble.py")

LAYERS = [
    ("L1 probe", L1),
    ("L2 asr", L2),
    ("L3 score", L3),
    ("L4 select", L4),
    ("L5 assemble", L5),
]

ORIENTATIONS = ("portrait", "landscape")
DEFAULT_ORIENTATION = "portrait"

# Where L1 insists on reading its input from. L1-L4 are frozen, so a source
# outside the project is staged here rather than plumbed through as a flag.
STAGED_INPUT = os.path.join(ROOT, "media", "input.mp4")


def layer_args(script, orientation=DEFAULT_ORIENTATION):
    """Extra CLI arguments for one layer. Only L5 takes any."""
    if script == L5:
        return ["--orientation", orientation]
    return []


def stage_input(input_path):
    """Copy a source video to media/input.mp4 and return that path.

    L1 hardcodes media/input.mp4 and its internals are off-limits, so an
    arbitrary --input (or a Gradio upload in a temp directory) is placed there
    instead of being threaded through every layer. Copying rather than moving
    keeps the caller's file - Gradio reuses its temp uploads - intact.
    """
    source = os.path.abspath(input_path)
    if not os.path.exists(source):
        raise FileNotFoundError(source)
    os.makedirs(os.path.dirname(STAGED_INPUT), exist_ok=True)
    if os.path.normcase(source) != os.path.normcase(STAGED_INPUT):
        shutil.copy2(source, STAGED_INPUT)
    return STAGED_INPUT


def run_layer(name, script, extra_args=(), capture=False):
    """Run one layer. Returns (returncode, elapsed_seconds, output).

    capture=False streams the layer's output straight to this process's stdout,
    which is what the CLI wants. capture=True collects it instead, so a caller
    such as app_ui.py can surface a failure in its own UI.
    """
    path = os.path.join(ROOT, script)
    if not os.path.exists(path):
        return 1, 0.0, "%s does not exist" % script

    cmd = [sys.executable, path, *extra_args]
    start = time.perf_counter()
    if capture:
        proc = subprocess.run(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, errors="replace",
        )
        output = proc.stdout or ""
        code = proc.returncode
    else:
        proc = subprocess.run(cmd, cwd=ROOT)
        output = ""
        code = proc.returncode
    return code, time.perf_counter() - start, output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the EmotionCut pipeline (L1..L5).")
    parser.add_argument(
        "--orientation", choices=ORIENTATIONS, default=DEFAULT_ORIENTATION,
        help="portrait = 1080x1920 centre-crop (default); "
             "landscape = 1920x1080 padded, nothing cropped",
    )
    parser.add_argument(
        "--input", metavar="PATH", default=None,
        help="source video; copied to media/input.mp4 before L1 runs "
             "(default: use media/input.mp4 as-is)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    # Children inherit this process's stdout and write to it directly. Without
    # line buffering, our own prints sit in a block buffer whenever stdout is a
    # pipe or a file, and the log comes out with every layer's output ahead of
    # the headers that introduce it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, OSError):
            pass

    args = parse_args(argv)

    if args.input:
        try:
            staged = stage_input(args.input)
        except (FileNotFoundError, OSError) as exc:
            print("run.py FAILED: cannot stage --input %r (%s)"
                  % (args.input, exc), file=sys.stderr)
            return 1
        print("staged %s -> %s"
              % (args.input, os.path.relpath(staged, ROOT).replace("\\", "/")))

    print("EmotionCut - running %d layers (%s)" % (len(LAYERS), args.orientation))
    print("=" * 60)

    timings = []

    def report_failure(name):
        """Same timing report whichever way a layer failed."""
        print("=" * 60)
        print("Timing (stopped at %s):" % name)
        for layer, seconds, code in timings:
            print("  %-14s %7.2fs  %s"
                  % (layer, seconds, "ok" if code == 0 else "FAILED"))
        print("  %-14s %7.2fs" % ("total", sum(t for _, t, _ in timings)))

    for name, script in LAYERS:
        print("\n>>> %s (%s)" % (name, script.replace("\\", "/")))
        code, elapsed, output = run_layer(
            name, script, layer_args(script, args.orientation))
        timings.append((name, elapsed, code))

        if code != 0:
            detail = (": " + output.strip()) if output.strip() else ""
            print("\n%s FAILED after %.2fs (exit %d)%s"
                  % (name, elapsed, code, detail), file=sys.stderr)
            report_failure(name)
            return code

        print("--- %s done in %.2fs" % (name, elapsed))

    total = sum(t for _, t, _ in timings)
    print("\n" + "=" * 60)
    print("Timing:")
    for name, seconds, _ in timings:
        share = (100.0 * seconds / total) if total > 0 else 0.0
        print("  %-14s %7.2fs  %4.1f%%" % (name, seconds, share))
    print("  %-14s %7.2fs" % ("total", total))
    print("\nout/short.mp4 and out/why.json are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
