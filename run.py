#!/usr/bin/env python3
"""Run L1..L5 in order, print per-layer timing, exit non-zero on any failure.

Each layer is a standalone script that talks to the next one only through JSON
in out/, so this is deliberately a thin driver: it sequences, times, and
reports. It owns no pipeline logic of its own.

Layers run with this interpreter (sys.executable), so activating the venv is
not required - `\\.venv\\Scripts\\python.exe run.py` is enough.
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

LAYERS = [
    ("L1 probe", os.path.join("src", "l1_probe.py")),
    ("L2 asr", os.path.join("src", "l2_asr.py")),
    ("L3 score", os.path.join("src", "l3_score.py")),
    ("L4 select", os.path.join("src", "l4_select.py")),
    ("L5 assemble", os.path.join("src", "l5_assemble.py")),
]


def main():
    # Children inherit this process's stdout and write to it directly. Without
    # line buffering, our own prints sit in a block buffer whenever stdout is a
    # pipe or a file, and the log comes out with every layer's output ahead of
    # the headers that introduce it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, OSError):
            pass

    print("EmotionCut - running %d layers" % len(LAYERS))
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
        path = os.path.join(ROOT, script)
        if not os.path.exists(path):
            print("\n%s FAILED: %s does not exist" % (name, script), file=sys.stderr)
            report_failure(name)
            return 1

        print("\n>>> %s (%s)" % (name, script.replace("\\", "/")))
        start = time.perf_counter()
        # stdout/stderr are inherited so layer progress streams live.
        result = subprocess.run([sys.executable, path], cwd=ROOT)
        elapsed = time.perf_counter() - start
        timings.append((name, elapsed, result.returncode))

        if result.returncode != 0:
            print("\n%s FAILED after %.2fs (exit %d)"
                  % (name, elapsed, result.returncode), file=sys.stderr)
            report_failure(name)
            return result.returncode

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
