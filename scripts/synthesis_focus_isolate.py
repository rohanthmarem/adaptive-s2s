from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import synthesis_focus_native_run as experiment
from synthesis_focus_guard import guarded
from synthesis_focus_native_study import STUDY, batches


def isolated_batches(panel, restart):
    folder = STUDY / panel
    completed = False
    for block, engine, samples in batches(panel):
        paths = [experiment.path(folder, row, arm) for row, arm in samples]
        if all(file.is_file() for file in paths):
            continue
        if completed:
            restart()
            raise RuntimeError("Failed to replace the model process")
        yield block, engine, samples
        if not all(file.is_file() for file in paths):
            raise RuntimeError("Incomplete model load")
        completed = True


def isolated(stage):
    def restart():
        os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).resolve()), stage])

    experiment.batches = lambda panel: isolated_batches(panel, restart)
    try:
        experiment.run(stage)
    finally:
        experiment.batches = batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "render"))
    args = parser.parse_args()
    if os.environ.get("SYNTHESIS_FOCUS_PARENT") != str(os.getppid()):
        guarded(f"native-{args.stage}", compact=True)
    else:
        isolated(args.stage)
