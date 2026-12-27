from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import monotonic

from decode_note_process import recognize

from adaptive_s2s import note_asr


def main():
    if os.environ.get("DECODE_NOTE_ASR_PARENT") != str(os.getppid()):
        raise SystemExit("Use guarded process parent")
    model, compute_type, count = sys.argv[1:]
    start = monotonic()
    row = {"pid": os.getpid(), "samples": int(count), "stages": {}}

    def mark(stage):
        row["stages"][stage] = [
            round(monotonic() - start, 6),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ]

    class MeasuredMel(note_asr.BoundedMel):
        def __call__(self, *args, **kwargs):
            mark("mel_start")
            matrix = super().__call__(*args, **kwargs)
            mark("mel_end")
            row["mel"] = hashlib.sha256(memoryview(matrix).cast("B")).hexdigest()
            row["shape"] = list(matrix.shape)
            mark("hash_end")
            return matrix

    original = note_asr.BoundedMel
    try:
        note_asr.BoundedMel = MeasuredMel
        recognize(model, compute_type, int(count))
    finally:
        note_asr.BoundedMel = original
    mark("finish")
    with Path(os.environ["DECODE_NOTE_ASR_STATS"]).open("x") as dest:
        json.dump(row, dest, allow_nan=False)


if __name__ == "__main__":
    main()
