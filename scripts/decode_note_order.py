from __future__ import annotations

import argparse
import fcntl
import os
import resource
import sys
import tempfile
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import decode_note_study as study
from spoken_reasoning import ROOT, digest, sha, write_json

HERE = Path(__file__).resolve()
SPEC = study.SPEC.with_name("order_protocol.json")
WORK = study.WORK / "order"
CASES = [(duration, arm) for duration, order in ((600, "BAAB"), (0, "ABBA")) for arm in order]
MAX_SECONDS = 90


def register():
    config = study.read(study.SPEC)
    config["prior_registration"] = digest(study.SPEC)
    config["order"] = CASES
    config["arms"]["B"] = "NoteASR_before_voice_import_and_mono_no_copy"
    config["guard"]["max_s"] = MAX_SECONDS
    config["decision"]["min_prefix_median_rss_ratio"] = 2
    for path in (HERE, HERE.with_name("decode_note_serial.py"), study.SPEC):
        config["sources"][str(path.relative_to(ROOT))] = digest(path)
    return config


def worker(index):
    if os.environ.get("DECODE_NOTE_PARENT") != str(os.getppid()):
        raise SystemExit("Use external guard")
    duration, arm = CASES[index]
    if arm == "A":
        study.worker(index)
        return
    start = monotonic()
    sys.path.insert(0, str(ROOT))
    import decode_note_serial as note

    from adaptive_s2s.note_asr import BoundedMel

    marks = {}
    row = {"index": index, "arm": arm, "duration": duration, "registration": digest(SPEC)}

    def mark(name):
        marks[name] = [round(monotonic() - start, 6), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]

    mark("imports")
    transcribe = note.NoteASR.transcribe
    extract = BoundedMel.__call__

    def timed_features(*args, **kwargs):
        mark("mel_start")
        features = extract(*args, **kwargs)
        mark("mel_end")
        row["mel"] = sha(memoryview(features).cast("B"))
        row["shape"] = list(features.shape)
        mark("hash_end")
        return features

    def timed_transcription(*args, **kwargs):
        mark("asr_start")
        result = transcribe(*args, **kwargs)
        mark("asr_end")
        row["word_count"] = len(result.words)
        row["transcript"] = study.transcript(
            result.text, [[w.text, w.start, w.end, w.prob] for w in result.words]
        )
        return result

    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        out = Path(folder) / "events"
        clip = study.prefix(Path(folder) / "prefix.wav", duration)
        argv = [
            "decode_note_serial",
            str(clip),
            "--encoder",
            str(study.BUNDLE),
            "--event-head",
            str(study.HEAD),
            "--out",
            str(out),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(BoundedMel, "__call__", timed_features),
            patch.object(note.NoteASR, "transcribe", timed_transcription),
        ):
            mark("start")
            note.main()
            mark("finish")
        row["files"] = study.signatures(out)
        write_json(WORK / f"worker-{index}.json", row | {"stages": marks})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run", "worker"))
    parser.add_argument("indices", nargs="*", type=int)
    args = parser.parse_args()
    if args.action == "freeze":
        if SPEC.exists():
            raise ValueError("Protocol exists")
        write_json(SPEC, register())
        return
    with patch.multiple(study, SPEC=SPEC, WORK=WORK, CASES=CASES, HERE=HERE, DEADLINE=MAX_SECONDS):
        if args.action == "worker":
            worker(*args.indices)
            return
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        WORK.mkdir(parents=True, exist_ok=True)
        with (study.ROOT / "out/decode/note/guard.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for index in args.indices:
                study.run(index)


if __name__ == "__main__":
    main()
