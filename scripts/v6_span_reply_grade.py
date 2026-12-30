from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import time
from pathlib import Path

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

from scripts import v6_span_reply_run as run

ORIGIN = "2079040aa6cd1aa8557d7a1124d441e25645b271"
FIT = "e8cca34c19c8a8d0a9f5e4b8b231fa92d12888bbbffd5ad5c18cb721dc766084"
FORECASTS = "4ad6ae00f0fb52673927367c87d048b7195f80e164f0479eeea27b4e4a11a914"
SCORE = "4ec8d36a5831d42f38927605e4fb9d9b8c2624d18a7277177bd58a6789289d45"
FILES = (
    Path("scripts/v6_span_reply_grade.py"),
    Path("tests/test_v6_span_reply_grade.py"),
)


def history():
    raw = subprocess.check_output(
        ["git", "show", f"{ORIGIN}:{run.store.SCORE}"], stdin=subprocess.DEVNULL
    )
    return hashlib.sha256(raw).hexdigest()


def amend(source, original):
    pins = source["antecedents"]
    if (
        original != SCORE
        or pins != run.committed(run.PLAN)["antecedents"]
        or run.sha(run.FIT) != FIT
        or run.sha(run.PRED) != FORECASTS
        or run.sha(run.store.SCORE) != original
        or [
            i
            for i, (a, b) in enumerate(zip(pins["score"], original, strict=True))
            if a != b
        ]
        != [30]
    ):
        raise ValueError("Outside P73 single-character reference correction")
    corrected = source | {"antecedents": pins | {"score": original}}
    return run.binding(corrected, "score") | {
        "supplied_score": pins["score"],
        "historical_commit": ORIGIN,
    }


def binding(source):
    return amend(source, history()) | {"grader": {str(k): run.sha(k) for k in FILES}}


def grade(verify):
    from scripts.v6_delivery_reply_inputs import tokenizer

    start = time.perf_counter()
    if not verify:
        run.store.unused(run.SCORE)
    source = run.registration()
    identity = binding(source)
    state, reference = run.frozen_fit(source, replay=verify)
    codec = tokenizer()
    rows = run.legacy._priors(codec)
    new, _ = run._read(source, state, rows, run.committed(run.PRED), replay=True)
    old, _ = run.legacy._read(
        source["p63"], reference, rows, seal=run.committed(run.store.PRED), replay=True
    )
    from scripts import v6_span_reply_score

    results = v6_span_reply_score.evaluate(rows, new, old, codec)
    if binding(run.registration()) != identity:
        raise ValueError("P73 dependencies changed while scoring")
    record = {"binding": identity, "result": results, "promotion": False}
    if verify:
        saved = run.committed(run.SCORE)
        run.store.check_cost(saved)
        if record != {k: saved[k] for k in record}:
            raise ValueError("P73 score replay mismatch")
    else:
        run.store.publish(run.SCORE, record | run.legacy._cost(start))
    print("P73", run.digest(run.SCORE), time.perf_counter() - start, run.store.rss())


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    stages = cli.add_mutually_exclusive_group(required=True)
    stages.add_argument("--score", action="store_true")
    stages.add_argument("--verify", action="store_true")
    grade(cli.parse_args().verify)


if __name__ == "__main__":
    main()
