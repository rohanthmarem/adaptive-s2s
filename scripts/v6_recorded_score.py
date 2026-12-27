from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_recorded_eval as pipeline
from scripts import v6_recorded_panel as panel
from scripts import v6_translate_metrics as metric

SPEC = panel.PLAN["analysis"]
ARMS = pipeline.ARMS


def edits(reference, observed):
    prev = list(range(len(observed) + 1))
    for i, x in enumerate(reference, 1):
        row = [i]
        for j, y in enumerate(observed, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def readback(row, voices, heard):
    text = pipeline.ko.spoken_text(row)
    if not text:
        return "", ""
    key = ps.sha(text)
    if key not in voices or key not in heard:
        raise ValueError("Missing spoken output")
    return text, heard[key]["text"].strip()


def join(cohort, past, examples):
    (source, decisions, voices, heard) = [item[1] for item in past]
    out = []
    for speaker, clips in cohort.items():
        rows = {row.key(speaker): row for row in examples}
        for clip in clips:
            key = clip["key"]
            example = rows[key]
            if ps.sha(example.text) != clip["group"] or not example.english.strip():
                raise ValueError("Mismatched speaker, phrase or reference")
            transcript = source[key]["transcript"]
            outputs = {}
            for arm in ARMS:
                item = decisions[key][arm]
                generated, spoken = readback(item, voices, heard)
                outputs[arm] = {
                    "generated": generated,
                    "spoken": spoken,
                    "limited": item["limited"],
                }
            out.append(
                {
                    "key": key,
                    "speaker": speaker,
                    "script": example.text,
                    "predicate": example.predicate,
                    "reference": example.english,
                    "act": ps.LABELS[example.label],
                    "transcript": transcript,
                    "outputs": outputs,
                }
            )
    if len({x["key"] for x in out}) != len(source):
        raise ValueError("Incomplete speech translation join")
    return out


def origin(rows):
    truth = [ps.compact(x["script"]) for x in rows]
    transcripts = [ps.compact(x["transcript"]) for x in rows]
    n = sum(map(len, truth))
    errors = sum(edits(a, b) for a, b in zip(truth, transcripts, strict=True))
    return {
        "utterances": len(rows),
        "reference_characters": n,
        "character_edits": errors,
        "cer": errors / n,
        "exact_no_spaces": sum(a == b for a, b in zip(truth, transcripts, strict=True)),
        "missing": sum(not s for s in transcripts),
    }


def audio_stats(rows, arm):
    data = [item["outputs"][arm] for item in rows]
    words = [metric.words(z["generated"]) for z in data]
    reads = [metric.words(z["spoken"]) for z in data]
    n = sum(map(len, words))
    errors = sum(edits(a, b) for a, b in zip(words, reads, strict=True))
    return {
        "limited": sum(z["limited"] for z in data),
        "generated": sum(bool(z["generated"]) for z in data),
        "spoken": sum(bool(z["spoken"]) for z in data),
        "rendered_words": n,
        "word_edits": errors,
        "output_wer": errors / n if n else None,
        **{
            k + "_chrf": fmean(
                metric.chrf(item[k], row["reference"]) for item, row in zip(data, rows, strict=True)
            )
            for k in ("spoken", "generated")
        },
    }


def paired(left, right, arm, field):
    r1, r2 = left["reference"], right["reference"]
    x = left["outputs"][arm][field]
    y = right["outputs"][arm][field]
    a = metric.chrf(x, r1) - metric.chrf(x, r2)
    b = metric.chrf(y, r2) - metric.chrf(y, r1)
    return int(bool(x and y) and a > metric.EPSILON and b > metric.EPSILON)


def outcomes(rows):
    groups = defaultdict(list)
    for item in rows:
        groups[(item["speaker"], item["script"])].append(item)
    result = []
    for readings in groups.values():
        if (
            not 2 <= len(readings) <= 4
            or len({x["predicate"] for x in readings}) != 1
            or len({x["act"] for x in readings}) != len(readings)
        ):
            raise ValueError("Repeated or incomplete phrase")
        for left, right in combinations(readings, 2):
            identical = left["transcript"] == right["transcript"]
            if identical and any(
                left["outputs"][k] != right["outputs"][k] for k in ("zero", "text")
            ):
                raise ValueError("Audio-independent controls changed under identical transcripts")
            result.append(
                {
                    "predicate": left["predicate"],
                    "speaker": left["speaker"],
                    "same": identical and bool(left["transcript"]),
                    "exact": left["transcript"] == right["transcript"] == left["script"],
                    "wh_yn": {left["act"], right["act"]} == {"wh", "yn"},
                    "equal_reference": left["reference"] == right["reference"],
                    **{
                        stage: {arm: paired(left, right, arm, stage) for arm in ARMS}
                        for stage in ("spoken", "generated")
                    },
                }
            )
    return result


def comparison(rows, field, baseline):
    diff = np.array([x[field]["audio"] - x[field][baseline] for x in rows])
    names, inv = np.unique([x["predicate"] for x in rows], return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    counts = np.bincount(inv)
    rng = np.random.default_rng(SPEC["seed"])
    ids = rng.integers(0, len(names), size=(SPEC["draws"], len(names)))
    samples = sums[ids].sum(1) / counts[ids].sum(1)
    return {
        "delta": float(diff.mean()),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "ci": np.quantile(samples, SPEC["ci"]).tolist(),
        "clusters": len(names),
    }


def rates(rows):
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "equal_references": sum(row["equal_reference"] for row in rows),
        **{
            field: {
                "correct": {arm: sum(x[field][arm] for x in rows) for arm in ARMS},
                "audio_minus": {
                    arm: comparison(rows, field, arm) for arm in ARMS if arm != "audio"
                },
            }
            for field in ("spoken", "generated")
        },
    }


def score(rows):
    pairs = outcomes(rows)
    if len(pairs) != SPEC["denominator"]:
        raise ValueError("Unexpected number of same-word comparisons")
    return {
        "input": origin(rows),
        "output": {arm: audio_stats(rows, arm) for arm in ARMS},
        "all": rates(pairs),
        "subsets": {
            flag: rates([row for row in pairs if row[flag]]) for flag in ("same", "exact", "wh_yn")
        },
        "readers": {
            speaker: rates([row for row in pairs if row["speaker"] == speaker])
            for speaker in ps.SPEAKERS
        },
    }


def main():
    cohort = panel.roster("test")
    history = pipeline.history("test", cohort, pipeline.STEPS)
    refs = ps.partition(ps.workbook())["test"]
    rows = join(cohort, history, refs)
    result = score(rows)
    panel.lock(
        "test",
        {
            "readback": ps.committed(panel.record("readback")),
            "metric": ps.committed(Path("scripts/v6_translate_metrics.py")),
            "scorer": ps.committed(Path("scripts/v6_recorded_score.py")),
            "result": result,
        },
    )
    print(result["input"], result["all"]["spoken"])


if __name__ == "__main__":
    main()
