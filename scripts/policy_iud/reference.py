import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError

from policy_iud import EXP, REVISION, PROJECT, SOURCE, WORK, read, save, sha, stamp
from policy_iud.catalog import acquire, bound, words
from policy_iud.audio import recordings
from policy_iud.options import checked, CHOICES, CONTRACT, TRAIN

ALIGNMENTS = WORK / "author_times.json"
AUDIT = EXP / "reference.json"
FOLDER = SOURCE / "author"


def intervals(raw, expected, duration):
    tokens = []
    spans = []
    for line in raw.decode("utf-8-sig").splitlines():
        columns = line.split("\t")
        if len(columns) != 3:
            return "invalid_columns", []
        try:
            a, b = map(float, columns[:2])
        except ValueError:
            return "invalid_number", []
        tokens.extend(words(columns[2]))
        spans.append([a, b])
    if list(expected) != tokens or len(spans) != len(tokens):
        return "word_mismatch", []
    if any(not math.isfinite(a + b) or a < 0 or b > duration + 0.021 for a, b in spans):
        return "out_of_range", []
    if any(a >= b for a, b in spans):
        return "zero_or_negative", []
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return "overlap", []
    return "usable", spans


def raw_cache(row, online):
    try:
        return acquire(row, FOLDER / (row["sha"] + ".txt"), 16384, online)
    except (HTTPError, URLError, TimeoutError, ConnectionError):
        return None


def role_audit(rows, by_id, online):
    fit = checked(TRAIN)
    choices = checked(CHOICES)
    by_sha = {}
    assignments = []
    for k, item in fit.items():
        row = rows[f"data/gold_label_txt/train/{by_id[k]}.txt"]
        by_sha[row["sha"]] = row
        assignments.append((item, row["sha"]))
    source = {key: raw_cache(row, online) for key, row in by_sha.items()}
    if not all(source.values()):
        raise ValueError("Retry missing public fit files")
    counts = Counter()
    for item, signature in assignments:
        entry = choices[item["word_id"]]
        data = [line.rsplit(None, 1) for line in source[signature].decode().splitlines() if line.strip()]
        if [word for token, value in data for word in words(token)] != entry["words"]:
            counts["words_differ"] += 1
            continue
        agreement = []
        for option in entry["options"]:
            marks = [0] * len(entry["words"])
            for (start, stop), (role, _) in zip(entry["entities"], option["roles"], strict=True):
                marks[start:stop] = [role] * (stop - start)
            expected = [{0: 0, 1: 1, 2: -1, 3: 1}[int(value)] for token, value in data]
            agreement.append(marks == expected)
        correct = item["correct"]
        if all(agreement):
            counts["both"] += 1
        elif agreement[correct]:
            counts["intended_only"] += 1
        elif agreement[1 - correct]:
            counts["opposite_only"] += 1
        else:
            counts["neither"] += 1
    return {"clips": len(fit), "unique_annotation_files": len(source), "agreement": dict(counts)}


def prepare(online):
    rows, _, inputs = bound()
    by_id = {r["sha"]: PurePosixPath(p).stem for p, r in rows.items() if p.endswith(".wav")}
    role = role_audit(rows, by_id, online)
    records = recordings()

    def lookup(item):
        k = item["id"]
        stem = by_id[k]
        row = rows[f"data/text_grid_files/{stem}.TextGrid"]
        raw = raw_cache(row, online)
        if not raw:
            return None
        text = inputs[int(stem.rsplit("_", 2)[1])]
        return intervals(raw, words(text), item["frames"] / 48000)

    counts = Counter()
    spans = {}
    with ThreadPoolExecutor(max_workers=3 if online else 1) as pool:
        for first in range(0, len(records), 60):
            chunk = records[first:first + 60]
            for item, result in zip(chunk, pool.map(lookup, chunk), strict=True):
                if result is None:
                    counts["download_failed"] += 1
                else:
                    status, timing = result
                    counts[status] += 1
                    spans[item["id"]] = timing
            if counts["download_failed"] >= 6:
                raise RuntimeError("Retry network failures")
            if online and not first % 300:
                print("processed", counts.total(), flush=True)
    if len(spans) != len(records):
        raise RuntimeError("Incomplete reference files")
    summary = {
        "method": sha(Path(__file__)), "options": sha(CONTRACT), "times": stamp(spans),
        "fit_only_gold_token_roles": role, "producer_forced_alignment": dict(counts),
        "held_token_role_files_opened": 0, "use": "sensitivity_only_no_ground_truth_timing_claim",
        "producer": {
            name: f"https://github.com/{PROJECT}/blob/{REVISION}/scripts/prosody_utils/{name}.py"
            for name in ("prosody_feature_extraction", "create_multi_labels", "generate_text_grid", "seperate_json")
        },
    }
    return summary, spans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("fetch", "verify"))
    args = parser.parse_args()
    result, spans = prepare(args.operation == "fetch")
    if args.operation == "fetch":
        save(ALIGNMENTS, spans)
        save(AUDIT, result)
    elif result != read(AUDIT) or spans != read(ALIGNMENTS):
        raise ValueError("Check published source timings")
    print(result["fit_only_gold_token_roles"], result["producer_forced_alignment"])


if __name__ == "__main__":
    main()
