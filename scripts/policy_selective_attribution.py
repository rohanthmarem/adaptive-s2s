import argparse
import json
import mmap
from collections import Counter
from pathlib import Path

from scripts import policy_confidence_panel as panel
from scripts import policy_selective_native_data as data
from scripts import policy_selective_native_review as review
from scripts import policy_selective_native_score as score

OUTPUT = data.ROOT / "attribution.json"
DEFER = frozenset("QSN")
UNKNOWN = frozenset("FX")


def reader_evidence(source):
    directories = set()
    reader_fields = {b'"speaker"', b'"reader"', b'"speaker_id"', b'"reader_id"', b'"user_id"'}
    n = matches = explicit = 0
    for row in data.spans(source):
        n += 1
        explicit += int(bool(reader_fields.intersection(row)))
        a, b = row[b'"file_path"']
        path = json.loads(source[a:b])
        directory, _, name = path.replace("\\", "/").rpartition("/")
        directories.add(panel.digest(directory))
        matches += name == data.project_value(source, row, "file")
    return {
        "rows": n, "explicit_reader_fields": explicit,
        "distinct_parent_directories": len(directories), "filename_matches": matches,
    }


def group_audit():
    result = {}
    for name in data.spec()["source"]["transcribers"]:
        with data.metadata(name).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            result[name] = reader_evidence(raw)
    if any(r["explicit_reader_fields"] for r in result.values()):
        raise ValueError("Verify documented reader identifiers before grouping")
    return {"reader_attribution": "unavailable_no_explicit_reader_map", "public_metadata": result}


def costs(pairs):
    reviewed = [(base, candidate) for base, candidate in pairs if not {base, candidate} & UNKNOWN]
    return {
        "eligible_pairs": len(reviewed),
        "excluded": len(pairs) - len(reviewed),
        "new_deferral_by_prior_outcome": dict(Counter(
            base for base, candidate in reviewed if base not in DEFER and candidate in DEFER
        )),
        "former_deferral_by_current_outcome": dict(Counter(
            candidate for base, candidate in reviewed if base in DEFER and candidate not in DEFER
        )),
        "prior_correct_outcomes": dict(Counter(b for a, b in reviewed if a == "C")),
        "prior_wrong_outcomes": dict(Counter(b for a, b in reviewed if a == "W")),
    }


def report():
    saved = data.locked(score.RESULT)
    inputs = review.context()
    cohort, outputs, _ = inputs
    labels = review.unblind(review.PRIMARY, inputs)
    details = review.unblind(review.FOLLOWUP, inputs)
    records = []
    totals = {}
    for key in cohort:
        pattern = "".join(labels[key, k] for k in score.ARMS)
        records.append([key, pattern, [details.get((key, k)) for k in score.ARMS]])
    for arm in score.ARMS:
        observed = Counter(labels[key, arm] for key in cohort)
        if observed != saved["all"]["arms"][arm]["codes"]:
            raise ValueError("Inconsistent masked counts")
        totals[arm] = {
            "defer_Q_S_N": sum(observed[code] for code in DEFER),
            "explicit_unknown": sum(
                labels[key, arm] not in UNKNOWN
                and panel.tokens(outputs[key, arm]["answer"]) == panel.tokens("I don't know")
                for key in cohort
            ),
        }
    return {
        "scope": "additional_descriptive_attribution_after_prediction_lock",
        "results": panel.fingerprint(score.RESULT), "script": panel.fingerprint(Path(__file__)),
        "grouping": group_audit(),
        "question_count": len(records),
        "question_rows_digest": panel.digest(panel.packed(sorted(records))),
        "counts_by_pattern_ABCD": dict(Counter(r[1] for r in records)),
        "deferrals": totals,
        "C_vs": {
            arm: costs([(labels[key, arm], labels[key, "C"]) for key in cohort])
            for arm in ("A", "B", "D")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "verify"])
    args = parser.parse_args()
    data.local()
    summary = report()
    if args.stage == "audit":
        panel.freeze(OUTPUT, summary)
    if panel.read(OUTPUT) != summary:
        raise ValueError("Question attribution changed")
    print(panel.packed({k: summary[k] for k in ("grouping", "question_count", "deferrals", "C_vs")}))
