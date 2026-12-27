import argparse
from functools import lru_cache

import numpy as np

from scripts import v6_delivery_data as data
from scripts import v6_delivery_infer as infer
from scripts import v6_delivery_metrics as measures
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_source as src

MAIN = data.PLAN["primary"]
WIDE, CONTROL = MAIN["comparison"]
PITCH = "pitch_level_clock"
SHUFFLED = "randomized_wide"
CHECKS = [
    "scripts/v6_delivery_metrics.py",
    "scripts/v6_delivery_score.py",
    "scripts/v6_translate_metrics.py",
]


def compare(rows, groups):
    draws = measures.bootstrap(groups, MAIN["bootstrap"], MAIN["seed"])
    comparisons = {}
    reference = [(WIDE, k) for k in infer.ARMS if k != WIDE]
    reference.extend(
        [
            ("mixed.grown.32677", "mixed.matched.32677"),
            ("listener_fixed", PITCH),
            ("oracle", "uniform"),
            ("oracle", "text"),
        ]
    )
    for left, right in reference:
        comparisons[left + "_vs_" + right] = {
            field: measures.contrast(
                [r[field] for r in rows[left]], [r[field] for r in rows[right]], groups, draws
            )
            for field in measures.BINARY
        }
    return comparisons


def criteria(effects, summary):
    main = effects[WIDE + "_vs_" + CONTROL]["both"]
    requirements = {
        "primary": main["delta"] >= 0.05 and main["interval"][0] > 0,
        "pitch": effects[WIDE + "_vs_" + PITCH]["both"]["interval"][0] > 0,
        "randomized": effects[WIDE + "_vs_" + SHUFFLED]["both"]["interval"][0] > 0,
    }
    return {
        "preference_checks": requirements,
        "preference_pass": all(requirements.values()),
        "free_recheck": True,
        "completed_without_failure": not any(x["failed"] for x in summary.values()),
        "human_evaluation": False,
        "production": False,
    }


def verify(rows, oracle, panel):
    if (
        len(panel) != MAIN["denominator"]
        or len(rows) != 2 * len(panel)
        or len(oracle) != len(rows)
        or any(set(r) != set(infer.ARMS) - {"oracle"} for r in rows)
        or any(set(r) != {"oracle"} for r in oracle)
    ):
        raise ValueError("Incorrect prediction coverage")
    for i in range(0, len(rows), 2):
        if any(rows[i][a] != rows[i + 1][a] for a in ("text", "uniform")):
            raise ValueError("Uninformative control was not constant within pair")


def grade(rows, oracle, panel, decode, training, specials, stops):
    verify(rows, oracle, panel)
    for group in (rows, oracle):
        for trial in group:
            for prediction in trial.values():
                if prediction != {"failure": "interrupted"}:
                    infer.validate(prediction, stops)
    groups = [a["family_id"] for a, b in panel]
    if len(set(groups)) != MAIN["expected_clusters"] or any(
        a["family_id"] != b["family_id"] or a["text"] != b["text"] for a, b in panel
    ):
        raise ValueError("Invalid grouped speech panel")
    scores = {arm: [] for arm in infer.ARMS}
    epsilon = data.PLAN["decoding"]["margin"]
    for i, pair in enumerate(panel):
        current = [rows[j] | oracle[j] for j in (2 * i, 2 * i + 1)]
        refs = [x["teacher_response"] for x in pair]
        baseline = [r["text"] for r in current]
        for name, grades in scores.items():
            grades.append(
                measures.grade(
                    [r[name] for r in current],
                    refs,
                    baseline,
                    stops,
                    decode,
                    training,
                    specials,
                    epsilon,
                )
            )
    summary = {k: measures.summarize(r) for k, r in scores.items()}
    if any(
        summary[control][key]
        for key in ("both", "reversed", "joint", "free", "words_both", "changed")
        for control in ("text", "uniform")
    ):
        raise ValueError("Impossible paired preference from identical outputs")
    effects = compare(scores, groups)
    return {
        "families": len(set(groups)),
        "arms": summary,
        "effects": effects,
        "gate": criteria(effects, summary),
    }


def score():
    from transformers import AutoTokenizer

    dependencies = {
        k: data.ps.committed(data.receipt(k)) for k in ("predictions", "requested", "posteriors")
    }
    signatures = data.pins(CHECKS)
    rows = infer.ledger(False)
    oracle = infer.ledger(True)
    panel = infer.roster()
    y = np.array([probe.NAMES.index(m["delivery"]) for pair in panel for m in pair])
    post = probe.posteriors()
    recognition = {k: measures.recognition(y, q) for k, q in post.items()}
    groups = src.pairs(src.read_index(), src.DATA["totals"])
    record = data.read("language")
    excluded = set(record["inputs"]["train"]["over_limit"])
    training = {
        x["teacher_response"].strip()
        for p in groups["train"]
        for x in p
        if x["utterance_id"] not in excluded
    }
    tok = AutoTokenizer.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)

    @lru_cache(maxsize=8192)
    def words(tokens):
        if any(i >= len(tok) for i in tokens):
            raise ValueError("Generated ID outside vocabulary")
        return tok.decode(
            list(tokens), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    result = grade(
        rows,
        oracle,
        panel,
        lambda ids: words(tuple(ids)),
        training,
        set(tok.all_special_ids),
        record["stops"],
    )
    result.update(recognition=recognition, locks=dependencies, code=signatures)
    data.seal("test", result)
    for name, r in result["arms"].items():
        print(name, r["both"], r["reversed"], r["free"], r["finished"], r["failed"])
    print(result["effects"][WIDE + "_vs_" + CONTROL]["both"])
    print(result["gate"])


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    score()
