from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import reasoning_styletalk_fit as fit
from scripts import reasoning_styletalk_model as model
from scripts import v6_style_custody as custody
from scripts import v6_style_join as ranks
from scripts.reasoning_direct_store import ROOT, read, require, save
from scripts.reasoning_styletalk_release import effective_size, training_bytes
from scripts.v6_style_join import PRIMARY

CAPTURE = "812c405e7b26a62eafec0021fba410c12bcb40c0c2860ff544eb7f3de2b626ed"
REASON = ROOT / "experiments/reasoning/styletalk"
HANDOFF = custody.STUDY / "style_custody.json"
RESULT = custody.STUDY / "style_test.json"
COMPARE = ("wide_soft", "small_wide_mean_soft")
SLICE_ARMS = (
    PRIMARY,
    *COMPARE,
    *model.PRIORITY,
    "pitch_level_clock_soft",
    "static32_soft",
    "small_hard",
    "circular_audio_soft",
    "oracle",
)


def stamp():
    path = REASON / "blind_capture_lock.json"
    require(custody.tracked(path) == CAPTURE, "lock")
    return read(path)


def match(lock, summary, guard, fingerprint):
    require(guard["ok"] is True and guard["pin"] == CAPTURE, "capture_failed")
    require(
        summary["graded"] is False
        and summary["input"] == lock["blind"]
        and summary["custody"] == lock["custody"]
        and summary["training_receipt"] == lock["fit"]
        and summary["predictions"] == fingerprint
        and len(fingerprint) == 64
        and summary["scorer"] == lock["files"]["scripts/reasoning_styletalk_blind.py"],
        "proof",
    )
    for key in ("primary", "selected", "predictor"):
        require(summary[key] == lock["frozen_decisions"][key], "affected_predictor")
    expect = lock["expected"]
    require(
        summary["arms"] == sorted(ranks.ARMS) and len(summary["arms"]) == expect["arms"],
        "prediction_arms",
    )
    for key in ("queries", "coverage_only", "ranked_queries", "primary_orders", "triple_orders"):
        require(summary[key] == expect[key], "capture_count")
    require(
        summary["orders"] == expect["permutations"]
        and summary["option_scores"] == expect["distinct_query_options_ranked"],
        "option_slots",
    )


def csv_records(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)


def gold(raw):
    result = {}
    for record in csv_records(raw):
        key = fit.key_for(fit.canonical(record["curr_audio_id"]))
        require(key not in result, "duplicate_source")
        labels = tuple(
            axis.index(record["curr_" + name])
            for name, axis in zip(model.NAMES, model.AXES, strict=True)
        )
        result[key] = (labels, fit.text_hash(record["res_text"]))
    return result


def words(text):
    return {
        t
        for t in model.tokens(model.SPEAKER.sub(" ", fit.canonical(text)))
        if any(c.isalpha() for c in t)
    }


def vocabulary(raw):
    return {
        token
        for row in csv_records(raw)
        for k in ("context", "curr_text", "res_text")
        for token in words(row[k])
    }


def panel(items, selected):
    require(items and selected in model.PRIORITY, "primary_basis")
    names = ranks.ORDERED
    contrast = [
        (PRIMARY, selected),
        ("wide_soft", PRIMARY),
        ("small_wide_mean_soft", PRIMARY),
        ("small_wide_mean_soft", "wide_soft"),
        (PRIMARY, "small_hard"),
        (PRIMARY, "circular_audio_soft"),
        (PRIMARY, "reversed_audio_in_context_soft"),
    ]
    m = np.array([[x.complete[k] for k in names] for x in items])
    intervals = ranks.effects(m, names, [x.component for x in items], contrast)
    sizes = Counter(x.component for x in items if x.kept)
    sections = {}
    raw_count = sum(r.size for r in items)
    for k, total in zip(names, m.sum(0).tolist(), strict=True):
        covered = sum(x.covered[k] for x in items)
        correct = sum(x.correct[k] for x in items)
        sections[k] = {
            "both": total,
            "accuracy": total / len(items),
            "correct": correct,
            "covered": covered,
            "turn_accuracy": correct / raw_count,
            "coverage": covered / raw_count,
        }
    return {
        "total": len(items),
        "kept": sum(sizes.values()),
        "turns": raw_count,
        "available_components": len(sizes),
        "effective": effective_size(list(sizes.values())),
        "effects": intervals,
        "arms": sections,
    }


def describe(items):
    return {
        "kept": len(items),
        "complete": {k: sum(t.complete[k] for t in items) for k in SLICE_ARMS},
    }


def style(items):
    correct = defaultdict(list)
    for item in items:
        for k, v in item.styles.items():
            correct[k].extend(v)
    available = sum(x.size for x in items if x.kept)
    require(correct and all(len(v) == available for v in correct.values()), "style_count")
    return {
        k: {
            "available": len(v),
            "correct": np.sum(v, axis=0).tolist(),
            "accuracy": np.mean(v, axis=0).tolist(),
        }
        for k, v in correct.items()
    }


def summarize(items, selected, vocab):
    sizes = Counter((x.size, x.kept) for x in items)
    require(
        sizes == {(1, False): 10, (1, True): 110, (2, False): 18, (2, True): 324, (3, True): 18},
        "retention",
    )
    baseline = [x for x in items if x.size == 2]
    main = panel(baseline, selected)
    repeated = [x for x in baseline if x.kept]
    triple = panel([x for x in items if x.size == 3], selected)
    main["slices"] = {
        "emotion_change_only": describe([x for x in repeated if x.polarity]),
        "known_current_words": describe([x for x in repeated if words(x.current) <= vocab]),
        "new_current_words": describe([x for x in repeated if words(x.current) - vocab]),
        "constant_emotion_or_other_axis_change": describe([x for x in repeated if not x.polarity]),
    }
    counts = {k: v["both"] for k, v in main["arms"].items()}
    decision = ranks.decide(main["effects"][f"{PRIMARY}-{selected}"], counts, main["effective"])
    return {
        "primary": PRIMARY,
        "selected": selected,
        "decision": decision,
        "voice_identity": False,
        "slices": "current_casefolded_word_types_excluding_speaker_markers_vs_all_training_text",
        "orders": "all_permutations_exact_after_index_restoration",
        "metric": "complete_dialogue",
        "bootstrap": {
            "draws": 10000,
            "seed": 60281,
            "unit": "connected_component",
            "retain": "dialogue_count",
        },
        "missing": "zero_over_original_denominators",
        "dyads": main,
        "triples": triple,
        "singles": {"total": 120, "kept": 110},
        "label_order": model.NAMES,
        "style": style(items),
        "generation_measured": False,
        "independent_voice": False,
    }


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate_field")
    return result


def invalid(_):
    raise ValueError("nonfinite")


def rows(path, pin, count):
    require(custody.regular(path) == pin and path.stat().st_size <= 64 * 2**20, "score_digest")
    result = []
    with path.open("rb") as stream:
        for line in stream:
            require(
                len(result) < count and len(line) <= 2**17 and line.endswith(b"\n"),
                "extra_prediction",
            )
            result.append(json.loads(line, object_pairs_hook=unique, parse_constant=invalid))
    require(len(result) == count and custody.regular(path) == pin, "lost_prediction")
    return result


def same_distribution(expected, saved):
    for x, y in zip(expected, ranks.distribution(saved), strict=True):
        require(np.allclose(x, y, atol=1e-12, rtol=0), "text_posterior")


def replay_words(predictor, roster, predictions):
    for query, record in zip(roster, predictions, strict=True):
        prompt = ranks.challenge(query)
        raw = predictor.logits("p", model.features(prompt.words))
        same_distribution(model.posterior(raw), record["prior"])
        for i, option in enumerate(prompt.options):
            target = predictor.candidate(prompt.words, option)
            same_distribution(target.posterior, record["replies"][i])
            if len(prompt.options) > 1:
                for key, value in (
                    ("lexical_only", target.lexical),
                    ("reply_only", target.unigram),
                ):
                    require(abs(record["scores"][key][i] - value) <= 1e-12, "lexical_score")


RECEIPT = REASON / "blind_capture.json"
APPROVED = "55e81d1753369c49545c1da77dee02ad5875aca5febf74931e6eb9295ccc1164"


def check_archive(report, guard, result, summary, checksum):
    require(report["phase"] == "capture" and report["graded"] is False, "unexpected_receipt")
    require(
        report["guard"] == guard
        and report["result"] == result
        and guard["result"] == checksum
        and result["pin"] == CAPTURE
        and result["freeze"] == guard["freeze"]
        and report["predictions"] == summary["predictions"],
        "attempt",
    )
    extras = {"pin", "freeze", "status_epoch", "completed"}
    require(
        set(summary).isdisjoint(extras)
        and set(result) == set(summary) | extras
        and all(result[k] == v for k, v in summary.items()),
        "wrong_attempt",
    )


def capture(pin):
    from scripts import reasoning_styletalk_blind as blind
    from scripts import reasoning_styletalk_blind_stage as stage

    require(pin == APPROVED == custody.tracked(RECEIPT), "capture_receipt")
    lock = stamp()
    require(
        stage.verify("capture", CAPTURE) == lock and custody.tracked(HANDOFF) == lock["custody"],
        "release_chain",
    )
    report = read(RECEIPT)
    folder = ROOT / report["attempt"]
    require(
        folder.parent == blind.OUTPUT
        and folder.resolve() == folder
        and ROOT / report["private_directory"] == folder / "sealed",
        "invalid_attempt",
    )
    files = {"guard.json", "result.json", "worker.log", "sealed/summary.json"}
    require(
        {k: custody.regular(folder / k) for k in files} == report["artifacts"], "artifact_change"
    )
    guard = read(folder / "guard.json")
    result = read(folder / "result.json")
    summary = read(folder / "sealed/summary.json")
    check_archive(report, guard, result, summary, report["artifacts"]["result.json"])
    path = folder / "sealed/predictions.jsonl"
    match(lock, summary, guard, custody.regular(path))
    return summary, path


def check_inputs():
    record = read(HANDOFF)
    outcome = record["result"]
    source = custody.WORK / "outcome.json"
    require(
        outcome == read(source)
        and custody.regular(source) == record["outcome"]
        and custody.authorize(custody.LOCK, outcome["registration"]) == outcome["fit"],
        "training_proof",
    )
    custody.verify(outcome["release"])
    return outcome


def score(pin):
    from scripts import reasoning_styletalk_blind as blind

    summary, path = capture(pin)
    outcome = check_inputs()
    frozen, _, _ = blind.training()
    roster = read(custody.WORK / "blind/roster.json")
    predictions = rows(path, summary["predictions"], summary["queries"])
    replay_words(frozen, roster, predictions)
    _, prior = custody.au.frozen(custody.AUDIO)
    vocab = vocabulary(training_bytes(prior))
    ledger = read(custody.WORK / "restricted/ledger.json")
    raw = custody.read_pinned(custody.SOURCE / "eval.csv", 394205, outcome["annotations"])
    labels = gold(raw)
    require(len(labels) == 858, "labels")
    data = ranks.join(ledger, roster, predictions, labels)
    publication = summarize(data, summary["selected"], vocab)
    require(
        capture(pin) == (summary, path)
        and check_inputs() == outcome
        and custody.regular(custody.SOURCE / "eval.csv") == outcome["annotations"],
        "changed_inputs",
    )
    code = {
        k: custody.tracked(Path(__file__).resolve().with_name(k + ".py"))
        for k in ("v6_style_join", "v6_style_results")
    }
    return publication | {
        "capture": pin,
        "lock": CAPTURE,
        "code": code,
        "predictions": summary["predictions"],
        "timing": summary["timing"],
        "custody": summary["custody"],
        "training": summary["training_receipt"],
        "predictor": summary["predictor"],
        "text_replay": len(roster),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        require(not RESULT.exists() and not RESULT.is_symlink(), "existing_result")
    output = score(args.pin)
    if not args.verify:
        save(RESULT, output)
    require(read(RESULT) == json.loads(json.dumps(output, allow_nan=False)), "result_mismatch")
    print(custody.regular(RESULT), output["decision"], flush=True)


if __name__ == "__main__":
    main()
