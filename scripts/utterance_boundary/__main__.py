from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path
from time import process_time

from scripts.utterance_boundary.candidate import EXTENSION, MAX_ENCLOSED
from scripts.utterance_boundary.controls import SYSTEMS
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.metrics import CAPS, latency, matrix, memory, overhead
from scripts.utterance_boundary.replay import CHUNKS
from scripts.utterance_boundary.sources import (
    MELD, MELD_HASH, SEED, STRATA, TRACES, digest, fingerprint, held, labeled, terms, trace_keys,
)

CODE = Path("scripts/utterance_boundary")
ROOT = Path("experiments/synthesis/boundary")
DESIGN = ROOT / "protocol.json"
DEV = ROOT / "development.json"
ANNOTATIONS = CODE / "constraints.py"
SEAL = ROOT / "annotation_lock.json"
HELD = ROOT / "dialogue.json"
TIMINGS = ROOT / "decoder.json"
RUNTIME = ROOT / "overhead.json"
DEV_CAPS = (0, 4, 2, 6)


def serialize(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    encoded = serialize(data)
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Conflicting immutable result at {path}")
    else:
        with path.open("xb") as handle:
            handle.write(encoded)
    print(path, digest(path))


def check_lock(path, data):
    snapshot = subprocess.check_output(["git", "show", f"HEAD:{path}"], timeout=5, stdin=subprocess.DEVNULL)
    if snapshot != path.read_bytes() or snapshot != serialize(data):
        raise ValueError(f"Uncommitted or changed method at {path}")


def design():
    names = ("__main__", "candidate", "controls", "development", "metrics", "replay", "sources")
    paths = [CODE / f"{name}.py" for name in names] + [
        Path(name) for name in ("src/inkling_duplex/phrases.py", "src/inkling_duplex/llm.py",
                               "src/adaptive_s2s/tts.py", "src/adaptive_s2s/textutil.py",
                               "tests/test_utterance_boundary.py")
    ]
    dev = list(cases())
    return {
        "code": {str(p): digest(p) for p in paths}, "python": platform.python_version(),
        "development": {"file": digest(DEV), "n": len(dev), "caps": DEV_CAPS,
                        "order": fingerprint([(v.key, v.text, v.spans, v.deadlines) for v in dev])},
        "mode": "offline_speech_text_only", "render_audio": False, "production_change": False,
        "candidate": "bounded_orthographic_context_shared_with_Kokoro_sentence_filter",
        "end_only": "all_input_at_flush", "one_later": "one_extra_piece_after_current_cut_without_preview",
        "veto": "current_scan_with_ambiguous_end_and_balanced_double_quote_filter_at_every_cut",
        "current": "unmodified_repository_splitter", "systems": tuple(SYSTEMS),
        "renderer": {"legacy": "existing_SENTENCE_GAP", "shared": "veto_unsafe_existing_gaps",
                     "check": "tokens_filter_and_call_text_only", "clock": "before_model_create"},
        "caps": CAPS, "default_cap": 0, "first_min_words": 2, "subsequent_min_words": 8,
        "cap_fallback": "last_safe_gap_at_or_before_cap_after_at_least_two_words_otherwise_extend",
        "max_extension_words": EXTENSION, "max_enclosed_words": MAX_ENCLOSED,
        "held": {"local_hub_csv": MELD, "sha256": MELD_HASH, "projection": ["Utterance", "Dialogue_ID"],
                 "eligibility": "at_least_two_speakable_words_no_casefolded_duplicate_or_development_or_trace_overlap",
                 "sample": "fixed_SHA_order_without_replacement_random_first_then_risk_enrichment",
                 "seed": SEED, "strata": list(STRATA.items()), "outcome_unit": "utterance"},
        "annotation": {
            "method": "single_agent_text_review_after_design_commit_before_system_outputs",
            "indices": "one_based_nonempty_rendered_words",
            "protected": ["title_plus_name", "spaced_or_compact_initials", "abbreviation_and_lexical_complement",
                          "numeric_date_price_time_quantity_or_identifier", "paired_quote_or_parenthesis",
                          "interior_of_url_or_compound_token"],
            "protected_failure": "normalized_end_offset_strictly_inside_interval",
            "landmark": "first_clear_pause_after_at_least_two_words_and_before_continuation_when_unambiguous",
            "immediate": "same_chunk_as_first_whitespace", "contextual": "same_chunk_as_first_following_nonspace",
            "contextual_types": ["numeric_terminal", "abbreviation_terminal", "calendar_terminal"],
            "missing_landmark": "retain_row_do_not_impute", "lock": "committed_ordered_word_ranges_before_scoring",
        },
        "metrics": {
            "primary": "utterances_with_any_protected_split_across_all_challenges",
            "matched": ["emitted_phrase", "after_legacy_gap", "after_shared_gap", "protected_previews",
                        "text_equality", "exact_deadline_gap", "any_first_by_deadline", "chunk_stability",
                        "idempotent_preview", "space_and_flush_equivalence", "cap_overdue", "preview_reuse"],
            "latency_proxy": {"unit": "input_events", "eos": "one_event_after_text", "schedules": CHUNKS,
                              "pieces": "words_or_individual_punctuation_with_leading_space",
                              "bursts": [1, 4, 2, 7, 1, 3, 5, 1]},
            "measured": {"files": TRACES, "unit": "ms_since_original_decode_start",
                         "first": "first_confirmed_phrase_or_total_s_at_flush",
                         "render": "start_of_last_uninterrupted_exact_preview_else_confirmation",
                         "scope": "token_availability_no_render_playback_or_wall_clock_speedup",
                         "pairing": "same_140_rows_per_arm_including_repeated_replies"},
            "overhead": "one_warmup_then_five_rotated_interleaved_passes_wall_us_feed_preview_flush",
            "p95": "nearest_rank", "multiplicity": "descriptive_only_no_population_inference",
            "selection": "no_held_tuning", "failures": "retain_all_by_source_order_and_deterministic_audit",
        },
        "sources": [
            "https://www.unicode.org/reports/tr29/tr29-49.html#Sentence_Boundary_Rules",
            "https://unicode-org.github.io/icu/userguide/boundaryanalysis/",
            "https://github.com/unicode-org/cldr/blob/main/common/segments/en.xml",
            "https://www.w3.org/TR/ssml-sayas/",
            "https://aclanthology.org/2020.findings-emnlp.346/",
            "https://aclanthology.org/P19-1050/",
        ],
    }


def review(family):
    rows, info = held()
    print(info)
    if family == "trace":
        rows = list(trace_keys().values())
    for case in rows:
        if case.family == family:
            print(case.key, " ".join(f"{n}={m[0]}" for n, m in enumerate(terms(case), 1)))


def annotation_plan():
    rows, info, measured = labeled()

    def coverage(values):
        return {"n": len(values), "protected": sum(bool(r.spans) for r in values),
                "landmarks": sum(bool(r.deadlines) for r in values),
                "families": dict(Counter(r.family for r in values)),
                "check": fingerprint([(r.key, r.spans, r.deadlines) for r in values])}

    return {"protocol": digest(DESIGN), "constraints": digest(ANNOTATIONS), "selection": info,
            "dialogue": coverage(rows), "decoder": coverage([r for r, _ in measured])}


def report(rows, caps):
    return {str(cap): matrix(rows, cap) for cap in caps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "review", "label", "score", "overhead", "audit", "check"))
    parser.add_argument("--family", choices=(*STRATA, "trace"), default="random")
    parser.add_argument("--arm", choices=tuple(SYSTEMS), default="candidate")
    parser.add_argument("--cap", type=int, choices=DEV_CAPS, default=0)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    begin = process_time()
    if args.stage == "register":
        save(DEV, report(list(cases()), DEV_CAPS))
        save(DESIGN, design())
    else:
        check_lock(DESIGN, design())
        if args.stage == "review":
            review(args.family)
            return
        seal = annotation_plan()
        if args.stage == "label":
            save(SEAL, seal)
            return
        check_lock(SEAL, seal)
        rows, _, measured = labeled()
        if args.stage == "audit":
            if not args.development and args.cap not in CAPS:
                raise ValueError("Unregistered dialogue word cap")
            matrix(list(cases()) if args.development else rows, args.cap, audit=args.arm)
            return
        if args.stage == "overhead":
            results = overhead(measured)
            if RUNTIME.exists():
                print(json.dumps(results))
            else:
                save(RUNTIME, {"lock": digest(SEAL), "runs": results, "peak_mib": memory()})
        else:
            store = save if args.stage == "score" else check_lock
            store(HELD, {"lock": digest(SEAL), "runs": report(rows, CAPS)})
            store(TIMINGS, {"lock": digest(SEAL), **latency(measured)})
            if args.stage == "check":
                check_lock(DEV, report(list(cases()), DEV_CAPS))
                print("All four development and both held caps reproduced")
    print("peak_mib", memory(), "cpu_seconds", round(process_time() - begin, 3))


if __name__ == "__main__":
    main()
