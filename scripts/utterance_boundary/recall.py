from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import process_time

from adaptive_s2s.textutil import tokens
from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.__main__ import CODE, DESIGN, ROOT, check_lock, design, save
from scripts.utterance_boundary.gold import DATA, corpus, source
from scripts.utterance_boundary.metrics import CAPS, memory
from scripts.utterance_boundary.positions import CLASSES, END, compare, reference_step, sites, tags
from scripts.utterance_boundary.replay import CHUNKS
from scripts.utterance_boundary.sources import digest

PLAN = ROOT / "recall_protocol.json"
RESULTS = ROOT / "recall.jsonl"
CORPORA = (*DATA, "diagnostic")
ORIGINAL = "current_legacy"
SHARED = "candidate_shared"
STAGES = (("current", "candidate"), (ORIGINAL, SHARED))


def plan():
    paths = [CODE / f"{stem}.py" for stem in ("gold", "positions", "recall")]
    paths.append(Path("tests/test_utterance_boundary_recall.py"))
    return {
        "parent": digest(DESIGN),
        "frozen_code": {str(path): digest(path) for path in paths},
        "source_bytes": DATA,
        "source_documentation": [
            "https://universaldependencies.org/treebanks/en_ewt/index.html",
            "https://universaldependencies.org/treebanks/en_gum/index.html",
            "https://universaldependencies.org/misc.html",
            "https://gucorpling.org/gum/",
            "https://aclanthology.org/2020.nlposs-1.15/",
        ],
        "selection": {
            "ewt": "UD_English_EWT_r2.17_test_every_paragraph",
            "gum": "UD_English_GUM_r2.17_test_every_paragraph",
            "spacing": "document_and_paragraph_reset_text_field_verbatim_default_space_honor_final_SpaceAfter_No",
            "golden": "pySBD_English_Golden_Rules_all_with_exact_reconstruction",
            "diagnostic": "author_constructed_minimal_pairs_standalone_tails_and_explicit_multisentence_cases",
            "no_pooling": "keep_sources_separate_no_test_tuning",
        },
        "primary": {"cap": 0, "mode": "pieces", "paired": [ORIGINAL, SHARED],
                    "safety": "false_over_internal", "recall": "on_time_plus_late_one_plus_late_many_over_terminal"},
        "schedule": {"caps": CAPS, "modes": CHUNKS, "eos": "one_event_after_input", "time_unit": "input_events",
                     "due": "chunk_with_first_whitespace_after_stop",
                     "wait": "extra_events_to_first_confirmed_segment_containing_stop_including_omissions",
                     "idle": "no_more_tokens_before_eos_bare_or_one_final_space_preview_at_idle_requires_exact_flush",
                     "first_held": "no_lexical_segment_yet_confirmed_at_idle",
                     "idle_eligibility": "lexical_final_sentence", "no_audio_or_wall_time": True},
        "stage": {
            "current_candidate": "stream_only",
            "legacy_suffix": "original_onnx_kokoro_gap_and_lexical_filter",
            "shared_suffix": "guarded_onnx_kokoro_gap_and_lexical_filter",
            "end_only": "all_text_submitted_at_eos",
            "pause": "adjacent_lexical_calls_in_same_submission_with_explicit_silence_inserted_between_only",
            "other_calls": "separate_submissions_no_inferred_silence",
        },
        "labels": {
            "offset": "end_of_speakable_prefix",
            "gold": "all_within_paragraph_adjacencies_with_lexical_tokens_on_both_sides",
            "nonlexical": "retain_in_input_and_count_separately_without_assigning_recall",
            "terminal": "spaced_gold_with_terminal_punctuation",
            "unmarked": "other_spaced_gold",
            "unspaced": "gold_without_whitespace",
            "internal": "interior_terminal_gaps_outside_all_gold_offsets_including_nonlexical_gold",
            "false": "internal_gap_split",
            "extra": "nonterminal_splits_outside_gold_including_intentional_clauses_and_caps",
            "fixed_by_renderer": "original_false_split_retained_by_candidate_stream_with_legacy_renderer_only",
            "lost_to_renderer": "original_true_split_retained_by_candidate_stream_with_legacy_renderer_only",
            "lost": "terminal_exact_under_original_only",
            "recovered": "terminal_exact_under_candidate_only",
            "late_one": "exact_one_event_after_due",
            "late_many": "exact_at_least_two_events_after_due",
            "expression": END.pattern,
            "overlapping_surface_slices": CLASSES,
            "additional_slices": ["one_word", "multi", "same_speaker", "question", "exclamation", "closed_quote"],
            "missing_counter": 0,
        },
        "audit": "source_order_paragraph_index_offset_step_plus_SHA256_of_all_paths_before_aggregation",
        "statistics": "descriptive_counts_per_source_cap_and_chunking_no_pooling_of_repeated_schedules",
    }


def score_site(c, site, path, due, eos):
    at = path.edges.get(site.offset)
    pause = site.offset in path.silence
    if site.kind == "internal":
        c["internal"] += 1
        c["false"] += at is not None
        c["false_pause"] += pause
        return
    c["gold"] += 1
    c["gold_kept"] += at is not None
    c[site.kind] += 1
    if site.kind != "terminal":
        c[site.kind + "_kept"] += at is not None
        return
    c["pause"] += pause
    if at is None:
        c["omitted"] += 1
    elif at <= due:
        c["on_time"] += 1
    elif at == due + 1:
        c["late_one"] += 1
    else:
        c["late_many"] += 1
    wait = max(0, path.available(site.offset, eos) - due)
    c["wait_sum"] += wait
    c["wait_max"] = max(c["wait_max"], wait)
    c["wait_over_one"] += wait > 1
    c["wait_over_eight"] += wait > 8


def paired(c, site, a, b, due, eos, candidate_legacy=None):
    i, j = site.offset, site.kind
    old, new = a.edges.get(i), b.edges.get(i)
    if candidate_legacy is not None and old is not None and new is None and i in candidate_legacy.edges:
        if j == "internal":
            c["fixed_by_renderer"] += 1
        if j == "terminal":
            c["lost_to_renderer"] += 1
    if j == "internal":
        c["fixed"] += old is not None and new is None
        c["introduced"] += old is None and new is not None
    if j != "terminal":
        return
    c["lost"] += old is not None and new is None
    c["recovered"] += old is None and new is not None
    c["lost_immediate"] += old is not None and old <= due and (new is None or new > due)
    c["gained_immediate"] += new is not None and new <= due and (old is None or old > due)
    c["later_kept"] += old is not None and new is not None and new > old
    c["earlier_kept"] += old is not None and new is not None and new < old
    d = b.available(i, eos) - a.available(i, eos)
    c["later_text"] += d > 0
    c["earlier_text"] += d < 0
    c["max_extra_events"] = max(c["max_extra_events"], d)
    c["extra_events_sum"] += d


def audit(key, site, paths, due):
    steps = {name: path.edges.get(site.offset) for name, path in paths.items()}
    print(json.dumps({"case": key, "kind": site.kind, "offset": site.offset, "tags": site.tags,
                      "due": due if site.kind != "internal" else None, "steps": steps}, sort_keys=True))


def collect(name, folder, inspect=None):
    totals = Counter()
    summaries, pairs, final = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    proof = hashlib.sha256()
    for key, passage in corpus(name, folder):
        indexed, marked = sites(passage)
        inside = {s.offset for s in indexed if s.kind == "internal"}
        totals["passages"] += 1
        totals["sentences"] += len(passage.parts)
        totals["nonlexical"] += len(passage.separators) - sum(s.kind != "internal" for s in indexed)
        totals["unspaced_raw"] += passage.separators.count("")
        totals["lexical_final"] += bool(tokens(speakable(passage.parts[-1])))
        proof.update(repr((key, indexed, sorted(marked))).encode())
        for cap in CAPS:
            for mode in CHUNKS:
                if inspect is not None and inspect != (cap, mode):
                    continue
                clocks, paths, idle = compare(passage, mode, cap)
                proof.update(repr((key, cap, mode, clocks, paths, idle)).encode())
                if idle and tokens(speakable(passage.parts[-1])):
                    tail = speakable(passage.parts[-1])
                    punctuated = any(m.end() == len(tail) for m in END.finditer(tail))
                    groups = ("all", "terminal" if punctuated else "unmarked", *tags(tail))
                    for arm, states in idle.items():
                        for suffix, (status, first_held) in states.items():
                            for group in groups:
                                c = final[cap, arm, suffix, group]
                                c["n"] += 1
                                c[status] += 1
                                c["first_held"] += first_held
                for arm, path in paths.items():
                    c = summaries[cap, mode, arm, "all"]
                    c["passages"] += 1
                    c["extra"] += len(set(path.edges) - marked - inside)
                    c["text_changes"] += path.changed_text
                    c["word_changes"] += path.changed_words
                    c["segments"] += len(path.ends)
                for site in indexed:
                    due, eos = reference_step(site, clocks), len(clocks) + 1
                    if inspect is not None:
                        audit(key, site, paths, due)
                    for arm, path in paths.items():
                        score_site(summaries[cap, mode, arm, "all"], site, path, due, eos)
                        if mode == "pieces" and arm in (ORIGINAL, SHARED):
                            for tag in site.tags:
                                score_site(summaries[cap, mode, arm, tag], site, path, due, eos)
                    for before, after in STAGES:
                        legacy = paths["candidate_legacy"] if after == SHARED else None
                        paired(pairs[cap, mode, after, "all"], site, paths[before], paths[after], due, eos, legacy)
                        if mode == "pieces" and after == SHARED:
                            for tag in site.tags:
                                paired(pairs[cap, mode, after, tag], site, paths[before], paths[after], due, eos, legacy)
        memory()
    yield {"source": name, "table": "flow", "proof": proof.hexdigest(), **totals}
    for table, rows in (("accuracy", summaries), ("paired", pairs), ("idle", final)):
        fields = ("cap", "mode", "arm", "group") if table != "idle" else ("cap", "arm", "suffix", "group")
        for key, values in sorted(rows.items()):
            if table == "accuracy" and values["terminal"] != sum(values[k] for k in (
                    "on_time", "late_one", "late_many", "omitted")):
                raise ValueError("Lost a terminal")
            if table == "idle" and values["n"] != sum(values[k] for k in ("held", "confirmed", "preview")):
                raise ValueError("Lost a tail")
            yield {"source": name, "table": table, **dict(zip(fields, key, strict=True)),
                   **{k: v for k, v in values.items() if v}}


def evaluate(folder):
    yield json.dumps({"protocol": digest(PLAN)}) + "\n"
    for name in CORPORA:
        start = process_time()
        for row in collect(name, folder):
            yield json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        print(name, "peak_mib", memory(), "cpu_seconds", round(process_time() - start, 3), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fetch", "register", "score", "check", "audit"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--source", choices=CORPORA, default="diagnostic")
    parser.add_argument("--cap", type=int, choices=CAPS, default=0)
    parser.add_argument("--mode", choices=CHUNKS, default="pieces")
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if args.stage != "register" and not args.folder:
        parser.error("Provide an explicit local folder for the reference data")
    check_lock(DESIGN, design())
    if args.stage == "register":
        save(PLAN, plan())
        return
    check_lock(PLAN, plan())
    if args.stage == "fetch":
        for name in DATA:
            source(args.folder, name, fetch=True)
            print(name, DATA[name][1])
    elif args.stage == "audit":
        list(collect(args.source, args.folder, (args.cap, args.mode)))
    else:
        values = "".join(evaluate(args.folder)).encode()
        if args.stage == "score" and not RESULTS.exists():
            with RESULTS.open("xb") as handle:
                handle.write(values)
        if RESULTS.read_bytes() != values:
            raise ValueError("Result reproduction failed")
        if args.stage == "check":
            snapshot = subprocess.check_output(["git", "show", f"HEAD:{RESULTS}"], timeout=5, stdin=subprocess.DEVNULL)
            if snapshot != values:
                raise ValueError("Result differs from the committed aggregate")
        print(RESULTS, digest(RESULTS), "peak_mib", memory())


if __name__ == "__main__":
    main()
