from __future__ import annotations

import argparse
import hashlib
import os
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path
from time import process_time

from adaptive_s2s.textutil import tokens
from inkling_duplex.phrases import speakable
from scripts.utterance_boundary.__main__ import (
    CODE, DESIGN, ROOT, SEAL, annotation_plan, check_lock, design, save,
)
from scripts.utterance_boundary.controls import SYSTEMS
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.fresh import DEV, RELATIONS, development_source, previous_texts, validation
from scripts.utterance_boundary.metrics import CAPS, clock, memory, movement
from scripts.utterance_boundary.positions import feed, outputs, reference_step, sites
from scripts.utterance_boundary.recall import PLAN, paired, plan, score_site
from scripts.utterance_boundary.replay import CHUNKS, GAP, Schedule, chunks, observe
from scripts.utterance_boundary.soft import SoftGuard
from scripts.utterance_boundary.sources import digest, labeled

LOCK = ROOT / "stream_protocol.json"
RESULT = ROOT / "stream_results.json"
ARMS = {"current": SYSTEMS["current"], "soft": SoftGuard}
REPLAY = {**ARMS, "broad": SYSTEMS["candidate"], "end_only": SYSTEMS["end_only"]}


def method():
    files = [CODE / f"{name}.py" for name in ("soft", "fresh", "stream_only")]
    files.append(Path("tests/test_utterance_boundary_stream_only.py"))
    return {
        "parent": [digest(path) for path in (DESIGN, SEAL, PLAN)],
        "code": {str(path): digest(path) for path in files},
        "arm": "keep_original_sentence_priority_and_veto_only_first_soft_breaks",
        "bound": "at_four_more_completed_words_revert_to_original_if_no_existing_safe_break",
        "renderer": "unchanged_legacy_SENTENCE_GAP_with_lexical_filter",
        "irremovable": "hard_space_with_lexical_whitespace_words_on_both_sides_for_any_verbatim_whitespace_partition",
        "irremovable_scope": "effective_model_input_call_boundaries_only_no_audio_or_playback_inference",
        "beyond_floor": "any_at_risk_gap_not_certified_irremovable_no_optimality_claim",
        "retrospective": {
            "arms": list(REPLAY), "sources": ["development", "dialogue", "decoder"],
            "status": "in_sample_only_existing_labels_unmodified",
            "timings": "decoder_original_ms_other_input_events_only",
            "risk": "utterances_with_any_hit_over_original_schedules_plus_distinct_offsets_per_case",
            "guesses": "count_each_preview_start_and_exact_reuse",
        },
        "independent": {
            "sources": DEV, "arms": list(ARMS),
            "validation": "UD_r2.17_dev_exclude_all_previous_test_document_and_sentence_ids",
            "clean": "no_normalized_whole_paragraph_or_constituent_sentence_previously_evaluated",
            "seen": "other_document_disjoint_paragraphs_retained_as_separate_descriptive_stratum",
            "primary": "per_source_clean_paragraphs_pieces_cap_zero_all_marked_sentence_breaks_and_false_terminal_gaps",
            "secondary": "cap_four_and_alternative_chunk_schedules",
            "labels": "sentence_annotations_as_in_recall_protocol",
            "syntax_proxy": sorted(RELATIONS) + ["compound_PROPN_PROPN"],
            "proxy_alignment": "only_directly_adjacent_UD_surface_forms_separated_by_whitespace_exact_text_alignment",
            "proxy_scope": "syntactic_link_crossings_are_not_golden_speech_errors",
            "unaligned": "retain_sentence_metrics_skip_only_the_syntax_proxy_for_the_unaligned_sentence",
            "first_steps": "first_confirmed_phrase_or_flush_in_input_events",
        },
        "caps": CAPS, "schedules": CHUNKS, "missing_counter": 0, "tuning": "none_after_lock",
    }


def forced(text):
    return {gap.start() for gap in GAP.finditer(text)
            if tokens(text[:gap.start()].split()[-1]) and tokens(text[gap.end():].split()[0])}


def calls(text, run):
    start = 0
    segments = []
    for end in run.cuts:
        segments.append((text[start:end], 0))
        start = end + 1
    parsed = outputs(segments, text, False)
    if parsed.changed_text != run.legacy.changed or parsed.changed_words != run.legacy.token_loss:
        raise ValueError("Inconsistent renderer input")
    return parsed


def evidence(proof, value):
    proof.update((repr(value) + "\n").encode())


def existing(rows, cap, measured=False):
    proof = hashlib.sha256()
    arms, changes = defaultdict(Counter), defaultdict(Counter)
    clocks = defaultdict(lambda: defaultdict(list))
    n_forced = hit_forced = 0
    for case, schedules in rows:
        clean = speakable(case.text)
        floor = set(filter(case.protected, forced(clean)))
        n_forced += len(floor)
        hit_forced += bool(floor)
        union = defaultdict(set)
        flags = defaultdict(set)
        for mode, schedule in schedules.items():
            for arm, factory in REPLAY.items():
                run = observe(factory, case, schedule, cap)
                path = calls(clean, run)
                bad = set(filter(case.protected, path.edges))
                if not floor.issubset(bad):
                    raise ValueError("A supposedly necessary gap disappeared")
                evidence(proof, (case.key, arm, cap, mode, run, sorted(bad)))
                clocks[mode][arm].append(run)
                union[arm].update(bad)
                if arm == "current":
                    original, delivered = run, path
                else:
                    changes[arm]["stream_changes_over_schedules"] += original.cuts != run.cuts
                    changes[arm]["call_changes_over_schedules"] += delivered.ends != path.ends
                    changes[arm]["new_explicit_pauses"] += len(set(path.silence) - set(delivered.silence))
                    changes[arm]["removed_explicit_pauses"] += len(set(delivered.silence) - set(path.silence))
                flags[arm].update(k for k, v in {
                    "stream": run.unsafe, "effective": bad, "beyond_floor": bad - floor,
                    "preview_risk": run.unsafe_preview, "wasted_preview": run.previewed > run.reused,
                    "missed_landmark": run.timely < len(case.deadlines), "late_first": case.deadlines and not run.early,
                    "past_cap": cap and run.first_words > cap, "past_bound": run.cap_delay,
                    "violations": run.violations, "word_changes": path.changed_words, "text_changes": path.changed_text,
                }.items() if v)
        for name in REPLAY:
            arms[name].update(flags[name])
            arms[name]["distinct_bad_offsets"] += len(union[name])
            if name == "current":
                continue
            a, b = union["current"], union[name]
            c = changes[name]
            c["fixed_utterances"] += bool(a) and not b
            c["introduced_utterances"] += bool(b) and not a
            c["fixed_offsets"] += len(a - b)
            c["introduced_offsets"] += len(b - a)
        memory()
    primary = "measured" if measured else "pieces"
    timing = {name: clock(values) | {"calls": sum(r.legacy.calls for r in values)}
              for name, values in clocks[primary].items()}
    return {"proof": proof.hexdigest(), "n": len(rows), "schedules_per_utterance": len(clocks),
            "forced_rows": hit_forced, "forced_offsets": n_forced,
            "risk": dict(arms), "transitions": dict(changes), "timing": timing,
            "soft_minus_current": {key: movement(value["soft"], value["current"]) for key, value in clocks.items()}}


def fresh_case(passage, mode, cap):
    clean = speakable(passage.text)
    pieces = chunks(passage.text, mode)
    if "".join(pieces) != passage.text:
        raise ValueError("Lost text")
    events = tuple(accumulate(map(len, pieces)))
    runs = {}
    for arm, factory in ARMS.items():
        segments, tail = feed(factory, pieces, cap, mode == "pieces")
        stream, rendered = outputs(segments, clean), outputs(segments, clean, False)
        first = segments[0][1] if segments else len(pieces) + 1
        runs[arm] = stream, rendered, first, tail
    return events, runs


def registered(folder, name, seen, mode, cap):
    proof = hashlib.sha256()
    stats = defaultdict(lambda: defaultdict(Counter))
    flow = Counter()
    for key, p, links, subset in validation(folder, name, seen, flow):
        indexed, annotated = sites(p)
        interior = {s.offset for s in indexed if s.kind == "internal"}
        required = forced(speakable(p.text))
        events, runs = fresh_case(p, mode, cap)
        evidence(proof, (key, subset, sorted(links), cap, mode, runs))
        counts = stats[subset]
        for arm, (stream, path, first, idle) in runs.items():
            if not required.issubset(path.edges):
                raise ValueError("Irremovable whitespace boundary was lost")
            c = counts[arm]
            c["passages"] += 1
            c["sentences"] += len(p.parts)
            c["stream_changes"] += stream.changed_text
            c["text_changes"] += path.changed_text
            c["word_changes"] += path.changed_words
            c["calls"] += len(path.ends)
            c["phrases"] += len(stream.ends)
            c["first_events"] += first
            c["other_cuts"] += len(set(path.edges) - interior - annotated)
            c["syntax"] += len(links)
            c["syntax_forced"] += len(links & required)
            c["syntax_cuts"] += len(links.intersection(path.edges))
            c["forced_false"] += len(interior & required)
            if idle and tokens(speakable(p.parts[-1])):
                c["tails"] += 1
                for suffix, (state, first_held) in idle.items():
                    c[suffix + "_" + state] += 1
                    c[suffix + "_first_held"] += first_held
        sa, a, start_a, _ = runs["current"]
        sb, b, start_b, _ = runs["soft"]
        delta = counts["paired"]
        delta["stream_different"] += sa.ends != sb.ends
        delta["calls_different"] += a.ends != b.ends
        delta["new_explicit_pauses"] += len(set(b.silence) - set(a.silence))
        delta["removed_explicit_pauses"] += len(set(a.silence) - set(b.silence))
        delta["later_first"] += start_b > start_a
        delta["earlier_first"] += start_b < start_a
        delta["max_first_delay"] = max(delta["max_first_delay"], start_b - start_a)
        delta["syntax_fixed"] += len(links.intersection(a.edges) - b.edges.keys())
        delta["syntax_introduced"] += len(links.intersection(b.edges) - a.edges.keys())
        for site in indexed:
            due, eos = reference_step(site, events), len(events) + 1
            score_site(counts["current"], site, a, due, eos)
            score_site(counts["soft"], site, b, due, eos)
            paired(delta, site, a, b, due, eos)
        memory()
    return {"proof": proof.hexdigest(), "flow": flow, "arms": dict(stats)}


def run(folder):
    rows, _, traced = labeled()
    seen = previous_texts(folder, rows, traced)
    data = {"protocol": digest(LOCK)}
    for group, items in (("development", list(cases())), ("dialogue", rows), ("decoder", traced)):
        if group == "decoder":
            inputs = [(r, {"measured": s}) for r, s in traced]
        else:
            inputs = [(r, {m: Schedule.steps(chunks(r.text, m)) for m in CHUNKS}) for r in items]
        data[group] = {str(k): existing(inputs, k, group == "decoder") for k in CAPS}
        print(group, "peak_mib", memory(), flush=True)
    for name in DEV:
        data[name] = {str(k): {m: registered(folder, name, seen, m, k) for m in CHUNKS} for k in CAPS}
        print(name, "peak_mib", memory(), flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fetch", "register", "score", "check"))
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    check_lock(DESIGN, design())
    check_lock(PLAN, plan())
    check_lock(SEAL, annotation_plan())
    if args.stage == "register":
        save(LOCK, method())
        return
    check_lock(LOCK, method())
    if args.folder is None:
        parser.error("Need the local folder prepared by the recall fetch stage")
    if args.stage == "fetch":
        for name in DEV:
            development_source(args.folder, name, fetch=True)
            print(name, DEV[name][1])
        return
    start = process_time()
    (save if args.stage == "score" else check_lock)(RESULT, run(args.folder))
    print("digest", digest(RESULT), "peak_mib", memory(), "cpu_seconds", round(process_time() - start, 3))


if __name__ == "__main__":
    main()
