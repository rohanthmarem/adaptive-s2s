from __future__ import annotations

import argparse
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

from scripts import ears_focus as original
from scripts import ears_focus_data as source
from scripts import ears_protocol as shared
from scripts.ears_focus_data import digest, encode, fingerprint, immutable
from scripts.ears_focus_decode import Decoder, ROLES, comparison_anchors, derange
from scripts.ears_focus_language import clip_slot, quoted, recover_span
from scripts.ears_locator import __main__ as ami
from scripts.ears_locator.analysis import quantiles
from scripts.ears_locator.search import ARMS, Pronounce, Search, at_time, select

TASKS = ("emphasis_clip", "stressed_word")
SPEC = ami.ROOT / "replay_plan.json"
ROWS = ami.WORK / "choices.jsonl"
SEAL = ami.ROOT / "replay_seal.json"
RESULT = ami.ROOT / "exploratory.json"
EXTRA = ("flat_primary", "flat_lexical")


def design():
    paths = (ami.PLAN, ami.LOCK, ami.HELD, source.LOCK, source.SEAL, shared.PLAN_FILE, shared.SEAL,
             Path(__file__).relative_to(Path.cwd()), Path("scripts/ears_locator/scoring.py"),
             Path("scripts/ears_focus_recount/__main__.py"), Path("scripts/ears_focus_recount/__init__.py"),
             Path("scripts/ears_protocol.py"), Path("experiments/ears/delivery_results.json"))
    return {
        "exploratory": True, "live": False, "fit_or_selection_on_ears": False,
        "digests": {str(p): digest(p) for p in paths},
        "features": "sealed_greedy_ASR_and_cached_word_and_frame_evidence_only",
        "change": "replace_only_target_to_ASR_binding", "locators": ARMS, "roles": ROLES,
        "affected": TASKS, "unchanged": sorted(set(source.EXPECTED) - set(TASKS)),
        "cohorts": ["all_600", "named_266", *TASKS, "current_incomplete", "current_complete"],
        "matched": "all_rows_same_masks_including_every_original_and_new_fallback",
        "other_controls": {"exact": "exact_word_sequence_only_no_cross_clip_transfer",
                           "current": "sealed_string_similarity_and_cross_clip_recovery",
                           "expand_and_rescue": "apply_only_after_original_transfer_fails",
                           "lexical_only": ["exact", "current", "phones", "text"],
                           "lexical_on_checked": "inherits_duration_and_level_dependent_binding",
                           "flat": "certainty_one_for_all_located_spans_with_unchanged_rejections",
                           "sensitivity": "uniform_expected_credit_instead_of_seeded_fallback"},
        "geometry": "original_word_index_intervals_with_bounds_check_no_reference_times_in_EARS",
        "paired": {"cluster": "connected_cached_PCM_identity", "seed": 12271155, "draws": 10000},
    }


class Bound(Decoder):
    def __init__(self, query, clips, spans):
        self.spans = tuple(spans)
        super().__init__(query, clips)

    def prepare(self, encoder):
        if len(self.clips) != self.query.count:
            return "missing_clip"
        if not all(self.words):
            return "no_recognized_words"
        if self.query.task == "emphasis_clip":
            if not all(self.spans):
                return "target_not_located"
            self.anchors = comparison_anchors(self.words, self.spans)
            self.mapping = [clip_slot(o) for o in self.query.options]
            if set(self.mapping) != {0, 1, 2}:
                return "unmapped_options"
        elif self.query.task == "stressed_word":
            if not any(self.spans):
                return "no_options_located"
        else:
            raise ValueError("Unsupported replay task")
        return None


def prepare(clip, pronounce):
    words = clip.get("words", ())
    spans = clip.get("spans", ())
    t, _, db = clip.get("trace", ([0.], [], [-120.]))
    if words and (len(words) != len(spans) or spans[-1][1] > clip["samples"] / 16000 + 1e-6):
        raise ValueError("Recognition span exceeds recording")
    return Search(words, spans, t, db, pronounce)


def binding(q, clips, model, pronounce):
    paired = q.task == "emphasis_clip"
    targets = [quoted(q.question)] * 2 if paired else [quoted(o) for o in q.options]
    banks = [prepare(clip, pronounce) for clip in clips]
    if len(banks) != q.count:
        return {arm: [None] * len(targets) for arm in ARMS}
    options = []
    for i, target in enumerate(targets):
        engine = banks[i if paired else 0]
        options.append(select(engine.proposals(target, model["models"]), model["thresholds"]))
    result = {arm: [row[arm] for row in options] for arm in ARMS}
    if paired:
        legacy = result["current"]
        for i in range(2):
            if not legacy[i]:
                legacy[i] = recover_span(banks[1 - i].words, banks[i].words, legacy[1 - i])
            for arm in ("expand", "rescue"):
                result[arm][i] = legacy[i] or result[arm][i]
    for spans in result.values():
        for i, span in enumerate(spans):
            if span:
                engine = banks[i if paired else 0]
                if not 0 <= span[0] < span[1] <= len(engine.words):
                    raise ValueError("Binding outside original word clock")
    return result


def interval_evidence(q, clips, spans):
    times = []
    for i, span in enumerate(spans):
        if span:
            clip = clips[i if q.task == "emphasis_clip" else 0]
            a, b = at_time(span, clip["spans"])
            times.append((a * 1000, b * 1000))
        else:
            times.append(None)
    return times


def alternatives(q, clips, donors, original_choices, model, pronounce):
    start = perf_counter_ns()
    aligned = binding(q, clips, model, pronounce)
    binding_ms = (perf_counter_ns() - start) / 1e6
    shuffled = binding(q, donors, model, pronounce)
    decisions, intervals = {}, {}
    for arm in ARMS:
        bound, displaced = Bound(q, clips, aligned[arm]), Bound(q, donors, shuffled[arm])
        choices = {r: asdict((displaced if r == "shuffled" else bound).predict(r)) for r in ROLES}
        if arm == "current" and choices != original_choices:
            raise ValueError("Replay changed an original role, fallback, or option")
        flat = Bound(q, clips, [(*span[:2], 1.) if span else None for span in aligned[arm]])
        choices.update({role: asdict(flat.predict(role.removeprefix("flat_"))) for role in EXTRA})
        decisions[arm] = choices
        intervals[arm] = interval_evidence(q, clips, aligned[arm])
    return {"decisions": decisions, "intervals_ms": intervals, "binding_ms": binding_ms}


def records(rows):
    seal = ami.read(source.SEAL)
    if seal["plan"] != digest(source.LOCK) or source.LOCK.read_bytes() != original.pretty(original.plan(rows)):
        raise ValueError("Original experiment changed")
    receipt, choices = shared.part(source.WORK, rows, ROLES)
    if receipt != ami.read(shared.SEAL)["parts"]["focus"] or receipt["sha256"] != seal["sha256"]:
        raise ValueError("Sealed choices changed")
    clips, decisions, audit = {}, {}, []
    for i, q in enumerate(rows):
        heard, projected, decoded = (original.read(stage, q, seal["plan"]) for stage in original.STAGES)
        audit.append([fingerprint(v) for v in (heard, projected, decoded)])
        clips[q.key] = [a | b for a, b in zip(heard["result"], projected["result"], strict=True)]
        decisions[q.key] = decoded["result"]
        if any(choices[r][i] != decisions[q.key][r]["index"] for r in ROLES):
            raise ValueError("Mismatch with released choice")
    if fingerprint(audit) != seal["audit"]:
        raise ValueError("Changed cached evidence")
    return clips, decisions


def replay():
    parts = ami.panel()
    if ami.pretty(ami.protocol(parts)) != ami.PLAN.read_bytes():
        raise ValueError("Independent protocol changed")
    model = ami.frozen(parts)
    pronounce = Pronounce()
    rows = source.prompts()
    donors = derange(rows)
    clips, decisions = records(rows)
    output = []
    for q in rows:
        ami.authorized()
        current = clips[q.key]
        values = {"key": q.key, "task": q.task, "options": len(q.options), "pcm": [c["pcm"] for c in current]}
        if q.task in TASKS:
            values.update(alternatives(q, current, clips[donors[q.key]], decisions[q.key], model, pronounce))
        else:
            values["decisions"] = {"current": decisions[q.key]}
        output.append(values)
    immutable(ROWS, b"".join(map(encode, output)))
    binding_times = [r["binding_ms"] for r in output if r["task"] in TASKS]
    receipt = {"plan": digest(SPEC), "predictions": digest(ROWS), "all": len(output),
               "replayed": len(binding_times), "unchanged": len(output) - len(binding_times),
               "original_choices_and_reasons_verified": len(ROLES) * len(output),
               "all_bindings_per_query_ms": quantiles(binding_times)}
    immutable(SEAL, ami.pretty(receipt))
    print("replayed", receipt, flush=True)


def committed(path):
    data = subprocess.check_output(["git", "show", f"HEAD:{path}"], timeout=5, stdin=subprocess.DEVNULL)
    if data != path.read_bytes():
        raise ValueError("Commit protocol and predictions before scoring")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "replay", "score"))
    stage = parser.parse_args().stage
    spec = ami.pretty(design())
    if stage == "register":
        immutable(SPEC, spec)
        print("registered", digest(SPEC))
        return
    ami.authorized()
    committed(SPEC)
    if SPEC.read_bytes() != spec:
        raise ValueError("Replay protocol changed")
    if stage == "replay":
        replay()
        return
    committed(SEAL)
    receipt = ami.read(SEAL)
    if receipt["plan"] != digest(SPEC) or receipt["predictions"] != digest(ROWS):
        raise ValueError("Unsealed replay")
    from scripts.ears_locator.scoring import score

    immutable(RESULT, ami.pretty(score()))
    print("scored", digest(RESULT))


if __name__ == "__main__":
    main()
