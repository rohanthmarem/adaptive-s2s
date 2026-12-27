import argparse
import hashlib
import os
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter_ns

from inkling_duplex.phrases import WORD_END, PhraseSplitter, speakable
from scripts.utterance_boundary.__main__ import ROOT, check_lock, save
from scripts.utterance_boundary.candidate import EXTENSION
from scripts.utterance_boundary.development import cases
from scripts.utterance_boundary.fresh import DEV, validation
from scripts.utterance_boundary.metrics import CAPS, memory, stats
from scripts.utterance_boundary.replay import CHUNKS, Case, Schedule, chunks, observe
from scripts.utterance_boundary.soft import SoftGuard
from scripts.utterance_boundary.sources import digest, labeled
from scripts.utterance_boundary.stream_only import LOCK, RESULT, calls, method

PARENT = "3b2d30d966b74051ef2957c40009c7ec5e6434b531fb5bd676d55b2161cbd2a5"
FILE = ROOT / "deadline.json"
SPEED = ROOT / "stream_cost.json"


class CapDeadline(SoftGuard):
    def _cut(self, text):
        decision = super()._cut(text)
        if decision > 0 or self.emitted or self.first_max_words <= 0:
            return decision
        at = self.first_max_words + EXTENSION
        if next(islice(WORD_END.finditer(text), at - 1, None), None):
            return PhraseSplitter._cut(self, text)
        return decision


def count(c, a, b, text):
    c["streams"] += 1
    c["was_late"] += a.cap_delay
    c["still_late"] += b.cap_delay
    c["first_earlier"] += a.first > b.first
    c["first_later"] += a.first < b.first
    c["render_change"] += a.render != b.render
    c["different_cuts"] += a.cuts != b.cuts
    c["preview_count_change"] += (a.previewed, a.reused) != (b.previewed, b.reused)
    c["violations"] += bool(b.violations)
    c["different_calls"] += calls(text, a).ends != calls(text, b).ends
    c["word_changes"] += b.legacy.token_loss
    c["changed_risk"] += a.legacy.unsafe != b.legacy.unsafe


def replay(items):
    proof = hashlib.sha256()
    total = Counter()
    for case, measured in items:
        total["cases"] += 1
        streams = [measured] if measured else [Schedule.steps(chunks(case.text, mode)) for mode in CHUNKS]
        for schedule in streams:
            a, b = (observe(s, case, schedule, cap=4, check=False) for s in (SoftGuard, CapDeadline))
            count(total, a, b, speakable(case.text))
            proof.update(repr((case.key, a, b)).encode())
        memory()
    return {"proof": proof.hexdigest(), **total}


def run(folder):
    rows, _, timed = labeled()
    result = {"parent": PARENT, "status": "posthoc_all_data_reused_no_held_claim",
              "first_max_words": 4, "deadline": "first_event_covering_eight_completed_words",
              "repair": "use_unmodified_current_cut_if_soft_still_waits_at_deadline",
              "coverage": "original_four_chunkings_or_one_replayed_decoder_schedule",
              "changed_risk": "only_previously_span_labeled_sets",
              "development": replay((case, None) for case in cases()),
              "dialogue": replay((case, None) for case in rows), "decoder": replay(timed)}
    for name in DEV:
        records = validation(folder, name, set(), Counter())
        result[name] = replay((Case(str(i), name, p.text), None) for i, p, _, _ in records)
    return result


def costs():
    _, _, rows = labeled()
    arms = (PhraseSplitter, SoftGuard, CapDeadline)
    runs = {}
    for cap in CAPS:
        times = {arm.__name__: [] for arm in arms}
        for repeat in range(7):
            for i, (_, schedule) in enumerate(rows):
                start = (repeat + i) % len(arms)
                for arm in arms[start:] + arms[:start]:
                    t = perf_counter_ns()
                    instance = arm(first_max_words=cap)
                    for piece in schedule.pieces:
                        if piece:
                            instance.feed(piece)
                            instance.preview()
                    instance.flush()
                    elapsed = (perf_counter_ns() - t) / 1000
                    if repeat:
                        times[arm.__name__].append(elapsed)
        runs[str(cap)] = {arm: stats(v) for arm, v in times.items()}
    return {"parent": PARENT, "unit": "local_wall_microseconds_per_whole_stream_feed_preview_flush_no_renderer",
            "rows": len(rows), "warmup": 1, "rotated_repetitions": 6, "runs": runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("score", "check", "cost"))
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    check_lock(LOCK, method())
    if digest(RESULT) != PARENT:
        raise ValueError("Expected the original stream-only comparison")
    if args.stage == "cost":
        save(SPEED, costs())
    else:
        if args.folder is None:
            parser.error("Supply the local reference folder")
        (save if args.stage == "score" else check_lock)(FILE, run(args.folder))
        print(FILE, digest(FILE), "peak_mib", memory())


if __name__ == "__main__":
    main()
