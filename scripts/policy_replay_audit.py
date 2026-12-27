import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_replay_mask as mask

GRADE_HASH = "0f316d7ef85b0f9669871a63be60a195e9e4021c97d1fe0bb3ef62347dfe1845"
REPORT = mask.ROOT / "attribution.json"
LABELS = "CAWwIQNRS"
STRICT = ("played_first_hit", "asr_first_hit", "both_first_hit")
JUDGED = ("C", "W", "Ww", "Q")
CELLS = ("batch", "literal_batch", "stream", "literal_stream")


@dataclass(frozen=True)
class Trial:
    key: str
    code: str
    valid: bool
    played: bool
    heard: bool
    transcript: str
    words: tuple
    reply: str
    input_edits: int
    input_words: int
    spoken_edits: int
    spoken_words: int
    endpoints: int
    users: int
    replies: int
    barge: bool
    error: bool
    complete: bool

    @property
    def exact(self):
        return self.input_edits == 0

    @property
    def question(self):
        return self.key.split("/")[0]

    def hit(self, metric):
        if metric == "valid":
            return self.valid
        if metric == "played_first_hit":
            return self.valid and self.played
        if metric == "asr_first_hit":
            return self.valid and self.heard
        if metric == "both_first_hit":
            return self.valid and self.played and self.heard
        if metric not in JUDGED:
            raise KeyError(metric)
        return self.valid and self.code in metric


def trial(qa, record, trace, heard, source, target, others, code):
    result = record.get("result", {})
    measure = result.get("measure", {})
    events = [event["type"] for event in trace.get("events", [])]
    users = measure.get("users", 0)
    replies = measure.get("replies", 0)
    endpoints = events.count("endpoint")
    barge = "barge_in" in events
    reply = mask.played(record)
    valid = bool(
        endpoints == users == replies == 1 and not barge and measure.get("valid") and reply
    )
    transcript = " ".join(t["text"] for t in trace.get("history", []) if t["role"] == "user")
    reference = qa.words(source["prompt"])
    tokens = qa.words(transcript)
    spoken = qa.words(reply)
    return Trial(
        key=record["trial"]["key"],
        code=code,
        valid=valid,
        played=qa.score(reply, target, others)["first_hit"],
        heard=qa.score(heard, target, others)["first_hit"],
        transcript=mask.digest(transcript),
        words=tuple(tokens),
        reply=mask.digest(reply),
        input_edits=qa.edit_distance(reference, tokens),
        input_words=len(reference),
        spoken_edits=qa.edit_distance(spoken, qa.words(heard)) if spoken else 0,
        spoken_words=len(spoken),
        endpoints=endpoints,
        users=users,
        replies=replies,
        barge=barge,
        error="error" in record,
        complete=valid and result["audio_complete"] and all(
            stream["complete"] for stream in result["streams"]
        ),
    )


def join():
    mask.checked(mask.GRADES, GRADE_HASH)
    mask.inventory()
    grades = mask.grades()
    cohort, plan = mask.inputs()
    public = mask.read(mask.REFERENCE)["questions"]
    questions = {row["row"]: row["question"] for row in cohort["questions"]}
    source = {index: public[q] for index, q in questions.items()}
    from scripts import policy_spoken_score as qa

    targets = qa.targets(cohort["questions"], source, plan["selection"]["aliases"])
    arms = {arm: {} for arm in plan["arms"]}
    used = set()
    for ordinal in range(mask.read(mask.RECEIPT)["trials"]):
        folder = mask.RAW / f"replays/{ordinal:04d}"
        record = mask.read(folder / "record.json")
        trace = mask.read(folder / "trace.json") if "result" in record else {}
        heard = mask.read(mask.RAW / f"retranscribed/{ordinal:04d}.json")["text"]
        arm, key = record["trial"]["arm"], record["trial"]["key"]
        index = int(key.split("/")[0])
        identity = mask.identity(questions[index], mask.played(record))
        used.add(identity)
        if key in arms[arm]:
            raise ValueError("Duplicated recording within arm")
        arms[arm][key] = trial(
            qa, record, trace, heard, source[index], targets[index], targets.values(), grades[identity]
        )
    if used != grades.keys():
        raise ValueError("Unexpected grade coverage")
    return arms


def histogram(codes):
    counts = Counter(codes)
    if not set(counts) <= set(LABELS):
        raise ValueError("Unexpected rubric code")
    return {k: counts[k] for k in LABELS}


def state(before, after):
    if before:
        return "retained" if after else "lost"
    return "gained" if after else "neither"


def counts(rows):
    return {
        "n": len(rows),
        "questions": len({r.question for r in rows}),
        "valid": sum(r.valid for r in rows),
        "input_exact": sum(r.exact for r in rows),
        "codes": histogram(r.code for r in rows if r.valid),
        "invalid_codes": histogram(r.code for r in rows if not r.valid),
        "played_to_readback": dict(Counter(state(r.played, r.heard) for r in rows if r.valid)),
        **{metric: sum(r.hit(metric) for r in rows) for metric in STRICT},
    }


def reconcile(observed, frozen):
    for key, value in observed.items():
        if key not in frozen or frozen[key] != value:
            raise ValueError(f"Frozen replay mismatch for {key}")


def arm_counts(rows, frozen):
    fields = (
        "input_edits", "input_words", "spoken_edits", "spoken_words", "barge", "error", "complete"
    )
    totals = counts(rows) | {key: sum(getattr(r, key) for r in rows) for key in fields}
    reconcile({k: totals[k] for k in ("n", "valid", "input_exact", *STRICT, *fields)}, frozen)
    invalid = Counter(
        (r.endpoints, r.users, r.replies, r.barge, r.error) for r in rows if not r.valid
    )
    totals["invalid"] = [
        dict(endpoints=e, users=u, replies=r, barge=b, error=x, n=n)
        for (e, u, r, b, x), n in sorted(invalid.items())
    ]
    totals["by_input"] = {
        name: counts([r for r in rows if r.exact == exact])
        for name, exact in (("exact", True), ("edited", False))
    }
    totals["strict_by_code"] = {
        code: {
            metric: sum(r.hit(metric) for r in rows if r.code == code)
            for metric in STRICT
        }
        for code in LABELS if totals["codes"][code]
    }
    return totals


def paired(baseline, candidate):
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Unpaired input recordings")
    return [(baseline[k], candidate[k]) for k in sorted(baseline)]


def movement(pairs, metric, detailed=False):
    gains, losses = Counter(), Counter()
    for old, new in pairs:
        before, after = old.hit(metric), new.hit(metric)
        if before != after:
            (gains if after else losses)[old.question] += 1
    result = {"gained": gains.total(), "lost": losses.total()}
    if detailed:
        result.update(
            gain_questions=len(gains),
            loss_questions=len(losses),
            net_positive_questions=len(gains - losses),
            net_negative_questions=len(losses - gains),
        )
    return result


def transitions(pairs):
    rows = [(a, b) for a, b in pairs if a.valid and b.valid]
    return {
        "joint_valid": len(rows),
        "codes_baseline_to_candidate": dict(Counter(a.code + b.code for a, b in rows)),
        "W_to_W_same_reply": sum(a.code == b.code == "W" and a.reply == b.reply for a, b in rows),
        "strict_played_to_readback_changes": dict(Counter(
            state(a.played, b.played) + "_to_" + state(a.heard, b.heard)
            for a, b in rows
        )),
    }


def switched_codes(pairs, metric):
    groups = defaultdict(Counter)
    for a, b in pairs:
        if a.valid and b.valid and a.hit(metric) != b.hit(metric):
            groups[state(a.hit(metric), b.hit(metric))][a.code + b.code] += 1
    return {k: dict(counts) for k, counts in groups.items()}


def cell(pairs, detailed=False):
    return {
        "n": len(pairs),
        "questions": len({a.question for a, _ in pairs}),
        "same_transcript": sum(a.transcript == b.transcript for a, b in pairs),
        "same_words": sum(a.words == b.words for a, b in pairs),
        "same_reply": sum(a.reply == b.reply for a, b in pairs),
        "joint_valid_same_transcript": sum(
            a.valid and b.valid and a.transcript == b.transcript for a, b in pairs
        ),
        **{k: movement(pairs, k, detailed) for k in (*STRICT, *JUDGED)},
        **transitions(pairs),
    }


def compare(arms, frozen):
    left, right = frozen["candidate"], frozen["baseline"]
    pairs = paired(arms[right], arms[left])
    totals = cell(pairs, detailed=True)
    reconcile({k: totals[k] for k in ("same_transcript", "same_reply")}, frozen)
    for k in (*STRICT, "valid"):
        reconcile(movement(pairs, k), frozen[k])
    by_input = defaultdict(list)
    by_change = defaultdict(list)
    for a, b in pairs:
        before, after = ("exact" if r.exact else "edited" for r in (a, b))
        by_input[before + "_to_" + after].append((a, b))
        change = "same_transcript" if a.transcript == b.transcript else (
            "same_words_only" if a.words == b.words else "different_words"
        )
        by_change[change].append((a, b))
    return {
        "baseline": right,
        "candidate": left,
        "all": totals,
        "joint_valid_switches": {k: switched_codes(pairs, k) for k in STRICT},
        "by_input": {k: cell(v) for k, v in by_input.items()},
        "by_change": {k: cell(v) for k, v in by_change.items()},
    }


def factorial(arms, metric):
    batch, literal_batch, stream, literal_stream = (
        sum(r.hit(metric) for r in arms[name].values()) for name in CELLS
    )
    return {
        "literal_minus_bundle_at_batch": literal_batch - batch,
        "literal_minus_bundle_at_stream": literal_stream - stream,
        "stream_minus_batch_at_bundle": stream - batch,
        "stream_minus_batch_at_literal": literal_stream - literal_batch,
        "difference_in_differences": literal_stream - stream - literal_batch + batch,
        "combined": literal_stream - batch,
    }


def report():
    arms = join()
    frozen = mask.read(mask.SOURCE / "spoken_test.json")
    design = mask.read(mask.DESIGN)
    expected = design["analysis"]["pairs_candidate_first"]
    comparisons = [frozen["primary"], *frozen["exploratory"]]
    if expected != [[x["candidate"], x["baseline"]] for x in comparisons]:
        raise ValueError("Unexpected contrasts")
    totals = {k: arm_counts(list(v.values()), frozen["totals"][k]) for k, v in arms.items()}
    comparisons = [compare(arms, x) for x in comparisons]
    interruptions = mask.read(mask.SOURCE / "spoken_predictions.json")["interruptions"]
    return {
        "study": design["study"],
        "grades": GRADE_HASH,
        "script": mask.file_hash(Path(__file__)),
        "original": design["sha256"]["spoken_test.json"],
        "inventory": frozen["inventory"],
        "rater": design["scope"]["rater"],
        "limitations": design["analysis"]["limitations"],
        "codes": design["rubric"],
        "scope": {
            "n": "all_attempts_including_invalid",
            "codes": "valid_only_with_invalid_codes_separate",
            "code_transitions": "joint_valid_baseline_then_candidate",
            "strict": "all_attempts_invalid_scores_zero",
            "Ww": "both_unqualified_and_qualified_incompatible_claims",
            "factorial_counts": "descriptive_differences_in_hit_counts_no_causal_attribution",
        },
        "validity": "necessary_single_turn_conditions_saturate_frozen_valid_count_per_arm",
        "guard_stops_outside_trials": sum(k.endswith("/stop.json") for k in interruptions),
        "unique_masked_codes": histogram(mask.grades().values()),
        "arms": totals,
        "paired": comparisons,
        "factorial_counts": {k: factorial(arms, k) for k in (*STRICT, *JUDGED)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "verify"])
    args = parser.parse_args()
    result = report()
    if args.stage == "build":
        mask.freeze(REPORT, result)
    if mask.read(REPORT) != result:
        raise ValueError("Changed attribution")
    print(result["inventory"], mask.file_hash(REPORT))
