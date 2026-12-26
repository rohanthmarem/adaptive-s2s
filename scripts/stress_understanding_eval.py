from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns

from scripts.stress_understanding import (
    TOKEN,
    WordNet,
    clears_gap,
    compare,
    tokens,
    top_occurrences,
)
from scripts.stress_understanding_source import (
    ANNOTATIONS,
    MANIFEST,
    TRANSCRIPTS,
    WORK,
    atomic,
    cast,
    contraprost,
    counterparts,
    resource,
    sha,
    stress_test,
)

SEED = 873041
MAX_NULL = 1024


@dataclass(frozen=True)
class Input:
    words: tuple[str, ...]
    focus: tuple[int, ...]
    eligible: tuple[int, ...]
    codes: tuple[int | None, ...] = ()

    def __post_init__(self):
        if any(i < 0 or i >= len(self.words) for i in self.eligible):
            raise ValueError("Out-of-range occurrence")
        if not set(self.focus).issubset(self.eligible):
            raise ValueError("Unobserved peak")
        if any(tuple(sorted(set(indices))) != indices for indices in (self.eligible, self.focus)):
            raise ValueError("Expected ordered distinct occurrences")

    @classmethod
    def oracle(cls, q):
        words = tuple(q.text.split())
        return cls(words, q.positions, tuple(range(len(words))))

    @classmethod
    def measured(cls, row):
        words = row["words"]
        if not isinstance(words, list) or len(words) > 256:
            raise ValueError("Invalid ASR length")
        surfaces = tuple(w["text"] for w in words)
        if any(not isinstance(t, str) or len(t.split()) != 1 for t in surfaces):
            raise ValueError("Expected one surface word per acoustic occurrence")
        ids = tuple(w.get("focus_id") for w in words)
        return cls(surfaces, top_occurrences(ids), tuple(i for i, x in enumerate(ids) if x is not None), ids)


def predictions(raw, questions):
    expected = {q.id for q in questions}
    inputs = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in inputs or key not in expected:
            raise ValueError("Duplicate or unknown clip")
        inputs[key] = Input.measured(row)
    if inputs.keys() != expected:
        raise ValueError("Missing clips, use an empty word list for failed recognition")
    return inputs


def distance(a, b):
    d = [list(range(len(b) + 1))]
    for i, x in enumerate(a):
        row = [i + 1]
        for j, y in enumerate(b):
            row.append(min(row[j] + 1, d[i][j + 1] + 1, d[i][j] + int(x != y)))
        d.append(row)
    return d


def align(observed, reference):
    def clean(words):
        cleaned = []
        for i, word in enumerate(words):
            surface = unicodedata.normalize("NFKC", word).casefold().replace("’", "'")
            if parts := TOKEN.findall(surface):
                cleaned.append((i, parts))
        return cleaned

    left, right = clean(observed), clean(reference)
    a, b = [w for _, w in left], [w for _, w in right]
    n, m = len(a), len(b)
    prefix = distance(a, b)
    cost = prefix[n][m]
    suffix = distance(a[::-1], b[::-1])
    matches = {}
    for i, (i0, x) in enumerate(left):
        possible = []
        for j in range(m + 1):
            d = prefix[i][j]
            if d + 1 + suffix[n - i - 1][m - j] == cost:
                possible.append(None)
            if j < m and d + int(x != b[j]) + suffix[n - i - 1][m - j - 1] == cost:
                possible.append(right[j][0] if x == b[j] else None)
        if len(possible) == 1 and possible[0] is not None:
            matches[i0] = possible[0]
    return matches, cost, m


def project(source, reference):
    mapping, cost, n = align(source.words, reference)

    def move(indices):
        return tuple(mapping[i] for i in indices if i in mapping)

    return Input(reference, move(source.focus), move(source.eligible)), cost, n, len(mapping)


def project_all(questions, inputs):
    normalized = {}
    totals = Counter()
    hits = {}
    for q in questions:
        source = inputs[q.id]
        item, errors, n, matches = project(source, tuple(q.text.split()))
        normalized[q.id] = item
        hits[q.id] = len(set(item.focus) & set(q.positions)) / len(source.focus) if source.focus else 0
        totals.update(
            clips=1,
            asr_exact=int(errors == 0),
            failures=int(not source.words),
            reference_words=n,
            word_edits=errors,
            unambiguous_matches=matches,
            observed_peaks=len(source.focus),
            aligned_peaks=len(item.focus),
            tied_peaks=int(len(source.focus) > 1),
            peak_hits=hits[q.id],
        )
    pairs = counterparts(questions)
    both = sum(hits[k] == hits[v] == 1 for k, v in pairs.items() if k < v)
    totals["pair_both_peaks_correct"] = both
    totals["pairs"] = len(pairs) // 2
    totals["word_error_rate"] = totals["word_edits"] / totals["reference_words"]
    totals["top1_accuracy"] = totals["peak_hits"] / len(questions)
    return normalized, dict(totals), hits


def reliability(observations):
    if not observations:
        return {"count": 0}
    n = len(observations)
    bins = [[] for _ in range(10)]
    for score, target in observations:
        bins[min(9, int(score * 10))].append((score, target))
    return {
        "count": n,
        "brier": math.fsum((s - y) ** 2 for s, y in observations) / n,
        "ece10": math.fsum(abs(math.fsum(s - y for s, y in group)) for group in bins) / n,
        "bins": [
            {
                "n": len(group),
                "positive": math.fsum(y for _, y in group),
                "mean_score": statistics.fmean(s for s, _ in group) if group else None,
            }
            for group in bins
        ],
    }


def calibration(questions, inputs, hits):
    counts = Counter()
    words, peaks = [], []
    for q in questions:
        item = inputs[q.id]
        mapping, _, n = align(item.words, q.text.split())
        matched = {mapping[i]: (item.codes[i] - 1) / 254 for i in item.eligible if i in mapping}
        positives = set(q.positions)
        counts.update(
            observed_words=len(item.words),
            scored_words=len(item.eligible),
            reference_words=n,
            mapped_scored_words=len(matched),
            gold_words=len(positives),
            mapped_scored_gold_words=len(positives & matched.keys()),
            clips_all_gold_words_scored=int(positives.issubset(matched)),
            clips_any_gold_word_scored=int(bool(positives & matched.keys())),
        )
        words.extend((score, int(j in positives)) for j, score in matched.items())
        if item.focus:
            peaks.append(((item.codes[item.focus[0]] - 1) / 254, hits[q.id]))
    return {**counts, "mapped_word_reliability": reliability(words), "peak_reliability": reliability(peaks)}


def shuffled(item):
    pool, k = item.eligible, len(item.focus)
    if math.comb(len(pool), k) <= MAX_NULL:
        return combinations(pool, k)
    rng = random.Random(SEED)
    return (tuple(rng.sample(pool, k)) for _ in range(MAX_NULL))


def decisions(evidence, flipped, focus, label):
    a = evidence.choose(focus)
    b = flipped.choose(focus)
    if (a is None) != (b is None) or (a is not None and a == b):
        raise ValueError("Answer-order dependence")
    if a is None:
        return 0.5
    return float(a == label and b == 1 - label)


def evaluate(questions, inputs, lexicon, center):
    pairs = counterparts(questions)
    credits = defaultdict(dict)
    swaps = Counter()
    times = []
    for q in questions:
        item = inputs[q.id]
        started = perf_counter_ns()
        evidence = compare(item.words, q.options, lexicon, center=center)
        evidence.choose(item.focus)
        times.append(perf_counter_ns() - started)
        flipped = compare(item.words, q.options[::-1], lexicon, center=center)
        score = partial(decisions, evidence, flipped, label=q.label)
        credits["no_cue"][q.id] = score(())
        credits["cue"][q.id] = score(item.focus) if item.focus else 0.5
        null = [score(positions) for positions in shuffled(item)] if item.focus else [0.5]
        credits["shuffled"][q.id] = statistics.fmean(null)
        credits["shuffled_strict"][q.id] = null.count(1.0) / len(null)
        if q.id in pairs:
            other = inputs[pairs[q.id]]
            swapped = project(other, item.words)[0].focus if item.words != other.words else other.focus
            credits["other_recording"][q.id] = score(swapped) if swapped else 0.5
            swaps.update(
                distinct=int(item.focus != swapped),
                disjoint=int(bool(item.focus and swapped) and not set(item.focus) & set(swapped)),
                mapped=int(bool(swapped)),
            )
    return credits, dict(swaps), times


def interval(questions, scores, base):
    groups = defaultdict(list)
    for q in questions:
        if q.id in scores and q.id in base:
            groups[q.text].append(scores[q.id] - base[q.id])
    g = len(groups)
    n = sum(map(len, groups.values()))
    if g < 2:
        return None
    mean = math.fsum(map(sum, groups.values())) / n
    variance = g / (g - 1) * math.fsum((sum(x) - len(x) * mean) ** 2 for x in groups.values()) / n**2
    half = 1.96 * math.sqrt(variance)
    return {"delta": mean, "ci95": [mean - half, mean + half], "transcript_clusters": g}


def summary(questions, credits, inputs, hits=None):
    pairs = counterparts(questions)
    unique = [(k, v) for k, v in pairs.items() if k < v]
    same = [
        (k, v)
        for k, v in unique
        if tuple(map(tokens, inputs[k].words)) == tuple(map(tokens, inputs[v].words))
    ]
    result = {}
    for key in ("no_cue", "cue", "shuffled", "other_recording"):
        scores = credits[key]
        if not scores:
            continue
        prepared = {
            "clips": len(scores),
            "accuracy": statistics.fmean(scores.values()),
            "paired_accuracy": statistics.fmean(scores[k] for k in pairs) if pairs else None,
        }
        if key == "shuffled":
            strict = credits["shuffled_strict"]
            prepared.update(
                expected_both_orders=math.fsum(strict.values()),
                expected_both_clips=math.fsum(strict[k] * strict[v] for k, v in unique),
            )
        else:
            strict = sum(x == 1 for x in scores.values())
            ties = sum(x == 0.5 for x in scores.values())
            prepared.update(
                correct_both_orders=strict,
                ties=ties,
                both_clips=sum(scores[k] == scores[v] == 1 for k, v in unique),
                neither_clip=sum(scores[k] == scores[v] == 0 for k, v in unique),
                same_input_both_clips=sum(scores[k] == scores[v] == 1 for k, v in same),
                paired_ties=sum(scores[k] == 0.5 for k in pairs),
            )
        result[key] = prepared
    result["deltas"] = {
        key: interval(questions, credits["cue"], credits[key])
        for key in ("no_cue", "shuffled", "other_recording")
    }
    paired_questions = [q for q in questions if q.id in pairs]
    result["paired_cue_minus_no_cue"] = interval(paired_questions, credits["cue"], credits["no_cue"])

    def solved(condition):
        c = credits[condition]
        return {k: int(c[k] == c[v] == 1) for k, v in pairs.items()}

    result["both_clips_delta"] = interval(paired_questions, solved("cue"), solved("no_cue"))
    if hits is not None:
        result["localization"] = {}
        for key, condition in [
            ("hit", lambda x: x == 1),
            ("miss", lambda x: x == 0),
            ("partial", lambda x: 0 < x < 1),
        ]:
            group = [k for k in credits["cue"] if condition(hits[k])]
            if group:
                result["localization"][key] = {
                    "clips": len(group),
                    "accuracy": statistics.fmean(credits["cue"][k] for k in group),
                }
    return result


def selective(questions, inputs, credits, hits, gap):
    admitted = {k for k, v in inputs.items() if clears_gap(v.codes, gap)}
    answered = {k for k in admitted if credits["cue"][k] != 0.5}
    correct = {k for k in answered if credits["cue"][k] == 1}
    pairs = counterparts(questions)

    def count_both(group):
        return sum(k in group and v in group for k, v in pairs.items() if k < v)

    return {
        "strict_byte_gap": gap,
        "admitted": len(admitted),
        "admitted_both": count_both(admitted),
        "located": sum(hits[k] == 1 for k in admitted),
        "answered": len(answered),
        "answered_both": count_both(answered),
        "correct": len(correct),
        "correct_both": count_both(correct),
        "coverage": len(answered) / len(inputs),
        "conditional_accuracy": len(correct) / len(answered) if answered else None,
        "admitted_accuracy": {
            key: statistics.fmean(credits[key][k] for k in admitted) if admitted else None
            for key in ("cue", "no_cue", "shuffled")
        },
    }


def run(questions, inputs, db, hits=None, *, timing=False, gap=None):
    pairs = counterparts(questions)
    views = {k: tuple(map(tokens, item.words)) for k, item in inputs.items()}
    metrics = {
        "clips": len(inputs),
        "usable_cue": sum(bool(row.focus) for row in inputs.values()),
        "sampled_null_clips": sum(
            math.comb(len(row.eligible), len(row.focus)) > MAX_NULL for row in inputs.values()
        ),
        "exact_transcripts": len({q.text for q in questions}),
        "pairs": len(pairs) // 2,
        "same_input_pairs": sum(views[k] == views[v] for k, v in pairs.items() if k < v),
    }
    contrast = None
    for name, lexicon, center in (
        ("contrast", db, True),
        ("word_overlap", None, False),
        ("centered_overlap", None, True),
    ):
        credits, swaps, times = evaluate(questions, inputs, lexicon, center)
        metrics[name] = summary(questions, credits, inputs, hits)
        if contrast is None:
            contrast = credits["cue"]
            if gap is not None:
                metrics["selective"] = selective(questions, inputs, credits, hits, gap)
        else:
            metrics["contrast_minus_" + name] = interval(questions, contrast, credits["cue"])
        metrics["swap_coverage"] = swaps
        if timing:
            metrics[name]["microseconds"] = {
                "median": statistics.median(times) / 1000,
                "p95": sorted(times)[math.ceil(0.95 * len(times)) - 1] / 1000,
                "max": max(times) / 1000,
            }
    return metrics


def rounded(x):
    if type(x) is float:
        return round(x, 6)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return list(map(rounded, x))
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--gold", action="store_true", help="Score human-recorded StressTest with oracle positions"
    )
    p.add_argument("--controls", action="store_true", help="Score text-only ContraProST and inverted CAST")
    p.add_argument("--predictions", type=Path, action="append", default=[])
    p.add_argument("--gap", type=int, help="Locked external strict minimum top-two byte difference")
    p.add_argument("--delivery", type=Path, help="Validate the independent v6 decode manifest")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not args.gold and not args.controls and not args.predictions:
        p.error("Use --gold, --controls or --predictions PATH")
    result = {
        "code": {
            path.name: sha(path.read_bytes())
            for path in sorted(Path(__file__).parent.glob("stress_understanding*.py"))
        },
        "manifest_sha256": MANIFEST,
        "reference_sha256": TRANSCRIPTS,
        "annotations_sha256": ANNOTATIONS,
    }
    start = perf_counter_ns()
    db = WordNet(resource("english-wordnet-2025.zip"))
    if args.timing:
        result["load_ms"] = (perf_counter_ns() - start) / 1e6
    questions = stress_test()

    def oracle(data):
        return run(data, {q.id: Input.oracle(q) for q in data}, db, timing=args.timing)

    if args.gold:
        result["StressTest_oracle"] = oracle(questions)
    if args.controls:
        result["ContraProST_oracle"] = oracle(contraprost())
        result["CAST_oracle"] = oracle(cast())
    if args.delivery:
        raw = args.delivery.read_bytes()
        delivery = json.loads(raw)
        if delivery["protocol"] != "a5185bd63b8755a8b8df936868cfcc70ca944ad7b52c38dbae9cf72556857908":
            raise ValueError("Unrecognized acoustic protocol")
        result["delivery"] = {
            "sha256": sha(raw),
            "protocol": delivery["protocol"],
            "training_overlap": delivery["overlap"],
        }
    for path in args.predictions:
        if path.stem in result:
            p.error("Duplicate prediction name")
        raw = path.read_bytes()
        observed = predictions(raw, questions)
        if args.delivery:
            entry = delivery["variants"][path.stem.removeprefix("v6_")]
            if (
                entry["sha256"] != sha(raw)
                or entry["count"] != len(observed)
                or list(observed) != [q.id for q in questions]
            ):
                raise ValueError("Mismatched acoustic delivery")
        projected, recognition, hits = project_all(questions, observed)
        result[path.stem] = {
            "sha256": sha(raw),
            "recognition": recognition,
            "calibration": calibration(questions, observed, hits),
            "observed": run(questions, observed, db, hits, timing=args.timing, gap=args.gap),
            "projected_to_reference": run(questions, projected, db, hits, timing=args.timing),
        }
    blob = json.dumps(rounded(result), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out:
        destination = args.out.resolve()
        if WORK not in destination.parents or destination.suffix != ".json":
            p.error("Write local aggregate JSON under out/stress_understanding")
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic(destination, blob.encode())
        print(destination, sha(blob.encode()))
    else:
        print(blob, end="")


if __name__ == "__main__":
    main()
