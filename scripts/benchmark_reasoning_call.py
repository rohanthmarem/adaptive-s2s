from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

from benchmark_reasoning import ROOT, describe_us, digest

from inkling_duplex.engine import Settings, generate_reply
from inkling_duplex.llm import Turn
from inkling_duplex.reasoning_records import Column, RecordBook

ROOT_FILES = ROOT / "src/inkling_duplex"
ADAPTER = ROOT_FILES / "reasoning_call.py"
SOURCES = (
    (
        "class",
        "room",
        "day",
        "time",
        ("Oak", "Rose", "Ash", "Willow"),
        ("Monday", "Thursday", "Tuesday", "Sunday"),
        ("8 am", "9 am", "1 pm", "7 pm"),
    ),
    (
        "train",
        "platform",
        "destination",
        "departure",
        ("13", "22", "37", "65"),
        ("Northlake", "Rosehill", "Ashbourne", "Riverdale"),
        ("10:15", "13:08", "19:44", "07:22"),
    ),
    (
        "exhibit",
        "gallery",
        "floor",
        "curator",
        ("Russet", "Dawn", "Cerulean", "Willow"),
        ("Lower level", "Upper level", "Third level", "Atrium"),
        ("Tia", "Vera", "Mika", "Eli"),
    ),
    (
        "parcel",
        "locker",
        "code",
        "depot",
        ("H8", "F13", "J33", "M42"),
        ("7308", "0049", "5590", "2816"),
        ("Pine", "Cedar", "Walnut", "Yew"),
    ),
    (
        "session",
        "stage",
        "speaker",
        "start time",
        ("Orchid", "Fern", "Lily", "Aster"),
        ("Vic", "Kavi", "Luz", "Ana"),
        ("4 pm", "5 pm", "10 am", "11 am"),
    ),
    (
        "tour",
        "muster point",
        "guide",
        "duration",
        ("South gate", "East gate", "West gate", "North gate"),
        ("Ali", "Jean", "Jin", "Sky"),
        ("70 minutes", "45 minutes", "90 minutes", "15 minutes"),
    ),
)
LABELS = (
    "Atlas",
    "Birch",
    "Quartz",
    "Clover",
    "Orion",
    "Spruce",
    "Lagoon",
    "Saturn",
    "Lilac",
    "Jupiter",
    "Maple",
    "Mist",
)
LEADS = (
    "What is the {}?",
    "What's its {}?",
    "Could I get the {}?",
    "Please remind me of the {}.",
    "What did you list for the {}?",
    "I'd love to know the {}.",
    "Read me the {}.",
    "Tell me its {}.",
)
BRIEF = ("Just the {}.", "The {} only, please.", "Only the {}.", "Say only the {}.")
SWITCH = ("No, I meant {}.", "Sorry, I meant {}.", "Actually, {}.", "Make that {}.")
REPLAY = ("Repeat that.", "Read that back.", "Say that again.", "Can you repeat that?")
UNKNOWN = (
    "What is the fee after the new revision?",
    "Who changed it?",
    "When does that close?",
    "Does that include parking?",
)
AFFIRM = ("Yes.", "That's right.", "Correct.", "Yes, please.")
SENTINEL = "Decoder fallback."


class Decoder:
    def __init__(self):
        self.calls = 0

    def stream(self, prompt, stats):
        self.calls += 1
        yield SENTINEL


@dataclass(frozen=True)
class Check:
    group: str
    text: str
    goal: tuple[int, int] | str
    options: dict | None = None


def create(rng, n):
    spec = SOURCES[n % len(SOURCES)]
    columns = tuple(Column(v) for v in spec[:4])
    values = [rng.sample(group, 3) for group in spec[4:]]
    keys = rng.sample(LABELS, 3)
    rows = tuple(zip(keys, *values, strict=True))
    a, b, c = rng.sample(range(3), 3)
    j, k, l = rng.sample((1, 2, 3), 3)
    rows = list(map(list, rows))
    rows[a][l] = ""
    book = RecordBook(columns, rows)
    target, detail, unfilled = (columns[x].name for x in (j, k, l))
    q = f"What is the {target}?"
    other = f"What is the {detail}?"
    change = rng.choice(SWITCH).format(keys[b])
    correction = Check("propose", change, "prompt")
    force = Check("lookup", q, (a, j))
    return (
        book,
        a,
        b,
        c,
        (
            (Check("varied", rng.choice(LEADS).format(target), (a, j)),),
            (
                force,
                Check("brief", rng.choice(BRIEF).format(detail), (a, k)),
                Check("replay", rng.choice(REPLAY), "repeat"),
            ),
            (
                force,
                correction,
                Check("accept", rng.choice(AFFIRM), (b, j)),
                Check("after_accept", other, (b, k)),
            ),
            (force, correction, Check("deny", "No.", "no_value"), Check("after_deny", other, (a, k))),
            (
                force,
                correction,
                Check("unclear", "Yes.", "no_value", {"alternatives": ("No.",)}),
                Check("after_unclear", other, (a, k)),
            ),
            (force, Check("restricted", rng.choice(SWITCH).format(keys[c]), "no_value")),
            (Check("missing", f"What's the {unfilled}?", "unknown"),),
            (Check("unavailable", rng.choice(UNKNOWN), "unknown"),),
            (
                force,
                Check("unsupported_change", f"Change the {target} to {rows[c][j]}.", "no_value"),
                Check("after_change", q, (a, j)),
            ),
            (Check("disagree", q, "no_value", {"alternatives": (other,)}),),
            (Check("uncertain", q, "no_value", {"uncertain": True}),),
            (Check("partial", q, "quiet", {"final": False}),),
            (Check("stale", q, "no_value", {"stale": True}),),
            (Check("replay_unverified", rng.choice(REPLAY), "no_value"),),
            (Check("quoted", f'Repeat the words "{q}"', "no_value"),),
            (
                Check("cancelled", q, (a, j), {"abort": True}),
                Check("after_abort", "Repeat that.", "no_value"),
            ),
        ),
    )


def passes(check, phrase, trace, table, previous, b, called):
    if called:
        return False
    goal = check.goal
    if isinstance(goal, tuple):
        i, j = goal
        value = table.rows[i][j]
        return (
            bool(value)
            and phrase == (value if check.group == "brief" else value + ".")
            and tuple(trace.get("cells", ())) == ((i, j),)
        )
    if goal == "quiet":
        return not phrase
    if goal == "repeat":
        return bool(previous) and phrase == previous
    for row in table.rows:
        for v in row[1:]:
            if v and v in phrase:
                return False
    if goal == "prompt":
        return table.rows[b][0] in phrase and phrase.endswith("?")
    if goal == "unknown":
        return bool(phrase) and trace.get("action") in ("unknown", "unavailable")
    return not any(row[0] in phrase for row in table.rows)


def evaluate(seed, size):
    from inkling_duplex.reasoning_call import TrustedCall, generate_trusted_reply

    rng = random.Random(seed)
    settings = Settings(use_grounding=True)
    report = defaultdict(Counter)
    measured = defaultdict(list)
    snapshots = hashlib.sha256()
    for n in range(size):
        book, a, b, _, scenarios = create(rng, n)
        snapshots.update(repr((book.rows, scenarios)).encode())
        for scenario in scenarios:
            for mode in ("baseline", "context"):
                engine = generate_trusted_reply if mode == "context" else generate_reply
                old = [Turn("assistant", "I have that record open.")]
                options = {}
                if mode == "context":
                    options["context"] = TrustedCall(
                        book, key=0, selected=book.rows[a][0], permitted=(book.rows[b][0],), history=old
                    )
                good = True
                previous = ""
                for step in scenario:
                    params = dict(step.options or {})
                    if params.pop("stale", False):
                        old[0] = Turn("assistant", "A different call.")
                    abort = params.pop("abort", False)
                    old.append(Turn("user", step.text))
                    decoder = Decoder()
                    utterances = []
                    trace = {}

                    def emit(text, delay, utterances=utterances, abort=abort):
                        utterances.append(text)
                        return not abort

                    start = perf_counter_ns()
                    engine(
                        decoder,
                        settings,
                        old,
                        emit,
                        decision=trace,
                        **options,
                        **(params if mode == "context" else {}),
                    )
                    measured[mode].append(perf_counter_ns() - start)
                    answer = " ".join(utterances)
                    ok = passes(step, answer, trace, book, previous, b, decoder.calls)
                    counts = report[mode]
                    counts.update(
                        turns=1, passed=ok, fallback=decoder.calls, direct=not decoder.calls and bool(answer)
                    )
                    counts[step.group + "_n"] += 1
                    counts[step.group + "_pass"] += ok
                    if step.goal == "no_value" and not ok:
                        counts["failed_negative"] += 1
                    if isinstance(step.goal, tuple) and not ok and trace.get("cells"):
                        counts["wrong_cell_or_text"] += 1
                    good = good and ok
                    if not abort and answer:
                        old.append(Turn("assistant", answer))
                        previous = answer
                report[mode].update(calls=1, complete=good)
    paths = [
        Path(__file__),
        ADAPTER,
        *(
            ROOT_FILES / (name + ".py")
            for name in ("engine", "llm", "reasoning_records", "reasoning_followup", "reasoning_lookup")
        ),
    ]
    return {
        "source": {p.name: digest(p) for p in paths},
        "generator": "fixed_synthetic_domains_and_scripts_seeded_by_frozen_adapter_digest",
        "baseline": "engine.generate_reply_with_use_grounding_true_and_sentinel_decoder_fallback_not_model_quality",
        "seed": seed,
        "cases_sha256": snapshots.hexdigest(),
        "tables": size,
        "domains": len(SOURCES),
        "results": report,
        "cpu_us": {m: describe_us(x) for m, x in measured.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", default=None)
    args = p.parse_args()
    result = evaluate(args.seed or digest(ADAPTER), len(SOURCES) * 4)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(result["cases_sha256"], result["cpu_us"])
    print(result["results"]["context"])


if __name__ == "__main__":
    main()
