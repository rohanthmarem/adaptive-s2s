from __future__ import annotations

from dataclasses import dataclass

from decode_opening_data import DEST as OPENING
from decode_opening_data import LOCK, ROOT, audit, lines, load, read
from decode_release_replay import Proxy, Reference, observed
from spoken_reasoning import digest
from synthesis_schedule import key

DEST = OPENING.parent / "release"
PROTOCOL = DEST / "protocol.json"
RAW = ROOT / "out/decode"
CONTOUR = ROOT / "experiments/synthesis/contour.csv"
TRANSFER = [RAW / f"blind-q2{suffix}/rows.jsonl" for suffix in ("", "-rest")]
REPEATS = {
    "q2_streamed": [RAW / "q2-real" / f"controls-optimized{suffix}/rows.jsonl" for suffix in ("", "-resume-1")],
    "q4_append": [RAW / "q4-controls/controls-optimized/rows.jsonl"],
}
PROMPTS = RAW / "blind-prompts.json"
UPSTREAM = "abafc841998c8a19df4f82f12a3f2bb6873bdebcc62640da518050ef09d49486"


@dataclass(frozen=True)
class Case:
    key: str
    group: str
    suite: str
    tokens: dict
    speed: float
    reference: Reference
    aligned: float | None


def cases(panel, model: Proxy):
    if panel in REPEATS:
        selected = {r.tokens["id"]: r for r in load("held") if r.suite == "control"}
        seen = set()
        for path in REPEATS[panel]:
            for row in lines(path):
                name = row["id"]
                if name not in selected:
                    continue
                original = selected[name]
                if name in seen or row["prompt_sha256"] != original.tokens["prompt_sha256"]:
                    raise ValueError("Repeated or changed test prompt")
                seen.add(name)
                speed = original.observed["speed"]
                yield Case(panel + "-" + name, original.group, "control", row, speed, model.reference(row, speed), None)
        if seen != set(selected):
            raise ValueError("Incomplete cross-profile replay")
        return
    if panel != "transfer":
        src, arm = ("held", "reuse") if panel == "reuse" else (panel, "current")
        for row in load(src, arm):
            yield Case(
                row.key,
                row.group,
                row.suite,
                row.tokens,
                row.observed["speed"],
                observed(row),
                row.metrics["content_word_ms"],
            )
        return
    source = {item["example_id"]: item["group_id"] for item in read(PROMPTS)}
    seen = set()
    for path in TRANSFER:
        for row in lines(path):
            name = row["id"]
            if (
                name not in source
                or name in seen
                or row["condition"] != "reasoning"
                or "".join(row["pieces"]) != row["text"]
                or row["server"]["predicted_n"] != len(row["pieces"]) + 1
                or row["token_times"] != sorted(row["token_times"])
                or row["token_times"][-1] > row["total_s"]
            ):
                raise ValueError("Invalid transfer row")
            seen.add(name)
            yield Case("blind-" + name, "blind-" + source[name], "numeric", row, 1, model.reference(row, 1), None)
    if seen != set(source) or len(source) != 150:
        raise ValueError("Incomplete transfer set")


def sources():
    if digest(LOCK) != UPSTREAM or audit() != read(LOCK)["inputs"]:
        raise ValueError("Original decoder, render or timing records changed")
    captures = [*TRANSFER, *(p for files in REPEATS.values() for p in files)]
    links = [
        LOCK,
        OPENING / "results.json",
        CONTOUR,
        PROMPTS,
        *captures,
        *(p.with_name("settings.json") for p in captures),
    ]
    dependencies = [
        "scripts/decode_release_guard.py",
        "scripts/decode_release_bank.py",
        "scripts/decode_release_study.py",
        "scripts/decode_release_boundary.py",
        "scripts/decode_release_replay.py",
        "scripts/decode_release_cases.py",
        "scripts/decode_release_data.py",
        "tests/test_decode_release.py",
        "scripts/decode_opening_clock.py",
        "scripts/decode_opening_data.py",
        "scripts/synthesis_schedule.py",
        "src/inkling_duplex/phrases.py",
        "src/inkling_duplex/llm.py",
    ]
    return {
        "data": {str(p.relative_to(ROOT)): digest(p) for p in links},
        "source": {path: digest(ROOT / path) for path in dependencies},
        "split": {
            k: v["source_panel"] for k, v in read(LOCK)["inputs"].items() if k in {"development", "held", "diagnostic"}
        },
        "transfer": {
            "groups": len({i["group_id"] for i in read(PROMPTS)}),
            "rows": len(read(PROMPTS)),
            "ids": key("\n".join(i["example_id"] for i in read(PROMPTS))),
        },
    }
