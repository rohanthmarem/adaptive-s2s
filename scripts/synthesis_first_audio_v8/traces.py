from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from .study import ORDER, PANEL, REFERENCE, ROOT


def digest(text):
    return sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Trace:
    case: dict
    phrases: tuple[str, ...]
    confirmed: tuple[float, ...]
    content: int

    def __post_init__(self):
        times = self.case["token_times"]
        clock = [*times, self.case["total_s"]]
        if (not times or len(self.case["pieces"]) != len(times) or self.case["first_token_s"] != times[0]
                or clock != sorted(clock) or not all(isfinite(t) and t >= 0 for t in clock)
                or not 0 <= self.content < len(self.phrases) or len(self.phrases) != len(self.confirmed)
                or any(at not in clock for at in self.confirmed)):
            raise ValueError("Invalid piece, phrase or EOS clock")


def development():
    from spoken_reasoning import encode
    from synthesis_schedule import SPEEDS, anchor, schedule

    registered = json.loads((ROOT / REFERENCE["development"]).read_bytes())["data"]["panels"]["development"]
    allowed = set(json.loads(PANEL.read_bytes()))
    if registered["digest"] != REFERENCE["digest"] or len(allowed) != registered["n"] or len(allowed) != ORDER["cases"]:
        raise ValueError("Wrong development panel")
    groups = {r["example_id"]: r["group_id"] for r in json.loads((ROOT / REFERENCE["groups"]).read_bytes())}
    rows = []
    fields = ("id", "suite", "text", "pieces", "token_times", "first_token_s", "total_s")
    for line in (ROOT / REFERENCE["data"]).read_text().splitlines():
        row = json.loads(line)
        key = "q2-0-" + row["id"]
        if key not in allowed:
            continue
        if row["suite"] != "control":
            raise ValueError("Expected a public development control")
        item = {field: row[field] for field in fields}
        item.update(group=groups.get(row["id"], row["id"]), speed=SPEEDS.get(row.get("condition"), 1.0), id=key)
        rows.append(item)
    if len(rows) != len(allowed) or digest(encode(rows)) != REFERENCE["digest"]:
        raise ValueError("Development material changed")
    traces = []
    for item in rows:
        plan = schedule(item)
        phrases = tuple(p["text"] for p in plan)
        confirmed = tuple(p["confirmed_s"] for p in plan)
        skip = anchor(item["text"])
        index = next(i for i in range(len(phrases)) if len(" ".join(phrases[:i + 1]).split()) > skip)
        traces.append(Trace(item, phrases, confirmed, index))
    return traces


if __name__ == "__main__":
    from .guard import bounds, utc

    start, end, _ = bounds("green")
    if not start <= utc() < end:
        raise SystemExit("Outside V8 green")
    panel = development()
    print("V8 development", len(panel), sum(len(t.phrases) for t in panel), REFERENCE["digest"])
