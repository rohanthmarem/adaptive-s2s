from __future__ import annotations

import json
import re
from collections import Counter
from hashlib import sha256
from statistics import median

from spoken_reasoning import ROOT, digest, encode
from inkling_duplex.llm import ThinkingStripper
from inkling_duplex.phrases import PhraseSplitter, speakable

DECODE = ROOT / "out/decode/q2-residency"
CASES = ROOT / "scripts/phase5_extra_scenarios.json"
LIVE = ROOT / "out/live_v5/verified/e2e_report.json"
CONTROLS = DECODE / "controls-optimized/rows.jsonl"
TRACES = [CONTROLS, *(DECODE / f"live-{i}-optimized/rows.jsonl" for i in range(2))]
PROTOCOL = ROOT / "experiments/synthesis/stream_protocol.json"
SPEEDS = dict(angry=0.95, sad=0.92, fearful=0.94, hesitant=0.94, happy=1.05, surprised=1.02)
LEAD = re.compile(
    r"^(?:got it|sounds good|i see|oh(?: (?:no|nice|okay))?|ok(?:ay)?|sure|alright|all right|well|yeah|right)"
    r"(?=\W|$)[,.!?\s]*",
    re.IGNORECASE,
)


def anchor(text):
    clean = speakable(text)
    rest = clean
    while match := LEAD.match(rest):
        rest = rest[match.end():]
    if rest and rest != clean:
        rest = re.sub(r"^that(?:'s| is)\s+(?=\w)", "", rest, flags=re.IGNORECASE)
    return len(clean.split()) - len(rest.split()) if rest else 0


def event_stream(row):
    if "pieces" not in row:
        yield (0.0, "confirm", row["text"])
        return
    stripper = ThinkingStripper()
    splitter = PhraseSplitter()
    for piece, at in zip(row["pieces"], row["token_times"], strict=True):
        clean = stripper.feed(piece)
        if not clean:
            continue
        for phrase in splitter.feed(clean):
            yield (at, "confirm", phrase)
        yield (at, "preview", splitter.preview())
    for phrase in splitter.feed(stripper.flush()) + splitter.flush():
        yield (row["total_s"], "confirm", phrase)
    yield (row["total_s"], "end", None)


def schedule(row):
    pending = None
    phrases = []
    for at, action, text in event_stream(row):
        if action == "preview":
            if not pending or pending[0] != text:
                pending = (text, at) if text else None
        elif action == "confirm":
            start = pending[1] if pending and pending[0] == text else at
            phrases.append(dict(text=text, preview_s=start, confirmed_s=at))
            pending = None
    if not phrases or speakable(" ".join(p["text"] for p in phrases)) != speakable(row["text"]):
        raise ValueError(f"Lost or leaked text in {row['id']}")
    return phrases


def key(text):
    return sha256(text.encode()).hexdigest()


def examples(split):
    extra = json.loads(CASES.read_text())
    for groups in extra.values():
        for case in groups:
            if case["split"] != split:
                continue
            replies = case.get("replies") or {
                name.removesuffix("_reply"): text for name, text in case.items() if name.endswith("reply")
            }
            for label, reply in replies.items():
                yield dict(
                    id=f"{case['id']}-{label}", text=reply, suite="phase5", group=case["id"],
                    speed=SPEEDS.get("hesitant" if label == "hes" else label, 1.0),
                )


def rows():
    groups = {r["example_id"]: r["group_id"] for r in json.loads((DECODE / "controls.json").read_text())}
    demos = json.loads(LIVE.read_text())["live_e2e_audio_demos"]
    styles = {demo["sentence_code"]: demo["style_directive"]["speed"] for demo in demos}
    for i, path in enumerate(TRACES):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            fields = ("id", "suite", "text", "pieces", "token_times", "first_token_s", "total_s")
            sample = {field: row[field] for field in fields}
            if sample["token_times"][0] != sample["first_token_s"]:
                raise ValueError("First token timestamp changed")
            stream = sample["token_times"] + [sample["total_s"]]
            if stream != sorted(stream) or stream[0] < 0:
                raise ValueError("Nonmonotone event times")
            speed = SPEEDS.get(row.get("condition"), 1.0)
            if sample["suite"] == "live":
                speed, = [value for name, value in styles.items() if name in row["id"]]
            sample.update(
                group=groups.get(row["id"], row["id"]), speed=speed, id=f"q2-{i}-{row['id']}",
            )
            yield sample
    for index, case in enumerate(demos):
        yield dict(
            id=f"v5-{index}", group=f"v5-{index}", suite="v5_direct",
            text=case["reply_adapted_lora_on"], speed=case["style_directive"]["speed"],
        )
    yield from examples("eval")


def panels():
    real = list(rows())
    by_group = {}
    for row in real:
        if row["suite"] == "control":
            by_group.setdefault(row["group"], set()).add(row["text"])
    clusters = {g for g in by_group if int(key("stream/1/" + g), 16) % 5 == 0}
    while True:
        texts = {t for group in clusters for t in by_group[group]}
        expanded = {g for g, values in by_group.items() if texts & values}
        if expanded == clusters:
            break
        clusters = expanded
    result = dict(development=[], held=[], diagnostic=[], reference=[])
    for row in real:
        panel = "held"
        if row["suite"] == "control":
            if row["group"] in clusters:
                panel = "development"
        elif row["suite"] == "scheduling":
            panel = "diagnostic"
        elif row["suite"] in {"v5_direct", "phase5"}:
            panel = "reference"
        result[panel].append(row)
    train = sorted(examples("train"), key=lambda x: key("stream/1/" + x["id"]))
    result["probe"] = train[:16]
    for panel in result.values():
        for row in panel:
            schedule(row)
    return result


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return None
    index = 0.95 * (len(ordered) - 1)
    start = int(index)
    tail = ordered[start] + (index - start) * (ordered[min(start + 1, len(ordered) - 1)] - ordered[start])
    return dict(n=len(ordered), p50=round(median(ordered), 3), p95=round(tail, 3))


def overview(cases):
    plans = [schedule(row) for row in cases]
    metrics = {
        "first_token_ms": [r.get("first_token_s", 0) for r in cases],
        "end_ms": [r.get("total_s", 0) for r in cases],
        "renderable_ms": [p[0]["preview_s"] for p in plans],
        "confirmed_ms": [p[0]["confirmed_s"] for p in plans],
        "preview_lead_ms": [p[0]["confirmed_s"] - p[0]["preview_s"] for p in plans],
        "next_render_delta_ms": [p[1]["preview_s"] - p[0]["preview_s"] for p in plans if len(p) > 1],
    }
    return dict(
        n=len(cases), unique=len({r["text"] for r in cases}), phrase_counts=dict(Counter(len(p) for p in plans)),
        filler_first=sum(
            len(p[0]["text"].split()) <= anchor(row["text"]) for row, p in zip(cases, plans, strict=True)
        ),
        **{k: percentiles(t * 1000 for t in values) for k, values in metrics.items()},
    )


def protocol():
    studies = panels()
    return dict(
        version=1, files={str(path.relative_to(ROOT)): digest(path) for path in [CASES, LIVE, *TRACES, DECODE / "controls.json"]},
        panels={name: dict(n=len(items), digest=key(encode(items)), suites=dict(Counter(r["suite"] for r in items)))
                for name, items in studies.items()},
        schedule={suite: overview([r for r in rows() if r["suite"] == suite])
                  for suite in ("control", "scheduling", "live", "engine", "phase5", "v5_direct")},
        setting=dict(voice="af_heart", speeds=SPEEDS, fallback=1.0, callback_ms=32, sample_rate=24000,
                     first_max_words=0, preview=True, cache="none", direct_clock="text_available",
                     decode_clock="first_completion_request_without_prime", leading_regex=LEAD.pattern),
    )


if __name__ == "__main__":
    print(json.dumps(protocol(), indent=2, sort_keys=True))
