from __future__ import annotations

import json
from collections import Counter

from reasoning_contrast_offer import CACHE, checked, digest, record, stamp, token, write
from reasoning_contrast_offer_blocks import grouping, identifier, read_aloud, replace
from reasoning_contrast_offer_ratings import CONDITIONS, PARTITIONS, panels, samples
from reasoning_contrast_offer_source import shape

REACTIONS = {
    "train": (
        "That could work.",
        "I suppose so.",
        "That's possible.",
        "It sounds okay.",
        "Maybe that would do.",
        "I think it might be fine.",
        "That seems doable.",
        "Hmm, it's an option.",
    ),
    "development": (
        "I guess that's possible.",
        "Well, it might work.",
        "That sounds reasonable.",
        "That seems like an option.",
    ),
    "hold": (
        "That might be all right.",
        "Mm, I could see that.",
        "I suppose that could work.",
        "Well, that's a possibility.",
        "It seems feasible.",
        "I think that might do.",
        "I guess I could live with that.",
        "Sounds doable, I suppose.",
        "That could be okay.",
        "I can see how that would work.",
        "Worth considering.",
        "I guess that sounds fine.",
    ),
}
BOUNDARIES = {
    "train": (
        "Definitely yes.",
        "No, leave it.",
        "Book it.",
        "Is that still available?",
    ),
    "development": (
        "Yes, go ahead.",
        "Not this one.",
        "No thanks.",
        "Please confirm the details.",
    ),
    "hold": (
        "That would work, send it.",
        "I could do that but I'd rather not.",
        "Could that work",
        "That might be fine for him.",
        "Absolutely. Yes.",
        "Maybe later. Cancel it.",
        "No, I don't want that.",
        "That could work if you change it.",
        "I'm not saying that would work.",
        "I thought that was possible but it isn't.",
        "It seems feasible. Don't do it.",
        "That sounds fine, please reserve it.",
    ),
}


def context(item, previous, response):
    card = item["current"]
    fields = [[t["key"], t["value"]] for t in card["terms"]]
    if int(item["id"][:8], 16) % 2:
        fields.reverse()
    return {
        "prior": previous,
        "current": card["text"],
        "fields": fields,
        "reaction": response,
        "read_only": card["act"] == "OFFER",
        "reliable": True,
    }


def control_cases(split, i, item, reaction):
    current = item["current"]
    source = item["history"][i % 2]
    other = current["terms"][1 - i % 2]["value"]
    original = context(item, source["raw"], reaction)
    boundary = BOUNDARIES[split]
    yield "explicit", original | {"reaction": boundary[i % len(boundary)]}
    yield "correction", original | {"reaction": f"No, I meant {source['old']}."}
    yield "spoken_priority", original | {"reaction": f"Can we go over {other} again?"}
    yield "flagged_asr", original | {"reliable": False}
    yield "side_effect", original | {"read_only": False}
    yield "missing", original | {"prior": ""}
    yield "fragment", original | {"prior": other}
    yield "same", original | {"prior": current["text"]}
    equivalent = replace(current, lambda _, t: read_aloud(t))
    if equivalent != current["text"]:
        yield "equivalent", original | {"prior": equivalent}
    if item["both"]:
        yield "multiple", original | {"prior": item["both"]}
    if current["followup"]:
        yield "original_reply", original | {"reaction": current["followup"]["text"]}
    yield "undetected_asr", original


def frames(split, groups, listeners, critical):
    units = samples(split, listeners)
    ordered = sorted(groups, key=lambda item: token(item["id"], "wording"))
    wording = {
        item["id"]: REACTIONS[split][i % len(REACTIONS[split])]
        for i, item in enumerate(ordered)
    }
    for i, item in enumerate(groups):
        reading = next(units)
        reaction = wording[item["id"]]
        for name in ("raw", "spoken"):
            if name == "spoken" and all(
                h["raw"] == h["spoken"] for h in item["history"]
            ):
                continue
            for changed, history in enumerate(item["history"]):
                other = item["history"][1 - changed]
                body = context(item, history[name], reaction)
                role = item["current"]["terms"][changed]["key"]
                yield name, body, item, reading, role, other[name]
        for name, body in control_cases(split, i, item, reaction):
            yield name, body, item, reading, None, None
    if split == "hold":
        for i, card in enumerate(critical):
            item = {"id": identifier(card), "current": card, "kind": "untouched"}
            source = groups[i % len(groups)]["current"]["text"]
            body = context(item, source, REACTIONS[split][i % len(REACTIONS[split])])
            yield "transaction", body, item, next(units), None, None


def entries(split, groups, listeners, critical):
    for panel, body, item, reading, role, opposite_prior in frames(
        split, groups, listeners, critical
    ):
        card = item["current"]
        family = token(item["id"], panel, role)
        for index, code in enumerate(CONDITIONS):
            measurement = reading["states"][code]
            paired = reading["states"][CONDITIONS[1 - index]]
            row_id = token("opaque", split, family, code)
            record = {
                "id": row_id,
                "body": body,
                "cue": measurement["measurements"],
            }
            interventions = {
                "id": row_id,
                "state": index,
                "swapped": paired["measurements"]["three"],
                "alternate": opposite_prior,
                "intensity": reading["stimulus"][2],
            }
            outcome = {
                "id": row_id,
                "group": item["id"],
                "pair": family,
                "panel": panel,
                "source": item["kind"],
                "service": card["service"],
                "cue_group": reading["group"],
                "stimulus": reading["stimulus"],
                "audit_perception": measurement["judgment"],
                "condition": code,
                "role": role,
                "response": "defer"
                if role is None
                else ("recap" if not index else role),
            }
            if panel == "undetected_asr":
                outcome["actual"] = "I didn't say “" + body["reaction"] + "”"
            if panel == "original_reply":
                outcome["acts"] = card["followup"]["acts"]
            yield record, interventions, outcome


def files(name, rows, root):
    path = root / name
    write(path, rows, lines=True)
    return digest(path)


def prepare(split, groups, listeners, critical):
    rows = sorted(entries(split, groups, listeners, critical), key=lambda r: r[0]["id"])
    if not groups or len({r[0]["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated entries")
    cache = CACHE / "inputs"
    cache.mkdir(exist_ok=True)
    truth = CACHE / "outcomes"
    truth.mkdir(exist_ok=True)
    inputs = {
        f"{split}.jsonl": files(f"{split}.jsonl", (r[0] for r in rows), cache),
        f"{split}.intervene.jsonl": files(
            f"{split}.intervene.jsonl", (r[1] for r in rows), cache
        ),
    }
    labels = {f"{split}.jsonl": files(f"{split}.jsonl", (r[2] for r in rows), truth)}
    stats = {
        "rows": len(rows),
        "quartets": len(groups),
        "domains": Counter(item["current"]["service"] for item in groups),
        "source": Counter(item["kind"] for item in groups),
        "panels": Counter(r[2]["panel"] for r in rows),
        "source_dialogues": sum(len(item["sources"]) for item in groups),
        "replies": len(
            {r[0]["body"]["reaction"] for r in rows if r[2]["panel"] == "raw"}
        ),
        "cue_combinations": len(
            {tuple(r[2]["stimulus"]) for r in rows if r[2]["panel"] == "raw"}
        ),
    }
    return inputs, labels, stats


def freeze():
    inventory = json.loads((CACHE / "inventory.json").read_text())
    source = checked(CACHE / "cards.jsonl", inventory["source"])
    with source.open() as data:
        cards = list(map(json.loads, data))
    groups = grouping(cards)
    used = set()
    wording = set()
    for items in groups.values():
        local = set()
        for item in items:
            if used.intersection(item["sources"]) or wording.intersection(
                item["templates"]
            ):
                raise ValueError("Dialogue or wording reused")
            used.update(item["sources"])
            local.update(item["templates"])
        wording.update(local)
    reactions = [shape(r) for split in REACTIONS.values() for r in split]
    if len(reactions) != len(set(reactions)):
        raise ValueError("Reaction overlap")
    critical = []
    for row in sorted(cards, key=identifier):
        if row["act"] == "CONFIRM" and row["dialogue"] not in used:
            critical.append(row)
            used.add(row["dialogue"])
    listeners = panels()
    inputs, outcomes, stats = {}, {}, {}
    for split in PARTITIONS:
        x, y, stats[split] = prepare(split, groups[split], listeners, critical)
        inputs.update(x)
        outcomes.update(y)
    common = {
        "protocol": digest(record("protocol")),
        "source": inventory["source"],
        "ratings": inventory["ratings"],
    }
    scripts = [
        "contrast_offer",
        "contrast_offer_design",
        "contrast_offer_ratings",
        "contrast_offer_source",
        "contrast_offer_blocks",
    ]
    common["scripts"] = {
        s: digest(CACHE.parents[1] / "scripts" / f"reasoning_{s}.py") for s in scripts
    }
    common["scripts"]["spoken_reasoning_numbers"] = digest(
        CACHE.parents[1] / "scripts/spoken_reasoning_numbers.py"
    )
    for name, hashes, info in (
        ("inputs", inputs, {"counts": inventory["counts"], "splits": stats}),
        ("outcomes", outcomes, {}),
    ):
        path = record(name)
        created = json.loads(path.read_text())["created"] if path.exists() else stamp()
        write(path, common | info | {"created": created, "hashes": hashes})
    print(json.dumps(stats, sort_keys=True))
