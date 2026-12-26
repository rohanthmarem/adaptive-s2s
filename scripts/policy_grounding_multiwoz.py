from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import httpx
from policy_grounding_sgd import Request, normalize

from inkling_duplex.llm import Turn

DATA = Path("out/policy/grounding/multiwoz")
PROTOCOL = Path("experiments/policy/grounding_multiwoz_protocol.json")
SOURCE = "https://raw.githubusercontent.com/budzianowski/multiwoz"


def release(name, source, fetch):
    rev = source["revision"]
    if (
        name not in source["git_blobs"]
        or not re.fullmatch("[0-9a-f]{40}", rev)
        or not re.fullmatch(r"dialog_acts\.json|(?:dev|test)/dialogues_00[12]\.json", name)
    ):
        raise ValueError("Invalid MultiWOZ input")
    path = DATA / name
    if path.is_file():
        raw = path.read_bytes()
    elif fetch:
        url = f"{SOURCE}/{rev}/data/MultiWOZ_2.2/{name}"
        raw = httpx.get(url, timeout=20, trust_env=False).raise_for_status().content
    else:
        raise FileNotFoundError(f"Use --fetch for the pinned public release. Missing {path}")
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode())
    blob.update(raw)
    if blob.hexdigest() != source["git_blobs"][name]:
        raise ValueError(f"Changed public input {name}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return json.loads(raw)


def key(name, slot):
    return ("Booking" if slot == "ref" else name.split("-")[0], slot)


def request(acts):
    items = [(name, slot) for name, pairs in acts["dialog_act"].items() for slot, _ in pairs]
    if len(items) == 1 and items[0][0].endswith("-Request"):
        return key(*items[0])
    return None


def literal_spans(text, acts):
    values = defaultdict(list)
    for name, slot, value, start, stop in acts["span_info"]:
        if not name.endswith(("-Inform", "-OfferBooked", "-Book", "-OfferBook")):
            continue
        if 0 <= start < stop <= len(text) and normalize(text[start:stop]) == normalize(value):
            values[key(name, slot)].append(normalize(value))
    return {k: v[0] for k, v in values.items() if len(v) == 1 and v[0]}


def requests(dialogue, annotations, probes):
    turns = dialogue["turns"]
    history = []
    prior, asked = set(), set()
    for user, reply in zip(turns[::2], turns[1::2], strict=True):
        if (user["speaker"], reply["speaker"]) != ("USER", "SYSTEM"):
            raise ValueError("Expected alternating turns")
        ask = annotations[user["turn_id"]]
        response = annotations[reply["turn_id"]]
        question, answer = user["utterance"], reply["utterance"]
        target = request(ask)
        prior.update(key(n, s) for n, s, *_ in ask["span_info"])
        words = " " + normalize(" ".join(t.text for t in history) + " " + question) + " "
        for field, value in literal_spans(answer, response).items():
            if field in prior or f" {value} " in words:
                continue
            service, slot = field
            selected = field in {("Booking", "ref"), ("Train", "arriveby"), ("Train", "leaveat")}
            name = f"{dialogue['dialogue_id']}/{user['turn_id']}/{slot}"
            if target == field:
                yield "request", Request(name, service, slot, selected, question, tuple(history), answer)
            if selected and field not in asked:
                yield "probe", Request(name, service, slot, True, probes[slot], tuple(history), answer)
                asked.add(field)
        prior.update(key(n, s) for n, s, *_ in response["span_info"])
        history.extend((Turn("user", question), Turn("assistant", answer)))


def collect(split, fetch=False):
    if split not in {"dev", "test"}:
        raise ValueError("Invalid MultiWOZ split")
    spec = json.loads(PROTOCOL.read_text())
    source = spec["source"]
    annotations = release("dialog_acts.json", source, fetch)
    records = {"request": [], "probe": []}
    seen = set()
    for index in (1, 2):
        dialogues = release(f"{split}/dialogues_{index:03}.json", source, fetch)
        for dialogue in dialogues:
            name = dialogue["dialogue_id"]
            if name in seen:
                raise ValueError("Repeated MultiWOZ dialogue")
            seen.add(name)
            for panel, item in requests(dialogue, annotations[name], spec["design"]["probes"]):
                records[panel].append(item)
    for rows in records.values():
        if len(rows) != len({r.key for r in rows}):
            raise ValueError("Duplicate MultiWOZ case")
    return records, seen
