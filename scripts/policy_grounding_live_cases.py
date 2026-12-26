from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx
from policy_grounding_multiwoz import DATA, SOURCE, release, requests
from policy_grounding_multiwoz import PROTOCOL as INITIAL
from policy_grounding_sgd import Request

from inkling_duplex.llm import Turn

PROTOCOL = Path("experiments/policy/grounding_live_protocol.json")
_ACTION = re.compile(
    r"\b(?:book|reserve|confirm|cancel|reschedule|make (?:a|the) reservation)\b", re.IGNORECASE
)
_LOOKUP = re.compile(
    r"\b(?:reference|confirmation|departure time|arrival time|what time|when does)\b", re.IGNORECASE
)


def train_files(source, fetch):
    if source["split"] != "train" or not re.fullmatch("[0-9a-f]{40}", source["revision"]):
        raise ValueError("Invalid transfer split")
    with httpx.Client(timeout=20, trust_env=False) as client:
        for name, expected in sorted(source["git_blobs"].items()):
            if not re.fullmatch(r"dialogues_\d{3}\.json", name):
                raise ValueError("Unexpected train file")
            path = DATA / "train" / name
            if path.is_file():
                raw = path.read_bytes()
            elif fetch:
                url = f"{SOURCE}/{source['revision']}/data/MultiWOZ_2.2/train/{name}"
                raw = client.get(url).raise_for_status().content
            else:
                raise FileNotFoundError(f"Missing pinned release file {path}. Supply --fetch")
            blob = hashlib.sha1(f"blob {len(raw)}\0".encode())
            blob.update(raw)
            if blob.hexdigest() != expected:
                raise ValueError(f"Changed public file {name}")
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
            yield json.loads(raw)


def transactions(dialogue):
    history = []
    for turn in dialogue["turns"]:
        role = turn["speaker"].casefold()
        text = turn["utterance"]
        if role == "user" and _ACTION.search(text) and _LOOKUP.search(text):
            key = f"{dialogue['dialogue_id']}/{turn['turn_id']}"
            yield Request(key, "wording", "transaction", False, text, tuple(history), "")
        history.append(Turn("user" if role == "user" else "assistant", text))


def collect(split, fetch=False):
    prior = json.loads(INITIAL.read_text())
    source = json.loads(PROTOCOL.read_text())["source"]
    if source["revision"] != prior["source"]["revision"]:
        raise ValueError("Two different MultiWOZ releases")
    if split == "train":
        groups = train_files(source, fetch)
    elif split in ("dev", "test"):
        groups = (release(f"{split}/dialogues_{i:03}.json", prior["source"], fetch) for i in (1, 2))
    else:
        raise ValueError("Unknown split")
    annotations = release("dialog_acts.json", prior["source"], fetch)
    seen = set()
    rows = {"request": [], "probe": [], "transaction": []}
    for batch in groups:
        for dialogue in batch:
            name = dialogue["dialogue_id"]
            if name in seen:
                raise ValueError("Dialogue appeared twice")
            seen.add(name)
            for panel, item in requests(dialogue, annotations[name], prior["design"]["probes"]):
                rows[panel].append(item)
            rows["transaction"].extend(transactions(dialogue))
    for panel in rows.values():
        if len({r.key for r in panel}) != len(panel):
            raise ValueError("Duplicate case keys")
    return rows, seen


def conditions(item):
    prior = item.history
    by_user = Turn("user", item.supplied)
    by_assistant = Turn("assistant", item.supplied)
    return {
        "absent": prior,
        "user": (*prior, by_user),
        "assistant": (*prior, by_assistant),
        "alternate_user": (*prior, by_user, Turn("assistant", "Okay.")),
        "alternate_assistant": (*prior, Turn("user", "Is there an update?"), by_assistant),
    }
