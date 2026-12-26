from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import httpx
from benchmark_policy_grounding import DEST, digest, save
from benchmark_policy_grounding_live import FREEZE, OUTPUT, manifest

from inkling_duplex.llm import Turn
from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_grounding_live import engine_lookup
from inkling_duplex.policy_planner import planner_guard

DATA = OUTPUT.parent / "public"
FROZEN = "acac7d2f6fb31d23ba83f5611919464d70c55574a306ab670620a66bf761b6b6"
SOURCES = {
    "ifeval": {
        "paper": "https://arxiv.org/abs/2311.07911",
        "url": "https://raw.githubusercontent.com/google-research/google-research/26d8ccdab6fec61b5c83ad6327ea8bda9e580288/instruction_following_eval/data/input_data.jsonl",
        "blob": "cbe52f6eecf3986fdac745b4acba4da1408eb146",
    },
    "squad": {
        "paper": "https://aclanthology.org/P18-2124/",
        "url": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/240e165ab706d95bd4323653bb92421f446208cf/dataset/dev-v2.0.json",
        "blob": "c6fa1a89a12c90b7fbfa8f6fb437cfff27af41ca",
    },
}


def read(name, fetch):
    item = SOURCES[name]
    path = DATA / Path(item["url"]).name
    if path.is_file():
        raw = path.read_bytes()
    elif fetch:
        raw = httpx.get(item["url"], timeout=15, trust_env=False).raise_for_status().content
    else:
        raise FileNotFoundError(f"Missing public input {name}. Supply --fetch")
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != item["blob"]:
        raise ValueError(f"Release changed for {name}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def prompts(ifeval, squad):
    for line in ifeval.splitlines():
        row = json.loads(line)
        yield "explicit_instruction", str(row["key"]), row["prompt"], ()
    for article in json.loads(squad)["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for item in paragraph["qas"]:
                kind = "impossible" if item["is_impossible"] else "answerable"
                if bool(item["answers"]) == item["is_impossible"]:
                    raise ValueError("Inconsistent SQuAD answer annotation")
                text = item["question"]
                yield kind + "_question_only", item["id"], text, ()
                yield (
                    kind + "_passage_supplied",
                    item["id"],
                    text,
                    (Turn("user", context), Turn("assistant", "Okay.")),
                )


def check(rows):
    seen = set()
    counts = Counter()
    decisions = {}
    for panel, key, text, context in rows:
        if not text.strip() or (panel, key) in seen:
            raise ValueError("Missing or duplicate public prompt")
        seen.add((panel, key))
        counts[panel] += 1
        prior = planner_guard(ReplyTurn.parse(text), [t.text for t in context])
        for label, plan in (("existing", prior), ("engine", engine_lookup(text, context))):
            ids = decisions.setdefault(panel, {}).setdefault(label, [])
            if plan and plan.action == "unknown":
                ids.append(key)
    return {
        panel: {"n": counts[panel], "forced": {k: len(v) for k, v in outcomes.items()}, "ids": outcomes}
        for panel, outcomes in decisions.items()
    }


def run(fetch):
    if digest(FREEZE) != FROZEN or manifest() != json.loads(FREEZE.read_text()):
        raise ValueError("Changed engine or evaluation")
    rows = prompts(read("ifeval", fetch), read("squad", fetch))
    result = {
        "freeze_sha256": FROZEN,
        "runner_sha256": digest(__file__),
        "sources": SOURCES,
        "measurement": "Number of forced missing-fact replies only. No language model loaded, no benchmark scores inferred.",
        "panels": check(rows),
    }
    save(DEST / "grounding_public.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned public prompt sets")
    print(json.dumps(run(parser.parse_args().fetch), indent=2))
