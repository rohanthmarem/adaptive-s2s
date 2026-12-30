import argparse
import json
import os
import re
from functools import cache
from pathlib import Path

import numpy as np

from scripts import run_v6_topic_binding as p50
from scripts import v6_scope_inputs as scope
from scripts import v6_scope_router_data as fresh
from scripts import v6_scope_router_tables as packets
from scripts import v6_scope_router_witness as witness
from scripts import v6_topic_binding_inputs as binding
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import write_once


PLAN = scope.PLAN.with_name("scope_router_plan.json")
INPUTS = PLAN.with_name("scope_router_inputs.json")
WORK = Path("out/encoder_v6/scope_router/inputs")
SOURCES = (
    "scripts/v6_scope_router_data.py", "scripts/v6_scope_router_witness.py",
    "scripts/v6_scope_router_tables.py", "scripts/v6_scope_router_inputs.py",
    "scripts/v6_scope_router_fit.py", "scripts/run_v6_scope_router.py",
    "scripts/v6_scope_router_evaluation.py", "scripts/v6_scope_router_report.py",
    "src/inkling_duplex/scope_router.py",
)
VARIANTS = {"alias": "p3", "decoy": "p6"}


def contract():
    from scripts import run_v6_scope_router as job

    if WORK.resolve() != WORK.absolute() or INPUTS.is_symlink() or committed(PLAN) != job.PROTOCOL:
        raise ValueError("Changed P53 registration or redirected packet root")
    spec = json.loads(PLAN.read_bytes())
    for filename, expected in spec["pins"].items():
        binding.check_pin(Path(filename), expected)
    model = spec["model"]
    if (
        spec["panels"] != packets.ROWS or spec["study"] != job.STUDY or spec["promotion"] is not False
        or tuple(spec["train"]["arms"]) != job.ARMS
        or spec["train"]["seeds"] != list(job.SEEDS)
        or spec["train"]["unique_undirected_flips"] != witness.EXPECTED["flips"]
        or spec["train"]["canonical_examples"] != witness.EXPECTED["canonical"]
        or model["backbone"] != job.p48.MODEL["model"] or model["sha"] != job.p48.BASE
        or model["revision"] != job.p48.MODEL["revision"] or model["action_tokens"] != list(job.TOKENS)
        or model["budget_seconds"] != job.TIMEOUT or model["max_sentences"] != packets.SLOTS
        or model["request_tokens"] != packets.WIDTH or model["sentence_tokens"] != packets.WIDTH
        or any(binding.NAMES[p50.PANELS.index(v)] != k + "_full" for k, v in VARIANTS.items())
    ):
        raise ValueError("Inconsistent P53 contract")
    p50.p48.signature()
    source, _ = binding.frozen()
    return {
        "study": job.STUDY, "protocol": job.PROTOCOL,
        "sources": {name: committed(Path(name)) for name in SOURCES},
        "p48": p50.p48.SEALED, "p50": source,
    }


def augment(prompts, chat, encode):
    n = len(prompts)
    slots = np.full((n, packets.SLOTS, packets.WIDTH), -1, dtype=np.int64)
    query = np.full((n, packets.WIDTH), -1, dtype=np.int64)

    @cache
    def encode_once(text):
        ids = encode(text)
        if not 0 < len(ids) <= packets.WIDTH or min(ids) < 0 or max(ids) >= packets.SPECIAL:
            raise ValueError("Out-of-budget or reserved natural language token")
        return ids

    rows = []
    for i, prompt in enumerate(prompts):
        cue, request = scope.grounded.delivery(prompt)
        if cue != chat["cue"][i] or prompt[0] != ("system", scope.data.SYSTEM) or prompt[2] != ("assistant", "Okay."):
            raise ValueError("Changed observed delivery, system or assistant")
        parts = witness.sentences(prompt[1][1])
        if len(parts) > packets.SLOTS:
            raise ValueError("Too many prior sentences")
        for j, sentence in enumerate(parts):
            ids = encode_once(sentence)
            slots[i, j, :len(ids)] = ids
        ids = encode_once(request)
        query[i, :len(ids)] = ids
        rows.append((parts, request, cue))
    table = chat | {"sentences": slots, "request": query}
    if "target" in chat:
        labels = chat["target"].tolist(), chat["shuffled"].tolist()
        word_ix, _ = witness.audit(rows, *labels)
        ids_ix, _ = witness.audit(list(packets.raw_rows(table)), *labels)
        for i, ((parts, _, _), a, b) in enumerate(zip(rows, word_ix, ids_ix, strict=True)):
            expected = parts.index(sorted(parts)[a])
            keys = [s.tobytes() for s in slots[i, :len(parts)]]
            if sorted(keys)[b] != keys[expected]:
                raise ValueError("Text and encoded support disagree")
    return table


def _prior(panel):
    if panel in VARIANTS:
        return p50.table(binding.WORK, VARIANTS[panel])
    path = p50.p48.FILES[panel + ".npz"]
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _verify_ids(prompts, panel):
    identifiers = set()
    for prompt in prompts:
        first, _, tail = prompt[1][1].partition(". ")
        digits = re.findall(r"\b\d+\b", first)
        if len(digits) != 1 or len(digits[0]) != 3 or any(c.isdigit() for c in tail):
            raise ValueError("Expected exactly one source number")
        identifiers.add(digits[0])
    if len(identifiers) != (32 if panel == "train" else 8):
        raise ValueError("Incorrect number of facts")
    return identifiers


def _panel(panel, tokenizer, template):
    if panel == "fresh":
        prompts = fresh.blind()
        raw = scope.pack(prompts, tokenizer, template)
    else:
        raw = _prior(panel)
        prompts = binding.decode(raw["ids"], tokenizer, scope.chat.render)
        if panel == "train":
            examples = scope.data.train()
            if prompts != tuple(e.messages for e in examples):
                raise ValueError("Changed train order or text")
            for name, labels in scope.labels(examples).items():
                if not np.array_equal(raw[name], labels):
                    raise ValueError("Changed training labels")
        if panel == "p48" and prompts != scope.data.blind():
            raise ValueError("Unbound P48 original")
        rebuilt = scope.pack(prompts, tokenizer, template)
        if any(not np.array_equal(raw[k], rebuilt[k]) for k in packets.CHAT):
            raise ValueError("Changed frozen chat table or mask")
    data = augment(prompts, raw, lambda text: scope._encoded(tokenizer, text).ids)
    return data, prompts


def tables(build):
    receipt = contract()
    fresh.check_splits()
    tokenizer, template = scope.encoder()
    all_rows = {}
    identifiers = set()
    info = {}
    for panel in packets.ROWS:
        rows, prompts = _panel(panel, tokenizer, template)
        info[panel] = packets.validate(panel, rows)
        if panel in ("train", *packets.PRIMARY):
            numbers = _verify_ids(prompts, panel)
            if identifiers & numbers:
                raise ValueError("Training and primary numbers overlap")
            identifiers.update(numbers)
        if panel in VARIANTS and not np.array_equal(rows["cue"], all_rows["p48"]["cue"]):
            raise ValueError("P50 changed the P48 delivery grid")
        all_rows[panel] = rows
    packets.disjoint(all_rows)
    for panel, rows in all_rows.items():
        info[panel]["sha"] = scope.chat.asset(WORK / f"{panel}.npz", rows, build)
    return receipt | {"tables": info}


def frozen():
    required = contract()
    pin = committed(INPUTS)
    receipt = json.loads(INPUTS.read_bytes())
    if (
        set(receipt) != {*required, "tables"} or set(receipt["tables"]) != set(packets.ROWS)
        or any(receipt[k] != v for k, v in required.items())
    ):
        raise ValueError("Changed P53 input registration")
    for panel, n in packets.ROWS.items():
        path = WORK / f"{panel}.npz"
        info = receipt["tables"][panel]
        if path.resolve() != path.absolute() or p50.sha(path) != info["sha"] or info["rows"] != n:
            raise ValueError(f"Unbound P53 {panel} packet")
    return pin, receipt


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.build and INPUTS.exists():
        raise FileExistsError("P53 inputs already sealed")
    receipt = tables(args.build)
    if args.build:
        write_once(INPUTS, receipt)
    elif receipt != frozen()[1]:
        raise ValueError("Rebuilt P53 prompts or tensors changed")
    print(json.dumps(receipt["tables"], sort_keys=True))


if __name__ == "__main__":
    main()
