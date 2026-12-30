import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import v6_free_reply_data as corpus
from scripts import v6_free_reply_inputs as p46
from scripts.v6_cache import digest
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import write_once


PLAN = Path("experiments/decode/fact_pointer/plan.json")
PROTOCOL = "838212a8d0961576a85dd0befb7bea0ed121c857e9e6a526caf73a07b0e4a09f"
INPUTS = PLAN.with_name("inputs.json")
ROOT = Path("out/decode/fact_pointer")
SOURCES = (
    "scripts/run_v6_fact_pointer.py", "scripts/v6_fact_pointer.py",
    "scripts/v6_fact_pointer_inputs.py", "scripts/v6_fact_pointer_report.py",
)
TRAIN = 1024
DEV = 64
WIDTH = 256


def signature():
    if committed(PLAN) != PROTOCOL:
        raise ValueError("D36 protocol drift")
    plan = json.loads(PLAN.read_bytes())
    if any(committed(Path(k)) != v for k, v in plan["pinned"].items()):
        raise ValueError("D36 source drift")
    p46.frozen()
    return {
        "study": "D36", "protocol": PROTOCOL, "sources": {k: committed(Path(k)) for k in SOURCES},
    }


def spans(messages):
    if tuple(role for role, _ in messages) != ("system", "user", "assistant", "user"):
        raise ValueError("Wrong conversation roles")
    text = messages[1][1]
    sentence, sep, tail = text.partition(". ")
    matches = list(re.finditer(r"\d+", sentence, re.ASCII))
    if not sep or not tail.strip() or len(matches) != 2:
        raise ValueError("Expected one prior sentence with two identifiers")
    a, b = matches
    pair = (a.group(), b.group())
    prefix = sentence[:a.start()].strip()
    if (
        pair[0] == pair[1] or any(not re.fullmatch(r"[1-9][0-9]{2}", k) for k in pair)
        or len(prefix.split()) < 3 or not sentence[:a.start()].endswith(" ")
        or sentence[a.end():b.start()] != " or "
        or not sentence[b.end():].startswith(", ") or not sentence[b.end() + 1:].strip()
    ):
        raise ValueError("Missing prefix, distinct pair or selection clause")
    return pair, prefix, b.end() + 1, len(sentence)


def reference(pair, replies):
    if len(replies) != 2 or replies[0] == replies[1] or any(not text.strip() for text in replies):
        raise ValueError("Two training references required")
    numbers = [re.findall(r"\d+", text, re.ASCII) for text in replies]
    if numbers[0] != numbers[1] or numbers[0] not in ([], [pair[0]], [pair[1]]):
        raise ValueError("Ambiguous saved identifier in training replies")
    return 2 if not numbers[0] else pair.index(numbers[0][0])


def groups(prompts, expected):
    if len(set(prompts)) != len(prompts):
        raise ValueError("Repeated input messages")
    pairs = {}
    counts = Counter()
    for prompt in prompts:
        pair, prefix, _, _ = spans(prompt)
        if pairs.setdefault(pair, prefix) != prefix:
            raise ValueError("Changed topic for the same numbers")
        counts[pair] += 1
    numbers = {n for pair in pairs for n in pair}
    if (
        len(pairs) != expected or len(set(pairs.values())) != expected
        or len(numbers) != 2 * expected or set(counts.values()) != {16}
    ):
        raise ValueError("Incomplete or overlapping number blocks")
    return pairs


def selection(blind):
    pairs = groups(blind, 32)
    chosen = sorted(pairs, key=lambda p: hashlib.sha256(f"D36/dev/{p[0]}/{p[1]}".encode("ascii")).digest())[:4]
    return [i for i, msg in enumerate(blind) if spans(msg)[0] in chosen]


def partition(prompts, blind):
    train = groups(prompts, 64)
    dev = groups(blind, 32)
    if {x for p in train for x in p} & {x for p in dev for x in p}:
        raise ValueError("An identifier crosses data splits")
    openings = {}
    topics = set()
    for pair, prefix in train.items():
        matches = [t for t in corpus.TRAIN_TOPICS if prefix.endswith(" " + t)]
        if len(matches) != 1 or matches[0] in topics:
            raise ValueError("Nonunique training topic")
        topic, = matches
        topics.add(topic)
        openings[pair] = prefix.removesuffix(" " + topic).strip()
    bank = sorted(set(openings.values()))
    if "" in bank or len(bank) != 4 or set(Counter(openings.values()).values()) != {16}:
        raise ValueError("Expected four distinct training opening folds")
    if any(
        any(text == t or text.endswith(" " + t) for t in topics)
        or any(text.startswith(opening + " ") for opening in bank)
        for text in dev.values()
    ):
        raise ValueError("Development repeats a training topic or opening")
    return np.array([bank.index(openings[spans(p)[0]]) for p in prompts], np.int64), selection(blind)


def clause_mask(offsets, start, end, prior):
    mask = np.zeros_like(prior)
    if not 0 <= start < end or not 0 < len(offsets) <= len(mask):
        raise ValueError("Empty or oversized pointer span")
    bounds = np.asarray(offsets, dtype=np.int64)
    active = (bounds[:, 0] < end) & (bounds[:, 1] > start)
    mask[:len(active)] = active
    covered = bounds[active]
    if (
        not mask.any() or (mask & ~prior).any() or covered[0, 0] != start or covered[-1, 1] != end
        or (covered[:, 0] >= covered[:, 1]).any() or (covered[1:, 0] != covered[:-1, 1]).any()
    ):
        raise ValueError("Pointer outside the prior selection clause")
    return mask


def variants(prompt, template):
    pair = spans(prompt)[0]
    user = prompt[-1][1] + template["prefix"]
    for memory in template["memory"]:
        for action in template["action"]:
            line = user + memory.format(first=pair[0], second=pair[1]) + " " + action
            yield (*prompt[:-1], ("user", line))


def pack(prompts, split, indices, tokenizer, template):
    plan = json.loads(PLAN.read_bytes())["training"]
    with np.load(p46.WORK / f"{split}.npz", allow_pickle=False) as archive:
        bundle = {k: archive[k][indices] for k in ("ids", "prior", "current", "cue")}
        plain = archive["plain"][indices]
        if split == "dev":
            bundle["baseline"] = np.stack([archive[k][indices] for k in ("direct", "permission")], axis=1)
        else:
            bundle["targets"] = archive["targets"][indices]
    masks = np.zeros_like(bundle["prior"])
    cards = np.full((len(indices), 3, 2, WIDTH), -1, np.int64)
    for i, index in enumerate(indices):
        msg = prompts[index]
        original = p46._encode(tokenizer, p46._render(msg, template))
        reader = p46._render(p46.fallback(msg), template)
        encoded = p46._encode(tokenizer, reader)
        if (
            plain[i, plain[i] >= 0].tolist() != original.ids
            or bundle["ids"][i, bundle["ids"][i] >= 0].tolist() != encoded.ids
        ):
            raise ValueError("D36 rows lost P46 alignment")
        _, _, begin, end = spans(msg)
        marker = "<|im_start|>user\n"
        pos = reader.index(marker) + len(marker)
        if not reader.startswith(msg[1][1], pos):
            raise ValueError("Changed first user turn")
        masks[i] = clause_mask(encoded.offsets, pos + begin, pos + end, bundle["prior"][i])
        for j, view in enumerate(variants(msg, plan)):
            ids = p46._encode(tokenizer, p46._render(view, template)).ids
            if len(ids) > WIDTH:
                raise ValueError("Plan would require truncation")
            cards[i, j // 2, j % 2, :len(ids)] = ids
    return bundle | {"clause": masks, "plans": cards}


def prepare(build=True):
    from scripts.v6_fact_pointer import validate

    proof = signature()
    examples = corpus.train()
    prompts = tuple(row.messages for row in examples)
    blind = corpus.blind()
    folds, indices = partition(prompts, blind)
    tokenizer, template = p46.encoder()
    train = pack(prompts, "train", list(range(TRAIN)), tokenizer, template)
    if not np.array_equal(train["targets"], p46.pack_targets(tuple(row.targets for row in examples), tokenizer)):
        raise ValueError("Mismatched original training references")
    train["state"] = np.array([reference(spans(row.messages)[0], row.targets) for row in examples], np.int64)
    train["fold"] = folds
    dev = pack(blind, "dev", indices, tokenizer, template)
    if ROOT.resolve() != ROOT.absolute() or INPUTS.resolve() != INPUTS.absolute():
        raise ValueError("Redirected D36 packet or seal")
    ROOT.mkdir(parents=True, exist_ok=True)
    proof["tables"] = {}
    for name, bundle in (("train", train), ("dev", dev)):
        validate(bundle, name)
        path = ROOT / f"{name}.npz"
        if build and not path.exists() and not INPUTS.exists():
            with path.open("xb") as file:
                np.savez_compressed(file, **bundle)
        if path.is_symlink():
            raise ValueError("Redirected D36 table")
        with np.load(path, allow_pickle=False) as saved:
            if sorted(saved.files) != sorted(bundle) or any(
                saved[k].dtype != a.dtype or not np.array_equal(saved[k], a) for k, a in bundle.items()
            ):
                raise ValueError("Changed D36 packet")
        proof["tables"][name] = {
            "sha": digest(path), "rows": len(bundle["ids"]),
            "reader_tokens": int((bundle["ids"] >= 0).sum()),
            "max_plan_tokens": int((bundle["plans"] >= 0).sum(-1).max()),
        }
    if build:
        write_once(INPUTS, proof)
    else:
        committed(INPUTS)
        if json.loads(INPUTS.read_bytes()) != proof:
            raise ValueError("D36 input replay changed")
    return proof


def frozen():
    if INPUTS.resolve() != INPUTS.absolute() or ROOT.resolve() != ROOT.absolute():
        raise ValueError("Redirected D36 input")
    pin = committed(INPUTS)
    proof = json.loads(INPUTS.read_bytes())
    if proof != signature() | {"tables": proof["tables"]} or set(proof["tables"]) != {"train", "dev"}:
        raise ValueError("Unbound D36 input manifest")
    for split, count in (("train", TRAIN), ("dev", DEV)):
        path = ROOT / f"{split}.npz"
        entry = proof["tables"][split]
        if path.is_symlink() or entry["rows"] != count or digest(path) != entry["sha"]:
            raise ValueError("Changed D36 tables")
    return pin
