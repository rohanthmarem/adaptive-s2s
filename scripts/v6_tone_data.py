import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts import v6_sympatheia_lengths as census
from scripts import v6_sympatheia_source as source

PLAN = census.DESIGN.with_name("tone_readout_plan.json")
INPUTS = PLAN.with_name("tone_readout_inputs.json")
ROOT = Path("out/encoder_v6/tone")
HERE = Path("scripts/v6_tone_data.py")
CORE = Path("src/inkling_duplex/tone_readout.py")
CFG = json.loads(PLAN.read_bytes())
SETUP = CFG["inputs"]
ARCH = CFG["intervention"]
PARTS = tuple(CFG["parts"])
NAMES = ("train", "dev", "initial", "local")


def vocabulary(ids):
    if any(type(i) is not int or not 0 <= i < ARCH["reserved_start"] for i in ids):
        raise ValueError("Nonlexical token in reply")
    return ids


def support(groups, size):
    counts = Counter(i for g in groups for a in g.answers for i in vocabulary(a.ids))
    if type(size) is not int or not 0 < size <= len(counts):
        raise ValueError("Insufficient distinct training tokens")
    return np.asarray(sorted(counts, key=lambda i: (-counts[i], i))[:size], np.int64)


def permutations(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(4) for _ in range(n)]).astype(np.int64)


def order_for(rows, order):
    if (
        order.shape != (rows, 4)
        or order.dtype != np.int64
        or not np.all(np.sort(order, axis=1) == np.arange(4))
    ):
        raise ValueError("Expected a permutation per query")
    return np.arange(rows)[:, None], order


def restore(items, order):
    rows, indices = order_for(len(items), order)
    if items.shape[1] != 4:
        raise ValueError("Expected four responses")
    return items[rows, np.argsort(indices, axis=1)]


def pack(groups, cap, stop, order=None):
    n = len(groups)
    census.counts(groups, SETUP["prompt"], cap)
    prompts = np.full((n, SETUP["prompt"]), -1, np.int64)
    targets = np.full((n, 4, cap), -1, np.int64)
    for i, g in enumerate(groups):
        prompts[i, : len(g.prompt_ids)] = g.prompt_ids
        for j, a in enumerate(g.answers):
            ids = vocabulary(a.ids)
            targets[i, j, : len(ids)] = ids
            targets[i, j, len(ids)] = stop
    if order is not None:
        targets = targets[order_for(n, order)]
    return {"prompts": prompts, "targets": targets}


def coverage(answers, tokens):
    inside = set(tokens.tolist())
    forks = []
    for quartet in answers:
        seqs = [a[a >= 0].tolist() for a in quartet]
        for a, b in combinations(seqs, 2):
            t = census.first(a, b)
            forks.append((a[t] in inside, b[t] in inside))
    return {
        "tokens": int((answers >= 0).sum()),
        "inside": int(np.isin(answers, tokens).sum()),
        "fork_tokens": 2 * len(forks),
        "fork_inside": sum(x + y for x, y in forks),
        "pairs": len(forks),
        "both_inside": sum(x and y for x, y in forks),
    }


def clusters(queries, replies, ordered):
    owners = {}
    links = {k: set() for k in queries}
    for k, q in sorted(queries.items()):
        for item in source.collision_keys(q, replies[k]):
            owner = owners.setdefault(item, k)
            links[k].add(owner)
            links[owner].add(k)
    by_text = {}
    seen = set()
    for idx, k in enumerate(sorted(links)):
        if k in seen:
            continue
        todo = [k]
        while todo:
            member = todo.pop()
            if member not in seen:
                seen.add(member)
                by_text[queries[member]] = idx
                todo.extend(links[member])
    if any(item not in by_text for item in ordered):
        raise ValueError("Retained query absent from raw inventory")
    return np.asarray([by_text[key] for key in ordered], np.int64)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def numeric(path, payload, build):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    if build and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            np.savez(file, **payload)
    if not path.is_file():
        raise ValueError(f"Missing payload {path}")
    shapes = {}
    with np.load(path, allow_pickle=False) as got:
        if sorted(got.files) != sorted(payload):
            raise ValueError("Changed payload keys")
        for key, item in payload.items():
            other = got[key]
            if (
                other.dtype != item.dtype
                or item.shape != other.shape
                or not np.array_equal(other, item)
                or other.tobytes() != item.tobytes()
            ):
                raise ValueError("Unexpected numeric input")
            shapes[key] = list(item.shape)
    return {"file": path.name, "sha": digest(path), "shapes": shapes}


def path(key):
    if key not in NAMES:
        raise ValueError("Unexpected tone input")
    return ROOT / f"{key}_tone.npz"


def initial(tokens):
    from inkling_duplex.tone_readout import ToneReadout

    readout = ToneReadout(ARCH["width"], ARCH["rank"], ARCH["size"], ARCH["initial_seed"])
    if sum(p.numel() for p in readout.parameters()) != ARCH["parameters"]:
        raise ValueError("Unexpected capacity")
    return {"support": tokens, **{k: v.numpy() for k, v in readout.state_dict().items()}}


def dependencies():
    if (
        json.loads(PLAN.read_bytes()) != CFG
        or tuple(CFG["labels"]) != source.LABELS
        or PARTS != census.PARTS
        or CFG["backbone"] != census.CFG["backbone"]
        or any(census.sha(p) != h for p, h in CFG["pins"].items())
    ):
        raise ValueError("Unrecognized tone design or source")
    return {str(p): census.sha(p) for p in (PLAN, census.OUTPUT, CORE, HERE)}


def prepare(build):
    pins = dependencies()
    batch, info = census.prepare()
    if info != json.loads(census.OUTPUT.read_bytes()):
        raise ValueError("Changed pretokenized split")
    cap, stop = info["cap"], info["stops"][0]
    tokens = support(batch.train, ARCH["size"])
    order = permutations(len(batch.dev), SETUP["hide_seed"])
    train = pack(batch.train, cap, stop)
    dev = pack(batch.dev, cap, stop, order)
    if not np.array_equal(restore(dev["targets"], order), pack(batch.dev, cap, stop)["targets"]):
        raise ValueError("Cannot restore reference order")
    train["shuffled"] = permutations(len(batch.train), SETUP["negative_seed"])
    ids = clusters(
        *source.index_records(source.training_rows()), [g.query for g in batch.train + batch.dev]
    )
    left, right = ids[: len(batch.train)], ids[len(batch.train) :]
    if set(left) & set(right) or len(set(right)) < 2:
        raise ValueError("Collision in held component IDs")
    local = {"order": order, "components": right}
    arrays = {"train": train, "dev": dev, "initial": initial(tokens), "local": local}
    files = {k: numeric(path(k), arrays[k], build) for k in NAMES}
    return {
        "pins": pins,
        "files": files,
        "cap": cap,
        "tokenizer": info["tokenizer"],
        "stops": info["stops"],
        "coverage": {k: coverage(arrays[k]["targets"], tokens) for k in PARTS},
        "clusters": {"train": len(set(left)), "dev": len(set(right)), "shared": 0},
        "attribution": CFG["attribution"],
    }


def frozen():
    pins = dependencies()
    census.sha(INPUTS)
    info = json.loads(INPUTS.read_bytes())
    if (
        info["pins"] != pins
        or set(info["files"]) != set(NAMES)
        or any(
            path(key).is_symlink()
            or item["file"] != path(key).name
            or item["sha"] != digest(path(key))
            for key, item in info["files"].items()
        )
    ):
        raise ValueError("Tone study inputs changed")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build and INPUTS.exists():
        raise FileExistsError(INPUTS)
    info = prepare(args.build)
    if args.build:
        with INPUTS.open("x") as file:
            json.dump(info, file, allow_nan=False, indent=2)
            file.write("\n")
    elif info != frozen():
        raise ValueError("Tone input replay failed")
    print(info["cap"], info["clusters"], info["coverage"]["dev"])


if __name__ == "__main__":
    main()
