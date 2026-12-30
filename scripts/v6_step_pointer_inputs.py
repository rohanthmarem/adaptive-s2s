from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts import run_v6_fact_pointer as prior
from scripts import v6_fact_pointer as number
from scripts import v6_fact_pointer_inputs as old
from scripts import v6_free_reply_data as corpus
from scripts import v6_free_reply_inputs as p46
from scripts import v6_step_pointer as step
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import write_once


PLAN = Path("experiments/decode/step_pointer/plan.json")
INPUTS = PLAN.with_name("inputs.json")
ROOT = Path("out/decode/step_pointer")
PROTOCOL = "cbdabaa2a74f147f3eeaa7e39708020b04c1bdee0d2413de5cc5a0c9e85e9777"
SOURCES = (
    "scripts/run_v6_step_pointer.py", "scripts/v6_step_pointer.py",
    "scripts/v6_step_pointer_inputs.py", "scripts/v6_step_pointer_report.py",
)


def signature():
    if committed(PLAN) != PROTOCOL:
        raise ValueError("Changed D38 preregistration")
    plan = json.loads(PLAN.read_bytes())
    for name, expected in plan["pinned"].items():
        if committed(Path(name)) != expected:
            raise ValueError("Changed D38 dependency")
    if old.frozen() != plan["pinned"][str(old.INPUTS)]:
        raise ValueError("D36 input mismatch")
    return {
        "study": "D38", "protocol": PROTOCOL,
        "sources": {name: committed(Path(name)) for name in SOURCES},
    }


def selection(blind):
    pairs = old.groups(blind, 32)
    ranked = sorted(pairs, key=lambda p: hashlib.sha256(f"D36/dev/{p[0]}/{p[1]}".encode("ascii")).digest())
    panels = {
        split: [i for i, message in enumerate(blind) if old.spans(message)[0] in ranked[j:j + 4]]
        for split, j in zip(step.STRATA, (0, 4), strict=True)
    }
    if panels["seen"] != old.selection(blind) or len(set(panels["seen"] + panels["extra"])) != 128:
        raise ValueError("Lost original 64 or overlapping D38 panels")
    return panels


def boundary(prefix, carriers):
    words = prefix.casefold().split()
    refs = [text.casefold().split() for text in carriers]
    if not refs:
        raise ValueError("No training witnesses")
    for start in range(len(words)):
        task = words[start:]
        if all(words_before[-len(task):] == task for words_before in refs):
            left = {r[-len(task) - 1] if len(r) > len(task) else None for r in refs}
            if None not in left and len(left) < 2:
                raise ValueError("Ambiguous shared carrier")
            return start
    raise ValueError("Unmatched training suffix")


def weak_labels(examples, state, folds):
    buckets = defaultdict(list)
    for i, example in enumerate(examples):
        pair, prefix, _, _ = old.spans(example.messages)
        if state[i] != old.reference(pair, example.targets):
            raise ValueError("D36 reference alignment changed")
        buckets[pair, prefix].append(i)
    result = np.full(len(state), -1, np.int64)
    for (pair, prefix), rows in buckets.items():
        if len(rows) != 16 or len(set(folds[rows])) != 1:
            raise ValueError("Partial or crossed training block")
        witnesses = []
        statement_pairs = []
        for i in rows:
            if state[i] == 2:
                continue
            leads = []
            for text in examples[i].targets:
                lead, marker, _ = text.partition(pair[state[i]])
                if not marker or not lead.endswith(" "):
                    raise ValueError("Missing training identifier boundary")
                leads.append(lead)
            witnesses.extend(leads)
            if all(t.endswith(".") for t in examples[i].targets):
                statement_pairs.append(leads)
        if len(witnesses) != 24:
            raise ValueError("Missing training references")
        start = boundary(prefix, witnesses)
        if not statement_pairs or any(boundary(prefix, leads) != start for leads in statement_pairs):
            raise ValueError("Unconfirmed training carrier boundary")
        result[rows] = start
    if (result < 0).any():
        raise ValueError("Incomplete training labels")
    return result


def word_positions(prefix, origin, offsets):
    matches = list(re.finditer(r"\S+", prefix))
    if not 3 <= len(matches) <= step.WORDS:
        raise ValueError("Invalid history width")
    bounds = np.asarray(offsets, dtype=np.int64)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("Missing token offsets")
    result = np.full((step.WORDS, 2), -1, np.int64)
    for j, word in enumerate(matches):
        begin, end = origin + word.start(), origin + word.end()
        active = np.flatnonzero((bounds[:, 0] < end) & (bounds[:, 1] > begin))
        if not len(active) or active[0] == 0:
            raise ValueError("Missing preceding state")
        pieces = bounds[active]
        left = origin if not j else origin + matches[j - 1].end()
        if (
            not left <= pieces[0, 0] <= begin or pieces[-1, 1] != end
            or (pieces[1:, 0] != pieces[:-1, 1]).any()
            or (pieces[:, 1] <= pieces[:, 0]).any() or not (np.diff(active) == 1).all()
        ):
            raise ValueError("Ambiguous word offsets")
        result[j] = (active[0], active[-1] + 1)
    return result


def endings(prefix, pair, config):
    for start, match in enumerate(re.finditer(r"\S+", prefix)):
        suffix = prefix[match.start():]
        for state in range(3):
            memory = config["neither"] if state == 2 else config["saved"].format(
                predicted_span=suffix, selected_number=pair[state],
            )
            for action, act in enumerate(config["acts"]):
                yield start, state, action, memory + config["final"].format(act=act)


def fragments(prompts, reader, tokenizer, template, config):
    n = len(prompts)
    history = np.full((n, 192), -1, np.int64)
    words = np.full((n, step.WORDS, 2), -1, np.int64)
    head = np.full((n, 256), -1, np.int64)
    cards = np.full((n, step.WORDS, 3, 2, step.TAIL), -1, np.int32)
    for i, msg in enumerate(prompts):
        pair, prefix, _, _ = old.spans(msg)
        text = p46._render(p46.fallback(msg), template)
        encoded = p46._encode(tokenizer, text)
        if reader[i, reader[i] >= 0].tolist() != encoded.ids:
            raise ValueError("Reader no longer aligned with D36")
        marker = "<|im_start|>user\n"
        origin = text.index(marker) + len(marker)
        if not text.startswith(prefix + " " + pair[0], origin):
            raise ValueError("Missing prior prefix")
        words[i] = word_positions(prefix, origin, encoded.offsets)
        end = int(words[i, :, 1].max())
        history[i, :end] = encoded.ids[:end]
        if tokenizer.decode(encoded.ids[:end], skip_special_tokens=False) != text[:origin] + prefix:
            raise ValueError("Reader leaked later tokens")
        message = msg[-1][1] + config["append_to_original_last_user_only"]
        empty = p46._render((*msg[:-1], ("user", message)), template)
        cut = empty.rindex(message) + len(message)
        base, close = empty[:cut], empty[cut:]
        front = p46._encode(tokenizer, base).ids
        head[i, :len(front)] = front
        for j, state, act, content in endings(prefix, pair, config):
            rendered = base + content + close
            if j == 0 and state == act == 0 and rendered != p46._render(
                (*msg[:-1], ("user", message + content)), template
            ):
                raise ValueError("Changed final user message boundary")
            ids = p46._encode(tokenizer, rendered).ids
            tail = ids[len(front):]
            if ids[:len(front)] != front or len(ids) > 256 or not 0 < len(tail) <= step.TAIL:
                raise ValueError("Plan requires retokenization or truncation")
            cards[i, j, state, act, :len(tail)] = tail
    return {"history": history, "words": words, "head": head, "cards": cards}


def prior_routes():
    spec = json.loads(PLAN.read_bytes())["frozen"]
    proof = json.loads(prior.PRED.read_bytes())
    path = prior.folder(spec["D36_job"]) / "measurements.npz"
    if (
        proof["job"] != spec["D36_job"] or path.resolve() != path.absolute()
        or prior.sha(path) != spec["measurements"]
        or proof["run"]["outputs"]["measurements.npz"] != spec["measurements"]
    ):
        raise ValueError("Changed D36 measurements")
    with np.load(path, allow_pickle=False) as archive:
        routes = {k: archive[k] for k in ("train_action", "train_scores", "dev_action", "dev_scores", "weights")}
    if number.digest(routes["weights"]) != spec["D36_ridge_weights"]:
        raise ValueError("Changed D36 selector")
    return routes, proof["run"]["metrics"]


def tables():
    config = json.loads(PLAN.read_bytes())["training"]
    tokenizer, template = p46.encoder()
    routes, metrics = prior_routes()
    blind = corpus.blind()
    choices = selection(blind)
    examples = corpus.train()
    for split in step.SPLITS:
        training = split == "train"
        if training:
            prompts = [r.messages for r in examples]
            raw = prior.load(old.ROOT / "train.npz")
        else:
            panels = choices[split]
            prompts = [blind[i] for i in panels]
            raw = old.pack(blind, "dev", panels, tokenizer, template)
        role = "train" if training else "dev"
        number.validate(raw, role)
        table = fragments(prompts, raw["ids"], tokenizer, template, config)
        if split != "extra":
            if number.digest(number.views(raw, routes, role)) != metrics[role + "_prompt_sha"]:
                raise ValueError("Lost original D36 views")
            table.update(scores=routes[role + "_scores"], action=routes[role + "_action"])
        if training:
            if not np.array_equal(raw["targets"], p46.pack_targets(tuple(x.targets for x in examples), tokenizer)):
                raise ValueError("Changed D36 teacher targets")
            table.update(
                targets=raw["targets"], fold=raw["fold"],
                start=weak_labels(examples, raw["state"], raw["fold"]),
            )
        else:
            table["plans"] = raw["plans"]
            if split == "extra":
                table.update({k: raw[k] for k in (*number.READER, "clause")})
                table["ridge"] = routes["weights"][-1]
        yield split, table


def prepare(build=True):
    proof = signature()
    if INPUTS.resolve() != INPUTS.absolute() or ROOT.resolve() != ROOT.absolute():
        raise ValueError("Redirected D38 inputs")
    ROOT.mkdir(parents=True, exist_ok=True)
    proof["tables"] = {}
    for split, table in tables():
        step.validate(table, split)
        path = ROOT / f"{split}.npz"
        if path.is_symlink():
            raise ValueError("Redirected D38 packet")
        if build and not path.exists() and not INPUTS.exists():
            with path.open("xb") as handle:
                np.savez_compressed(handle, **table)
        with np.load(path, allow_pickle=False) as saved:
            if sorted(saved.files) != sorted(table):
                raise ValueError("Changed D38 packet fields")
            for key, value in table.items():
                packed = saved[key]
                if packed.dtype != value.dtype or not np.array_equal(packed, value):
                    raise ValueError("Changed D38 input packet")
        proof["tables"][split] = {
            "sha": prior.sha(path), "rows": len(table["history"]),
            "max_words": int((table["words"][:, :, 0] >= 0).sum(1).max()),
            "unique_prefixes": int(len(np.unique(table["history"], axis=0))),
        }
    if build:
        write_once(INPUTS, proof)
    elif not INPUTS.is_file() or committed(INPUTS) != prior.sha(INPUTS) or json.loads(INPUTS.read_bytes()) != proof:
        raise ValueError("Changed D38 input registration")
    return proof


def frozen():
    if INPUTS.resolve() != INPUTS.absolute() or ROOT.resolve() != ROOT.absolute():
        raise ValueError("Redirected D38 input proof")
    pin = committed(INPUTS)
    proof = json.loads(INPUTS.read_bytes())
    if proof != signature() | {"tables": proof["tables"]} or set(proof["tables"]) != set(step.SPLITS):
        raise ValueError("Changed D38 input inventory")
    for split in step.SPLITS:
        entry = proof["tables"][split]
        path = ROOT / f"{split}.npz"
        if (
            path.is_symlink() or entry["rows"] != step.ROWS[split]
            or entry["unique_prefixes"] != step.ROWS[split] // 16
            or prior.sha(path) != entry["sha"]
        ):
            raise ValueError("Changed D38 packet")
    return pin
