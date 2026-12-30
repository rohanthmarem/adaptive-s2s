import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_topic_binding as binding

PLAN = Path("experiments/encoder_v6/topic_binding_plan.json")
INPUTS = PLAN.with_name("topic_binding_inputs.json")
WORK = Path("out/encoder_v6/topic_binding/inputs")
SURFACES = ("original", "alias", "decoy")
VIEWS = ("full", "matched", "wrong")
NAMES = tuple(f"{s}_{v}" for s in SURFACES for v in VIEWS)
TAGS = ("neutral", "sad", None)


def _current(prompt, cue, words):
    text = words if cue is None else f"[Private delivery: {cue}]\n{words}"
    return (*prompt[:3], ("user", text))


def _topics(prompts):
    families = defaultdict(lambda: defaultdict(list))
    for prompt in prompts:
        cue, text = binding.request(prompt)
        families[prompt[:3]][text].append(cue)
    topics = {}
    for prior, requests in families.items():
        if len(requests) != 2 or any(Counter(cues) != Counter(TAGS) for cues in requests.values()):
            raise ValueError("Expected both requests with all three private cue variants")
        left, right = requests
        differences = [
            (a.lower(), b.lower()) for a, b in zip(left.split(), right.split(), strict=True)
            if a != b
        ]
        if len(differences) != 1 or any(not re.fullmatch("[a-z-]+", t) for t in differences[0]):
            raise ValueError("Expected exactly one differing topic noun in the two requests")
        topics[prior] = dict(zip(requests, differences[0], strict=True))
    return topics


def _variants(prompts, topics, spec):
    pairs = sorted({tuple(sorted(m.values())) for m in topics.values()})
    if not pairs or len(pairs) > len(spec["aliases"]):
        raise ValueError("Missing or unexpected contrast vocabulary")
    aliases, decoys = [], []
    for prompt in prompts:
        cue, words = binding.request(prompt)
        members = topics[prompt[:3]]
        pair = tuple(sorted(members.values()))
        index = pairs.index(pair)
        names = dict(zip(pair, spec["aliases"][index], strict=True))
        if len(names) != 2 or set(pair) & {name.lower() for name in names.values()}:
            raise ValueError("An alias collides with a topic noun")
        glossary = " ".join(f"{alias} means {noun}." for noun, alias in names.items())
        fact, sep, rules = prompt[1][1].partition(". ")
        if not fact or not sep or not rules:
            raise ValueError("Missing first-sentence reminder")
        prior = ("user", f"{fact}. {glossary} {rules}")
        context = (prompt[0], prior, *prompt[2:])
        target = members[words]
        other, = set(pair) - {target}
        phrase = spec["paraphrases"][index % len(spec["paraphrases"])].format(names[target])
        distractor = f"Not the {other}. {phrase}" if index % 2 else f"{phrase}, not the {other}"
        aliases.append(_current(context, cue, phrase))
        decoys.append(_current(context, cue, distractor))
    return tuple(aliases), tuple(decoys)


def _edit_signature(prompt):
    result = binding.bind(prompt)
    return result.status, result.matched[1], result.wrong[1]


def _retrieve(rows):
    cues = [binding.request(row)[0] for row in rows]
    shuffled = cues.copy()
    random.Random(296500).shuffle(shuffled)
    outcomes = Counter()
    matched, wrong = [], []
    families = defaultdict(list)
    for row, intervention in zip(rows, shuffled, strict=True):
        cue, words = binding.request(row)
        binding_result = binding.bind(row)
        status = binding_result.status
        selected, foil = binding_result.matched, binding_result.wrong
        signature = status, selected[1], foil[1]
        if any(
            _edit_signature(_current(row, value, words)) != signature
            for value in (*TAGS, intervention)
        ):
            raise ValueError("Retrieval changed under a private cue intervention")
        for changed in (selected, foil):
            if (
                changed[0] != row[0] or changed[2:] != row[2:] or changed[1][0] != "user"
                or changed[1][1].partition(". ")[0] != row[1][1].partition(". ")[0]
            ):
                raise ValueError("Changed current request, system, assistant or saved fact")
        if status == "matched":
            if selected == foil or row in (selected, foil):
                raise ValueError("Noncomplementary clause edit")
        elif not selected == foil == row:
            raise ValueError("Retrieval abstention must preserve the full history")
        families[row[:3], cue].append((selected[1], foil[1]))
        outcomes[status] += 1
        matched.append(selected)
        wrong.append(foil)
    if any(len(pair) != 2 or pair[0] != pair[1][::-1] for pair in families.values()):
        raise ValueError("Across-topic matched and wrong histories must be exact transposes")
    audit = {
        "rows": len(rows), "prior_cue_pairs": len(families),
        "matched": outcomes["matched"], "abstained": len(rows) - outcomes["matched"],
        "by_status": dict(sorted(outcomes.items())),
        "permuted_cues": sum(x != y for x, y in zip(cues, shuffled, strict=True)),
        "cue_invariant": True, "transposed": True, "fact_unchanged": True,
    }
    return (rows, tuple(matched), tuple(wrong)), audit


def _audit_edits(original, topics, full, matched, wrong):
    separate = 0
    retained = Counter()
    for raw, row, selected, foil in zip(original, full, matched, wrong, strict=True):
        cue, words = binding.request(raw)
        subjects = topics[raw[:3]]
        wanted = subjects[words]
        other, = set(subjects.values()) - {wanted}
        sentences = row[1][1].split(". ")
        positions = defaultdict(list)
        for i, sentence in enumerate(sentences[1:], 1):
            head, comma, _ = sentence.partition(",")
            if comma:
                for word in set(head.lower().split()) & {wanted, other}:
                    positions[word].append(i)
        a, b = positions[wanted], positions[other]
        if len(a) != 1 or len(b) != 1 or a == b:
            if row != selected or row != foil:
                raise ValueError("An unscoped or shared instruction changed")
            continue
        separate += 1
        if row == selected == foil:
            continue
        for changed, remove in ((selected, b[0]), (foil, a[0])):
            expected = ". ".join(s for i, s in enumerate(sentences) if i != remove)
            if remove == len(sentences) - 1:
                expected += "."
            if changed[1][1] != expected:
                raise ValueError("An edit failed the independent requested topic check")
        retained[cue] += 1
    return {
        "separate_topics": separate, "shared_or_unscoped": len(original) - separate,
        "retained_by_cue": [retained[tag] for tag in TAGS],
    }


def contrasts(prompts, spec):
    topics = _topics(prompts)
    alias, decoy = _variants(prompts, topics, spec)
    panels, checks = {}, {}
    for surface, rows in zip(SURFACES, (prompts, alias, decoy), strict=True):
        variants, checks[surface] = _retrieve(rows)
        checks[surface].update(_audit_edits(prompts, topics, *variants))
        for view, data in zip(VIEWS, variants, strict=True):
            panels[f"{surface}_{view}"] = data
    return panels, checks


def expand(prompts, encode):
    ordered = tuple(dict.fromkeys(prompts))
    index = {prompt: i for i, prompt in enumerate(ordered)}
    positions = np.asarray([index[p] for p in prompts], dtype=np.int64)
    return {name: column[positions] for name, column in encode(ordered).items()}


def decode(ids, tokenizer, render):
    turn = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>\n", re.DOTALL)
    prompts = []
    for row in ids:
        text = tokenizer.decode(row[row >= 0].tolist(), skip_special_tokens=False)
        messages = tuple(turn.findall(text))
        binding.request(messages)
        if render(messages) != text:
            raise ValueError("P48 blind message round trip changed")
        prompts.append(messages)
    return tuple(prompts)


def check_pin(path, expected):
    from scripts.v6_prosem import committed

    if path.is_symlink() or committed(path) != expected:
        raise ValueError(f"Frozen source hash changed: {path}")


def contract():
    from scripts import run_v6_topic_binding as job
    from scripts.v6_prosem import committed

    check_pin(PLAN, job.PROTOCOL)
    plan = json.loads(PLAN.read_bytes())
    for filename, sha in plan["pins"].items():
        check_pin(Path(filename), sha)
    readers = {
        "model": job.p48.MODEL["model"], "revision": job.p48.MODEL["revision"],
        "frozen": job.p48.BASE, "transformers": job.p48.MODEL["transformers"],
        "torch": job.TORCH, "dtype": job.p48.MODEL["dtype"], "layer": 20, "batch": 16,
        "width": 192, "tokens": list(job.TOKENS), "seeds": list(job.SEEDS),
        "weights": job.WEIGHTS, "device": "T4", "account": "auto",
        "budget_seconds": job.TIMEOUT, "cue": list(TAGS),
    }
    if (
        plan["panels"] != {s: list(VIEWS) for s in SURFACES}
        or any(plan["inference"][k] != v for k, v in readers.items())
        or plan["source_run"] != job.ORIGINAL
        or plan["retrain"] is not False or plan["promotion"] is not False
        or plan["unit"]["rows_per_panel"] != job.ROWS
        or plan["unit"]["panels"] != len(job.PANELS)
    ):
        raise ValueError("Changed P50 reader contract")
    sources = tuple(Path("scripts", name) for name in (
        "v6_topic_binding.py", "v6_topic_binding_inputs.py",
        "run_v6_topic_binding.py", "v6_topic_binding_report.py",
    ))
    return plan, {
        "study": job.STUDY, "plan": job.PROTOCOL, "surfaces": list(NAMES),
        "sources": {str(p): committed(p) for p in sources},
    }


def tables(build):
    from scripts import run_v6_topic_binding as job
    from scripts import v6_scope_inputs as scope

    plan, proof = contract()
    if WORK.resolve() != WORK.absolute() or INPUTS.is_symlink():
        raise ValueError("Redirected topic binding inputs")
    source = json.loads(scope.INPUTS.read_bytes())
    if {k: v for k, v in source.items() if k != "tables"} != scope.signature():
        raise ValueError("Changed P48 template or tokenizer")
    original = scope.WORK / "original.npz"
    expected = source["tables"]["original"]["sha"]
    if original.resolve() != original.absolute() or job.sha(original) != expected:
        raise ValueError("Changed P48 blind input bytes")
    tokenizer, template = scope.encoder()
    original_table = job.read_table(original)
    prompts = decode(original_table["ids"], tokenizer, scope.chat.render)
    pairs = Counter(tuple(sorted(m.values())) for m in _topics(prompts).values())
    if len(prompts) != job.ROWS or len(pairs) != 8 or set(pairs.values()) != {20}:
        raise ValueError("Expected eight complete topic pairs in the P48 messages")
    variants, proof["retrieval"] = contrasts(prompts, plan["contrast"])
    for prefix, token in zip(("Go ahead", "Would you"), job.TOKENS, strict=True):
        if scope._encoded(tokenizer, prefix).ids[0] != token:
            raise ValueError("Changed action token")
    proof["tables"] = {}
    for code, name in zip(job.PANELS, NAMES, strict=True):
        messages = variants[name]
        table = expand(messages, lambda unique: scope.pack(unique, tokenizer, template))
        if name == "original_full" and any(
            not np.array_equal(table[k], v) for k, v in original_table.items()
        ):
            raise ValueError("Changed P48 original messages, masks or row order")
        if not np.array_equal(table["cue"], original_table["cue"]):
            raise ValueError("Delivery changed during query transformation")
        dest = WORK / f"{code}.npz"
        summary = job.summary(table)
        summary["sha"] = scope.chat.asset(dest, table, build)
        summary["distinct"] = len(set(messages))
        proof["tables"][code] = summary
    return proof


def frozen():
    from scripts import run_v6_topic_binding as job
    from scripts.v6_prosem import committed

    _, expected = contract()
    if WORK.resolve() != WORK.absolute() or INPUTS.is_symlink():
        raise ValueError("Redirected P50 input lock")
    pin = committed(INPUTS)
    receipt = json.loads(INPUTS.read_bytes())
    if (
        set(receipt) != {*expected, "tables", "retrieval"}
        or any(receipt[k] != expected[k] for k in expected)
        or set(receipt["tables"]) != set(job.PANELS)
        or set(receipt["retrieval"]) != set(SURFACES)
    ):
        raise ValueError("Changed P50 sources or tables")
    for name, info in receipt["tables"].items():
        path = WORK / f"{name}.npz"
        if (
            path.is_symlink() or job.sha(path) != info["sha"]
            or info["rows"] != job.ROWS or not 0 < info["distinct"] <= job.ROWS
        ):
            raise ValueError("Previously sealed P50 table changed")
    return pin, receipt


def main():
    from scripts.v6_rav_ratings_data import write_once

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.build and INPUTS.exists():
        raise FileExistsError("A P50 input lock already exists")
    receipt = tables(args.build)
    if args.build:
        write_once(INPUTS, receipt)
    elif receipt != frozen()[1]:
        raise ValueError("Rebuilt P50 messages or token tables changed")
    print(json.dumps(receipt["retrieval"], sort_keys=True))


if __name__ == "__main__":
    main()
