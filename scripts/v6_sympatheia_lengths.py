import argparse
import hashlib
import json
import subprocess
from itertools import combinations
from pathlib import Path

from scripts import v6_sympatheia_source as source

HERE = Path("scripts/v6_sympatheia_lengths.py")
DESIGN = Path("experiments/encoder_v6/sympatheia_lengths_plan.json")
OUTPUT = DESIGN.with_name("sympatheia_lengths.json")
INVENTORY = DESIGN.with_name("sympatheia_source.json")
CFG = json.loads(DESIGN.read_bytes())
PARTS = ("train", "dev")


def sha(path):
    p = Path(path)
    blob = subprocess.check_output(["git", "show", f"HEAD:{p}"])
    if p.is_symlink() or p.read_bytes() != blob:
        raise ValueError(f"Commit the exact version of {p}")
    return hashlib.sha256(blob).hexdigest()


def source_info():
    if any(sha(key) != h for key, h in CFG["pins"].items()):
        raise ValueError("Source or preprocessing changed")
    inventory = json.loads(INVENTORY.read_bytes())
    if (
        inventory["source"]["repo"] != source.REPO
        or source.REPO != CFG["source"]
        or inventory["source"]["revision"] != source.REVISION
        or source.REVISION != CFG["revision"]
        or inventory["source"]["sha256"] != source.FILE_HASH
        or inventory["source"]["path"] != source.TRAIN
        or inventory["protocol"]["condition_ids"] != dict(zip(source.LABELS, range(4), strict=True))
        or tuple(CFG["limits"]) != source.REPLY_BUDGETS
        or any(sha(k) != v for k, v in inventory["sha256"].items())
    ):
        raise ValueError("Training inventory does not match the released partition")
    return inventory


def choose(audit):
    rule = CFG["choice"]
    caps = (rule["preferred"], rule["alternative"])
    allowed = set(caps)
    for part in PARTS:
        row = audit[part]
        total = row["input_groups"]
        values = row["groups_within_prompt_and_joint_reply_cap"]
        counts = [values[str(k)] for k in caps]
        if (
            any(type(x) is not int for x in [total, *counts])
            or not 0 <= counts[0] <= counts[1] <= total
            or total <= 0
        ):
            raise ValueError("Inconsistent retention")
        for cap, n in zip(caps, counts, strict=True):
            if n < rule["minimum_internal_groups"] or n < total * rule["minimum_fraction"]:
                allowed.discard(cap)
    if not allowed:
        raise ValueError("Insufficient complete four-answer groups")
    return min(allowed)


def first(a, b):
    if a == b:
        raise ValueError("Repeated token sequence")
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def verified_ids(text, encode, decode):
    ids = source.token_ids(encode, text, source.RESERVED)
    if decode(ids) != text:
        raise ValueError("Reply or query did not round trip")
    return ids


def counts(groups, max_prompt, cap):
    if not groups or len({g.prompt_ids for g in groups}) != len(groups):
        raise ValueError("Missing groups or repeated prompt")
    sizes = {c: [] for c in source.LABELS}
    longer = dict.fromkeys(source.LABELS, 0)
    lengths = []
    forks = []
    total_positions = equal = 0
    for g in groups:
        if (
            not 1 <= len(g.prompt_ids) <= max_prompt
            or source.RESERVED.intersection(g.prompt_ids)
            or tuple(a.code for a in g.answers) != source.LABELS
        ):
            raise ValueError("Invalid user prompt or condition order")
        for j, ans in enumerate(g.answers):
            size = len(ans.ids) + 1
            if (
                type(ans.code_id) is not int
                or ans.code_id != j
                or not 1 < size <= cap
                or source.RESERVED.intersection(ans.ids)
            ):
                raise ValueError("Invalid answer, label or length")
            sizes[ans.code].append(size)
            lengths.append(size)
            total_positions += len(g.prompt_ids) + size - 1
        for a, b in combinations(g.answers, 2):
            forks.append(first(a.ids, b.ids))
            if len(a.ids) == len(b.ids):
                equal += 1
            else:
                longer[a.code if len(a.ids) > len(b.ids) else b.code] += 1
    return {
        "groups": len(groups),
        "targets": len(lengths),
        "pairs": len(forks),
        "prompt_tokens": sum(len(g.prompt_ids) for g in groups),
        "target_tokens": sum(lengths),
        "scored_positions_full_cross": 4 * sum(lengths),
        "prefix_positions_full_cross": 4 * total_positions,
        "by_code": {c: len(v) for c, v in sizes.items()},
        "longer": longer,
        "equal_length_pairs": equal,
        "target_with_stop": source.summarize(lengths),
        "lengths_by_code": {c: source.summarize(v) for c, v in sizes.items()},
        "fork_position_0_based": source.summarize(forks),
        "fork_on_initial_token": forks.count(0),
    }


def prepare():
    inventory = source_info()
    prepared = source.prepare(source.training_rows())
    if prepared.metrics != inventory["census"]:
        raise ValueError("Changed connected split or source")
    from scripts import v6_reply_data as data

    if data.FROZEN != CFG["backbone"] or data.PLAN["decoding"]["stopping"] != CFG["stops"]:
        raise ValueError("Unexpected backbone")
    render, encode, stops = data.tokenizer()
    vocab = render.args[0]

    def checked(text):
        return verified_ids(
            text,
            encode,
            lambda ids: vocab.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
        )

    def prompt(text):
        return render(system_prompt=CFG["system"], history=[], user_text=text, num_audio_tokens=0)

    def build(reply, generation):
        return source.encode_groups(
            prepared,
            checked,
            render_prompt=prompt,
            max_prompt=CFG["prompt"],
            max_reply=reply,
            max_new_tokens=generation,
            reserved_ids=stops,
        )

    original = build(**CFG["original"])
    audit = original.metrics["tokens"]
    cap = choose(audit)
    batch = build(cap, cap)
    selected = {}
    for part in PARTS:
        expected = audit[part]["groups_within_prompt_and_joint_reply_cap"]
        if (
            batch.metrics["tokens"][part]["groups_within_prompt_and_joint_reply_cap"] != expected
            or len(getattr(batch, part)) != expected[str(cap)]
            or len(getattr(original, part)) != expected[str(CFG["original"]["generation"])]
        ):
            raise ValueError("Selection does not match the census")
        selected[part] = counts(getattr(batch, part), CFG["prompt"], cap)
    return batch, {
        "plan": sha(DESIGN),
        "implementation": sha(HERE),
        "attribution": CFG["attribution"],
        "shape": "one_query_four_full_answers_one_terminal_token_per_answer",
        "tokenizer": data.qd.vocabulary_pins(),
        "stops": stops,
        "original": audit,
        "cap": cap,
        "selected": selected,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    _, result = prepare()
    if args.verify:
        if json.loads(OUTPUT.read_bytes()) != result:
            raise ValueError("Census did not reproduce")
        print("verified", sha(OUTPUT))
    else:
        with OUTPUT.open("x") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    print(result["cap"], {p: result["selected"][p]["groups"] for p in PARTS})


if __name__ == "__main__":
    main()
