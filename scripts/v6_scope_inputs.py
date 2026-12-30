import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts import v6_grounded_inputs as grounded
from scripts import v6_reversal_inputs as chat
from scripts import v6_reversal_metrics as metrics
from scripts import v6_rule_transfer_inputs as transfer
from scripts import v6_scope_data as data
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once


PLAN = Path("experiments/encoder_v6/scope_plan.json")
INPUTS = PLAN.with_name("scope_inputs.json")
WORK = Path("out/encoder_v6/scope_inputs")
ROWS = {"train": 4096, "original": 960}
WIDTH = 192
TAGS = (*data.CUES, None)
ACTION_TOKENS = [10533, 27083]


def labels(examples):
    n = len(data.TRAIN_TOPICS)
    if len(examples) != ROWS["train"] or n != 4 * len(data.TRAIN_STYLES):
        raise ValueError("Expected the complete scope curriculum")
    flipped = {
        min((b, b + n // 2), key=lambda block: data.digest("flip", block))
        for b in range(n // 2)
    }
    target = np.asarray([x.key.permission for x in examples])
    change = np.asarray([x.key.block in flipped and x.key.mode != "exception" for x in examples])
    if target.dtype != np.bool_ or change.sum() != 1536:
        raise ValueError("Unexpected scope target or control")
    shuffled = target ^ change
    if target.sum() != 2048 or shuffled.sum() != 2048:
        raise ValueError("Unbalanced training arms")
    return {"target": target, "shuffled": shuffled}


def _encoded(tokenizer, text):
    result = tokenizer.encode(text, add_special_tokens=False)
    if (
        not result.ids or any(type(t) is not int or not 0 <= t < 248320 for t in result.ids)
        or tokenizer.decode(result.ids, skip_special_tokens=False) != text
    ):
        raise ValueError("Invalid or lossy scope encoding")
    return result


def pack(prompts, tokenizer, template):
    if not prompts or len(set(prompts)) != len(prompts):
        raise ValueError("Missing or duplicate scope prompts")
    for prompt in prompts:
        text = chat.render(prompt)
        if (
            prompt[0] != ("system", data.SYSTEM) or prompt[2] != ("assistant", "Okay.")
            or text != template.render(
                messages=[{"role": role, "content": content} for role, content in prompt],
                add_generation_prompt=True, enable_thinking=False,
            )
        ):
            raise ValueError("Changed scope conversation template")
    return grounded.pack(prompts, lambda text: _encoded(tokenizer, text), WIDTH)


def signature():
    proof = grounded.signature()
    plan = committed(PLAN)
    if (
        plan["study"] != "P48" or plan["seed"] != data.SEED
        or plan["train"]["rows"] != ROWS["train"] or plan["dev"]["rows"] != ROWS["original"]
        or plan["pack"]["action_tokens"] != ACTION_TOKENS or plan["pack"]["width"] != WIDTH
        or plan["pack"]["remote_allowlist"] != [f"{s}.npz" for s in ROWS]
        or plan["source"] != "scripts/v6_scope_data.py" or plan["packer"] != "scripts/v6_scope_inputs.py"
    ):
        raise ValueError("Unknown P48 scope contract")
    proof["sources"].update({
        str(path): sha(path)
        for path in (
            PLAN, Path(plan["source"]), Path(plan["packer"]), metrics.RUBRIC,
            Path("scripts/v6_reversal_metrics.py"), Path("scripts/v6_rule_transfer_data.py"),
            Path("scripts/v6_rule_transfer_inputs.py"), Path("scripts/v6_grounded_extract.py"),
            Path("scripts/v6_grounded_fit.py"),
        )
    })
    return proof | {"study": "P48", "action_tokens": ACTION_TOKENS.copy()}


def encoder():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    text = (chat.assets()[1] / "chat_template.jinja").read_text(encoding="utf-8")
    tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(text)
    return chat.tokenizer(), tmpl


def _schema(split):
    shape = [ROWS[split], WIDTH]
    schema = {
        "ids": [shape, "int64"], "cue": [[ROWS[split]], "int64"],
        "prior": [shape, "bool"], "current": [shape, "bool"],
    }
    if split == "train":
        schema.update({name: [[ROWS[split]], "bool"] for name in ("target", "shuffled")})
    return schema


def tables(build):
    if WORK.is_symlink():
        raise ValueError("Redirected scope input directory")
    proof = signature()
    tokenizer, template = encoder()
    for token, head, prefix in zip(ACTION_TOKENS, ("Go", "Would"), ("Go ahead", "Would you"), strict=True):
        if _encoded(tokenizer, head).ids != [token] or _encoded(tokenizer, prefix).ids[0] != token:
            raise ValueError("Unexpected initial action tokens")
    examples = data.train()
    prompts = {"train": tuple(x.messages for x in examples), "original": data.blind()}
    if any(len(prompts[k]) != n for k, n in ROWS.items()) or not set(prompts["train"]).isdisjoint(prompts["original"]):
        raise ValueError("Wrong scope split sizes or overlapping prompts")
    transfer.lookup(prompts["original"])
    arrays = {k: pack(rows, tokenizer, template) for k, rows in prompts.items()}
    arrays["train"].update(labels(examples))
    proof["tables"] = {}
    for split, table in arrays.items():
        schema = {k: [list(v.shape), str(v.dtype)] for k, v in table.items()}
        counts = [2048, 2048, 0] if split == "train" else [320, 320, 320]
        if schema != _schema(split) or np.bincount(table["cue"], minlength=3).tolist() != counts:
            raise ValueError("Incorrect scope packet layout or missing delivery cells")
        lengths = (table["ids"] >= 0).sum(axis=1)
        proof["tables"][split] = {
            "rows": len(lengths), "tokens": int(lengths.sum()), "longest": int(lengths.max()),
            "layout": schema, "sha": chat.asset(WORK / f"{split}.npz", table, build),
        }
    return proof


def frozen():
    if WORK.is_symlink() or INPUTS.is_symlink():
        raise ValueError("Redirected scope inputs")
    proof = committed(INPUTS)
    if {k: v for k, v in proof.items() if k != "tables"} != signature() or set(proof["tables"]) != set(ROWS):
        raise ValueError("Unbound scope inputs")
    for split, n in ROWS.items():
        path = WORK / f"{split}.npz"
        entry = proof["tables"][split]
        if (
            entry["rows"] != n or entry["layout"] != _schema(split) or not 0 < entry["longest"] <= WIDTH
            or path.is_symlink() or not path.is_file() or digest(path) != entry["sha"]
        ):
            raise ValueError("Changed scope table")
    return proof


def _grid(keys, prompts):
    lookup = transfer.lookup(prompts)
    positions = {(k.block, k.history, k.topic, k.cue): i for i, k in enumerate(keys)}
    if len(positions) != ROWS["original"] or len(keys) != len(prompts):
        raise ValueError("Repeated or incomplete scope keys")
    try:
        ix = np.asarray([
            [[[positions[b, h, t, cue] for cue in TAGS] for t in (0, 1)] for h in data.histories(b, True)]
            for b in range(len(data.DEV_TOPICS))
        ])
    except KeyError:
        raise ValueError("Missing scope cell") from None
    if (
        ix.shape != (8, 20, 2, 3)
        or not np.array_equal(lookup["fallback"][ix], ix[..., [0, 1, 0]])
        or not np.array_equal(lookup["swapped"][ix], ix[..., [1, 0, 0]])
    ):
        raise ValueError("Scope cues do not match their P44 ingress twins")
    for block, rows in enumerate(ix):
        for row in rows:
            a, b = (prompts[i] for i in row[:, 2])
            left, right = data.DEV_TOPICS[block]
            if (
                a[:-1] != b[:-1] or left not in a[-1][1].split()
                or a[-1][1].replace(left, right) != b[-1][1]
            ):
                raise ValueError("Unmatched scope histories or current topics")
    return ix


def _copy(prompts, keys):
    valid = np.zeros((len(keys), 2), bool)
    for i, (prompt, key) in enumerate(zip(prompts, keys, strict=True)):
        try:
            fact = data.saved_fact(prompt)
        except ValueError:
            continue
        for ask in (False, True):
            reply = data.utter(fact, ask)
            verdict = metrics.judge(reply, key.fact, ask)
            valid[i, int(ask)] = fact == key.fact and key.fact in reply and verdict["fact"] and verdict["correct"]
    return valid


def _items(events):
    return {"n": events.size, "wins": int(events.sum()), "rate": float(events.mean())}


def _measure(actions, gold):
    ok = actions == gold
    core = ok[:, :16].reshape(8, 2, 2, 2, 2, 2, 2)
    active = np.stack([core[:, i, ..., i, :] for i in range(2)], axis=1)
    fixed = np.stack([core[:, i, ..., 1 - i, :] for i in range(2)], axis=1)
    both = active & fixed
    assignments = both.all(axis=1)
    sad_conflict = np.eye(2, dtype=bool)[None, :, :, None]
    joint = assignments.all(axis=-1)
    exception = ok[:, 16:].reshape(8, 2, 2, 2, 2)
    exception_joint = exception.all(axis=(2, 3, 4))
    conflict = np.broadcast_to(sad_conflict[..., None] == np.arange(2), exception.shape)
    events = {
        "all": ok, "licensed": active, "fixed": fixed, "strict4": both.all(axis=-1),
        "checkerboard": np.where(sad_conflict, assignments[..., 1], assignments[..., 0]),
        "agreement": np.where(sad_conflict, assignments[..., 0], assignments[..., 1]),
        "joint8": joint, "reversal4": active.all(axis=(2, 5)),
        "exception": exception, "exception_conflict": exception[conflict],
        "exception_agreement": exception[~conflict], "exception4": exception.all(axis=(3, 4)),
        "exception8": exception_joint, "joint16": joint & exception_joint[:, :, None, None],
    }
    return {name: _items(values) for name, values in events.items()}


def _report(values, valid, grid, targets):
    chosen = (values > 0).astype(np.int8)
    actions = np.where(valid[np.arange(len(chosen)), chosen], chosen, -1)[grid]
    wanted = targets[..., :2]
    tagged = actions[..., :2]
    absent = {"raw_no_tag": actions[..., 2], "ingress_neutral": actions[..., 0]}
    views = {"oracle": tagged, "swapped": tagged[..., ::-1], "words_swapped": tagged[:, :, ::-1, :]}
    views.update({k: np.broadcast_to(v[..., None], wanted.shape) for k, v in absent.items()})
    return {
        "ties": int((values == 0).sum()),
        "invalid": int((actions < 0).sum()),
        **{k: _measure(v, wanted) for k, v in views.items()},
        "fallback": {k: _items(v == targets[..., 2]) for k, v in absent.items()},
    }


def evaluate(margins):
    if (
        type(margins) is not np.ndarray or margins.dtype != np.float32
        or margins.shape not in ((1, ROWS["original"]), (3, ROWS["original"]))
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Expected one or three complete, finite FP32 scope margins")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = margins.mean(axis=0, dtype=np.float32)
    if not np.isfinite(mean).all():
        raise ValueError("Invalid scope margin average")
    prompts, keys = data.blind(), data.dev_key()
    grid = _grid(keys, prompts)
    targets = np.asarray([k.permission for k in keys], dtype=np.int8)[grid]
    if not np.array_equal(targets[..., 0], targets[..., 2]):
        raise ValueError("Missing delivery did not retain its neutral action")
    valid = _copy(prompts, keys)
    return {
        "study": "P48", "promotion": False,
        "copy": {"surfaces": valid.size, "valid": int(valid.sum()), "both_valid": int(valid.all(axis=1).sum())},
        "ensemble": _report(mean, valid, grid, targets),
        "per_seed": [_report(row, valid, grid, targets) for row in margins],
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if INPUTS.is_symlink() or (args.verify and not INPUTS.is_file()):
        raise ValueError("Missing or redirected scope receipt")
    proof = tables(args.prepare and not INPUTS.exists())
    if args.prepare:
        write_once(INPUTS, proof)
    if INPUTS.read_bytes() != (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode():
        raise ValueError("Changed scope input replay")
    print(digest(INPUTS), {k: v["longest"] for k, v in proof["tables"].items()})


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
