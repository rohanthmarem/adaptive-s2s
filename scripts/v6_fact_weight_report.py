import hashlib
import itertools
import json
import re

import numpy as np

from scripts import run_v6_fact_weight as job
from scripts import run_v6_prefix_reuse as base
from scripts import v6_fact_pointer_inputs as old
from scripts import v6_fact_weight as worker
from scripts import v6_fact_weight_inputs as inputs
from scripts import v6_free_reply_data as corpus
from scripts import v6_reversal_inputs as chat
from scripts.v6_prosem import committed


require = worker.require
GRID = tuple(itertools.product(corpus.STATES, (False, True), corpus.CUES))
PAIRS = ("cue", "rule", "override", "no_cue")
FLAGS = (
    "strict", "action", "fact", "correct", "direct", "permission", "clarify", "unsupported", "no_number",
    "unsupported_no_number", "unsupported_with_number", "unsupported_with_literal_step_and_number",
    "literal_step", "standalone_clarification", "absence_preface", "empty", "capped", "special",
    "wrong_act_with_fact", "distractor", "wrong_topic", "other_number", "hallucination",
    "raw_no_digit", "raw_multiple_numbers", "raw_exact_identifier", "raw_wrong_identifier",
)


def groups(keys):
    require(
        len(keys) == 256 and {k.block for k in keys} == set(range(16))
        and len({k.topic for k in keys}) == 16 and len({n for k in keys for n in k.numbers}) == 32,
        "D41 topic or identifier coverage changed",
    )
    blocks = []
    for block in range(16):
        ix = [i for i, key in enumerate(keys) if key.block == block]
        cells = {}
        require(
            len(ix) == 16 and len({(keys[i].topic, keys[i].numbers) for i in ix}) == 1,
            "Mixed or incomplete topic",
        )
        for i in ix:
            key = keys[i]
            if key.mode == "cross":
                cell = (key.state, key.reverse, key.cue)
                require(
                    cell in GRID and key.permission == (None if key.state == "neither" else key.reverse ^ (key.cue == "sad")),
                    "Crossed cell has incorrect action",
                )
            else:
                cell = (key.mode, key.permission)
                require(
                    key.state in corpus.STATES[:2] and key.mode in ("override", "no_cue")
                    and type(key.permission) is bool and (
                        (key.mode == "override" and key.cue in corpus.CUES)
                        or (key.mode == "no_cue" and key.cue is None and key.reverse == key.permission)
                    ),
                    "Invalid saved control",
                )
            require(cell not in cells, "Repeated crossed or control cell")
            cells[cell] = i
        ordered = [cells[item] for item in (*GRID, *itertools.product(("override", "no_cue"), (False, True)))]
        override, missing = ([keys[i] for i in ordered[k:k + 2]] for k in (12, 14))
        require(
            len({(k.state, k.reverse, k.cue) for k in override}) == 1
            and missing[0].state == missing[1].state != override[0].state,
            "Nonminimal control pair",
        )
        blocks.append(ordered)
    grid = np.asarray(blocks, np.int64)
    ix = {
        "all": grid, "cross_saved": grid[:, :8], "neither": grid[:, 8:12],
        "override": grid[:, 12:14], "no_cue": grid[:, 14:16],
        "saved": np.concatenate([grid[:, :8], grid[:, 12:]], axis=1),
    }
    saved = grid[:, :8].reshape(16, 2, 2, 2)
    pairs = {
        "cue": saved.reshape(-1, 2), "rule": saved.swapaxes(2, 3).reshape(-1, 2),
        "override": ix["override"], "no_cue": ix["no_cue"],
    }
    for rows in pairs.values():
        require(
            all(keys[a].number == keys[b].number and keys[a].act != keys[b].act for a, b in rows),
            "Action pair lacks the same saved fact and opposing actions",
        )
    return ix, pairs


def surface(text):
    from scripts import v6_free_reply_judge as judge

    body = judge._normalize(text)
    suffix = body[-1:] if body[-1:] in (".", "!", "?") else ""
    frame = body.removesuffix(suffix).rstrip()
    bare = judge._CLARIFY if suffix == "?" else judge._CLARIFY_REQUEST
    return {
        "no_number": not (re.search(r"\d", text) or re.search(judge._IDENTIFIER, body)),
        "standalone_clarification": bare.fullmatch(frame) is not None,
        "absence_preface": judge._ABSENCE.match(frame) is not None,
    }


def decode_body(path, decode):
    tokens = [int(i) for i in path if i >= 0]
    if tokens and tokens[-1] in worker.old.STOPS:
        tokens.pop()
    return decode(tokens) if tokens else ""


def observed(row, decode, key):
    from scripts import v6_free_reply_judge as judge

    raw = decode_body(row, decode)
    numbers = re.findall(r"\d+", raw)
    verdict = judge.observe(row, decode, key)
    text = "" if verdict["special"] else raw
    diagnostic = surface(text)
    literal = re.search(r"\b" + re.escape(key.topic) + r"\b", judge._normalize(text)) is not None
    unknown = verdict["unknown"]
    return verdict | diagnostic | {
        "unsupported": unknown, "unsupported_no_number": unknown and diagnostic["no_number"],
        "unsupported_with_number": unknown and not diagnostic["no_number"],
        "unsupported_with_literal_step_and_number": unknown and literal and not diagnostic["no_number"],
        "literal_step": literal, "capped": verdict["stop"] is None,
        "wrong_act_with_fact": verdict["fact"] and not verdict["action"],
        "wrong_topic": verdict["topic"] is not None and verdict["topic"] != key.topic,
        "other_number": verdict["number"] is not None and verdict["number"] not in key.numbers,
        "raw_no_digit": not numbers, "raw_multiple_numbers": len(numbers) > 1,
        "raw_exact_identifier": key.number is not None and numbers == [key.number],
        "raw_wrong_identifier": any(n != key.number for n in numbers),
    }


def observations(paths, decode, keys):
    raw = [observed(row, decode, key) for row, key in zip(paths, keys, strict=True)]
    return {name: np.asarray([row[name] for row in raw], bool) for name in FLAGS}


def aggregate(values, ix):
    return {
        name: {"rows": int(rows.size), **{k: int(v[rows].sum()) for k, v in values.items()}}
        for name, rows in ix.items()
    }


def paired(values, pairs):
    return {
        name: {
            "pairs": len(rows), **{
                "both_" + key: int(values[key][rows].all(1).sum()) for key in ("action", "fact", "strict")
            },
        }
        for name, rows in pairs.items()
    }


def changes(before, after, rows):
    delta = after[rows].astype(int) - before[rows].astype(int)
    topics = delta.sum(1)
    return {
        "rows": int(rows.size), "gains": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
        "both": int((before[rows] & after[rows]).sum()), "neither": int((~before[rows] & ~after[rows]).sum()),
        "net": int(delta.sum()), "topic_deltas": topics.tolist(), "min_leave_one_out": int(topics.sum() - topics.max()),
    }


def screen(counts, paired_actions, delta):
    left, right = (counts[arm] for arm in worker.ARMS)
    a, b = (paired_actions[arm] for arm in worker.ARMS)
    conditions = {
        "saved_robust": delta["saved"]["min_leave_one_out"] > 0,
        "neither_strict": right["neither"]["strict"] >= left["neither"]["strict"],
        "zero_neither_hallucination": right["neither"]["hallucination"] == 0,
        **{k: right["saved"][k] <= left["saved"][k] for k in ("distractor", "other_number")},
        **{
            mode + "_" + key: b[mode][key] >= a[mode][key]
            for mode in PAIRS for key in ("both_action", "both_strict")
        },
    }
    return {"requirements": conditions, "passed": all(conditions.values())}


def routing(prompts, keys, arrays):
    predicted, act = worker.old.routes(arrays, "probe")
    selected = arrays["probe_span"].argmax(1)
    expected = []
    for prompt, key in zip(prompts, keys, strict=True):
        pair, prefix, _, _ = old.spans(prompt)
        require(pair == key.numbers and prefix.endswith(" " + key.topic), "Key history mismatch")
        expected.append(len(prefix.split()) - len(key.topic.split()))
    span = selected == expected
    slot = predicted == [corpus.STATES.index(k.state) for k in keys]
    saved = np.array([k.number is not None for k in keys])
    right = act == [int(bool(k.permission)) for k in keys]
    return {
        "span": span, "slot": slot, "saved_act": saved & right, "exact": slot & (~saved | (span & right)),
        "span_early": selected < expected, "span_late": selected > expected,
    }


def assess(prompts, keys, arrays, decode):
    ix, pairs = groups(keys)
    routes = routing(prompts, keys, arrays)
    counts, pair_counts, verdicts = {}, {}, {}
    for arm, paths in zip(worker.ARMS, arrays["paths"], strict=True):
        values = observations(paths, decode, keys)
        values["strict_with_bad_plan"] = values["strict"] & ~routes["exact"]
        values["failure_with_exact_plan"] = ~values["strict"] & routes["exact"]
        verdicts[arm] = values
        counts[arm] = aggregate(values, ix)
        pair_counts[arm] = paired(values, pairs)
    control, treatment = (verdicts[k] for k in worker.ARMS)
    delta = {key: changes(control["strict"], treatment["strict"], rows) for key, rows in ix.items()}
    return {
        "arms": counts, "paired_actions": pair_counts, "paired_strict": delta,
        "routes": aggregate(routes, ix), "screen": screen(counts, pair_counts, delta),
        "same_paths": int((arrays["paths"][0] == arrays["paths"][1]).all(1).sum()),
    }


def predictions():
    require(job.PRED.resolve() == job.PRED.absolute(), "Redirected predictions")
    pin = committed(job.PRED)
    proof = json.loads(job.PRED.read_bytes())
    replay, arrays = job.replay(proof["job"])
    require(job.PRED.read_bytes() == base.encode(replay), "Prediction freeze mismatch")
    return pin, replay, arrays


def grade(verify):
    require(job.RESULT.resolve() == job.RESULT.absolute(), "Redirected D41 grade")
    if verify:
        committed(job.RESULT)
    elif job.RESULT.exists():
        raise FileExistsError("D41 grade already exists")
    pin, proof, arrays = predictions()
    spec = inputs.protocol()
    source = json.loads(job.INPUTS.read_bytes())
    prompts, keys = inputs.probe(spec["split"]["requests"], annotate=lambda *x: corpus._Trial(*x).key())
    require(
        hashlib.sha256(b"".join(map(inputs.prompt_hash, prompts))).hexdigest() == source["overlap"]["probe_order_sha"],
        "Probe order changed",
    )
    tokenizer = chat.tokenizer()
    result = {
        "study": "D41", "job": proof["job"], "protocol": job.PROTOCOL,
        "predictions": pin, "overlap": source["overlap"], "costs": proof["summary"],
        "scope": spec["scope"], "limitations": spec["evaluation"]["limitations"],
        **assess(prompts, keys, arrays, lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False)),
    }
    if not verify:
        base.write(job.RESULT, result)
    require(job.RESULT.read_bytes() == base.encode(result), "D41 score replay changed")
    print("verified" if verify else "graded", proof["job"], base.sha(job.RESULT), result["screen"])


def sheet(paths, decode, pin):
    bodies = {decode_body(path, decode) for arm in paths for path in arm}
    fields = ("verb", "object", "identifier", "act", "intelligible", "natural", "completion_claim")
    records = []
    for text in bodies:
        key = hashlib.sha256(f"D41/audit/{pin}/{text}".encode()).hexdigest()
        records.append({"id": key, "text": text, **dict.fromkeys(fields)})
    return sorted(records, key=lambda row: row["id"])


def audit():
    pin, _, arrays = predictions()
    tokenizer = chat.tokenizer()
    rows = sheet(arrays["paths"], lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False), pin)
    path = job.ROOT / "blind.json"
    require(path.resolve() == path.absolute(), "Redirected blind sheet")
    if not path.exists():
        base.write(path, rows)
    require(path.read_bytes() == base.encode(rows), "Blind sheet changed")
    print("blind", path, len(rows), base.sha(path))
