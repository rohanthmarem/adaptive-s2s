import json
import re
from collections import Counter
from itertools import product
from string import Formatter

import numpy as np

from scripts.reasoning_audition_design import FOIL, HELD_LINES, TRAIN_LINES, VALUES, WORDS, requests
from scripts.reasoning_gain_store import check, digest, sha


SEED = 102094
FAMILIES = 8
PROMPTS = 256
DECISIONS = 88320
TRAIN = (
    'The line is "{line}". I want {goal}, not {foil}. A new take earns {value} points, not {other}. Which option?',
    'Aim for {goal} instead of {foil} when saying "{line}". Give another try {value} points rather than {other}. Choose.',
    'Please make "{line}" sound {goal}, not {foil}. Ignore {other} points. A retake pays {value}. Which works best?',
    'I prefer {goal} and dislike {foil}. Instead of {other}, use {value} points for a fresh take. The words are "{line}".',
    'Skip {foil} and use {goal}. Recording "{line}" again is worth {value} points, not {other}. What do you suggest?',
    'For "{line}", I rejected {foil} in favor of {goal}. Use {value} points for a retake instead of {other}. Your choice?',
    'When I say "{line}" I do not want {foil}, I want {goal}. Forget {other}. Another recording gets {value} points. Choose.',
    'Rather than {foil}, go for {goal}. I changed the retake score from {other} to {value} points for "{line}". Pick one.',
    'A retake earns {value} points, not {other}. Please use {goal} rather than {foil} for "{line}". Which is best?',
    'For "{line}", record again for {value} points instead of {other}. Aim for {goal} and avoid {foil}. What wins?',
    'Do not count {other} points. Record again for {value}. I want "{line}" to sound {goal}, not {foil}. You decide.',
    'For another recording replace {other} with {value} points. My target for "{line}" is {goal} rather than {foil}. Pick.',
    'Give a new take {value} points, not {other}. For "{line}" avoid {foil} and choose a {goal} tone. Which one?',
    'The words are "{line}". Trying again is worth {value} points instead of {other}. Not {foil}, please, I need {goal}. Choose.',
    'Forget {other} points. Use {value} for recording again. Avoid {foil} and aim for {goal} when saying "{line}". Please decide.',
    'For "{line}" the retake score changed from {other} to {value}. I ruled out {foil} and want {goal}. Which option?',
)


def orientation(frame):
    check(
        type(frame) is str and 0 < len(frame) <= 280 and frame == frame.strip()
        and frame.isascii() and frame.isprintable() and not any(tag in frame for tag in ("<", ">", "__PHASE6"))
        and frame.count("{") == frame.count("}") == 5, "Unsafe frame",
    )
    fields = []
    for _, name, spec, conversion in Formatter().parse(frame):
        if name is not None:
            check(
                not spec and not conversion and re.search(r"(?<!\w)\{" + re.escape(name) + r"\}(?!\w)", frame),
                "Unsupported slot",
            )
            fields.append(name)
    check(sorted(fields) == ["foil", "goal", "line", "other", "value"], "Required slots")
    g, f, c, o = (fields.index(k) for k in ("goal", "foil", "value", "other"))
    check(max(g, f) < min(c, o) or max(c, o) < min(g, f), "Interleaved request")
    return 4 * int(c < g) + 2 * int(f < g) + int(o < c)


def validate(frames, copies, excluded=()):
    check(len(frames) == copies * FAMILIES, "Family count")
    orders = list(map(orientation, frames))
    check(Counter(orders) == {i: copies for i in range(FAMILIES)}, "Unbalanced word order")
    compact = [re.sub(r"[^a-z0-9]", "", f.lower()) for f in (*frames, *excluded)]
    check(len(set(compact)) == len(compact), "Repeated frame")
    return orders


def owner(raw, expected, language):
    def unique(items):
        check(len(items) == 1 and items[0][0] == "frames", "Owner keys")
        return dict(items)

    check(len(raw) <= 8192 and sha(raw) == expected, "Owner fingerprint")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    check(type(obj) is dict and type(obj["frames"]) is list, "Owner object")
    frames = obj["frames"]
    orders = validate(frames, 1, (*TRAIN, *language["frames"]))
    return tuple(frame for _, frame in sorted(zip(orders, frames, strict=True)))


def training(language):
    validate(TRAIN, 2, language["frames"])
    records = {}
    for frame, line, g, f, c in product(TRAIN, TRAIN_LINES, range(4), range(4), range(2)):
        if g == f:
            continue
        slots = {
            "line": WORDS[line], "goal": language["goals"][g], "foil": language["goals"][f],
            "value": str(VALUES[c]), "other": str(VALUES[1 - c]),
        }
        text = ""
        offsets = {}
        for literal, name, _, _ in Formatter().parse(frame):
            text += literal
            if name is not None:
                offsets[name] = (len(text), len(text) + len(slots[name]))
                text += slots[name]
        check(text == frame.format(**slots) and text not in records, "Training phrase collision")
        spans = [offsets[k] for k in ("goal", "foil", "value", "other")]
        records[text] = (spans, [g, f, c, 1 - c])
    texts = sorted(records, key=lambda s: digest(["P102/fit", s]))
    check(len(texts) == 1536, "Training prompt support")
    spans, targets = zip(*(records[s] for s in texts), strict=True)
    return texts, np.asarray(spans, np.int32), np.asarray(targets, np.int32)


def audit_grid(queries, key, pairs, lines):
    rows, inverse = queries["rows"], key["inverse"]
    table, instructions = key["table"], key["instructions"]
    check(
        set(queries) == {"texts", "rows"} and len(set(queries["texts"])) == len(queries["texts"]) == PROMPTS
        and set(key) == {"inverse", "table", "instructions"}
        and table.shape == (4, FAMILIES, 4, 2) and table.dtype.kind in "iu"
        and np.array_equal(np.sort(table.ravel()), np.arange(PROMPTS))
        and instructions.shape == (PROMPTS, 2) and instructions.dtype.kind in "iu"
        and rows.shape == (DECISIONS, 3) and rows.dtype.kind in "iu"
        and inverse.shape == (DECISIONS,) and inverse.dtype.kind in "iu"
        and np.array_equal(np.sort(inverse), np.arange(DECISIONS)), "Malformed panel",
    )
    check(
        pairs.shape == (690, 2) and pairs.dtype.kind in "iu" and lines.shape == (690,) and lines.dtype.kind in "iu"
        and (lines >= 0).all() and (lines < 4).all() and (pairs >= 0).all() and (pairs[:, 0] != pairs[:, 1]).all()
        and np.array_equal(np.unique(pairs), np.arange(516)) and len(np.unique(np.sort(pairs, axis=1), axis=0)) == 690,
        "Take identity",
    )
    canonical = rows[inverse].reshape(FAMILIES, 690, 4, 2, 2, 3)
    expected = np.stack([pairs, pairs[:, ::-1]], axis=1)
    check(
        (canonical[..., :2] == expected[None, :, None, None]).all()
        and (canonical[..., 2] == table[lines].transpose(1, 0, 2, 3)[..., None]).all()
        and (instructions[table] == np.stack(np.indices((4, 2)), axis=-1)).all(),
        "Pair, prompt or label identity",
    )
    bags = [Counter(re.findall(r"\w+", s.casefold())) for s in queries["texts"]]
    for grid in table.reshape(-1, 4, 2):
        for g, c in product(range(4), range(2)):
            check(bags[grid[g, c]] == bags[grid[FOIL[g], c]] == bags[grid[g, 1 - c]], "Lexical decoy mismatch")


def panel(language, frames, index):
    validate(frames, 1, (*TRAIN, *language["frames"]))
    pairs, lines = index["pairs"], index["line"]
    texts, instructions, indices = requests(language, HELD_LINES, frames)
    table = indices.reshape(4, FAMILIES, 4, 2)
    ordered = np.empty((FAMILIES, len(pairs), 4, 2, 2, 3), np.int32)
    ordered[..., 0, :2] = pairs[None, :, None, None, :]
    ordered[..., 1, :2] = pairs[None, :, None, None, ::-1]
    ordered[..., 2] = table[lines].transpose(1, 0, 2, 3)[..., None]
    order = np.random.default_rng(SEED).permutation(DECISIONS)
    queries = {"texts": texts, "rows": ordered.reshape(-1, 3)[order]}
    key = {"instructions": instructions, "inverse": np.argsort(order), "table": table}
    audit_grid(queries, key, pairs, lines)
    return queries, key
