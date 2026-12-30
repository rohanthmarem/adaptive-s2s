import json
import re
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from string import Formatter

import numpy as np

from scripts.reasoning_gain_store import check, digest, read, sha


PLAN = Path("experiments/reasoning/audition_plan.json")
PLAN_SHA = "6aed551c27a24328b025744b2fa5e625a7dbbd088a4930a6015a5381e03f8191"
ACTED = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
FOIL = (3, 2, 1, 0)
VALUES = (20, 60)
HELD_LINES = ("IOM", "ITH", "R0", "R1")
TRAIN_LINES = ("TAI", "IWL", "MTI", "TSI")
WORDS = {
    "TAI": "The airplane is almost full",
    "IWL": "I would like a new alarm clock",
    "MTI": "Maybe tomorrow it will be cold",
    "TSI": "The surface is slick",
    "IOM": "I'm on my way to the meeting",
    "ITH": "I think I have a doctor's appointment",
    "R0": "Kids are talking by the door",
    "R1": "Dogs are sitting by the door",
}


def registration():
    raw = read(PLAN)
    check(sha(raw) == PLAN_SHA, "Changed P94 registration")
    return json.loads(raw)


def _one_field(items):
    check(len(items) == 1 and items[0][0] == "frame", "Expected one owner frame")
    return items[0][1]


def owner_frame(raw, fingerprint, language):
    check(len(raw) <= 8192 and sha(raw) == fingerprint, "Owner frame digest")
    check(raw.strip().startswith(b"{"), "Expected a JSON object")
    frame = json.loads(raw.decode("utf-8"), object_pairs_hook=_one_field)
    check(
        type(frame) is str and frame == frame.strip() and frame.isprintable()
        and "<|" not in frame and "|>" not in frame and "<think" not in frame.lower()
        and "__PHASE6" not in frame and frame.count("{") == frame.count("}") == 5,
        "Invalid owner instruction",
    )
    slots = []
    for _, name, spec, conversion in Formatter().parse(frame):
        if name is not None:
            check(not spec and not conversion, "Unsupported owner slot transformation")
            slots.append(name)
    check(sorted(slots) == sorted(language["slots"]), "Owner slot mismatch")
    compact = lambda value: re.sub(r"\W+", "", value.casefold())
    check(compact(frame) not in {compact(v) for v in language["frames"]}, "Repeated training frame")
    return frame


def requests(language, lines, frames):
    result = {}
    for index, kind, g, c in product(range(len(lines)), range(len(frames)), range(4), range(2)):
        text = frames[kind].format(
            line=WORDS[lines[index]], goal=language["goals"][g], foil=language["goals"][FOIL[g]],
            value=VALUES[c], other=VALUES[1 - c],
        )
        result[index, kind, g, c] = text
    check(len(set(result.values())) == len(result), "Request identity collision")
    for (i, j, g, c), text in result.items():
        for other in (result[i, j, FOIL[g], c], result[i, j, g, 1 - c]):
            check(
                Counter(re.findall(r"\w+", text.casefold())) == Counter(re.findall(r"\w+", other.casefold())),
                "Different word inventories across matched instructions",
            )
    keys = sorted(result, key=lambda k: digest(["P94/prompt", result[k]]))
    index = {k: i for i, k in enumerate(keys)}
    table = np.array([
        [index[line, frame, g, c] for frame, g, c in product(range(len(frames)), range(4), range(2))]
        for line in range(len(lines))
    ], np.int32)
    return [result[k] for k in keys], np.array([k[2:] for k in keys], np.int32), table


def training(language):
    return requests(language, TRAIN_LINES, language["frames"])


def crema_grid(actors, lines):
    for actor, line in product(actors, lines):
        for a, b in combinations(ACTED, 2):
            yield actor, line, f"{actor}_{line}_{a}_XX", f"{actor}_{line}_{b}_XX"


def rav_grid(actors):
    for actor, line, emotion in product(actors, range(2), range(1, 9)):
        for intensity in ((1,) if emotion == 1 else (1, 2)):
            key = f"03-01-{emotion:02d}-{intensity:02d}-{line+1:02d}"
            yield (
                f"ravdess_a{actor:02d}", f"R{line}", f"{key}-01-{actor:02d}.wav",
                f"{key}-02-{actor:02d}.wav",
            )


def inventory(rows, by_name, train):
    lines = TRAIN_LINES if train else HELD_LINES
    names = sorted({r for row in rows for r in row[2:] if r in by_name}, key=lambda r: digest(["P94/take", r]))
    positions = {name: i for i, name in enumerate(names)}
    check(len({by_name[n] for n in names}) == len(names), "Duplicate source mapping")
    chosen, labels, groups = [], [], {}
    for actor, line, a, b in rows:
        check(line in lines and a != b, "Malformed comparison")
        pair = [positions.get(a, -1), positions.get(b, -1)]
        if min(pair) < 0 and train:
            continue
        chosen.append(pair)
        labels.append((actor, lines.index(line)))
        if train:
            groups.setdefault((actor, line), set()).update(pair)
    pairs = np.asarray(chosen, dtype=np.int32)
    check(
        len(pairs) > 0 and len({tuple(sorted(p)) for p in pairs if min(p) >= 0}) == int((pairs.min(1) >= 0).sum()),
        "Duplicate available pair",
    )
    out = {
        "pairs": pairs, "line": np.array([line for _, line in labels], np.int32),
        "indices": [by_name[n] for n in names], "names": names, "actors": [actor for actor, _ in labels],
    }
    if train:
        shuffle = np.full(len(names), -1, np.int32)
        for members in groups.values():
            group = sorted(members)
            check(len(group) > 1 and (shuffle[group] == -1).all(), "Non-disjoint shuffle groups")
            shuffle[group] = np.roll(group, 1)
        check(
            np.array_equal(np.sort(shuffle), np.arange(len(names))) and (shuffle != np.arange(len(names))).all(),
            "Incomplete within-line permutation",
        )
        out["shuffle"] = shuffle
    return out


def held_design(language, frame, pairs, lines):
    texts, factors, table = requests(language, HELD_LINES, (frame,))
    n = len(pairs)
    check(
        pairs.shape == (n, 2) and lines.shape == (n,) and lines.dtype.kind in "iu"
        and (lines >= 0).all() and (lines < 4).all(), "Panel shape",
    )
    rows = np.empty((n, 8, 2, 3), np.int32)
    rows[:, :, 0, :2] = pairs[:, None, :]
    rows[:, :, 1, :2] = pairs[:, None, ::-1]
    rows[:, :, :, 2] = table[lines, :, None]
    order = np.random.default_rng(940094).permutation(16 * n)
    queries = {"texts": texts, "rows": rows.reshape(-1, 3)[order]}
    key = {"inverse": np.argsort(order), "instructions": factors}
    verify_design(queries, key, pairs, lines)
    return queries, key


def verify_design(queries, key, pairs, lines):
    rows, inverse = queries["rows"], key["inverse"]
    n = len(pairs)
    check(
        set(queries) == {"texts", "rows"} and len(set(queries["texts"])) == len(queries["texts"]) == 32
        and rows.shape == (16 * n, 3) and rows.dtype.kind in "iu" and inverse.shape == (16 * n,)
        and inverse.dtype.kind in "iu" and np.array_equal(np.sort(inverse), np.arange(16 * n))
        and key["instructions"].shape == (32, 2) and (rows[:, 2] >= 0).all() and (rows[:, 2] < 32).all(),
        "Incomplete blind design",
    )
    unshuffled = rows[inverse].reshape(n, 8, 2, 3)
    check(
        np.all(unshuffled[:, :, 0, :2] == pairs[:, None]) and np.all(unshuffled[:, :, 1, :2] == pairs[:, None, ::-1])
        and np.array_equal(unshuffled[:, :, 0, 2], unshuffled[:, :, 1, 2])
        and np.all(key["instructions"][unshuffled[:, :, 0, 2]] == np.array(list(product(range(4), range(2))))),
        "Counterfactual alignment",
    )
    for line in np.unique(lines):
        refs = unshuffled[lines == line, :, 0, 2]
        check(np.all(refs == refs[0]) and all(WORDS[HELD_LINES[line]] in queries["texts"][j] for j in refs[0]), "Line join")
