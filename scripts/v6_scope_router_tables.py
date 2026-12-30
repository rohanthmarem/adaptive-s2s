from collections import defaultdict

import numpy as np

if __package__:
    from . import v6_scope_router_witness as witness
else:
    import v6_scope_router_witness as witness


ROWS = {
    "train": 4096, "p48": 960, "fresh": 960, "alias": 960, "decoy": 960,
    "p43": 512, "p44": 1152, "p45": 126,
}
PANELS = tuple(k for k in ROWS if k != "train")
PRIMARY = ("p48", "fresh")
PAIRED = (*PRIMARY, "alias", "decoy")
CHAT = ("ids", "cue", "prior", "current")
CONTROL = ("cue_swap", "word_swap", "no_tag", "neutral")
SLOTS = 5
WIDTH = 64
CONTEXT = 192
SPECIAL = 248044
CUES = {"train": [2048, 2048, 0], "p43": [224, 224, 64], "p44": [384] * 3, "p45": [42] * 3}
N_SLOTS = {"fresh": 4, "alias": 5, "decoy": 5}


def fields(panel):
    n = ROWS[panel]
    expected = {
        "ids": (np.int64, (n, CONTEXT)), "cue": (np.int64, (n,)),
        "prior": (np.bool_, (n, CONTEXT)), "current": (np.bool_, (n, CONTEXT)),
        "sentences": (np.int64, (n, SLOTS, WIDTH)), "request": (np.int64, (n, WIDTH)),
    }
    if panel == "train":
        expected.update(target=(np.bool_, (n,)), shuffled=(np.bool_, (n,)))
    return expected


def _tokens(x, vocab):
    sizes = (x >= 0).sum(-1)
    if x.min() < -1 or x.max() >= vocab or not np.array_equal(
        x >= 0, np.arange(x.shape[-1]) < sizes[..., None]
    ):
        raise ValueError("Invalid token or non-trailing padding")
    return sizes


def raw_rows(table):
    for slots, query, code in zip(table["sentences"], table["request"], table["cue"], strict=True):
        yield tuple(s.tobytes() for s in slots if s[0] >= 0), query.tobytes(), int(code)


def common_prefix(table):
    start = table["prior"].argmax(1)
    prefix = table["ids"][0, :start[0]]
    if not len(prefix) or not np.all(start == len(prefix)) or not np.all(
        table["ids"][:, :len(prefix)] == prefix
    ):
        raise ValueError("Variable or missing common prefix")
    return prefix


def controls(table):
    groups = defaultdict(dict)
    n = len(table["ids"])
    for i, (slots, words, code) in enumerate(raw_rows(table)):
        if (words, code) in groups[slots]:
            raise ValueError("Duplicate current request with the same cue and history")
        groups[slots][words, code] = i
    lookup = {k: np.full(n, -1, dtype=np.int64) for k in CONTROL}
    for group in groups.values():
        words = {word for word, _ in group}
        if len(group) != 6 or len(words) != 2 or any(
            (word, code) not in group for word in words for code in range(3)
        ):
            raise ValueError("Expected the full two-request by three-cue blind cross")
        for (word, code), pos in group.items():
            other, = words - {word}
            lookup["word_swap"][pos] = group[other, code]
            lookup["cue_swap"][pos] = group[word, 2 if code == 2 else 1 - code]
            lookup["neutral"][pos] = group[word, 0]
            lookup["no_tag"][pos] = group[word, 2]
    index = np.arange(n)
    if not all(np.array_equal(a[a], index if k.endswith("swap") else a) for k, a in lookup.items()):
        raise ValueError("Invalid blinded intervention alignment")
    return lookup


def validate(panel, table):
    spec = fields(panel)
    if type(table) is not dict or table.keys() != spec.keys() or any(
        type(table[k]) is not np.ndarray or table[k].dtype != dtype or table[k].shape != shape
        for k, (dtype, shape) in spec.items()
    ):
        raise ValueError(f"Unexpected {panel} packet schema")
    ids, cue = table["ids"], table["cue"]
    sizes = _tokens(ids, 248320)
    slots = _tokens(table["sentences"], SPECIAL)
    query = _tokens(table["request"], SPECIAL)
    counts = CUES.get(panel, [320] * 3)
    if (
        cue.min() < 0 or cue.max() > 2 or np.bincount(cue, minlength=3).tolist() != counts
        or query.min() == 0
        or not np.array_equal(slots > 0, np.broadcast_to(np.arange(SLOTS) < N_SLOTS.get(panel, 3), slots.shape))
    ):
        raise ValueError(f"Wrong {panel} cue, sentence or request population")
    last = np.full(len(cue), -1)
    for k in ("prior", "current"):
        mask = table[k]
        begin = mask.argmax(1)
        end = CONTEXT - mask[:, ::-1].argmax(1)
        if (
            not mask.any(1).all() or (begin <= last).any() or (end > sizes).any()
            or not np.array_equal(end - begin, mask.sum(1))
        ):
            raise ValueError("Missing or overlapping user masks")
        last = end
    prefix = common_prefix(table)
    if len(prefix) + int(slots.max()) > CONTEXT:
        raise ValueError("Isolated Qwen input too long")
    rows = list(raw_rows(table))
    if (
        len(set(rows)) != len(rows) or len(set(row.tobytes() for row in ids)) != len(rows)
        or any(len(set(sentences)) != len(sentences) for sentences, _, _ in rows)
    ):
        raise ValueError("Duplicate prompt or sentence")
    info = {
        "rows": len(rows), "tokens": int(sizes.sum()), "longest": int(sizes.max()),
        "cues": counts, "sentences": len({s for sentences, _, _ in rows for s in sentences}),
        "longest_sentence": int(slots.max()), "longest_request": int(query.max()), "prefix": len(prefix),
    }
    if panel == "train":
        _, info["graph"] = witness.audit(rows, table["target"].tolist(), table["shuffled"].tolist())
    if panel in PAIRED:
        controls(table)
    return info


def training(table):
    selected, _ = witness.audit(
        list(raw_rows(table)), table["target"].tolist(), table["shuffled"].tolist()
    )
    inputs = {k: v for k, v in table.items() if k not in ("target", "shuffled")}
    return inputs, table["target"], table["shuffled"], np.array(selected, dtype=np.int64)


def disjoint(tables):
    if tables.keys() != ROWS.keys():
        raise ValueError("Expected all registered panels")
    protected = {}
    prefix = common_prefix(tables["train"])
    for panel, table in tables.items():
        if not np.array_equal(prefix, common_prefix(table)):
            raise ValueError("Different system prefix")
        rows = list(raw_rows(table))
        protected[panel] = (
            {i.tobytes() for i in table["ids"]},
            {tuple(sorted(slots)) for slots, _, _ in rows},
            {sentence for slots, _, _ in rows for sentence in slots},
            {words for _, words, _ in rows},
        )
    for a, b in [("train", p) for p in PANELS] + [("p48", "fresh")]:
        size = 4 if b in PRIMARY else 2
        if any(protected[a][j] & protected[b][j] for j in range(size)):
            raise ValueError(f"Prompt, history or held-out language leakage between {a} and {b}")


def read(path, panel):
    if path.resolve() != path.absolute() or not 0 < path.stat().st_size <= 44_000_000:
        raise ValueError("Redirected or oversized packet")
    expected = fields(panel)
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(expected) or set(archive.files) != set(expected):
            raise ValueError(f"Unexpected {panel} packet fields")
        table = dict(archive)
    validate(panel, table)
    return table
