import json
from itertools import combinations

import numpy as np

from scripts import v6_action_seed_score as decoded

data = decoded.data
ps = data.ps
PLAN = data.PLAN.with_name("reply_batch_audit_plan.json")
HERE = data.HERE.with_name("v6_reply_batch_audit.py")
LIMITS = json.loads(PLAN.read_bytes())["disabled"]


def repeated(arrays, cfg, sizes):
    decoded.validate_grid(arrays, cfg, False)
    ids, n, lp = (arrays[k] for k in ("generated", "lengths", "logp"))
    if (
        sorted(sizes) != [4, 5]
        or not (ids == ids[:, :1]).all()
        or not (n == n[:, :1]).all()
        or decoded.D != LIMITS["rank_margin"]
    ):
        raise ValueError("Reply or scene sizes differ in a disabled batch")
    scores = lp.astype(np.float64)
    spread = float(np.ptp(scores, axis=0).max())
    if spread > LIMITS["max_range"]:
        raise ValueError("Repeated rows exceed the registered numerical bound")
    pairs = []
    start = 0
    for count in sizes:
        pairs.extend(combinations(range(start, start + count), 2))
        start += count
    a, b = zip(*pairs, strict=True)
    gap = scores[:, a] - scores[:, b]
    ranks = np.where(gap > decoded.D, 1, np.where(gap < -decoded.D, -1, 0))
    if len(pairs) != 16 or not np.all(ranks == ranks[:1]):
        raise ValueError("Batch position changed the disabled response ordering")
    return {
        "comparisons": len(pairs),
        "rows": len(lp),
        "targets": lp.shape[1],
        "unequal_to_first": int(np.count_nonzero(lp != lp[:1])),
        "max_abs_difference": float(np.abs(scores - scores[:1]).max()),
        "max_range": spread,
        "greedy_ids_equal": True,
        "greedy_lengths_equal": True,
    }


def sensitivity(panel, packet, grid, actual):
    def separate(value, directions):
        if not isinstance(value, dict):
            return value
        out = {}
        for k, v in sorted(value.items()):
            if k == "direction":
                directions.append(v)
            else:
                out[k] = separate(v, directions)
        return out

    observed = []
    reference = separate(actual, observed)
    text, limited, lp = grid
    for row in lp:
        simulated = decoded.metrics(panel, packet, (text, limited, np.broadcast_to(row, lp.shape)))
        directions = []
        if reference != separate(simulated, directions) or any(directions):
            raise ValueError("A disabled score copy changed a non-directional outcome")
    return {
        "positions": len(lp),
        "direction_differences": sum(v != 0 for v in observed),
        "direction_fields": len(observed),
    }


def validation_panel():
    corpus = data.corpus
    with corpus.SOURCE.open(encoding="utf8") as stream:
        panel = corpus.form_panel(
            [r for r in map(json.loads, stream) if r.get("pair_id") and r.get("split") == "val"]
        )
    if (
        corpus.fingerprint(panel) != corpus.read("inputs")["inputs"]["val"]["order"]
        or corpus.describe(panel) != data.CFG["cohort"]["val"]
    ):
        raise ValueError("Changed validation assignments")
    return panel


def inputs():
    from transformers import AutoTokenizer

    stamp = data.frozen()
    packet = data.audio.load(data.ROUTES, stamp["local"]["sha"])
    panel = validation_panel()
    tok = AutoTokenizer.from_pretrained(data.replies.qd.TOKENIZER, local_files_only=True)
    keys, lookup = decoded.sources(panel, packet)
    values = data.audio.load(data.source.path("val"), stamp["files"]["val"]["sha"])
    if values["codes"].tolist() != [t for _, t in keys] or any(
        tok.decode([int(x) for x in ids if x not in stamp["stops"]]) != lookup[k]
        for k, ids in zip(keys, values["target"], strict=True)
    ):
        raise ValueError("Changed reply or candidate order")
    return panel, packet, tok, stamp["stops"]


def scoring_data(record, job):
    root = job.folder(record["job"])
    panel, packet, tok, stops = inputs()
    grids = {
        arm: decoded.decode(root / (arm + ".npz"), record["outputs"][arm + ".npz"], tok, stops)
        for arm in job.worker.OUTPUTS
    }
    return panel, packet, grids


def bindings():
    return {str(path): ps.committed(path) for path in (HERE, PLAN, data.INPUTS, decoded.job.REPORT)}
