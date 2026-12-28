from collections import defaultdict

import numpy as np

from scripts.v6_paired_depth_data import utterance


def indices(keys, train, domain, keep):
    if (
        len(keys) != len(domain)
        or domain.ndim != 1
        or train.shape != domain.shape
        or train.dtype.kind != "b"
        or domain.dtype.kind not in "iu"
        or not len(keys)
    ):
        raise ValueError("Invalid speaker grouping rows")
    panel = {}
    owners = {}
    codes = defaultdict(dict)
    sentences = defaultdict(dict)
    speakers = np.full(len(keys), -1, dtype=np.int64)
    prompts = np.full(len(keys), -1, dtype=np.int64)
    for i, (corpus, speaker, sentence) in enumerate(keys):
        block = int(domain[i])
        if (
            not corpus
            or speaker in (None, "")
            or sentence in (None, "")
            or panel.setdefault(corpus, block) != block
            or owners.setdefault((corpus, speaker), train[i]) != train[i]
        ):
            raise ValueError("Overlapping speakers or malformed identities")
        if keep == train[i]:
            speakers[i] = codes[block].setdefault(speaker, len(codes[block]))
            prompts[i] = sentences[block].setdefault(sentence, len(sentences[block]))
    if len(set(panel.values())) != len(panel):
        raise ValueError("Repeated corpus")
    return speakers, prompts


def encode(keys, train, domain):
    return indices(keys, train, domain, True)[0]


def development(keys, train, domain):
    actors, prompts = indices(keys, train, domain, False)
    return {"actor": actors[~train], "prompt": prompts[~train], "corpus": domain[~train]}


def inventory(growth, bank):
    with np.load(growth.data.DEV, allow_pickle=False) as source:
        keys = [utterance(key) for key in source["ids"].tolist()]
        cut = len(keys)
        if not np.array_equal(source["train"], bank["train"][:cut]) or not np.array_equal(
            source["classes"], bank["classes"][:cut]
        ):
            raise ValueError("Changed English inventory")
    with growth.italian.archive() as z:
        files = growth.italian.order(z)
        records = {s: growth.table.table(z, "split/" + s) for s in ("train", "dev", "test")}
        selected, train, labels = growth.assign(files, records)
    if (
        not np.array_equal(train, bank["train"][cut:])
        or not np.array_equal(labels, bank["y"][cut:])
        or not np.all(bank["classes"][cut:] == 7)
    ):
        raise ValueError("Changed Italian inventory")
    rows = {row["file_name"]: row for s in ("train", "dev") for row in records[s]}
    keys.extend(("italian", rows[k]["actor"], rows[k]["sentence"]) for k in selected)
    return keys, bank["train"], bank["classes"]


def match(vectors, labels, parts):
    n = len(vectors)
    if (
        vectors.ndim != 2
        or vectors.dtype.kind != "f"
        or not np.isfinite(vectors).all()
        or n < 1
        or labels.shape != (n,)
        or labels.dtype.kind not in "iu"
        or set(parts) != {"actor", "corpus", "prompt"}
        or any(a.shape != (n,) or a.dtype.kind not in "iu" or a.min() < 0 for a in parts.values())
    ):
        raise ValueError("Invalid speaker verification bank")
    vectors = vectors.astype(np.float64)
    lengths = np.linalg.norm(vectors, axis=1)
    if not (lengths > 0).all():
        raise ValueError("Cannot compare empty vectors")
    vectors /= lengths[:, None]
    answer = {}
    for corpus in np.unique(parts["corpus"]):
        ids = np.flatnonzero(parts["corpus"] == corpus)
        who = parts["actor"][ids]
        what = parts["prompt"][ids]
        y = labels[ids]
        similarities = vectors[ids] @ vectors[ids].T
        candidates = (what[:, None] != what[None, :]) & (y[:, None] == y[None, :])
        same = who[:, None] == who[None, :]
        eligible = (candidates & same).any(1) & (candidates & ~same).any(1)
        if not eligible.any():
            raise ValueError("No cross-prompt comparisons")
        best = np.where(candidates, similarities, -np.inf).argmax(1)
        hits = who[best] == who
        speakers, group = np.unique(who[eligible], return_inverse=True)
        rate = np.bincount(group, hits[eligible]) / np.bincount(group)
        answer[str(corpus)] = {
            "eligible": int(eligible.sum()),
            "all_rows": len(ids),
            "speakers": len(speakers),
            "top1": float(hits[eligible].mean()),
            "balanced_top1": float(rate.mean()),
        }
    return answer
