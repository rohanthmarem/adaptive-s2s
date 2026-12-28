import re

import numpy as np


def utterance(key):
    crema = re.fullmatch(r"cremad_(\d{4})_([A-Z]{3})_[A-Z]{3}_[A-Z]{2}", key)
    if crema:
        return ("cremad", *crema.groups())
    rav = re.fullmatch(r"ravdess_(a\d{2})_[a-z]+_[a-z]+_(s[01])_r[12]", key)
    if rav:
        return ("ravdess", *rav.groups())
    raise ValueError("Unknown recording identifier")


def number(keys, train):
    if train.dtype.kind != "b" or train.shape != (len(keys),):
        raise ValueError("Need one split flag per utterance")
    actor = {}
    groups = {}
    codes = np.full(len(keys), -1, dtype=np.int64)
    for i, (corpus, speaker, sentence) in enumerate(keys):
        if (
            not (corpus and speaker and sentence)
            or actor.setdefault((corpus, speaker), train[i]) != train[i]
        ):
            raise ValueError("Missing metadata or overlapping development speaker")
        if train[i]:
            codes[i] = groups.setdefault((corpus, speaker, sentence), len(groups))
    return codes


def assignments(growth, bank):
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
    return number(keys, bank["train"])
