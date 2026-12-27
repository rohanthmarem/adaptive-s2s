import copy
import hashlib
import json
from itertools import count

import numpy as np
import pytest

from scripts import v6_nv_extended as extended


def document(phase, skip=()):
    for i in count(1):
        name = f"MSP-PODCAST_{i:04}"
        if extended.assign(name) == phase and name not in skip:
            return name


def item(name, number=7):
    return {
        "Document": name,
        "Part Number": str(number),
        "total time": "2",
        "NUM_SPKS": "1",
        "Valence": "3",
        "Arousal": "2",
        "Dominance": "4",
        "text": "unused",
    }


def test_expansion_filters_the_entire_previous_recording_and_licenses():
    new, held, dev = [document(k) for k in ("train", "hold", "dev")]
    old = document("train", [new])
    restricted = document("dev", [dev])
    rights = {key: "cc-by" for key in (new, held, dev, old)}
    rights[restricted] = "cc-by-nc-sa"
    source = [item(n) for n in (new, held, dev, old, restricted)]
    fit = extended.table(source, rights, {old})
    assert fit.shape == (3,)
    assert set(fit.dtype.names) == {"show", "part", "phase", "seconds", "targets"}
    assert sorted(fit["phase"].tolist()) == [0, 1, 2]
    np.testing.assert_equal(fit["targets"][fit["phase"] == 2], [[0, 0, 0]])
    np.testing.assert_equal(fit["targets"][fit["phase"] < 2], [[3, 2, 4], [3, 2, 4]])
    try_blind = copy.deepcopy(source)
    for row in try_blind:
        if row["Document"] == held:
            for key in ("Valence", "Arousal", "Dominance"):
                del row[key]
    assert extended.table(try_blind, rights, {old}).tobytes() == fit.tobytes()
    expected = extended.table(source, rights, {old}, score=True)
    np.testing.assert_equal(expected["targets"], [[3, 2, 4]])
    assert set(expected["phase"]) == {2}


def test_bad_annotations_and_ambiguous_ids_stop_expansion():
    name = document("train")
    row = item(name)
    with pytest.raises(ValueError, match="Duplicate"):
        extended.table([row, row], {name: "cc-by"}, set())
    for field, value in (
        ("NUM_SPKS", "2"),
        ("Arousal", "nan"),
        ("Part Number", "-3"),
        ("total time", "inf"),
    ):
        with pytest.raises(ValueError):
            extended.table([row | {field: value}], {name: "cc-by"}, set())


def test_release_identity_and_fresh_recording_counts_are_fixed():
    spec = extended.CONFIG
    assert sum(a["bytes"] for a in spec["archives"].values()) > 80_000_000_000
    assert set(spec["archives"]) == {f"part_{i}.tar.gz" for i in range(7)}
    assert spec["new"]["train"] == [543939, 4072] and spec["new"]["hold"] == [
        58757,
        492,
    ]
    assert spec["policy"] == hashlib.sha256(extended.POLICY.read_bytes()).hexdigest()
    json.dumps(spec, allow_nan=False)
