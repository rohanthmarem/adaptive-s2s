import hashlib

import numpy as np
import pytest

from scripts import v6_paired_strength as study
from scripts import v6_perceived_strength_features as features


def rows():
    x = np.arange(4 * 42, dtype=np.float16).reshape(4, 42) / 100
    return [x, x + 0.1, x + 0.2, x + 0.2, x + 0.3, x + 0.4]


def test_link_only_proven_duplicate():
    batch = rows()
    part = study.unique_descriptors(iter(batch), 6, 1, 1, (), features.features)
    direct = features.extract([batch[i] for i in (0, 1, 2, 4, 5)], 5)
    assert np.array_equal(part.values, direct.values[[0, 1, 2, 2, 3, 4]])
    assert np.array_equal(part.fingerprints, direct.fingerprints[[0, 1, 2, 2, 3, 4]])


@pytest.mark.parametrize(
    "bad",
    [
        "cross",
        "unexpected",
        "moved",
        "absent",
        "truncated",
        "extra",
        "nan",
        "length",
        "short",
    ],
)
def test_other_repeats_or_changes_are_fatal(bad):
    batch = rows()
    exclude = []
    if bad == "cross":
        exclude = [hashlib.sha256(batch[3].tobytes()).digest()]
    if bad == "unexpected":
        batch[1] = batch[-1]
    if bad == "moved":
        batch = batch[::-1]
        batch[2], batch[0] = batch[0], batch[2]
    if bad == "absent":
        batch[3][2, 3] = 1
    if bad == "truncated":
        batch.pop()
    if bad == "extra":
        batch.append(batch[0] + 1)
    if bad == "nan":
        batch[3][2, 3] = np.nan
    if bad == "length":
        batch[3] = batch[3][:2]
    if bad == "short":
        batch = batch[:3]
    with pytest.raises(ValueError):
        study.unique_descriptors(iter(batch), 6, 1, 1, exclude, features.features)


@pytest.mark.parametrize(
    "bad", ["missing", "additional", "train", "unpaired", "not_equal"]
)
def test_provenance_requires_matching_pairs(bad):
    index = [b"a", b"b", b"c", b"c", b"d", b"e"]
    study.confirm(index, 1)
    if bad == "missing":
        index = index[:-3]
    if bad == "additional":
        index[-1] = index[0]
    if bad == "train":
        index[0] = index[2]
    if bad == "unpaired":
        index[0], index[2] = index[2], index[0]
    if bad == "not_equal":
        index[3] = b"f"
    with pytest.raises(ValueError):
        study.confirm(index, 1)


def test_sensitivity_only_drops_the_duplicate_pair_while_preserving_control_choices():
    predictions = np.tile(
        np.array([3.0, 1.0, 4.0, 4.0, 1.0, 6.0])[:, None], (1, len(features.ARMS))
    )
    predictions[:, -1] *= -1
    panel = np.tile(np.array([3, 1, 2, 3, 1, 3])[:, None], (1, 10))
    subset = study.distinct(predictions, panel, 1)
    assert subset["pairs"] == 2
    assert subset["arms"]["ordered"]["concordance"] == 1.0
    assert subset["arms"]["second"] == {"concordance": 0.0, "ordered_minus_arm": 1.0}
    study.recount_distinct(predictions, panel, 1, subset)
    subset["arms"]["second"]["concordance"] = 1.0
    with pytest.raises(ValueError):
        study.recount_distinct(predictions, panel, 1, subset)
