import copy

import pytest

from scripts import v6_gated_lineage as lineage


def stages():
    ref = {"fit": "reference", "reader": "reader", "trajectory": ["speaker", "order"]}
    wide = ref | {"development": "wide", "sources": {}}
    gated = ref | {"fit": "gated", "baseline": "wide_pred", "sources": {"x": 1}}
    deep = ref | {"fit": "deep", "baseline": "gated_pred", "sources": {"x": 2}}
    return ref, wide, gated, deep


def test_each_generation_replaces_only_its_own_fit_and_baseline():
    ref, wide, gated, deep = stages()
    original = copy.deepcopy((ref, wide, gated, deep))
    expected = lineage.successor(ref, wide, "gated", "wide_pred")
    assert expected == {k: v for k, v in gated.items() if k != "sources"}
    expected = lineage.successor(expected, gated, "deep", "gated_pred")
    lineage.require(expected, deep)
    assert (ref, wide, gated, deep) == original


@pytest.mark.parametrize("index", [1, 2, 3])
@pytest.mark.parametrize("field", ["fit", "reader", "trajectory"])
def test_no_reference_fit_or_speaker_metadata_can_drift(index, field):
    parts = stages()
    parts[index][field] = "changed"
    ref, wide, gated, deep = parts
    with pytest.raises(ValueError):
        stamp = lineage.successor(ref, wide, "gated", "wide_pred")
        stamp = lineage.successor(stamp, gated, "deep", "gated_pred")
        lineage.require(stamp, deep)


@pytest.mark.parametrize("index", [2, 3])
def test_reject_swapped_prediction_links(index):
    parts = stages()
    del parts[index]["baseline"]
    ref, wide, gated, deep = parts
    with pytest.raises(ValueError):
        stamp = lineage.successor(ref, wide, "gated", "wide_pred")
        stamp = lineage.successor(stamp, gated, "deep", "gated_pred")
        lineage.require(stamp, deep)
