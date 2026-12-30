import json
from copy import deepcopy

import pytest

from scripts import v6_conditioned_act_grade as bridge


def test_live_schema_translates_only_two_column_labels():
    raw = json.loads(bridge.run.PLAN.read_bytes())
    untouched = deepcopy(raw)
    native = bridge.translate(raw)
    assert raw == untouched
    untouched["grading"]["mask_fields"] = ["actors", "triplets", "groups", "actions"]
    assert native == untouched
    for key, mask in native["grading"]["masks"].items():
        assert (
            list(
                map(
                    bridge.store.sealed("score")[1]["results"][key].__getitem__,
                    native["grading"]["mask_fields"],
                )
            )
            == mask
        )
    for fields in (
        [],
        ["actors", "triplets", "groups", "actions"],
        raw["grading"]["mask_fields"][::-1],
    ):
        raw["grading"]["mask_fields"] = fields
        with pytest.raises(ValueError):
            bridge.translate(raw)


def test_registered_input_hashes_and_stage_order_are_mandatory():
    receipts = bridge.receipts()
    assert set(receipts) == {"fit", "predict"}
    for key in receipts:
        bad = receipts | {key: "0" * 64}
        with pytest.raises(ValueError):
            bridge.verify(bad)
    with pytest.raises(ValueError):
        bridge.execute("predict")
