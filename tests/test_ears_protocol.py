import io
import json
from dataclasses import replace

import pytest

from scripts import ears_protocol as ep


def trial(row, *audio):
    return ep.Trial(
        "compare_delivery", row, "style_clip", "what", ("first", "second"), audio
    )


def test_overlapping_pairs_and_repeats_form_one_resampling_group():
    items = [trial(0, "a", "b"), trial(1, "c", "d"), trial(2, "x"), trial(3, "c", "b")]
    assert ep.clusters(items) == [0, 0, 1, 0]
    with pytest.raises(ValueError):
        ep.clusters([trial(0)])


def read(row, items=None):
    return ep.parse(
        io.StringIO(json.dumps(row) + "\n"), [trial(1, "a")] if items is None else items
    )


def choice(row=1, answer=0):
    return {"set": "compare_delivery", "row": row, "choice": answer}


def test_answers_are_aligned_to_file_ordinals():
    q = [trial(4, "a"), trial(0, "b")]
    data = "\n".join(map(json.dumps, [choice(0, 1), choice(4)]))
    assert ep.parse(io.StringIO(data), q) == [0, 1]


@pytest.mark.parametrize("value", [-1, True, 0.0, 2, None, "0"])
def test_invalid_answers_raise(value):
    with pytest.raises(ValueError):
        read(choice(answer=value))


def test_wrong_scope_missing_duplicate_or_label_in_payload_raise():
    for r in (choice(0), choice(True), {**choice(), "answer_index": 1}):
        with pytest.raises(ValueError):
            read(r)
    with pytest.raises(ValueError):
        read(choice(), [trial(1, "a"), trial(3, "b")])
    with pytest.raises(ValueError):
        ep.parse(io.StringIO((json.dumps(choice()) + "\n") * 2), [trial(1, "a")])
    with pytest.raises(ValueError):
        ep.parse(
            io.StringIO('{"choice":1, "set":"compare_delivery","row":1,"choice":0}\n'),
            [trial(1, "a")],
        )


def test_focus_and_delivery_are_disjoint():
    item = trial(0, "a")
    b = replace(item, task="emphasis_clip")
    assert ep.subset([item, b], "voice") == [item]
    assert ep.subset([item, b], "focus") == [b]


def test_seal_binds_predictions_order_and_archive_hashes(tmp_path):
    rows = [trial(7, "a"), trial(8, "b")]
    for name in ep.PLAN["paired"]:
        (tmp_path / (name + ".jsonl")).write_text(
            "\n".join(map(json.dumps, [choice(7), choice(8, 1)]))
        )
    ref, values = ep.part(tmp_path, rows, ["primary", "baseline", "shuffled", "silent"])
    assert values["primary"] == [0, 1]
    assert ref["rows"] == 2
    with pytest.raises(ValueError):
        ep.part(tmp_path, rows, ["primary"])
    (tmp_path / "silent.jsonl").write_text(
        "\n".join(map(json.dumps, [choice(7), choice(8, 0)]))
    )
    modified, _ = ep.part(tmp_path, rows, ep.PLAN["paired"])
    assert modified != ref
