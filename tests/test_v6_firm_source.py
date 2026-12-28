import json
from copy import deepcopy
from hashlib import sha256

import pytest

from scripts import v6_firm_source as source


def recipe():
    return {
        "SYNTH_VOICES_TRAIN": ("Ryan", "Aiden", "Serena"),
        "SYNTH_VOICES_VAL": ("Vivian",),
        "SYNTH_FIRM_TENTATIVE_SCRIPTS": tuple(
            (
                f"key{i}",
                "train" if i < 8 else "val",
                f"context {i}",
                f"utterance {i}",
                f"accept {i}",
                f"check {i}",
            )
            for i in range(10)
        ),
        "SYNTH_OVERRIDE_SCRIPTS": tuple(
            (f"key{o}", "train", f"other context {o}", f"decline {o}", f"decline accepted {o}")
            for o in range(2)
        ),
        "DELIVERY_INSTRUCTIONS": {"firm": "decisive", "tentative": "uncertain", "urgent": "fast"},
    }


def sample():
    data = recipe()
    data["SYNTH_OVERRIDE_SCRIPTS"] = tuple(
        (f"override_{o}", *entry[1:]) for o, entry in enumerate(data["SYNTH_OVERRIDE_SCRIPTS"])
    )
    return data


def as_bytes(values):
    return "".join(f"{name}={value!r}\n" for name, value in values.items()).encode()


def read(blob):
    return source.literals(blob, dict(source.PLAN["recipe"], sha=sha256(blob).hexdigest()))


def test_read_only_selected_literals(tmp_path):
    path = tmp_path / "unwanted"
    code = f"import pathlib\npathlib.Path({str(path)!r}).touch()\n".encode()
    raw = code + as_bytes(sample()) + b"OTHER='hidden'\n"
    assert read(raw) == sample()
    assert not path.exists()
    with pytest.raises(ValueError):
        source.literals(raw, source.PLAN["recipe"])


@pytest.mark.parametrize("mode", ["duplicate", "missing", "expression", "multiple"])
def test_unsafe_recipe(mode):
    fields = sample()
    raw = as_bytes(fields)
    target = "SYNTH_VOICES_VAL"
    one = as_bytes({target: fields.pop(target)})
    altered = {
        "duplicate": raw + one,
        "missing": as_bytes(fields),
        "expression": raw.replace(one, b"SYNTH_VOICES_VAL=tuple(['Vivian'])\n"),
        "multiple": raw.replace(one, b"SYNTH_VOICES_VAL=OTHER=('Vivian',)\n"),
    }
    with pytest.raises(ValueError):
        read(altered[mode])


def test_minimal_projection_and_full_local_rows():
    rows = source.expand(sample())
    remote = source.project(rows)
    assert len(rows) == len(remote) == 58
    assert len({x["seed"] for x in remote}) == 32
    assert [r["split"] for r in rows] == ["train"] * 48 + ["val"] * 4 + ["train"] * 6
    assert [r["delivery"] for r in rows] == ["firm", "tentative"] * 26 + ["tentative"] * 6
    assert all(r["override"] for r in rows[-6:])
    assert not any(r["override"] for r in rows[:-6])
    assert set(rows[0]["references"]) == {"firm", "tentative"}
    assert set(rows[-1]["references"]) == {"plain"}
    assert remote[0] == {
        "ordinal": 0,
        "seed": 372152,
        "text": "utterance 0",
        "speaker": "Ryan",
        "instruct": "decisive",
    }
    assert remote[1] == dict(remote[0], ordinal=1, instruct="uncertain")
    assert all(set(x) == set(source.PLAN["privacy"]["input_columns"]) for x in remote)
    assert all(
        k not in json.dumps(remote)
        for k in ("accept", "context", "check", "key", "path", "override", "fast")
    )
    assert source.project([dict(x, local_note="never export") for x in rows]) == remote


@pytest.mark.parametrize(
    "case",
    [
        "voice",
        "count",
        "label",
        "words",
        "id",
        "context",
        "fold",
        "control",
        "collapse",
        "instruction",
    ],
)
def test_reject_invalid_cases(case):
    values = deepcopy(sample())
    rows = list(map(list, values["SYNTH_FIRM_TENTATIVE_SCRIPTS"]))
    if case == "voice":
        values["SYNTH_VOICES_VAL"] = ("Ryan",)
    if case == "count":
        rows.pop()
    if case == "label":
        rows[0][4] = "  "
    if case == "words":
        rows[9][3] = rows[0][3].upper() + "!"
    if case == "id":
        rows[-1][0] = rows[1][0]
    if case == "context":
        rows[-1][2] = rows[1][2] + "?!"
    if case == "fold":
        rows[-1][1] = "test"
    if case == "control":
        values["SYNTH_OVERRIDE_SCRIPTS"] = values["SYNTH_OVERRIDE_SCRIPTS"][:1]
    if case == "collapse":
        rows[1][4] = rows[1][5]
    if case == "instruction":
        values["DELIVERY_INSTRUCTIONS"]["firm"] = "uncertain"
    values["SYNTH_FIRM_TENTATIVE_SCRIPTS"] = tuple(map(tuple, rows))
    with pytest.raises(ValueError):
        source.expand(values)
