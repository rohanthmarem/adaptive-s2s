import hashlib
import json
import warnings
import zipfile
from unittest import mock

import pytest

from scripts import v6_aeq_source as source


def row(number=1):
    return {
        "id": f"arctic_a{number:04}",
        "text": f"Utterance {number}",
        "contexts": {"Context": f"Situation {number}"}
        | {
            f"{key}_{field}": f"{field} {k} phrase {number}"
            for k, key in enumerate(source.SCHEMA["conditions"].values())
            for field in ["explanation", "response"]
        },
    }


def member(tone, number=1, span="1-28"):
    return f"{source.AUDIO}{tone}_{span}_{number:04}.wav"


def bundle(directory, rows, names, hostile=None):
    path = directory / "sample.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(source.JSON, json.dumps(rows))
            for name in names:
                z.writestr(name, b"unread")
            if hostile is not None:
                z.writestr(hostile, b"no")
    return path


@pytest.fixture
def names():
    return [member(t) for t in ("anger", "Neutral", "disgust", "amused")]


def test_text_normalization():
    assert source.normalized(" ＷＥ’RE... fine! 👋") == source.normalized("we  RE fine")


def test_joins_per_utterance_without_reading_audio(tmp_path, names):
    path = bundle(tmp_path, [row()], names[::-1] + [member("sleepiness")], "__MACOSX/._note")
    opened = []
    original = zipfile.ZipFile.open

    def tracked(z, name, *args, **kwargs):
        opened.append(name if isinstance(name, str) else name.filename)
        return original(z, name, *args, **kwargs)

    with mock.patch.object(zipfile.ZipFile, "open", tracked), zipfile.ZipFile(path) as z:
        data, links = source.inspect(z, strict=False)
    assert opened == [source.JSON]
    assert data["complete"] == 1
    assert data["extra"] == 1
    assert data["unknown"] == 0
    assert data["distinct_responses"] == 4
    assert links[1]["neutral"] == names[1]


def test_link_by_number_not_order(tmp_path, names):
    extra = [member(t, 3) for t in source.SCHEMA["conditions"]]
    with zipfile.ZipFile(bundle(tmp_path, [row(3), row(1)], names + extra)) as z:
        data, links = source.inspect(z, strict=False)
    assert data["complete"] == 2
    assert list(links) == [1, 3]
    assert set(links[3].values()) == set(extra)


@pytest.mark.parametrize(
    ("edit", "issue"),
    [
        (lambda rows, names: names.pop(), "missing"),
        (lambda rows, names: names.append(member("Anger", span="1-34")), "ambiguous"),
        (lambda rows, names: rows.append(row()), "duplicate_id"),
        (lambda rows, names: rows.append(row(2) | {"text": "Utterance 1!!"}), "duplicate_text"),
        (lambda rows, names: rows[0].update(text="  "), "empty_text"),
        (lambda rows, names: rows[0]["contexts"].update(Context="!"), "empty_context"),
        (lambda rows, names: rows[0]["contexts"].update(Neutral_response=""), "empty_response"),
        (
            lambda rows, names: rows[0]["contexts"].update(Neutral_response="Response 0 PHRASE 1."),
            "duplicate_response",
        ),
        (lambda rows, names: rows[0]["contexts"].update(Angry_explanation=""), "empty_explanation"),
    ],
)
def test_refuse_incomplete_or_ambiguous(tmp_path, names, edit, issue):
    rows = [row()]
    edit(rows, names)
    with zipfile.ZipFile(bundle(tmp_path, rows, names)) as z:
        data, links = source.inspect(z, strict=False)
    assert not links
    assert data["reasons"][issue] > 0


@pytest.mark.parametrize("key", ["a_a1.wav", "a_002", "b_A12x", "", "a_b0000", 5, "a_b１"])
def test_bad_id(key):
    with pytest.raises(ValueError):
        source.number(key)


@pytest.mark.parametrize("name", ["../x", "/x", "d/../x", "d\\x", "d//x", "x/./a", "X:/test"])
def test_unsafe_member(tmp_path, names, name):
    with zipfile.ZipFile(bundle(tmp_path, [row()], names, name)) as z, pytest.raises(ValueError):
        source.inspect(z, strict=False)


def test_duplicate_paths_stop(tmp_path, names):
    with (
        zipfile.ZipFile(bundle(tmp_path, [row()], names, names[0])) as z,
        pytest.raises(ValueError),
    ):
        source.inspect(z, strict=False)


def test_repeat_json_keys_stop():
    with pytest.raises(ValueError):
        source.unique([("a", 1), ("a", 4)])


def test_changed_keys(tmp_path, names):
    with (
        zipfile.ZipFile(bundle(tmp_path, [row() | {"label": 2}], names)) as z,
        pytest.raises(ValueError),
    ):
        source.inspect(z, strict=False)


def test_unreviewed_folder_in_audio(tmp_path, names):
    with (
        zipfile.ZipFile(
            bundle(tmp_path, [row()], names, source.AUDIO + "copy/a_1-20_0001.wav")
        ) as z,
        pytest.raises(ValueError),
    ):
        source.inspect(z, strict=False)


def test_strict_size(tmp_path, names):
    with zipfile.ZipFile(bundle(tmp_path, [row()], names)) as z, pytest.raises(ValueError):
        source.inspect(z)


def test_check_file(tmp_path, names):
    path = bundle(tmp_path, [row()], names)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = {"bytes": path.stat().st_size, "sha256": digest}
    source.verify(path, expected)
    for key in ["bytes", "sha256"]:
        with pytest.raises(ValueError):
            source.verify(path, expected | {key: 0})


def test_no_shadowed_answer_by_casing(tmp_path, names):
    item = row()
    item["contexts"]["angry_response"] = "other"
    with zipfile.ZipFile(bundle(tmp_path, [item], names)) as z, pytest.raises(ValueError):
        source.inspect(z, strict=False)
