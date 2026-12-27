import hashlib
import io

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_delivery_source as source


def clip(tag, side, split="train"):
    key = f"{tag}-{side}"
    return {
        "case_id": key,
        "utterance_id": tag,
        "family_id": f"f-{tag}",
        "split": split,
        "domain": "home",
        "intent": "chat",
        "text": f"hello {tag}",
        "delivery": ["neutral", "sad"][side],
        "teacher_response": "OK",
        "audio_sha256": hashlib.sha256(key.encode()).hexdigest(),
        "sample_rate": 24000,
        "duration_seconds": 1.2,
    }


def panel():
    return [
        clip(k, i, s) for k, s in zip("abc", source.DATA["modes"], strict=True) for i in range(2)
    ]


def test_complete_pairs_keep_equivalent_replies_and_order_without_delivery():
    rows = panel()
    out = source.pairs(rows, counts=dict.fromkeys(source.DATA["modes"], 1))
    assert list(out) == ["train", "validation", "test"]
    for split, values in out.items():
        assert len(values) == 1
        a, b = values[0]
        assert a["teacher_response"] == b["teacher_response"]
        assert a["audio_sha256"] < b["audio_sha256"]
        assert a["split"] == b["split"] == split
    assert out == source.pairs(rows[::-1], counts=dict.fromkeys(source.DATA["modes"], 1))


@pytest.mark.parametrize(
    "field",
    [
        "case_id",
        "audio_sha256",
        "delivery",
        "utterance_id",
        "split",
        "domain",
        "intent",
        "text",
        "family_id",
        "teacher_response",
        "duration_seconds",
        "sample_rate",
    ],
)
def test_rejects_unpaired_or_invalid_records(field):
    rows = panel()
    if field in {"case_id", "audio_sha256", "delivery"}:
        replacement = rows[0][field]
    elif field == "duration_seconds":
        replacement = float("nan")
    elif field == "sample_rate":
        replacement = 16000
    elif field == "teacher_response":
        replacement = " "
    else:
        replacement = "alien"
    rows[1][field] = replacement
    with pytest.raises(ValueError):
        source.pairs(rows, counts=dict.fromkeys(source.DATA["modes"], 1))


@pytest.mark.parametrize("field", ["family_id", "text"])
def test_train_test_crossover(field):
    rows = panel()
    for x in rows[-2:]:
        x[field] = rows[0][field]
    with pytest.raises(ValueError):
        source.pairs(rows, counts=dict.fromkeys(source.DATA["modes"], 1))


def test_sources_cover_only_registered_archives_and_selected_training_indices():
    paths = source.chosen()
    assert len(paths) == 13
    assert sum(p["examples"] for p in paths) == 3150
    assert {
        int(x["path"].split("-")[-1].split(".")[0]) for x in paths if x["split"] == "train"
    } == set(source.DATA["train_indices"])


def test_git_blob_and_audio_integrity(tmp_path):
    tmp = tmp_path / "file"
    tmp.write_bytes(b"abc")
    source.verify_index(tmp, 3, hashlib.sha1(b"blob 3\0abc").hexdigest())
    with pytest.raises(ValueError):
        source.verify_index(tmp, 3, hashlib.sha1(b"abc").hexdigest())
    handle = io.BytesIO()
    sf.write(handle, np.zeros(28800), 24000, format="WAV")
    item = panel()[0]
    value = handle.getvalue()
    item["audio_sha256"] = hashlib.sha256(value).hexdigest()
    assert source.decode(item, value).shape == (19200,)
    with pytest.raises(ValueError):
        source.decode(item, value + b"1")
    item["duration_seconds"] = 1.3
    with pytest.raises(ValueError):
        source.decode(item, value)
