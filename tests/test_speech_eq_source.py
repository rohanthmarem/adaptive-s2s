import copy
import hashlib
import io

import numpy as np
import pytest
import soundfile as sf

from scripts import speech_eq_data as data
from scripts import speech_eq_source as source


def scenario():
    turns = [
        {
            "sentence_number": n,
            "speaker": "speaker1" if n % 2 else "speaker2",
            "has_high_low_options": n in (4, 6),
            "audio_high": bytes([n]),
            "audio_low": bytes([n + 9]) if n in (4, 6) else None,
        }
        for n in range(1, 7)
    ]
    return {
        "conversation": turns,
        "dataset_id": "id",
        "scenario_context": "setting",
        "scenario_description": "description",
        "speaker2_voice": "voice",
        "eq_scale": "scale",
    }


def swap(turn):
    turn["audio_high"], turn["audio_low"] = turn["audio_low"], turn["audio_high"]


def test_swapping_authored_label_never_changes_evaluator_input():
    first = scenario()
    raw, record, key = data.separate(first)
    flipped = copy.deepcopy(first)
    for t in flipped["conversation"]:
        if t["sentence_number"] in (4, 6):
            swap(t)
    left, info, inverse = data.separate(flipped)
    assert key == [1 - x for x in inverse]
    assert raw == left and info == record
    assert [raw[i] for i in (0, 1, 2, 5)] == [bytes([i]) for i in (1, 2, 3, 5)]
    assert raw[3 + key[0]] == bytes([4])
    assert raw[6 + key[1]] == bytes([6])
    assert record["clips"] == [hashlib.sha256(r).hexdigest() for r in raw]
    assert set(record) == {"id", "clips", "voice", "scale", "scenario", "context"}
    assert len(raw) == 8


@pytest.mark.parametrize(
    "mutation", ["missing", "speaker", "number", "extra", "identical", "options"]
)
def test_malformed_dialogue_never_survives(mutation):
    row = scenario()
    t = row["conversation"]
    if mutation == "missing":
        t[5]["audio_low"] = None
    if mutation == "identical":
        t[3]["audio_low"] = t[3]["audio_high"]
    if mutation == "speaker":
        t[5]["speaker"] = "speaker1"
    if mutation == "number":
        t[3]["sentence_number"] = 6
    if mutation == "extra":
        t[4]["audio_low"] = b"noise"
    if mutation == "options":
        t[5]["has_high_low_options"] = False
    with pytest.raises(ValueError):
        data.separate(row)


def test_validate_all_pinned_source_shards(monkeypatch, tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"source")
    monkeypatch.setattr(source, "ROOT", tmp_path)
    monkeypatch.setattr(
        source,
        "SPEC",
        {
            "files": [
                {
                    "path": "x",
                    "bytes": 6,
                    "sha256": hashlib.sha256(b"source").hexdigest(),
                }
            ]
        },
    )
    assert list(source.shards()) == [path]
    path.write_bytes(b"sealed")
    with pytest.raises(ValueError):
        list(source.shards())


def test_measured_duration_and_loudness_exclude_alignment_padding():
    buf = io.BytesIO()
    rate = 16000
    n = rate // 2 + 1
    sf.write(
        buf,
        0.25 * np.sin(2 * np.pi * 200 * np.arange(n) / rate),
        rate,
        format="WAV",
        subtype="FLOAT",
    )
    frames, stats = data.acoustics(buf.getvalue())
    assert frames.shape == (28, 42)
    assert frames.dtype == np.float16
    assert stats[0] == pytest.approx(n / rate)
    assert stats[1] == pytest.approx(20 * np.log10(0.25 / np.sqrt(2)), abs=0.002)
    assert 0 <= stats[2] < 0.15
    assert stats[3] == len(buf.getvalue())


def test_shard_reuse_checks_inputs_order_and_saved_arrays(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "FEATURES", tmp_path)
    monkeypatch.setattr(
        data,
        "acoustics",
        lambda _: (np.zeros((12, 42), np.float16), [0.24, -10.0, 3.0, 50]),
    )
    items = [data.separate(scenario() | {"dataset_id": str(i)}) for i in range(3)]
    receipt = data.store_group(1, items, {"source": "pinned"})
    assert receipt["clips"] == 24 and receipt["ticks"] == 72
    monkeypatch.setattr(data, "acoustics", None)
    assert data.store_group(1, items, {"source": "pinned"}) == receipt
    with pytest.raises(ValueError):
        data.store_group(1, items[::-1], {"source": "pinned"})
    with pytest.raises(ValueError):
        data.store_group(1, items, {"source": "changed"})
    (tmp_path / receipt["name"]).write_bytes(b"partial")
    with pytest.raises(ValueError):
        data.store_group(1, items, {"source": "pinned"})


def test_dialogue_lock_preserves_key_separation_and_group_order(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(data, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(data, "INDEX", tmp_path / "index.json")
    monkeypatch.setattr(data, "KEY", tmp_path / "target.json")
    monkeypatch.setattr(
        data,
        "acoustics",
        lambda _: (np.zeros((4, 42), np.float16), [0.08, -20.0, 0.0, 50]),
    )
    monkeypatch.setattr(source, "shards", lambda: [None])
    monkeypatch.setitem(source.SPEC, "dialogues", 17)
    monkeypatch.setitem(source.SPEC, "eq_subscales", 1)
    monkeypatch.setitem(source.SPEC, "per_subscale", 17)
    inputs = [data.separate(scenario() | {"dataset_id": str(i)}) for i in range(17)]
    monkeypatch.setattr(data, "read_input", lambda _: iter(inputs))
    data.extract(0)
    assert not data.INDEX.exists()
    data.extract(100)
    locked = data.index()
    assert [p["clips"] for p in locked["shards"]] == [128, 8]
    assert json.loads(data.KEY.read_bytes()) == [key for _, _, key in inputs]
    data.KEY.unlink()
    assert locked == data.index()
    locked["recordings"].reverse()
    data.INDEX.write_text(json.dumps(locked))
    with pytest.raises(ValueError):
        data.index()
