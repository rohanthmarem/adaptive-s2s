import hashlib

import numpy as np
import pytest

from scripts import v6_synthetic_voice_data as data


def sha(n):
    return hashlib.sha256(bytes([n])).hexdigest()


def table():
    rows = [
        {
            "utterance_id": str(i // 2),
            "split": "train" if i < 8 else "test",
            "audio_sha256": sha(i),
            "sample_rate": 24000,
            "duration_seconds": (i + 1.125) * 0.08,
            "teacher_response": "unused",
            "delivery": "unused",
        }
        for i in (6, 0, 7, 5, 8, 1, 2, 9, 3, 4)
    ]
    pairs = []
    for i in (0, 2):
        pairs.append(
            sorted(
                (r for r in rows if r["utterance_id"] == str(i)), key=lambda r: r["audio_sha256"]
            )
        )
    return rows, {"pairs": 2, "positions": [0, 2], "order": data.feats.order(pairs)}


def selected():
    rows, metadata = table()
    return data.index(rows, "train", metadata, 4)


def test_training_uses_only_physical_positions_in_prior_order():
    desc = selected()
    assert list(desc) == sorted((sha(0), sha(1))) + sorted((sha(4), sha(5)))
    assert all(set(d) == {"sample_rate", "duration_seconds", "audio_sha256"} for d in desc.values())


def test_delivery_and_text_cannot_reach_the_extractor():
    rows, meta = table()
    projection = [
        {k: v for k, v in r.items() if k not in {"delivery", "teacher_response"}} for r in rows
    ]
    assert data.index(projection[::-1], "train", meta, 4) == selected()


@pytest.mark.parametrize(
    "change", ["removed", "duplicate", "split", "order", "rate", "time", "sha", "key"]
)
def test_broken_audio_index_rejected(change):
    rows, meta = table()
    if change == "order":
        meta["positions"] = [1, 2]
    elif change == "removed":
        rows.pop(1)
    elif change == "duplicate":
        rows[1]["audio_sha256"] = rows[2]["audio_sha256"]
    else:
        k, v = {
            "split": ("split", "test"),
            "rate": ("sample_rate", 16000),
            "time": ("duration_seconds", float("nan")),
            "sha": ("audio_sha256", "A"),
            "key": ("utterance_id", "1"),
        }[change]
        rows[1][k] = v
    with pytest.raises(ValueError):
        data.index(rows, "train", meta, 4)


def stream():
    return [(sha(i), bytes([i])) for i in (0, 3, 5, 4, 7, 1)]


def decode(d, blob):
    n = blob[0]
    assert sha(n) == d["audio_sha256"]
    return np.full(1280 * (n + 1) + 200, n, np.float32)


def release():
    desc = selected()
    ticks = np.array([round(d["duration_seconds"] / 0.08) for d in desc.values()], np.int32)
    return desc, ticks


def test_stream_tracks_out_of_order_rows_and_discards_only_partial_ticks():
    desc, ticks = release()
    blocks = list(data.packets(desc, ticks, stream(), 2, decode))
    assert len(blocks) == 2
    indices = np.concatenate([b["indices"] for b in blocks])
    assert indices.tolist() == [list(desc).index(sha(i)) for i in (0, 5, 4, 1)]
    for block in blocks:
        waves = data.verify(block, ticks, 2)
        assert [len(w) for w in waves] == list(ticks[block["indices"]] * 1280)
        for w, j in zip(waves, block["indices"], strict=True):
            assert w.dtype == np.float32 and np.all(w == ticks[j] - 1)
        assert set(block) == {"indices", "wave", "ticks"}


def test_partial_last_group_is_serialized():
    desc, ticks = release()
    assert [len(b["ticks"]) for b in data.packets(desc, ticks, stream(), 3, decode)] == [3, 1]


@pytest.mark.parametrize(
    "mutate",
    [
        "missing",
        "extra",
        "not_selected_twice",
        "wrong_floor",
        "corrupt",
        "precision",
        "negative",
        "zero",
        "blank",
    ],
)
def test_stream_rejects_changes(mutate):
    desc, ticks = release()
    rows = stream()
    read = decode
    if mutate == "missing":
        rows.pop()
    elif mutate == "extra":
        rows.append(rows[0])
    elif mutate == "not_selected_twice":
        rows.append(rows[1])
    elif mutate == "wrong_floor":
        ticks[0] += 1
    elif mutate == "negative":
        ticks[1] = -1
    elif mutate == "zero":
        ticks[1] = 0
    elif mutate == "blank":
        rows[0] = (rows[0][0], b"")
    elif mutate == "precision":

        def read(d, x):
            return decode(d, x).astype(np.float64)
    elif mutate == "corrupt":

        def read(d, x):
            wave = decode(d, x)
            wave[0] = float("nan")
            return wave

    with pytest.raises(ValueError):
        list(data.packets(desc, ticks, rows, 2, read))


@pytest.mark.parametrize(
    "change", ["dtype", "neg", "repeated", "rows", "ticks", "wave", "extra", "nan"]
)
def test_archive_rechecked_after_reload(change):
    desc, ticks = release()
    block = next(data.packets(desc, ticks, stream(), 2, decode))
    if change == "dtype":
        block["indices"] = block["indices"].astype(np.float32)
    if change == "neg":
        block["indices"][0] = -1
    if change == "repeated":
        block["indices"][0] = block["indices"][1]
    if change == "rows":
        block["indices"][0] = len(ticks)
    if change == "ticks":
        block["ticks"][0] += 1
    if change == "wave":
        block["wave"] = block["wave"][1:]
    if change == "extra":
        block["labels"] = np.zeros(2)
    if change == "nan":
        block["wave"][-1] = np.nan
    with pytest.raises(ValueError):
        data.verify(block, ticks, 2)


def test_reopened_recordings_have_the_same_sample_order(tmp_path):
    desc, ticks = release()
    value = next(data.packets(desc, ticks, stream(), 2, decode))
    target = tmp_path / "sample.npz"
    marker = {"part": "train", "block": 3}
    ids, n, waves = data.recover(target, marker, ticks, 2, value)
    for got, want in zip(data.recover(target, marker, ticks, 2)[:2], (ids, n), strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.concatenate(waves), value["wave"])
    with pytest.raises(ValueError, match="Mismatched"):
        data.recover(target, marker | {"part": "test"}, ticks, 2)
    with pytest.raises(ValueError, match="change"):
        data.recover(target, marker, ticks, 2, value | {"wave": value["wave"] + 1})
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        data.recover(target, marker, ticks, 2)


def test_no_target_audio_before_fit(monkeypatch):
    calls = []

    def check(path):
        calls.append(path)
        raise ValueError("Missing lock")

    monkeypatch.setattr(data.ps, "committed", check)
    with pytest.raises(ValueError, match="Missing lock"):
        data.fingerprint("test")
    assert calls == [data.receipt("fit")]


def test_reject_recording_alias(tmp_path):
    p = tmp_path / "part.npz"
    p.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="link"):
        data.check_path(p)
