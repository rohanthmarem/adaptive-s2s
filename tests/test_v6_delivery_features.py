import hashlib

import numpy as np
import pytest

from scripts import v6_delivery_features as feats


def groups():
    return [
        [
            {
                "audio_sha256": hashlib.sha256(str(2 * i + j).encode()).hexdigest(),
                "split": "train",
                "delivery": "never pass",
                "text": "never pass",
                "duration_seconds": 0.16,
                "sample_rate": 24000,
            }
            for j in range(2)
        ]
        for i in range(4)
    ]


def test_no_crossovers_and_no_filling_missing_partners():
    pairs = groups()
    hashes = [a["audio_sha256"] for pair in pairs for a in pair]
    selected, left = feats.retain(pairs, hashes[3:] + hashes[:1], "train")
    assert selected == pairs[2:]
    assert left == 2
    for part in ("validation", "test"):
        with pytest.raises(ValueError):
            feats.retain(pairs, hashes[1:], part)
    for bad in (hashes + hashes[:1], hashes + ["not in roster"], hashes[:1]):
        with pytest.raises(ValueError):
            feats.retain(pairs, bad, "train")


def test_wave_lookup_is_one_to_one_labels_are_not_features_and_tail_is_discarded():
    records = groups()[0]
    bank = {x["audio_sha256"]: x for x in records}
    seen = []

    def decode(descriptor, blob):
        assert set(descriptor) == {"duration_seconds", "sample_rate", "audio_sha256"}
        seen.append(descriptor["audio_sha256"])
        return np.arange(2560 + 350, dtype=np.float32)

    def frame(x):
        np.testing.assert_array_equal(x, np.arange(2560, dtype=np.float32))
        return np.zeros((8, 42), dtype=np.float32), None, None

    first = records[0]["audio_sha256"]
    second = records[1]["audio_sha256"]
    samples = [(second, b"b"), (first, b"a")]
    output = feats.measure(bank, samples, decode, frame)
    assert list(output) == seen == [second, first]
    for invalid in (samples + samples[:1], samples + [("unknown", b"bad")]):
        with pytest.raises(ValueError):
            feats.measure(bank, invalid, decode, frame)
    for shape in [(8, 41), (12, 42)]:
        with pytest.raises(ValueError):
            feats.measure(
                bank, samples, decode, lambda _, shape=shape: (np.zeros(shape, dtype=np.float32),)
            )
    with pytest.raises(ValueError):
        feats.measure(
            bank, samples, decode, lambda _: (np.full((8, 42), np.nan, dtype=np.float32),)
        )


def test_storage_retains_pair_order_and_excludes_index_strings(tmp_path):
    roster = groups()
    hashes = [r["audio_sha256"] for pair in roster for r in pair]
    features = {
        h: np.full((4 * (j + 1), 42), j, dtype=np.float32)
        for j, h in reversed(list(enumerate(hashes)))
    }
    path = tmp_path / "bank.npz"
    meta = feats.store(path, roster, features, 0)
    raw = feats.load_raw(path, meta)
    assert set(raw) == {"frames", "ticks"}
    assert raw["ticks"].tolist() == list(range(1, 9))
    assert meta["ticks"] == 36 and meta["pairs"] == 4
    assert feats.align(roster, meta) == roster
    with pytest.raises(ValueError):
        feats.align(roster[::-1], meta)
    with pytest.raises(ValueError):
        feats.load_raw(path, meta | {"pairs": 1})
    with pytest.raises(ValueError):
        feats.load_raw(path, meta | {"sha256": "a" * 64})
    np.testing.assert_array_equal(raw["frames"], np.concatenate([features[h] for h in hashes]))


def test_held_feature_access_requires_both_locks(monkeypatch):
    called = []

    def require(key):
        called.append(key)
        if key == "tables":
            raise FileNotFoundError
        return {}

    monkeypatch.setattr(feats.data, "read", require)
    with pytest.raises(FileNotFoundError):
        feats.extract("test")
    assert called == ["probes", "tables"]
