import numpy as np
import pytest

from adaptive_s2s.intonation_codes import IntonationCodec
from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_intonation as data


def fixture():
    rng = np.random.default_rng(774)
    table = ProductVocabulary(
        np.zeros(320, np.float32),
        np.ones(320, np.float32),
        rng.permutation(320),
        rng.normal(size=(8, 128, 40)).astype(np.float32),
    )
    codec = IntonationCodec(table)
    keys = np.array(["a", "b"])
    frames = np.zeros((16, 42), "f")
    frames[:, 36] = 1
    frames[:, 33] = np.arange(16) / 20
    rows = {"frames": frames, "lengths": np.array([4, 12]), "keys": keys}
    features = rng.standard_normal((2, 8, 320)).astype("f")
    return codec, rows, features


def test_round_trip_via_wire_and_decoded_ablations():
    codec, rows, x = fixture()
    record = data.capture(codec, rows, x)
    assert set(record) == {"keys", "pq", "mix"}
    keys = record["keys"]
    decoded = {
        name: data.decode(record, keys, codec, name) for name in ("mix", "hidden", "pitch", "pq")
    }
    np.testing.assert_array_equal(decoded["hidden"] + decoded["pitch"], decoded["mix"])
    assert not decoded["hidden"][:, :, 160:].any()
    assert not decoded["pitch"][:, :, :160].any()
    assert decoded["mix"].shape == (2, 8, 320)
    np.testing.assert_array_equal(
        decoded["pq"], codec.learned.table.decode(codec.learned.table.encode(x))
    )
    for key in ("pq", "mix"):
        assert record[key].dtype == np.uint8 and record[key].shape == (2, 64)
    assert not np.array_equal(record["mix"], record["pq"])
    np.testing.assert_array_equal(
        codec.unpack(record["mix"][0].tobytes())[:, 4:], data.curves(rows["frames"][:4])
    )


def test_packet_mismatch_or_mixed_order_is_rejected():
    codec, rows, x = fixture()
    record = data.capture(codec, rows, x)
    with pytest.raises(ValueError):
        data.decode(record, record["keys"][::-1], codec, "mix")
    with pytest.raises(ValueError):
        data.decode(record, record["keys"], codec, "unregistered")
    with pytest.raises(ValueError):
        data.decode(record | {"mix": record["pq"]}, record["keys"], codec, "mix")
    with pytest.raises(ValueError):
        data.decode(record | {"labels": np.array([2, 4])}, record["keys"], codec, "pq")
    with pytest.raises(ValueError):
        data.decode(record | {"mix": record["mix"][::-1]}, record["keys"], codec, "mix")
    for item in (
        {"lengths": [4, 8]},
        {"lengths": [0, 16]},
        {"lengths": [3, 13]},
        {"frames": rows["frames"][:-1]},
    ):
        with pytest.raises(ValueError):
            data.capture(codec, rows | item, x)


def test_reader_direction_for_all_materialized_tensors():
    for reader in data.ps.SPEAKERS:
        assert data.source(reader, "test") == data.ps.other(reader)
        for part in ("train", "dev"):
            assert data.source(reader, part) == reader
    with pytest.raises(ValueError):
        data.source("missing", "train")


def test_splice_at_packet_boundary_and_equal_width_masks():
    codec, rows, x = fixture()
    record = data.capture(codec, rows, x)
    damaged = record["mix"].copy()
    damaged[0, 10] ^= 16
    with pytest.raises(ValueError):
        data.decode(record | {"mix": damaged}, record["keys"], codec, "pitch")
    with pytest.raises(ValueError):
        data.decode(record | {"mix": record["mix"][:, :63]}, record["keys"], codec, "pq")
    no_pitch = rows["frames"].copy()
    no_pitch[:, 36] = -1
    row = data.capture(codec, rows | {"frames": no_pitch}, x)
    np.testing.assert_array_equal(record["pq"], row["pq"])
    assert not data.decode(row, record["keys"], codec, "pitch").any()
    np.testing.assert_array_equal(
        data.decode(row, record["keys"], codec, "mix"),
        data.decode(record, record["keys"], codec, "hidden"),
    )


@pytest.mark.parametrize("width", [320, 384, 768])
def test_compatibility_at_every_encoder_size(width):
    rng = np.random.default_rng(1042)
    source = ProductVocabulary(
        rng.normal(size=width),
        rng.uniform(0.4, 1.3, size=width),
        rng.permutation(width),
        rng.normal(size=(8, 128, width // 8)),
    )
    codec = IntonationCodec(source)
    waves = np.linspace(-1.0, 1.0, 112 * 42, dtype=np.float32).reshape(112, 42)
    encoded = codec.encode(rng.normal(size=(28, width)), waves)
    decoded = codec.table.decode(codec.unpack(encoded))
    assert len(encoded) == 64 and decoded.shape == (8, width)
    assert np.isfinite(decoded).all()
