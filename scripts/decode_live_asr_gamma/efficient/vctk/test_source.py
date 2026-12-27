from __future__ import annotations

import io
import struct
import zlib
from collections import Counter

import numpy as np
import pytest
from decode_live_asr_gamma.efficient.vctk import cohort, prepare, source


def test_range_response_must_be_exact():
    valid = {"Content-Range": "bytes 12-15/40", "Content-Length": "4"}
    source.validate_range(206, valid, 12, 4, 40)
    for status, override in (
        (200, {}), (302, {}), (206, {"Content-Range": "bytes 10-13/40"}),
        (206, {"Content-Range": "bytes 12-15/41"}), (206, {"Content-Length": "5"}),
        (206, {"Content-Encoding": "gzip"}),
    ):
        with pytest.raises(ValueError):
            source.validate_range(status, valid | override, 12, 4, 40)
    with pytest.raises(ValueError):
        source.validate_range(206, {"Content-Range": "bytes 0-3/4"}, 0, 4, 4)


def test_nothing_fetched_over_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "PRIVATE", tmp_path)
    monkeypatch.setattr(source, "RAW", tmp_path / "raw")
    client = source.CSTR.__new__(source.CSTR)
    client.reserved = source.SOURCE["payload_limit"] - 1
    with pytest.raises(SystemExit, match="payload"):
        client.get("metadata", "forbidden", 2)


def test_directory_span_and_validation():
    offset, length = 11_000_000_000, 20_000_000
    directory = struct.pack("<4sQ2H2I4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, 130000, 130000, length, offset)
    locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, offset + length, 1)
    tail = directory + locator + b"PK\x05\x06" + bytes(18)
    assert source.directory_span(tail, offset + length + len(tail)) == (offset, length, 130000)
    tagged = tail[:-2] + struct.pack("<H", 58) + bytes(58)
    assert source.directory_span(tagged, offset + length + len(tagged)) == (offset, length, 130000)
    with pytest.raises(ValueError):
        source.directory_span(tagged[:-1], offset + length + len(tagged) - 1)
    with pytest.raises(ValueError):
        source.directory_span(tail, offset + length + len(tail) + 1)


def test_only_paired_request_members_are_considered():
    assert source.candidate("VCTK-Corpus-0.92/txt/p230/p230_001.txt") == "p230_001.txt"
    assert source.candidate("wav48_silence_trimmed/p230/p230_002_mic1.flac") == "p230_002_mic1.flac"
    for path in (
        "../speaker-info.txt", "txt/p225/p225_001.txt", "txt/p280/p280_001.txt", "txt/p315/p315_002.txt",
        "wav48_silence_trimmed/p230/p230_002_mic2.flac", "txt/p230/p231_002.txt", "txt/p230/p230_003.txt",
    ):
        assert source.candidate(path) is None


@pytest.mark.parametrize("method", [0, 8])
def test_central_location_crc_and_bounded_inflate(tmp_path, monkeypatch, method):
    name = b"txt/p230/p230_001.txt"
    body = b"abc" * 20
    data = zlib.compress(body, wbits=-15) if method else body
    extra = struct.pack("<HHQ", 1, 8, 9_000_000_000)
    common = (0, 0, method, 0, 0, zlib.crc32(body), len(data), len(body), len(name))
    record = source.CENTRAL.pack(
        b"PK\x01\x02", 0, *common, len(extra), 0, 0, 0, 0, 0xFFFFFFFF
    ) + name + extra
    entry = source.entries(io.BytesIO(record), 1)["p230_001.txt"]
    assert entry["start"] == 9_000_000_000
    monkeypatch.setattr(source, "RAW", tmp_path)
    local = source.LOCAL.pack(b"PK\x03\x04", *common, 0) + name + data + bytes(96)
    path = source.member_path(entry)
    path.write_bytes(local)
    entry["range_sha256"] = source.sha(local)
    assert cohort.inflate(entry) == body
    with pytest.raises(ValueError, match="CRC32"):
        cohort.inflate(entry | {"crc32": 0})
    with pytest.raises(ValueError):
        cohort.inflate(entry | {"size": 5})
    with pytest.raises(ValueError, match="Changed"):
        cohort.inflate(entry | {"range_sha256": "bad"})
    with pytest.raises(ValueError, match="duplicate"):
        source.entries(io.BytesIO(record + record), 2)


def test_pairs_excluded_when_missing_member_or_known_example():
    meta = b"ID age gender accent\np225 21 F English\np234 26 M English\np235 22 F Irish\np238 23 F Unknown\n"
    keys = {
        f"p{s}_{i}{ext}" for s in (225, 234, 235, 238) for i in ("001", "002") for ext in (".txt", "_mic1.flac")
    }
    keys.remove("p235_002.txt")
    assert cohort.inventory(meta, keys) == {"p234": "English"}


def test_stratification_order_and_channel_balance():
    labels = {f"p{x:03}": "abcd"[x % 4] for x in range(92)}
    drawn = cohort.draw(labels)
    assert cohort.draw(dict(reversed(list(labels.items())))) == drawn
    assert len(drawn) == 128
    assert Counter(row["accent"] for row in drawn) == {c: 32 for c in "abcd"}
    assert set(Counter((r["accent"], r["block"], r["kind"], r["channel"]) for r in drawn).values()) == {4}
    with pytest.raises(ValueError):
        cohort.draw({k: v for k, v in labels.items() if v != "d"})
    with pytest.raises(ValueError):
        cohort.validate_order(drawn[:-1] + [drawn[0]])


def test_repeat_source_is_rejected_even_after_different_channel_processing():
    rows = cohort.draw({f"p{x:03}": "abcd"[x % 4] for x in range(64)})
    for row in rows:
        kind = row["kind"]
        row.update(
            pcm=row["id"], flac=row["id"], source_pcm=row["id"], start=0, stop=2561,
            samples_48k=2, target=source.COHORT["targets_sha256"][kind], ref=source.COHORT["words"][kind],
        )
    cohort.validate(rows)
    rows[-1]["source_pcm"] = rows[0]["source_pcm"]
    with pytest.raises(ValueError, match="Repeated recording"):
        cohort.validate(rows)


@pytest.mark.parametrize("n", [4800, 4801, 4802, 4803, 4804, 4805])
def test_channel_conversion_does_not_shift_endpoints(n):
    samples = np.rint(12000 * np.sin(2 * np.pi * np.arange(n) / 107)).astype("<i2")
    clean = cohort.convert(samples, "clean")
    band = cohort.convert(samples, "ulaw8")
    assert clean != band
    for audio in (clean, band):
        assert len(audio) == 2 * ((n + 2) // 3 + 2560)
        assert audio[-5120:] == bytes(5120)


@pytest.mark.parametrize("index,value,reason", [
    (0, 9.49, "memory"), (1, 799.9, "memory"), (2, 2, "pressure"), (3, 380, "peak"),
    (4, 8.01, "growth"), (5, 1, "swapout"), (6, False, "growth"), (7, 2.99, "deadline"),
])
def test_guard_fails_closed(index, value, reason):
    values = [9.5, 800, 1, 379, 8, 0, True, 10]
    assert prepare.check(*values) is None
    values[index] = value
    assert prepare.check(*values) == reason
