import importlib
from pathlib import Path

import pytest


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("v6_podcast_fillers")


def eligible(name, target="Words", show="a", **kw):
    return dict(dict(clip_name=f"{name:05d}.wav", podcast_filename=show, confidence="1.0", n_annotators="2",
                     duration="0.3", label_full_vocab=target, clip_split_subset="test", episode_split_subset="test",
                     clip_start_inepisode=str(name * 3)), **kw)


def test_match_before_download_frozen_splits_licenses_and_time(mod):
    rows = [eligible(1, "Uh"), eligible(2), eligible(3, "Um"), eligible(4, "Repetitions"),
            eligible(5, "Words", "b"), eligible(6, "Uh", "b"), eligible(7, "Music")]
    for bad in ({"confidence": ".88"}, {"duration": "0.8"}, {"clip_split_subset": "train"},
                {"episode_split_subset": "validation"}, {"n_annotators": "1"}, {"clip_start_inepisode": "3.1"}):
        assert not mod.select([rows[0], eligible(8, **bad)], {"a": "CC BY 3.0"})
    licenses = {"a": "CC BY 3.0", "b": "CC BY-ND 3.0"}
    result = mod.select(rows, licenses)
    assert result == mod.select(list(reversed(rows)), licenses)
    assert len(result) == 2 and {x[-1] for x in result} == {"Words", "Repetitions"}
    assert {x for row in result for x in row[:2]} == {r["clip_name"] for r in rows[:4]}


def test_archive_members_checked_before_use(mod):
    with pytest.raises(ValueError):
        mod.members(b"z" * 64)
    with pytest.raises(ValueError):
        mod.unpack(b"z" * 128, "00000.wav", 3)


def test_pinned_wav_rejects_changed_bytes_and_wrong_name(mod):
    name = "00001.wav"
    path = (mod.PREFIX + name).encode()
    raw = b"x" * 32088
    crc = mod.binascii.crc32(raw)
    compressed = mod.zlib.compress(raw)[2:-4]
    header = mod.struct.pack("<I5H3I2H", 0x04034B50, 20, 0, 8, 0, 0, crc, len(compressed), len(raw), len(path), 32)
    member = header + path + bytes(32) + compressed
    assert mod.unpack(member, name, crc) == raw
    for blob, key in ((member, "00000.wav"), (member[:-1], name), (member + b"a", name)):
        with pytest.raises(ValueError):
            mod.unpack(blob, key, crc)
    with pytest.raises(ValueError):
        mod.unpack(member, name, crc - 1)


def test_remove_nearby_music_or_already_selected_window(mod):
    rows = [eligible(1, "Uh"), eligible(2), eligible(3, "Music", clip_start_inepisode="5.2")]
    assert mod.select(rows, {"a": "CC BY 3.0"}) == []
