import io
import tarfile
import wave

import pytest

from scripts.v6_libri_data import aggregate, collect, partitions

NAME = "40_12345_000001_000000"


def response(y):
    return {"stem": NAME, "words": [["one", 0., .2], ["two", .25, .45]], "score": y}


def test_each_worker_gets_one_vote_including_repeats():
    table, votes = aggregate({"a": {"annotations": [response([1, 1]), response([1, 0])]},
                              "b": {"annotations": [response([0, 0])]}})
    assert votes == 3 and table[NAME]["listeners"] == 2
    assert table[NAME]["target"] == [.5, .25]


def test_each_turn_requires_a_single_alignment_and_one_partition():
    left, right = response([1, 0]), response([0, 1])
    right["words"][0][2] = .19
    with pytest.raises(ValueError):
        aggregate({"a": {"annotations": [left, right]}})
    with pytest.raises(ValueError):
        aggregate({"a": {"annotations": [response([0])]}})
    with pytest.raises(ValueError):
        partitions({NAME}, {"train": [NAME], "test": [NAME]})
    with pytest.raises(ValueError):
        partitions({NAME}, {"train": []})


def test_archive_extracts_only_canonical_members(tmp_path):
    raw = io.BytesIO()
    with wave.open(raw, "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        out.writeframes(bytes(24000))
    archive = tmp_path / "input.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for member in ("../ignored", f"LibriTTS/train-clean-100/40/12345/{NAME}.wav"):
            info = tarfile.TarInfo(member)
            info.size = len(raw.getvalue())
            tar.addfile(info, io.BytesIO(raw.getvalue()))
    records = collect(archive, {NAME}, tmp_path / "audio")
    assert records[NAME]["samples"] == 12000
    assert not (tmp_path / "ignored").exists()
    assert (tmp_path / "audio" / (NAME + ".wav")).read_bytes() == raw.getvalue()
    with pytest.raises(ValueError):
        collect(archive, {"40_12345_000007_000000"}, tmp_path / "missing")
