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


@pytest.mark.parametrize("prefix", ["", "./"])
def test_archive_extracts_only_canonical_members(tmp_path, prefix):
    raw = io.BytesIO()
    with wave.open(raw, "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        out.writeframes(bytes(24000))
    archive = tmp_path / "input.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for member in ("../ignored", f"{prefix}LibriTTS/train-clean-100/40/12345/{NAME}.wav"):
            info = tarfile.TarInfo(member)
            info.size = len(raw.getvalue())
            tar.addfile(info, io.BytesIO(raw.getvalue()))
    records = collect(archive, {NAME}, tmp_path / "audio")
    assert records[NAME]["samples"] == 12000
    assert not (tmp_path / "ignored").exists()
    assert (tmp_path / "audio" / (NAME + ".wav")).read_bytes() == raw.getvalue()
    with pytest.raises(ValueError):
        collect(archive, {"40_12345_000007_000000"}, tmp_path / "missing")


def test_feature_extraction_does_not_consume_listener_targets():
    import numpy as np

    from scripts.v6_libri_features import pool

    states = np.arange(5 * 3, dtype=np.float32).reshape(5, 3)
    words = [["it", 0., .08], ["does", .1, .16]]
    measured = pool("unit232", words, states)
    np.testing.assert_equal(measured["unit232"][:, :3], states[2:4])
    np.testing.assert_equal(pool("v5", words, states)["v5"][:, :3], states[:2])
    np.testing.assert_equal(pool("raw", words, np.ones((20, 42), dtype="f"))["duration"].shape, (2, 6))
    assert len(pool("unit232", [["last", .32, .4]], states)["unit232"]) == 1


def test_feature_files_cannot_be_reordered_or_changed(tmp_path):
    import numpy as np

    from scripts.v6_libri_features import cached, save

    path = tmp_path / "test.npz"
    meta = {"identity": "0123", "names": ["a", "b"]}
    save(path, meta, {"x": np.arange(4)})
    assert cached(path, meta)
    assert not cached(path, {**meta, "names": ["b", "a"]})
    path.write_bytes(b"abc")
    assert not cached(path, meta)
