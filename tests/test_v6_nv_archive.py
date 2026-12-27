import hashlib
import io
import tarfile

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_nv_archive as ar
from scripts.v6_nv_extended import COLUMNS


def pcm(value):
    f = io.BytesIO()
    sf.write(f, np.full(32000, value, np.float32), 16000, format="wav")
    return f.getvalue()


def packed(root, items, number=1):
    path = root / f"part_{number}.tar.gz"
    with tarfile.open(path, "w:gz") as z:
        for key, data in items:
            info = tarfile.TarInfo(key)
            info.size = len(data)
            z.addfile(info, io.BytesIO(data))
    return path, {
        "bytes": path.stat().st_size,
        "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def features(x):
    return (np.full((len(x) // 320, 42), x.mean(), np.float32),)


def key(i, part=1):
    return f"part_{part}/MSP-PODCAST_{i:04}/MSP-PODCAST_{i:04}_1.wav"


def table():
    return np.array(
        [(1, 1, 0, 2.0, [3.0, 2.0, 1.0]), (10, 1, 2, 2.0, [0.0, 0.0, 0.0])],
        dtype=COLUMNS,
    )


def bundle(root, entries):
    path, meta = packed(root, entries)
    return ar.convert(path, meta, table(), root / "out", features, shard_clips=1)


def test_training_and_blind_inputs_are_indexed_without_targets(tmp_path):
    info = bundle(
        tmp_path, [(key(10), pcm(0.5)), (key(2), b"excluded"), (key(1), pcm(0.25))]
    )
    assert info["excluded"] == 1 and info["kept"] == 2
    view = ar.verify(tmp_path / "out", [info], table(), complete=True)
    assert view["rows"].tolist() == [1, 0]
    assert "targets" not in view
    assert [part["ticks"] for part in info["shards"]] == [25, 25]
    tensor = tmp_path / "out" / info["shards"][0]["file"]
    data = np.load(tensor)
    assert data.shape == (25, 4, 42) and data.dtype == np.float16
    assert np.all(data == 0.5)
    tensor.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        ar.verify(tmp_path / "out", [info], table(), complete=True)


def test_reject_duplicate_ids_reused_audio_and_partial_publication(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        bundle(tmp_path, [(key(1), pcm(0.5)), (key(1), pcm(0.25))])
    info = bundle(tmp_path, [(key(1), pcm(0.5)), (key(10), pcm(0.5))])
    with pytest.raises(ValueError, match="Audio crosses"):
        ar.verify(tmp_path / "out", [info], table(), complete=True)
    info = bundle(tmp_path, [(key(10), pcm(0.5))])
    with pytest.raises(ValueError, match="coverage"):
        ar.verify(tmp_path / "out", [info], table(), complete=True)


def test_tar_cannot_escape_the_partition_or_skip_verification(tmp_path):
    with pytest.raises(ValueError, match="path"):
        bundle(tmp_path, [("../" + key(1), pcm(0.5))])
    path, meta = packed(tmp_path, [(key(10), pcm(0.55))])
    with pytest.raises(ValueError, match="checksum"):
        ar.convert(path, meta | {"sha": "d" * 64}, table(), tmp_path / "out", features)
    with pytest.raises(ValueError, match="duration"):
        ar.convert(path, meta, wrong_length(), tmp_path / "out", features)


def wrong_length():
    test = table()
    test["seconds"][1] = 2.2
    return test


def test_audited_durations_remove_whole_recording_before_deduplication(tmp_path):
    records = table()
    records["phase"][1] = 0
    records["show"][1] = 1
    records["part"][1] = 10
    records["seconds"][1] = 2.002
    records = np.append(records, np.array([(2, 1, 0, 2.0, [1, 2, 3])], dtype=COLUMNS))
    part, expected = packed(
        tmp_path,
        [
            (key(1), pcm(0.5)),
            (key(1).replace("_1.wav", "_10.wav"), pcm(0.25)),
            (key(2), pcm(0.5)),
        ],
    )
    folder = tmp_path / "out"
    report = ar.convert(part, expected, records, folder, features, audit_duration=True)
    with pytest.raises(ValueError, match="quarantine"):
        ar.verify(folder, [report], records)
    checked = ar.verify(folder, [report], records, previous=np.empty(0, dtype="V32"))
    assert len(checked["ledger"]) == 3
    assert checked["ledger"]["samples"].tolist() == [32000] * 3
    assert checked["ledger"]["rate"].tolist() == [16000] * 3
    assert checked["keep"].tolist() == [False, False, True]
    assert checked["audit"]["duration_shows"] == [1]
    assert checked["audit"]["duration_rows"] == [1]
    assert checked["audit"]["dropped"] == 2
    assert checked["audit"]["repeated"] == 0


def test_audited_durations_fail_closed_on_undecodable_audio(tmp_path):
    part, meta = packed(tmp_path, [(key(1), b"corrupt")])
    with pytest.raises(sf.LibsndfileError):
        ar.convert(part, meta, table(), tmp_path / "out", features, audit_duration=True)


def test_exact_missing_count_quarantines_the_whole_show_and_nothing_else(tmp_path):
    data = np.r_[table()[[0, 0]], table()[1:]]
    data["part"][1] = 2
    path, meta = packed(tmp_path, [(key(10), pcm(0.25)), (key(1), pcm(0.2))])
    folder = tmp_path / "out"
    info = ar.convert(path, meta, data, folder, features, audit_duration=True)
    previous = np.empty(0, dtype="V32")
    view = ar.verify(folder, [info], data, previous=previous, expected_missing=1)
    assert view["rows"].tolist() == [2, 0]
    assert view["keep"].tolist() == [True, False]
    assert view["audit"]["missing_rows"] == [1]
    assert view["audit"]["missing_shows"] == [1]
    assert view["audit"]["duration_shows"] == []
    for count in (0, 2, -1):
        with pytest.raises(ValueError):
            ar.verify(folder, [info], data, previous=previous, expected_missing=count)
    with pytest.raises(ValueError):
        ar.verify(folder, [info], data, expected_missing=1)
    with pytest.raises(ValueError):
        ar.verify(folder, [info], data, False, previous, expected_missing=1)
    with pytest.raises(ValueError):
        ar.verify(folder, [info, info], data, previous=previous, expected_missing=1)
