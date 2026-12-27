import hashlib
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import v6_language_data as data


def test_urdu_uses_persistent_speaker_key_and_checks_both_labels():
    assert data.urdu("folder/Sad/SM6_F4_S0100.wav") == ("SM6", 3)
    assert data.urdu("folder/Happy/SM6_F1_H9.wav") == ("SM6", 1)
    assert data.urdu("folder/Neutral/SF6_F01_N01.wav") == ("SF6", 2)
    with pytest.raises(ValueError):
        data.urdu("folder/Angry/SM6_F4_S0100.wav")


def test_emodb_labels_are_joined_by_file_and_never_unpickled(tmp_path):
    path = tmp_path / "e.zip"
    with ZipFile(path, "w") as z:
        z.writestr("emodb/db.files.csv", "file,speaker\nwav/a.wav,3\nwav/b.wav,8\n")
        z.writestr(
            "emodb/db.emotion.csv", "file,emotion\nwav/b.wav,fear\nwav/a.wav,sadness\n"
        )
        z.writestr("emodb/db.emotion.pkl", b"unused")
    with ZipFile(path) as z:
        assert data.emodb(z) == {
            "emodb/wav/a.wav": ("3", 3),
            "emodb/wav/b.wav": ("8", 6),
        }


@pytest.mark.parametrize("stage", ["speaker", "clip"])
def test_every_fold_has_distinct_partitions_and_exact_coverage(stage):
    groups = np.repeat(np.arange(29), np.arange(29) + 1)
    folds = list(data.folds(groups, 123, stage))
    assert len(folds) == 10
    for i, (tr, dv, te) in enumerate(folds):
        assert np.array_equal(
            np.sort(np.concatenate([tr, dv, te])), np.arange(len(groups))
        )
        assert np.array_equal(dv, folds[(i + 1) % 10][2])
        if stage == "speaker":
            assert not set(groups[tr]) & set(groups[dv])
            assert not set(groups[te]) & (set(groups[tr]) | set(groups[dv]))
    assert sorted(np.concatenate([f[2] for f in folds])) == list(range(len(groups)))


def test_clip_split_matches_ravdess_order():
    blocks = np.array_split(np.random.default_rng(162).permutation(535), 10)
    train, dev, test = next(data.folds(np.arange(535), 162, "clip"))
    assert np.array_equal(train, np.concatenate(blocks[2:]))
    assert np.array_equal(dev, blocks[1])
    assert np.array_equal(test, blocks[0])


def test_bad_source_fails_before_opening_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    path = tmp_path / "urdu.zip"
    path.write_bytes(b"not data")
    with pytest.raises(ValueError, match="archive"):
        data.read("urdu")


def test_frozen_manifest_binds_order_and_clip_content():
    entries = [("first", "s1", 2), ("second", "s1", 3)]
    assert data.identity(entries) != data.identity(entries[::-1])
    assert data.identity(entries) != data.identity([("other", "s1", 2), entries[-1]])
    assert len(data.identity(entries)) == hashlib.sha256().digest_size * 2
