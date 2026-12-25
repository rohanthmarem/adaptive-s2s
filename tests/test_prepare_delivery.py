import io
import json
import runpy
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/prepare_delivery.py"))
voice_votes = script["voice_votes"]
prepare = script["prepare"]
fetch = script["fetch"]


def test_only_voice_ratings_contribute_and_ties_survive():
    name = "1001_DFA_ANG_XX"
    row = {"fileName": name, "numResponses": 20, "A": 1, "D": 2, "F": 3, "H": 4, "N": 5, "S": 5}
    observations = [
        {"": "100001", **row},
        {"": "200001", **row, "N": 0, "A": 6},
        {"": "300001", **row, "S": 0, "A": 6},
    ]
    assert voice_votes(observations) == {name: [1, 2, 3, 4, 5, 5]}
    with pytest.raises(ValueError, match="Invalid voice votes"):
        voice_votes([observations[0], observations[0]])
    with pytest.raises(ValueError, match="Invalid voice votes"):
        voice_votes([dict(observations[0], numResponses=19)])


def write_archive(directory, sample_rate=16_000):
    data = io.BytesIO()
    sf.write(data, np.linspace(-0.5, 0.5, 100), sample_rate, format="WAV")
    member = tarfile.TarInfo("data/AudioWAV/1040_ITH_SAD_X.wav")
    member.size = len(data.getvalue())
    archive = directory / "audio.tar.gz"
    with tarfile.open(archive, "w:gz") as files:
        files.addfile(member, io.BytesIO(data.getvalue()))
    return archive, data.getvalue()


def test_join_by_original_filename_keeps_audio_and_listener_votes(tmp_path):
    archive, data = write_archive(tmp_path)
    votes = {"1040_ITH_SAD_XX": [0, 0, 0, 0, 8, 2]}
    manifest = prepare(archive, votes, tmp_path)
    target = tmp_path / "audio" / "1040_ITH_SAD_XX.wav"
    assert json.loads(manifest.read_text()) == {
        "path": str(target),
        "speaker": "1040",
        "sentence": "ITH",
        "votes": [0, 0, 0, 0, 8, 2],
        "acted": "SAD",
    }
    assert target.read_bytes() == data


def test_incomplete_and_invalid_corpus_fails_before_manifest(tmp_path):
    votes = {"1040_ITH_SAD_XX": [0, 0, 0, 0, 8, 2]}
    archive, _ = write_archive(tmp_path)
    with pytest.raises(ValueError, match="Unmatched"):
        prepare(archive, {}, tmp_path)
    with pytest.raises(ValueError, match="Missing audio"):
        prepare(archive, dict(votes, other=[1, 0, 0, 0, 0, 0]), tmp_path)
    archive, _ = write_archive(tmp_path, 8_000)
    with pytest.raises(ValueError, match="mono 16 kHz"):
        prepare(archive, votes, tmp_path)
    assert not (tmp_path / "manifest.jsonl").exists()


def test_cached_sources_must_still_match_the_pinned_digest(tmp_path):
    (tmp_path / "votes.csv").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch(tmp_path, "https://example.com/votes.csv", "0" * 64)
