import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mine_archive_movies as movies


def test_bounded_parallel_decode_and_cache(tmp_path, monkeypatch):
    films = [{"id": str(i)} for i in range(5)]
    monkeypatch.setattr(movies, "PD_FILMS", films)
    raw = tmp_path / "raw"
    raw.mkdir()
    for film in films:
        (raw / f"{film['id']}.mp3").write_bytes(bytes(1_000_001))
    calls = []
    executor = movies.ThreadPoolExecutor

    def pool(max_workers):
        assert max_workers == 3
        return executor(max_workers=max_workers)

    def run(cmd, check):
        assert check and cmd[:4] == ["nice", "-n", "10", "ffmpeg"]
        assert "-nostdin" in cmd
        assert cmd[cmd.index("-filter_threads") + 1] == "2"
        index = cmd.index("-i")
        assert cmd[index - 2 : index] == ["-threads", "2"]
        assert cmd[-3:-1] == ["-threads", "2"]
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(bytes(1_000_001))

    monkeypatch.setattr(movies, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(movies.subprocess, "run", run)
    expected = [raw / f"{film['id']}_16k.wav" for film in films]
    assert movies._decode_films(tmp_path) == expected
    assert movies._decode_films(tmp_path) == expected
    assert len(calls) == len(films)


def test_interrupted_decode_does_not_poison_cache(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "test.mp3").write_bytes(bytes(1_000_001))

    def fail(cmd, check):
        Path(cmd[-1]).write_bytes(bytes(1_000_001))
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(movies.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        movies._download_and_decode_16k({"id": "test"}, tmp_path)
    assert not (raw / "test_16k.wav").exists()
