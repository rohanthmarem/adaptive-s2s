from contextlib import contextmanager

import numpy as np
import pytest

from scripts import v6_gated_fill as fill
from scripts.v6_cache import digest, save

pool = fill.pool


@pytest.fixture()
def work(tmp_path, monkeypatch):
    progress = []

    def block(key, size):
        names = [key + str(i) for i in range(size)]
        ticks = np.array([i % 12 + 1 for i in range(size)], np.int64)

        def load(i, j):
            progress.append((key, i, j))
            return np.arange(i, j)

        return names, ticks, load

    @contextmanager
    def readings(split):
        assert split == pool.DEV
        yield [block("a", 65), block("b", 71)]

    def encode(context, frames, counts, branch):
        return {
            branch + str(k): np.repeat(
                (k + frames[:, None] + counts[:, None]).astype(np.float32), 2048, axis=1
            )
            for k in pool.TAPS[branch]
        }

    monkeypatch.setattr(fill, "groups", lambda: readings(pool.DEV))
    monkeypatch.setattr(pool, "recordings", readings)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "require", lambda s, b: None)
    monkeypatch.setattr(pool, "protocol", lambda: None)
    monkeypatch.setattr(pool, "stamp", lambda s, b: {"branch": b})
    monkeypatch.setattr(pool, "model_for", lambda b: (None, None))
    monkeypatch.setattr(pool.audio, "convolve", lambda x, *args: x)
    monkeypatch.setattr(pool, "encode", encode)
    return progress


@pytest.mark.parametrize("branch", ["raw", "wf"])
def test_resume_without_reencoding_and_original_reader_replay(work, branch, monkeypatch):
    assert fill.run(branch, 60, 1) == 64
    assert work == [("a", 0, 64)]
    before = digest(pool.ROOT / pool.DEV / branch / "00000.npz")
    assert fill.run(branch, 60) == 136
    assert work == [("a", 0, 64), ("a", 64, 65), ("b", 0, 64), ("b", 64, 71)]
    assert before == digest(pool.ROOT / pool.DEV / branch / "00000.npz")
    monkeypatch.setattr(pool, "model_for", lambda *_: pytest.fail("unused model"))
    assert fill.run(branch, 60) == 136
    x, report = pool.collect(pool.DEV, branch, False)
    assert report["rows"] == 136 and len(report["parts"]) == 4
    assert x[branch + "4"].shape == (136, 2048)
    assert (x[branch + "4"][[0, 64, 65], 0] == [5, 73, 5]).all()


def test_never_repair_changed_input_or_partial_files(work):
    fill.run("raw", 60, 1)
    key = pool.ROOT / pool.DEV / "raw" / "00000.npz"
    key.write_bytes(b"broken")
    with pytest.raises(ValueError):
        fill.run("raw", 60)
    assert work == [("a", 0, 64)] and key.read_bytes() == b"broken"


@pytest.mark.parametrize("args", [("raw", 0), ("wf", -1), ("wrong", 2), ("wf", 3, 0)])
def test_refuse_other_scopes(work, args):
    with pytest.raises(ValueError):
        fill.run(*args)
    assert work == []


def test_stop_at_deadline_does_not_load_audio_or_model(work, monkeypatch):
    times = iter([0, 2])
    monkeypatch.setattr(fill, "clock", lambda: next(times))
    monkeypatch.setattr(pool, "model_for", lambda *_: pytest.fail("model past deadline"))
    assert fill.run("raw", 1) == 0
    assert not work


def test_only_history_metadata_is_loaded(tmp_path, monkeypatch):
    ref = pool.audio.src
    path = tmp_path / "dev.npz"
    meta = {"rows": 4}
    save(
        path,
        meta,
        {
            "ticks": np.arange(4) + 1,
            "train": np.array([True, False, True, False]),
            "ignored": np.ones(24),
        },
    )
    record = {"sha": digest(path), "inputs": meta}
    monkeypatch.setattr(ref, "TRAIN", path)
    monkeypatch.setattr(ref, "split_metadata", lambda: meta)
    monkeypatch.setattr(fill, "committed", lambda _: record)
    assert set(fill.history()) == {"ticks", "train"}
    record["sha"] = "3" * 64
    with pytest.raises(ValueError):
        fill.history()
