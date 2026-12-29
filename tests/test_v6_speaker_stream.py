from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import v6_speaker_stream as replay


class Turn:
    def __init__(self):
        self.calls = 0

    def push(self, pcm):
        assert pcm.shape == (1280,)
        self.calls += 1

    def scores(self):
        return torch.full((3, 8), self.calls, dtype=torch.float32)

    def vector(self):
        return np.full(15, self.calls, dtype=np.float32)


def test_feed_charges_open_and_commit_and_rejects_incomplete_audio():
    log = []

    def now():
        log.append("clock")
        return len(log) * 1_000_000

    def start():
        log.append("open")
        return Turn()

    def finish(turn):
        log.append("commit")
        return turn.scores()

    session = SimpleNamespace(stream=start, commit=finish)
    ref, scores, ms = replay.feed(session, np.zeros(3840, np.float32), now)
    assert ms == [2, 1, 2]
    assert log == ["clock", "open", "clock", "clock", "clock", "clock", "commit", "clock"]
    assert np.all(ref == 3) and np.all(scores == 3)
    for x in (
        np.empty(0, np.float32),
        np.zeros(1, np.float32),
        np.zeros(1280),
        np.zeros((1, 1280), np.float32),
    ):
        with pytest.raises(ValueError):
            replay.feed(session, x, now)
    assert log[-1] == "clock" and len(log) == 8


def test_batch_uses_exactly_eight_prior_turns_not_the_current_or_next_one():
    def head(x, past):
        return past[:, :8], None

    x = np.arange(12 * 12, dtype=np.float32).reshape(12, 12)
    scores = replay.baseline(x, [(head, t) for t in (0.5, 1, 2)])
    assert scores.shape == (12, 3, 8)
    np.testing.assert_array_equal(scores[0], 0)
    for i in range(1, len(x)):
        h = x[max(i - 8, 0) : i, :8]
        np.testing.assert_array_equal(scores[i, 1], h.sum(0) / (len(h) + 2))
        np.testing.assert_array_equal(scores[i, 2], 2 * scores[i, 1])


def test_save_and_restore_checks_byte_binding_and_tick_lengths(tmp_path):
    rng = np.random.default_rng(106)
    live = rng.normal(size=(2, 3, 8)).astype(np.float32)
    v = rng.normal(size=(2, 15)).astype(np.float32)
    times = [[0.12, 0.52], [2.45]]
    f = tmp_path / "trace.npz"
    meta = {"arm": "wide", "domain": "test", "model": "frozen"}
    ident = replay.archive(f, meta, live, v, times)
    with pytest.raises(ValueError):
        replay.archive(f, meta, live, v, times)
    a, b, t = replay.read_trace(f, meta, ident, [2, 1])
    assert t == times
    np.testing.assert_array_equal(a, live)
    np.testing.assert_array_equal(b, v)
    for m, h, lengths in (
        (meta, "b" * 64, [2, 1]),
        (meta, ident, [1, 2]),
        (meta | {"domain": "other"}, ident, [2, 1]),
    ):
        with pytest.raises(ValueError):
            replay.read_trace(f, m, h, lengths)
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError):
        replay.read_trace(f, meta, ident, [2, 1])


def test_refuses_partial_or_invalid_traces(tmp_path):
    a = np.zeros((2, 3, 8), np.float32)
    x = np.zeros((2, 15), np.float32)
    for i, bad in enumerate(([[1]], [[1], []], [[1], [0]], [[float("nan")], [1]], [[1], [-1]])):
        f = tmp_path / f"test_{i}.npz"
        with pytest.raises(ValueError):
            replay.archive(f, {}, a, x, bad)
        assert not f.exists()


def test_check_basis_refuses_a_changed_array_and_missing_fields(tmp_path):
    path = tmp_path / "basis.npz"
    np.savez(path, extra=np.zeros(2))
    with pytest.raises(ValueError):
        replay.basis(path, replay.digest(path))
    fields = dict.fromkeys(replay.sv.Projection._fields, np.ones(4, np.float64))
    np.savez(path, **fields)
    got = replay.basis(path, replay.digest(path))
    np.testing.assert_array_equal(got.axes, fields["axes"])
    with pytest.raises(ValueError):
        replay.basis(path, "bad")


def test_head_loader_requires_registered_seed_selection_and_exact_scores(monkeypatch):
    seeds = replay.views.SEEDS
    cases = [
        [
            {"score": float(1 + i), "file": "hash", "seed": s, "inverse_temperature": 1.25}
            for s in seeds
        ]
        for i in range(2)
    ]
    record = {"cases": cases, "selected": 0}
    monkeypatch.setattr(replay.views, "case", lambda arm, index, seed, meta: (None, {"seed": seed}))
    monkeypatch.setattr(
        replay.views,
        "restore",
        lambda path, meta: (object(), {"score": 1.0, "inverse_temperature": 1.25}),
    )
    monkeypatch.setattr(replay, "digest", lambda p: "hash")
    assert len(replay.heads("wide", record, {})) == 3
    with pytest.raises(ValueError):
        replay.heads("wide", record | {"selected": 1}, {})
    record["cases"][0][1]["file"] = "modified"
    with pytest.raises(ValueError):
        replay.heads("wide", record, {})
