from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_acts_audio as a


class Turn:
    def __init__(self):
        self.count = 0

    def push(self, x):
        assert x.shape == (1280,) and x.dtype == np.float32
        self.count += 1
        self.marker = x[0]

    def vector(self):
        return np.full(960, self.count + self.marker, np.float32)

    def scores(self):
        return SimpleNamespace(numpy=lambda: np.full((3, 8), self.count, np.float32))


@pytest.fixture
def data(tmp_path, monkeypatch):
    n = 7
    actor = np.array([2, 208, 250, 212, 264, 76, 3], "<i4")
    valid = np.array([False, True, True, False, True, True, False])
    index = {
        "actor": actor,
        "id": np.arange(n * 32, dtype="u1").reshape(n, 32),
        "valid": valid,
        "phrase": np.arange(n, dtype="u1") + 1,
        "act": np.arange(n, dtype="u1") % 3,
        "native": valid.copy(),
    }
    home = tmp_path / "inputs"
    home.mkdir()
    for key, value in index.items():
        np.save(home / (key + ".npy"), value)
    wave = np.repeat((np.arange(n, dtype="<f4") / 8) * valid, a.SAMPLES)
    wave.tofile(home / "mono.f32")
    monkeypatch.setattr(a, "HOME", tmp_path)
    monkeypatch.setattr(a, "WIDTH", 4)
    monkeypatch.setattr(a, "LEDGER", tmp_path / "sealed.json")
    monkeypatch.setattr(a, "binding", lambda: "f" * 64)
    monkeypatch.setattr(a, "listener", lambda: (SimpleNamespace(stream=Turn), "a" * 64))
    monkeypatch.setattr(
        a,
        "acoustic",
        lambda x: (np.full(20, x[0], np.float32), np.full(32, x[0] * 8, np.uint8)),
    )
    monkeypatch.setattr(a, "pin", a.digest)
    monkeypatch.setattr(a, "committed", lambda p: a.json.loads(p.read_bytes()))
    return index


def finish(data, monkeypatch):
    a.work(False, 60)
    monkeypatch.setattr(a, "getpid", lambda: 871134)
    a.work(True, 60)
    a.seal()
    a.seal(verify=True)


def test_fresh_edges_and_opaque_join(data, monkeypatch):
    finish(data, monkeypatch)
    assert a.fingerprint("held") == a.fingerprint("train") == a.digest(a.LEDGER)
    for split, ix in [("train", [0, 1, 5, 6]), ("held", [2, 3, 4])]:
        bank = a.bank(split)
        assert set(bank) == {
            "actor",
            "phrase",
            "id",
            "valid",
            "views",
            "logits",
            "prosody",
        }
        for k in ("actor", "phrase", "id", "valid"):
            np.testing.assert_array_equal(bank[k], data[k][ix])
        assert bank["views"].shape == (len(ix), 3, 5, 192)
        assert bank["logits"].shape == (len(ix), 3, 3, 8)
        assert bank["prosody"].shape == (len(ix), 20)
        for value in bank.values():
            assert type(value) is np.ndarray and not value.flags.writeable
        for j, i in enumerate(ix):
            if data["valid"][i]:
                np.testing.assert_array_equal(
                    bank["views"][j, :, 0, 0], np.array([4, 8, 12]) + i / 8
                )
                np.testing.assert_array_equal(bank["logits"][j, :, 1, 6], [4, 8, 12])
                assert bank["prosody"][j, 0] == i / 8
            else:
                for key in ("views", "logits", "prosody"):
                    assert not bank[key][j].any()
        labels = a.targets(split)
        assert set(labels) == {"id", "act"}
        np.testing.assert_array_equal(labels["id"], bank["id"])
        np.testing.assert_array_equal(labels["act"], data["act"][ix])
        np.testing.assert_array_equal(a.native(split), data["native"][ix])
    assert a.committed(a.LEDGER)["replayed"] == 4
    assert a.committed(a.LEDGER)["usable"] == 4
    with pytest.raises(ValueError):
        a.bank("test")


def test_replay_requires_independent_capture(data, monkeypatch):
    with pytest.raises(ValueError):
        a.work(True, 60)
    a.work(False, 60)
    with pytest.raises(ValueError):
        a.seal()
    with pytest.raises(ValueError):
        a.work(True, 60)
    monkeypatch.setattr(a, "getpid", lambda: 871134)
    monkeypatch.setattr(Turn, "vector", lambda s: np.full(960, 7, np.float32))
    with pytest.raises(ValueError, match="replay"):
        a.work(True, 60)
    assert not a.LEDGER.exists()


@pytest.mark.parametrize("field", ["frames", "views"])
def test_cross_split_collision_veto(data, monkeypatch, field):
    if field == "frames":
        monkeypatch.setattr(
            a, "acoustic", lambda x: (np.ones(20, np.float32), np.ones(32, np.uint8))
        )
    else:
        monkeypatch.setattr(Turn, "vector", lambda s: np.full(960, s.count, np.float32))
    with pytest.raises(ValueError, match="collision"):
        finish(data, monkeypatch)
    assert not a.LEDGER.exists()


def test_capture_uses_only_unlabeled_inputs_and_resumes(data, monkeypatch):
    load = a.np.load

    def restricted(path, *args, **kwargs):
        assert path.name not in {"act.npy", "native.npy"}
        return load(path, *args, **kwargs)

    monkeypatch.setattr(a.np, "load", restricted)
    clock = iter([0, 0, 61])
    monkeypatch.setattr(a, "monotonic", lambda: next(clock, 61))
    a.work(False, 60)
    artifacts = list(a.HOME.rglob("*.npz"))
    assert len(artifacts) == 1
    first = artifacts[0]
    start = first.stat().st_mtime_ns
    finish(data, monkeypatch)
    assert first.stat().st_mtime_ns == start
    a.bank("train")
    with first.open("ab") as output:
        output.write(b"x")
    with pytest.raises(ValueError):
        a.bank("held")
    with pytest.raises(ValueError):
        a.seal(verify=True)


def test_no_model_or_source_substitution(data, monkeypatch):
    a.work(False, 60)
    monkeypatch.setattr(a, "getpid", lambda: 871134)
    monkeypatch.setattr(a, "listener", lambda: (SimpleNamespace(stream=Turn), "b" * 64))
    with pytest.raises(ValueError):
        a.work(True, 60)
    monkeypatch.setattr(a, "binding", lambda: "1" * 64)
    with pytest.raises(ValueError):
        a.work(False, 60)
