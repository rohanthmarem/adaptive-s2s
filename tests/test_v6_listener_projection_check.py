import numpy as np
import pytest

from scripts import v6_listener_projection_check as verify


def fixture():
    rng = np.random.default_rng(2026)
    ticks = rng.integers(1, 9, 120, dtype=np.int64)
    train = np.arange(len(ticks)) % 3 != 1
    x = rng.normal(size=(ticks.sum(), 96)).astype(np.float16)
    basis = verify.frames.fit_basis(x, ticks, train, 64)
    states = verify.frames.project(x, basis)
    return x, ticks, train, states, verify.frames.fields("small", basis)


def test_readback_accepts_only_unchanged_values_and_basis():
    x, ticks, train, states, basis = fixture()
    verify.compare("small", x, ticks, train, states, basis)
    wrong = states.copy()
    wrong[-1, -1] = np.nextafter(states[-1, -1], np.float32(np.inf))
    for changed in (wrong, states[:-1], states.astype(np.float64)):
        with pytest.raises(ValueError):
            verify.compare("small", x, ticks, train, changed, basis)
    for corrupt in ({}, {k: -v for k, v in basis.items()}):
        with pytest.raises(ValueError):
            verify.compare("small", x, ticks, train, states, corrupt)
    with pytest.raises(ValueError):
        verify.compare("small", x, ticks, ~train, states, basis)


def test_compare_uses_only_registered_basis_and_projector(monkeypatch):
    x, ticks, train, states, basis = fixture()
    calls = []
    original = verify.frames.project

    def project(a, b):
        calls.append(a.shape)
        return original(a, b)

    monkeypatch.setattr(verify.frames, "project", project)
    verify.compare("small", x, ticks, train, states, basis)
    assert calls == [x.shape]


def test_record_preserves_original_stamp_and_checks_every_branch(tmp_path):
    split = "development"
    meta = {"split": split}
    traces = {"pair": "a", "wave": ["b", "c"]}
    path = tmp_path / "basis.npz"
    path.write_bytes(b"proof")
    ticks = np.array([2, 1, 3])
    evidence = verify.record(meta, traces, path, "def", ticks)
    assert evidence == {
        "split": split,
        "rows": 3,
        "total": 6,
        "basis": verify.digest(path),
        "frames": traces,
        "output": "def",
    }
    for changed in (traces | {"wave": []}, {"wave": ["b", "c"]}, traces | {"other": 1}):
        with pytest.raises(ValueError):
            verify.record(meta, changed, path, "def", ticks)
    with pytest.raises(ValueError):
        verify.record({"split": "italian"}, traces, path, "def", ticks)


def test_wave_inventory_finishes_before_loading_projected_rows(tmp_path, monkeypatch):
    module = verify.frames
    path = tmp_path / "basis.npz"
    path.with_suffix(".json").write_text('{"inputs":{"frames":{"pair":"a","wave":["b"]}}}')
    path.write_bytes(b"header")
    monkeypatch.setattr(module, "projection_path", lambda: path)
    started = []

    def block(where, key, build):
        if where == path:
            return {
                f"{name}_{field}": None
                for name in module.NAMES
                for field in module.sv.Projection._fields
            }
        assert not started, "New read during projection audit"
        started.append("projected")
        raise ValueError("Stop before loading projected features")

    def waveform(split, meta, ticks, build, seconds):
        assert not build and not started and split == module.DEV
        raise ValueError("Truncated wave inventory")

    monkeypatch.setattr(module.bank, "block", block)
    monkeypatch.setattr(module, "wave", waveform)
    with pytest.raises(ValueError, match="Truncated wave inventory"):
        verify.validate({"split": module.DEV}, {"ticks": np.array([4, 2, 3])})
