import hashlib
import io
import json

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_mandarin_speech as study


def sample(rate=48000, channels=1):
    data = np.random.default_rng(22).normal(size=(rate // 4, channels)).astype(np.float32) * 0.07
    f = io.BytesIO()
    sf.write(f, data, rate, format="WAV", subtype="PCM_16")
    return f.getvalue()


def test_waveforms_preserve_anchor_frames_and_only_whole_ticks():
    raw = sample()
    features = study.data.frontend.features(raw)
    w = study.waveform(raw, features, 3)
    assert w.dtype == np.float32
    assert w.shape == (3840,)
    assert np.isfinite(w).all()


@pytest.mark.parametrize(
    "fault", ["rate", "channels", "corrupt", "length", "alignment", "prefix", "storage"]
)
def test_waveform_contract(fault):
    raw = sample()
    features = study.data.frontend.features(raw)
    ticks = 3
    if fault == "rate":
        raw = sample(rate=44100)
    if fault == "channels":
        raw = sample(channels=2)
    if fault == "corrupt":
        raw = raw[:7]
    if fault == "length":
        ticks = 2
    if fault == "alignment":
        features[2, 0] += 1e-4
    if fault == "prefix":
        features = features[:-1]
    if fault == "storage":
        features = features.astype(float)
    with pytest.raises(ValueError):
        study.waveform(raw, features, ticks)


def sequence():
    for i in range(6):
        yield str(i), bytes([i, 7, 8])


def spec(rows):
    h = hashlib.sha256()
    for k, raw in rows:
        h.update(json.dumps(k).encode())
        h.update(hashlib.sha256(raw).digest())
    return {"n": len(rows), "source": h.hexdigest()}


def test_match_prior_groups_and_identity():
    all_rows = list(sequence())
    blocks = [spec(all_rows[:4]), spec(all_rows[4:])]
    assert list(study.aligned(sequence(), list("012345"), blocks)) == [all_rows[:4], all_rows[4:]]


@pytest.mark.parametrize(
    "bad", ["row", "byte", "short", "leftover", "split", "index", "duplicate", "empty"]
)
def test_no_wrong_join(bad):
    a = list(sequence())
    names = [k for k, _ in a]
    blocks = [spec(a[:2]), spec(a[2:])]
    if bad == "row":
        a.reverse()
    elif bad == "byte":
        a[5] = ("5", b"other")
    elif bad == "short":
        a.pop()
    elif bad == "leftover":
        a.append(("5", b"other"))
    elif bad == "split":
        blocks[1]["n"] = 2
    elif bad == "index":
        names[2] = "wrong"
    elif bad == "duplicate":
        names[0] = "1"
        a[0] = a[1]
        blocks[0] = spec(a[:2])
    elif bad == "empty":
        blocks.insert(0, spec([]))
    with pytest.raises(ValueError):
        list(study.aligned(iter(a), names, blocks))


@pytest.mark.parametrize("tag", ["old", "raw", "adapted", "stem"])
def test_storage_roundtrip_and_non_overwrite(tag, tmp_path):
    ticks = np.array([1, 2], np.int32)
    if tag == "stem":
        values = {"stem": np.zeros((12, 512), np.float16)}
    else:
        values = {k: np.full((2, n), 0.2, np.float32) for k, n in study.widths(tag).items()}
    path = tmp_path / "n.npz"
    assert study.open_block(path, {"version": 0}, tag, ticks, True) is None
    study.store(path, {"version": 0}, tag, ticks, values)
    loaded = study.open_block(path, {"version": 0}, tag, ticks, False)
    for k in values:
        np.testing.assert_array_equal(loaded[k], values[k])
    with pytest.raises(ValueError):
        study.open_block(path, {"version": 1}, tag, ticks, True)
    with pytest.raises(ValueError):
        study.store(path, {"version": 0}, tag, ticks, values)
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        study.open_block(path, {"version": 0}, tag, ticks, True)


@pytest.mark.parametrize("fault", ["partial", "side_only", "symlink", "orphan", "wrong", "root"])
def test_no_unsafe_restore(tmp_path, fault):
    path = tmp_path / "x.npz"
    if fault == "partial":
        path.write_bytes(b"")
    if fault == "side_only":
        path.with_suffix(".json").write_text("{}")
    if fault == "symlink":
        path.symlink_to("bad")
    if fault == "orphan":
        path.with_suffix(".json").symlink_to("bad")
    if fault == "wrong":
        study.save(path, {}, {"stem": np.zeros((5, 512), np.float16)})
    if fault == "root":
        parent = tmp_path / "linked"
        parent.symlink_to(tmp_path)
        path = parent / "x.npz"
    with pytest.raises(ValueError):
        study.open_block(path, {}, "stem", np.array([1]), True)


@pytest.mark.parametrize("tag", ["raw", "adapted"])
def test_known_taps_only(tag):
    assert set(study.widths(tag)) == set(study.layers.KEYS[tag])
    assert all(v == 2048 for v in study.widths(tag).values())
    with pytest.raises(ValueError):
        study.widths("unregistered")


def test_reject_fractional_stem():
    with pytest.raises(ValueError):
        study.validate("stem", np.array([2]), {"stem": np.ones((7, 512), np.float16)})


@pytest.mark.parametrize("seconds", [0, -1, np.nan, np.inf])
def test_refuse_invalid_capture_budget(seconds):
    with pytest.raises(ValueError):
        study.collect("stem", seconds)


def test_raw_control_uses_the_three_registered_layers(monkeypatch):
    from types import SimpleNamespace

    wave = study.deep.wave
    default = wave.Geometry()
    monkeypatch.setattr(study.deep.check.proof, "pretrained", dict)
    monkeypatch.setattr(study.deep.check.proof, "stem", lambda state: None)
    monkeypatch.setattr(
        wave.GatedContext,
        "from_ssl",
        staticmethod(lambda state, shape=default: SimpleNamespace(shape=shape)),
    )
    monkeypatch.setattr(study.deep.prior, "raw_context", lambda teacher: teacher)
    model = study.model_for("raw")
    assert model.shape.taps == study.layers.TAPS["raw"] == (4, 8, 16)
    assert study.layers.SHAPE.taps == (4, 8, 16, 24)
