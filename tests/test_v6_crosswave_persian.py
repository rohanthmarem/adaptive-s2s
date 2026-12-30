import hashlib
import json
import mmap
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from adaptive_s2s import crosswave as wave
from scripts import v6_crosswave_persian as study
from scripts import v6_crosswave_persian_audio as audio


@pytest.fixture(autouse=True)
def cpu():
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(296501)
            yield
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)


def tiny(stem=8):
    return wave.Geometry(stem=stem, width=16, heads=4, groups=4, kernel=8, rank=2)


def test_folding_matches_native_merge_preserves_storage_and_checkpoint(tmp_path, monkeypatch):
    filename = tmp_path / "teacher.pt"
    torch.save(wave.Context(tiny()).state_dict(), filename)
    before = study.digest(filename)
    with torch.serialization.set_default_mmap_options(mmap.MAP_PRIVATE):
        state = torch.load(filename, mmap=True, weights_only=True, map_location="cpu")
        with torch.device("meta"):
            teacher = wave.Context(tiny())
        teacher.load_state_dict(state, assign=True)
        student = wave.convert(teacher.requires_grad_(False).eval())
        with torch.no_grad():
            for block in student.blocks:
                for name in block.projections:
                    getattr(block, name).up.weight.normal_(std=0.02)
        reference = wave.merge(deepcopy(student))
        result = audio._fold(student)
        assert not result.training and not any(p.requires_grad for p in result.parameters())
        actual = result.state_dict()
        assert actual.keys() == reference.state_dict().keys()
        for key, expected in reference.state_dict().items():
            assert torch.equal(actual[key], expected)
        for i, block in enumerate(result.blocks):
            for name in block.projections:
                key = f"blocks.{i}.{name}.weight"
                assert actual[key].data_ptr() == state[key].data_ptr()
        assert study.digest(filename) == before
        monkeypatch.setattr(torch.serialization, "get_default_mmap_options", lambda: mmap.MAP_SHARED)
        with pytest.raises(ValueError, match="Private"):
            audio._fold(student)


@torch.inference_mode()
def test_pcm_to_three_residuals_with_short_padded_and_long_cached_clips(monkeypatch):
    shape = tiny(stem=512)
    stem = wave.Stem(shape).requires_grad_(False).eval()
    context = wave.Context(shape, causal=True).requires_grad_(False).eval()
    ticks = np.array([5, 1, 2], np.int32)
    rng = np.random.default_rng(296501)
    waves = [rng.normal(0, 0.04, 1280 * n).astype(np.float32) for n in ticks]
    monkeypatch.setattr(audio.pool, "MAX_FRAMES", 16)
    seen = []

    def check_boundary(_module, args):
        assert args[0].dtype == torch.float32
        assert torch.equal(args[0], args[0].half().float())
        seen.append(args[0].shape[:2])

    with context.norm.register_forward_pre_hook(check_boundary):
        result, replay = audio.encode((stem, context), waves, ticks, float("inf"), range(3))
    assert (2, 8) in seen and seen.count((1, 4)) >= 5
    assert set(replay) == {0, 1, 2}
    assert set(result) == {"x8", "x15", "x18", "trace"}
    with sdpa_kernel(SDPBackend.MATH):
        for row, pcm in enumerate(waves):
            h = F.pad(torch.from_numpy(pcm)[None, None], (80, 0)) * 32
            for conv, norm in zip(stem.convs, stem.norms, strict=True):
                h = F.gelu(norm(conv(h).transpose(1, 2))).transpose(1, 2)
            captured = {}

            def tap(block, _args, output):
                captured[block] = output[0][0].numpy()

            handles = [layer.register_forward_hook(tap) for layer in context.blocks]
            try:
                context(h.transpose(1, 2).half().float())
            finally:
                for handle in handles:
                    handle.remove()
            for key, i in (("x8", 7), ("x15", 14), ("x18", 17)):
                actual = captured[context.blocks[i]]
                expected = np.concatenate([actual.mean(0), actual.std(0, ddof=0)])
                assert result[key].dtype == np.float32 and result[key].shape == (3, 32)
                np.testing.assert_allclose(result[key][row], expected, rtol=0, atol=3e-5)
    again, _ = audio.encode((stem, context), waves, ticks, float("inf"))
    assert audio.pool.fingerprint(again) == audio.pool.fingerprint(result)
    with pytest.raises(TimeoutError):
        audio.encode((stem, context), waves, ticks, 0)


def test_original_order_shards_witnesses_and_bounds():
    ticks = np.array([256, 256, 425, 87, 1, 100, 425, 1])
    assert list(audio.spans(ticks)) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert study.witnesses(ticks, np.array([22050, 44100] * 4)) == [0, 1, 2, 6, 7]
    for bad in [[], [0], [-1], [426], [1.1], [[3]]]:
        with pytest.raises(ValueError):
            list(audio.spans(np.array(bad)))
    with pytest.raises(ValueError):
        study.witnesses(ticks, np.full(8, 44100))


def test_exact_source_bound_resume_and_no_recreation_during_replay(tmp_path):
    folder = tmp_path.resolve() / "shard"
    meta = {"signals": "old", "lo": 8, "hi": 11}
    values = {"x": np.zeros((3, 4), dtype=np.float32)}
    _, sha = study.archive(folder, meta, values)
    assert study.archive(folder, meta, expected=sha)[1] == sha
    with pytest.raises(ValueError):
        study.archive(folder, meta | {"lo": 7}, values)
    with pytest.raises(ValueError):
        study.archive(folder, meta, {"x": -values["x"]}, sha)
    with pytest.raises(ValueError):
        study.archive(folder.parent / "absent", meta, values, sha)
    assert not (folder.parent / "absent").exists()
    with (folder / "data.npz").open("ab") as file:
        file.write(b"corruption")
    with pytest.raises(ValueError):
        study.archive(folder, meta, values, sha)


def test_resume_skips_only_complete_shards_and_seal_requires_fresh_replay(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    for attr in ("FEATURES", "PRED", "RESULT", "ROOT"):
        monkeypatch.setattr(study, attr, root / attr)
    monkeypatch.setattr(study, "BUILT", set())
    monkeypatch.setattr(study.data, "N", 6)
    monkeypatch.setattr(study, "committed", lambda _: {"training": {"job": "synthetic"}})
    ticks = np.array([210, 302, 402, 1, 320, 190], np.int32)
    rates = np.array([22050, 44100] * 3)
    monkeypatch.setattr(study, "signals", lambda *_: (list(range(6)), ticks, rates))
    monkeypatch.setattr(audio, "load", lambda *_: object())
    calls = []

    def encode(models, rows, counts, deadline, witnesses=()):
        calls.append(rows[0])
        if calls == [0, 2]:
            raise TimeoutError("interrupted")
        result = {k: np.full((len(rows), 2560), rows[0], np.float32) for k in audio.KEYS}
        result["trace"] = np.zeros(64, np.uint8)
        return result, dict.fromkeys(witnesses, {})

    monkeypatch.setattr(audio, "encode", encode)
    manifest = {"ticks": int(ticks.sum()), "rates": {"22050": 3, "44100": 3}}
    args = ({"adapter": "test"}, manifest, [None], root, float("inf"))
    with pytest.raises(TimeoutError):
        study.extract(*args, seal=False)
    study.extract(*args, seal=False)
    assert calls == [0, 2, 2, 4]
    with pytest.raises(ValueError, match="fresh"):
        study.extract(*args, seal=True)
    monkeypatch.setattr(study, "BUILT", set())
    study.extract(*args, seal=True)
    assert calls[4:] == [0, 2, 4]
    seal = json.loads(study.FEATURES.read_bytes())
    assert [(s["lo"], s["hi"]) for s in seal["shards"]] == [(0, 2), (2, 4), (4, 6)]


def test_opaque_order_and_history_fingerprints_without_roster(monkeypatch):
    ids = [f"{person}?{i}" for i in range(10) for person in ("M07", "F08", "M03")]
    expected = study.data.timeline(np.tile(np.array([2, 0, 1], np.int32), 10))
    locked = {
        "order": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "schedule": {k: study.data.fingerprint(v) for k, v in expected.items()},
    }
    monkeypatch.setattr(study.data, "selected", lambda: pytest.fail("premature labels"))
    for k, v in study.histories(ids, locked).items():
        np.testing.assert_array_equal(v, expected[k])
    with pytest.raises(ValueError, match="order"):
        study.histories(ids[::-1], locked)
    locked["schedule"]["foreign"] = locked["schedule"]["self"]
    with pytest.raises(ValueError, match="schedule"):
        study.histories(ids, locked)


def test_scoring_does_not_join_labels_if_logit_replay_drifts(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    for attr in ("FEATURES", "PRED", "RESULT", "ROOT"):
        monkeypatch.setattr(study, attr, root / attr)
    monkeypatch.setattr(study.data, "N", 30)
    monkeypatch.setattr(study.data, "selected", lambda: pytest.fail("premature labels"))
    part = study.data.timeline(np.tile(np.arange(3, dtype=np.int32), 10))
    x = np.zeros((3, 4, 8, 30, 8), np.float32)
    previous = {"shape": list(x.shape), "inputs": {}, "arrays": dict.fromkeys(study.BASELINES)}
    monkeypatch.setattr(study, "pin", lambda _: "pinned")
    monkeypatch.setattr(study, "committed", lambda path: (
        previous if path == study.data.PRED else json.loads(path.read_bytes())
    ))
    monkeypatch.setattr(study.listen, "marker", dict)
    monkeypatch.setattr(study.listen, "read", lambda *_: np.zeros_like(x))
    monkeypatch.setattr(study, "schedule", lambda _: part)
    monkeypatch.setattr(study, "views", lambda *_: {})
    monkeypatch.setattr(study, "predict", lambda *_: x)
    args = ({}, {"fit": "fit"}, {"inputs": {"schedule": {}}})
    with pytest.raises(FileNotFoundError):
        study.score({}, *args)
    study.capture(*args, build=True)
    study.capture(*args, build=False)
    x[..., 0] = 1
    with pytest.raises(ValueError, match="archive or replay"):
        study.score({}, *args)


def test_frozen_power_view_order_calibration_and_four_controls(monkeypatch):
    part = study.data.timeline(np.tile(np.arange(3, dtype=np.int32), 10))
    views = ("small", "wide_delta", "x8", "x15", "x18")
    arrays = {k: np.full((30, 192), i, np.float32) for i, k in enumerate(views, 1)}
    cases = [
        {"seed": s, "inverse_temperature": t, "score": 0.5}
        for s, t in zip((81237, 81238, 81239), (0.5, 1.0, 2.0), strict=True)
    ]
    fit = {
        "models": {"cross": {"cases": [[x | {"score": 1} for x in cases], cases], "selected": 1}},
        "metadata": {"projection": {k: k for k in views}},
    }

    class Frozen:
        training = False

        def __call__(self, x, h):
            return (torch.cat((x[:, ::192], h[:, :3]), dim=1),)

    def basis(path, expected):
        assert path.stem == expected
        return expected

    def reduce(key, rows, power):
        assert rows is arrays[key] and power == 0.25
        return rows

    def restore(prior, arm, best, seed, meta, cfg):
        assert prior is study.base.prior and arm == "cross" and best == 1
        assert meta is fit["metadata"] and cfg is study.base.CFG
        return Frozen(), cases[seed - 81237].copy()

    monkeypatch.setattr(study.listen.legacy.stream, "basis", basis)
    monkeypatch.setattr(study.base.pca, "reduce", reduce)
    monkeypatch.setattr(study.reader, "restore", restore)
    x = study.predict(fit, arrays, part)
    study.listen.audit(x, part)
    assert x.shape == (3, 4, 8, 30, 8)
    np.testing.assert_array_equal(x[:, 0, 0, 0, :5], np.outer([0.5, 1, 2], np.arange(1, 6)))
    assert np.any(x[:, 0, :, :, 5:]) and not np.any(x[:, 2, :, :, 5:])
    assert np.all(x[1, 3, :, :, 5:] == np.float32(0.8))


def test_six_way_restriction_no_ensemble_and_paired_speaker_draws():
    y = np.tile(np.array([0, 2, 3, 4, 5, 7], np.int32), 4)
    actors = np.repeat(np.arange(4, dtype=np.int32), 6)
    right = np.eye(8, dtype=np.float32)[y]
    wrong = np.roll(right, 1, axis=0)
    x = np.broadcast_to(right, (3, 4, 8, len(y), 8)).copy()
    x[..., 1] = 2
    x[0, :, :, :, :] = wrong
    gated = np.zeros_like(x)
    late = np.broadcast_to(wrong, x.shape).copy()
    values = {"cross": x, "gated": gated, "late": late}
    prior = study.prior
    a = prior.analyze(gated[:, 0], y, actors)
    b = prior.analyze(late[:, 0], y, actors)
    weights, dropped = prior.draws(a[1][:, :, 0], 10000, 290388)
    previous = {
        "models": {
            k: dict.fromkeys(study.reader.NAMES, pair[0]) for k, pair in (("gated", a), ("late", b))
        },
        "contrasts": {"late": prior.compare(a, b, weights)},
        "clips": 24, "speakers": 4, "counts": [4] * 6,
        "order": list(study.data.ROLES), "full_indices": [0, 2, 3, 4, 5, 7],
        "bootstrap_speakers": 10000, "resampled": dropped, "draw_hash": study.data.fingerprint(weights),
    }
    result = study.metrics(values, y, actors, previous)
    cross = result["models"]["cross"]["self"]
    assert cross["uar"] == pytest.approx(2 / 3) and cross["open"] == 0
    assert cross["seed_uar"] == [0, 1, 1]
    assert result["contrasts"]["gated.self"]["delta"] == pytest.approx(0.5)
    assert result["contrasts"]["late.self"]["interval"] == pytest.approx([2 / 3, 2 / 3])
    with pytest.raises(ValueError, match="bootstrap"):
        study.metrics(values, y, actors, previous | {"draw_hash": "wrong"})
    with pytest.raises(ValueError, match="prior Persian"):
        study.metrics(values | {"late": gated}, y, actors, previous)
