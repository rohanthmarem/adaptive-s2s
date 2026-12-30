from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from adaptive_s2s import crosswave as wave
from adaptive_s2s import crosswave_stream as live
from adaptive_s2s.innovation import ChangeConfig, ChangePath, DualScale
from adaptive_s2s.speaker_views import Projection, SpeakerViews
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_crosswave_stream as run
from scripts import v6_crosswave_stream_export as ref
from scripts import v6_crosswave_stream_trace as trace
from scripts import v6_tone_listen as tone

SHAPE = wave.Geometry(stem=8, width=16, heads=2, groups=4, kernel=8, taps=(1, 2, 3, 4), rank=2)


def signal(n, seed=195):
    return np.random.default_rng(seed).normal(0, 0.03, n * 1280).astype(np.float32)


def basis(width, rng):
    size = 2 * width
    return Projection(
        np.zeros(size), np.ones(size), np.zeros(size),
        rng.normal(0, 0.15, (size, 4)), np.array([1.5, 1.0, 0.75, 0.5]),
    )


@pytest.fixture(scope="module")
def model():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH):
            torch.manual_seed(195)
            small = StreamingAffect(EncoderConfig(width=8, heads=2, layers=1))
            parent = StreamingAffect(EncoderConfig(width=12, heads=3, layers=2))
            change = ChangePath(ChangeConfig(
                width=8, heads=2, layers=1, taps=(1, 2), projection=4, tapped_width=12,
            ))
            anchor = DualScale(small, parent, change, True)
            stem = wave.Stem(SHAPE).requires_grad_(False)
            context = wave.Context(SHAPE, causal=True).requires_grad_(False)
            speech = wave.Speech(stem, context)
            rng = np.random.default_rng(23)
            axes = {k: basis(8, rng) for k in ("small", "wide_delta")}
            axes.update({f"x{i}": basis(16, rng) for i in SHAPE.primary})
            heads = [(SpeakerViews(4, 8, 12, 0.1, 0.1), a) for a in (0.45, 1.0, 2.5)]
            reader = live.CrosswaveReadout(axes, 0.25, heads, SHAPE.primary)
            yield live.stream(anchor, speech, reader)
    finally:
        torch.set_num_threads(original)


def test_protocol_and_public_denominators():
    cfg = ref.protocol()
    ticks = cfg["cohort"]["ticks"]
    assert list(ticks) == ["cremad", "ravdess", "italian"]
    assert [sum(t) for t in ticks.values()] == [397, 446, 109]
    assert sum(len(t) for t in ticks.values()) == 22
    assert cfg["cohort"]["total_ticks"] == 952
    assert cfg["timing"]["max_rss_mib"] * 2**20 == run.MAX_RSS
    assert cfg["properties"]["layers"] == list(wave.Geometry().primary)
    assert cfg["timing"]["threads"] == 1
    assert "cross" not in tone.ARMS


@torch.inference_mode()
def test_online_equals_native_causal_prefix_with_calibration_and_earlier_turn(model):
    session = model.session()
    recordings = [signal(3), signal(4, 43)]
    rows = [trace.measure(session, x) for x in recordings]
    finals = trace.validate_turns(rows, [3, 4], model.reader.width, SHAPE)
    batch = trace.audit(model, recordings, finals, {
        "ticks": np.array([3, 4]),
        "history": np.zeros((2, 4, 2, model.reader.width), np.float32),
    })
    trace.validate_audit(batch, [3, 4], model.reader.width)
    for name in ("scores", "vectors"):
        values = np.concatenate([x[name] for x in rows])
        np.testing.assert_allclose(values, batch[name], atol=0.002, rtol=0)
    expected = torch.stack([
        net(torch.from_numpy(finals[1:]), torch.from_numpy(finals[:1] / 3))[0][0] * alpha
        for net, alpha in model.reader.heads
    ])
    np.testing.assert_allclose(expected.numpy(), rows[1]["scores"][-1], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(rows[1]["previous"], finals[0] / 3)
    assert rows[0]["cache"][trace.CACHE.index("key_value")] == 2 * 4 * 16 * 12 * 4


@torch.inference_mode()
def test_half_round_trip_and_selected_order(model):
    waveforms = torch.from_numpy(signal(4))[None]
    latent = model.wave.stem.features(waveforms)[0]
    rounded = latent.half().float()
    assert not torch.equal(latent, rounded)
    expected = model.wave.context.trunk(rounded)
    for left, k in zip(model.wave(waveforms), (0, 2, 3), strict=True):
        assert torch.equal(left, expected[k])
    assert model.reader.keys == ("small", "wide_delta", "x1", "x3", "x4")
    with pytest.raises(ValueError):
        live.stream(model.anchor, wave.Speech(model.wave.stem, model.wave.context.trunk, (1, 2, 4)), model.reader)
    with pytest.raises(ValueError):
        live.CrosswaveReadout(model.reader.bases, 0, model.reader.heads, SHAPE.primary)


def test_no_future_and_identical_repartition_or_reset(model):
    pcm = signal(6)
    other = pcm.copy()
    other[3840:] = signal(3, 4)
    session = model.session()
    a = trace.measure(session, pcm)
    session.reset()
    b = trace.measure(session, other)
    for key in ("vectors", "scores"):
        np.testing.assert_array_equal(a[key][:3], b[key][:3])
    assert not np.array_equal(a["scores"][-1], b["scores"][-1])
    session.reset()
    turn = session.stream()
    turn.push(pcm[:3840])
    turn.push(pcm[3840:])
    np.testing.assert_array_equal(turn.vector(), a["vectors"][-1])
    np.testing.assert_array_equal(turn.scores().numpy(), a["scores"][-1])
    centered = a["scores"].mean(1)
    centered -= centered.mean(1, keepdims=True)
    np.testing.assert_allclose(turn.bridge_ticks().hidden.numpy(), centered, atol=1e-6, rtol=0)


def test_cancel_never_enrolls_and_previous_session_cannot_be_reused(model):
    session = model.session()
    dropped = session.stream()
    dropped.push(signal(1))
    with pytest.raises(ValueError):
        session.stream()
    session.cancel(dropped)
    next_turn = session.stream()
    assert not next_turn.previous.any()
    with pytest.raises(ValueError):
        dropped.push(signal(1))
    with pytest.raises(ValueError):
        session.commit(dropped)
    session.reset()
    with pytest.raises(ValueError):
        next_turn.push(signal(1))
    with pytest.raises(ValueError):
        session.commit(next_turn)


def test_ninth_commit_evicts_only_oldest_turn(model):
    session = model.session()
    rows = [trace.measure(session, signal(1, i)) for i in range(10)]
    final = trace.validate_turns(rows, [1] * 10, model.reader.width, SHAPE)
    np.testing.assert_array_equal(rows[-1]["previous"], final[1:9].sum(0) / 10)
    assert len(session.history.history) == 8


def test_fresh_reader_mean_and_padded_residual(model):
    reader = tone.Reader("cross", model)
    pcm = signal(3)[:-109]
    result = tone.read(reader, pcm)
    padded = np.pad(pcm, (0, 109))
    scores = trace.measure(model.session(), padded)["scores"]
    np.testing.assert_array_equal(result, scores[-1].mean(0, keepdims=True))
    np.testing.assert_allclose(result, tone.batch_reference(reader, pcm), rtol=0, atol=0.002)
    np.testing.assert_array_equal(tone.read(reader, pcm), result)


def test_four_draws_keep_original_donors_separate_from_stream_order(model):
    x = np.random.default_rng(879).standard_normal((7, model.reader.width)).astype(np.float32)
    part = {k: np.full((4, 7, 8), -1, np.int32) for k in ("self", "foreign")}
    for i in range(4):
        part["self"][i, 0, :2] = [i + 1, i + 2]
        part["foreign"][i, 0, :2] = [5, 6]
    index = np.array([0, 3, 6])
    draws = ref.histories(x, part, index)
    np.testing.assert_array_equal(draws[0, 2, 0], (x[3] + x[4]) / 4)
    np.testing.assert_array_equal(draws[1, 3, 0], (x[5] + x[6]) / 4)
    assert not trace.enrollment(x[index])[0].any()
    scores = trace.controls(model.reader, x[index], draws)
    for seed, (head, scale) in enumerate(model.reader.heads):
        original = ref.base.prior.estimate(head, torch.from_numpy(x), part, scale)
        for j, name in enumerate(ref.fit.NAMES):
            np.testing.assert_allclose(
                scores[j, :, :, seed], original[name][:, index], rtol=0, atol=2e-6,
            )
    altered = trace.controls(model.reader, x[index] + 1, draws)
    assert not np.array_equal(altered[3], scores[3])


def test_clock_includes_start_and_commit_and_retains_negative_result(model):
    session = model.session()
    clock = iter([0, 80_000_000, 90_000_000, 171_000_000])
    row = trace.measure(session, signal(2), clock.__next__)
    assert row["timing_ns"].tolist() == [80_000_000, 81_000_000]
    held = np.zeros((4, 4, 1, 3, 8), np.float32)
    target = {"scores": row["scores"][-1:], "vectors": row["vectors"][-1:], "held": held}
    batch = {"scores": row["scores"], "vectors": row["vectors"], "held_live": held + 1}
    out = trace.summarize([(target, [row], batch)], ref.wf.old.LIMITS)
    assert not out["pass"] and not out["primary_pass"]
    assert out["time"]["misses"] == 1
    assert out["time"]["p95"] == 81
    assert out["native_prefix"]["comparisons"] == 6
    assert out["matched_held"]["self"]["score_max_error"] == 1
    assert out["matched_held"]["self"]["comparisons"] == 12


@pytest.mark.parametrize("bad", ["truncated", "clock", "shape", "history", "cache", "nan"])
def test_invalid_or_partial_observations_never_count(model, bad):
    row = trace.measure(model.session(), signal(2))
    if bad == "clock":
        row["timing_ns"][0] = 0
    elif bad == "shape":
        row["scores"] = row["scores"].transpose(0, 2, 1)
    elif bad == "history":
        row["previous"][0] = 1
    elif bad == "cache":
        row["cache"][trace.CACHE.index("key_value")] += 1
    elif bad == "nan":
        row["vectors"][0, 0] = np.nan
    else:
        row["scores"] = row["scores"][:1]
    with pytest.raises(ValueError):
        trace.validate_turns([row], [2], model.reader.width, SHAPE)


def test_artifacts_and_attempt_are_exclusive_even_on_interrupt(tmp_path):
    where = tmp_path / "attempt"
    packet = where / "turn.npz"
    with pytest.raises(KeyboardInterrupt):
        with run.attempt(where, {"probe": 1}):
            sha = ref.save(packet, {"v": np.ones(3)})
            raise KeyboardInterrupt
    assert json.loads((where / "stopped.json").read_bytes())["retained"] == ["turn.npz"]
    with pytest.raises(FileExistsError), run.attempt(where, {"probe": 2}):
        pytest.fail("repeated an interrupted timing")
    with pytest.raises(FileExistsError):
        ref.save(packet, {"v": np.zeros(3)})
    np.testing.assert_array_equal(ref.read(packet, sha)["v"], np.ones(3))
    with packet.open("ab") as out:
        out.write(b"changed")
    with pytest.raises(ValueError):
        ref.read(packet, sha)


def test_recording_order_must_match_held_selection(monkeypatch, model):
    monkeypatch.setattr(ref.fit, "RANK", model.reader.rank)
    w = model.reader.width
    row = {
        "positions": np.array([0, 3, 7]),
        "ticks": np.array([2, 1, 2]),
        "pcm_sha256": np.zeros((3, 32), np.uint8),
        "vectors": np.zeros((3, w), np.float32),
        "scores": np.zeros((3, 3, 8), np.float32),
        "history": np.zeros((2, 4, 3, w), np.float32),
        "held": np.zeros((4, 4, 3, 3, 8), np.float32),
    }
    ref.check_reference(row, [2, 1, 2], 8)
    for key, value in (
        ("positions", np.array([0, 7, 3])),
        ("positions", np.array([0, 3, 8])),
        ("ticks", np.array([2, 2, 1])),
        ("history", row["history"][:, :3]),
        ("scores", row["scores"].astype(np.float64)),
    ):
        with pytest.raises(ValueError):
            ref.check_reference(row | {key: value}, [2, 1, 2], 8)


def test_export_reconstructs_all_heads_and_draws_before_subsetting(tmp_path, monkeypatch, model):
    head = model.reader
    monkeypatch.setattr(ref, "VIEWS", head.keys)
    monkeypatch.setattr(ref.fit, "RANK", head.rank)
    actors = np.array([1, 2, 1, 2])
    ids = ["a", "b", "c", "d"]
    domain = "cremad"
    schedule = ref.base.prior.src.prior
    part = {"actors": actors}
    for name in ("self", "foreign"):
        part[name] = np.stack([
            schedule.timeline(domain, ids, actors, s, name == "foreign")
            for s in schedule.PANEL["salts"]
        ])
    rng = np.random.default_rng(319)
    matrices = {
        key: rng.normal(size=(4, len(head.bases[alias].mean))).astype(np.float32)
        for key, alias in zip(head.keys, head.names, strict=True)
    }
    x = np.concatenate([
        trace.project(head.bases[alias], matrices[key], head.power)
        for key, alias in zip(head.keys, head.names, strict=True)
    ], axis=1)
    candidates = []
    for net, scale in head.heads:
        predictions = ref.base.prior.estimate(net, torch.from_numpy(x), part, scale)
        candidates.append(np.stack([predictions[k] for k in ref.fit.NAMES]))
    full = np.stack(candidates)
    path = tmp_path / "synthetic.npz"
    source = {
        "rows": 4, "singletons": 0, "donors": ref.bank.hash_array(np.array([2, 3, 0, 1])),
    }
    meta = {"domain": domain, "features": source, "arm": "cross"}
    expected = ref.base.seal(path, meta, full, True)
    monkeypatch.setattr(ref.fit, "path_for", lambda *_: path)
    monkeypatch.setattr(ref.bank, "verified", lambda d: ({"rows": 4}, matrices.items()))
    monkeypatch.setattr(ref, "recordings", lambda *_: (None, np.zeros((2, 32), np.uint8)))
    row = ref.exported(domain, part, head, source, {}, expected, [2, 3])
    np.testing.assert_array_equal(row["positions"], [0, 2])
    np.testing.assert_array_equal(row["vectors"], x[[0, 2]])
    np.testing.assert_array_equal(row["scores"], ref.trace.baseline(x[[0, 2]], head.heads))
    np.testing.assert_array_equal(row["held"][1, 2, 1], full[:, 1, 2, 2])
    changed = part.copy()
    changed["self"] = np.full_like(part["self"], -1)
    changed["foreign"] = np.full_like(part["foreign"], -1)
    with pytest.raises(ValueError, match="comparison"):
        ref.exported(domain, changed, head, source, {}, expected, [2, 3])


def test_complete_capture_replays_without_models_or_pcm_and_refuses_repeat(tmp_path, monkeypatch, model):
    cfg = {
        "cohort": {
            "order": ["synth"], "ticks": {"synth": [2, 1]}, "turns": 2, "total_ticks": 3,
        },
        "verification": {"limits": ref.wf.old.LIMITS},
    }
    clips = [signal(2), signal(1, 810)]
    projected = np.stack([trace.native_prefixes(model, x)[-1] for x in clips])
    history = np.zeros((2, 4, 2, model.reader.width), np.float32)
    expected = {
        "ticks": np.array([2, 1]), "history": history, "vectors": projected,
        "scores": ref.trace.baseline(projected, model.reader.heads),
        "held": trace.controls(model.reader, projected, history),
    }
    frozen = {"inputs": {"synthetic": True}}
    monkeypatch.setattr(ref, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(ref, "OUT", tmp_path / "result.json")
    monkeypatch.setattr(ref, "provenance", lambda: frozen["inputs"])
    monkeypatch.setattr(run, "peak", lambda: 1024)
    monkeypatch.setattr(run, "pin", lambda path: "synthetic")
    monkeypatch.setattr(run, "build", lambda: model)
    monkeypatch.setattr(run, "prefetch", lambda *_: {"synth": clips})
    monkeypatch.setattr(run.crosswave, "Geometry", lambda: SHAPE)
    host = {"cpu": "Apple M5", "threads": 1}
    refs = {"synth": expected}
    result = run.capture(cfg, host, frozen, refs)
    assert result["arms"]["cross"]["corpora"]["all"]["comparisons"] == 6
    assert result == json.loads(ref.OUT.read_bytes())
    monkeypatch.setattr(run, "build", lambda: pytest.fail("model during replay"))
    monkeypatch.setattr(run, "prefetch", lambda *_: pytest.fail("PCM during replay"))
    assert run.replay(cfg, refs) == result
    with pytest.raises(ValueError, match="spent"):
        run.capture(cfg, host, frozen, refs)
    (ref.CAPTURE / "synth.00.npz").write_bytes(b"truncated synthetic trace")
    with pytest.raises(ValueError):
        run.replay(cfg, refs)
