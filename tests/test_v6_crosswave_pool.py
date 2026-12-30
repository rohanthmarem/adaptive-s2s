import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from adaptive_s2s import crosswave as wave
from adaptive_s2s.listener_reference import pool as moments
from scripts import v6_crosswave_pool as pool


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def models():
    geometry = wave.Geometry(stem=8, width=16, heads=4, groups=4, kernel=8, rank=2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(296501)
        raw = wave.Context(geometry, causal=True).eval().requires_grad_(False)
    adapted = deepcopy(raw)
    adapted.blocks[7].outer.bias[2].add_(0.25)
    return {"xr": raw, "x": adapted}


def packet(lengths, stem=8):
    counts = np.asarray(lengths, dtype=np.int64)
    rng = np.random.default_rng(81237)
    frames = rng.standard_normal((int(counts.sum()), stem)).astype(np.float16)
    return {"lengths": counts, "frames": frames}


def test_packet_boundary_and_stable_greedy_batches():
    data = packet([4] * 128, 512)
    np.testing.assert_array_equal(pool.check_packet(data), data["lengths"])
    lengths = np.array([1024, 8, 4, 8, 4, 8, 8, 8, 512, 512], np.int64)
    assert list(pool.batches(lengths)) == [[2, 4, 1, 3, 5, 6], [7, 8], [9], [0]]
    assert list(pool.batches(np.array([512, 512, 512]))) == [[0, 1], [2]]
    assert pool.check_packet(packet([1024], 512)).tolist() == [1024]


def test_packet_rejects_partial_ticks_overflow_leakage_and_silent_casts():
    data = packet([4, 8], 512)
    frames = data["frames"]
    for bad in (
        packet([], 512),
        packet([4] * 129, 512),
        packet([1028], 512),
        packet([6, 6], 512),
        packet([12, 0], 512),
        packet([4], 511),
        data | {"labels": np.zeros(2)},
        data | {"lengths": np.array([-4, 16])},
        data | {"lengths": np.array([2**62, 2**62, 12], np.int64)},
        data | {"lengths": np.array([4, 8], np.int32)},
        data | {"lengths": np.array([[4, 8]])},
        data | {"frames": frames.astype(np.float32)},
        data | {"frames": frames[:-1]},
        data | {"frames": np.full_like(frames, np.inf)},
    ):
        with pytest.raises(ValueError):
            pool.check_packet(bad)


def test_mask_compares_against_individual_keys_and_includes_whole_current_tick():
    lengths = np.array([4, 8, 12, 16])
    valid, keep, mask = pool._layout(lengths)
    assert mask.shape == (4, 1, 16, 16)
    assert keep.sum(axis=1).tolist() == [4, 4, 4, 8]
    assert valid.sum(axis=1).tolist() == lengths.tolist()
    for i, end in enumerate(lengths):
        for q in range(16):
            for k in range(16):
                assert mask[i, 0, q, k] == (k < end and k // 4 <= q // 4)


def test_original_order_valid_frames_and_exact_fp32_population_pool(models):
    data = packet([12, 4, 8, 4, 12, 4, 16])
    engine = pool.Engine(models)
    values, evidence, states = engine.probe(data)
    assert tuple(values) == ("xr8", "xr15", "xr18", "x8", "x12", "x15", "x18")
    assert evidence["batches"] == 2
    assert evidence["one_tick_rows"] == 3
    assert evidence["future_rows"] == 4
    assert evidence["prefix_frames"] == 32
    assert evidence["padding_frames"] == 28
    assert evidence["output_sha"] == pool.fingerprint(values)
    assert evidence["input_sha"] == pool.fingerprint(data)
    pool.verify(json.loads(json.dumps(evidence)), 7, 60)
    assert not np.array_equal(values["x8"], values["xr8"])
    for key in pool.KEYS:
        assert values[key].shape == (7, 32)
        assert values[key].dtype == np.float32
        assert values[key].tobytes() == moments(states[key], data["lengths"]).tobytes()
    start = 0
    with torch.inference_mode():
        for i, n in enumerate(data["lengths"]):
            sample = torch.from_numpy(data["frames"][None, start : start + n]).float()
            for name, model in models.items():
                for level, ref in zip((8, 12, 15, 18), model(sample), strict=True):
                    key = f"{name}{level}"
                    if key == "xr12":
                        continue
                    frames = ref[0].numpy()
                    np.testing.assert_allclose(states[key][start : start + n], frames, atol=0.003, rtol=0)
                    expected = np.r_[frames.mean(0), frames.std(0, ddof=0)]
                    np.testing.assert_allclose(values[key][i], expected, atol=0.003, rtol=0)
            start += int(n)
    again, replay = engine.encode(data)
    assert replay == evidence and pool.fingerprint(again) == pool.fingerprint(values)


def test_single_tick_reports_no_future_and_frozen_state_is_rechecked(models):
    engine = pool.Engine(models)
    _, evidence = engine.encode(packet([4]))
    assert evidence["future_rows"] == 0 and evidence["one_tick_rows"] == 1
    models["xr"].blocks[0].train()
    with pytest.raises(ValueError, match="frozen"):
        engine.encode(packet([4]))
    models["xr"].eval().half()
    with pytest.raises(ValueError, match="FP32"):
        engine.encode(packet([4]))


def test_wrong_attention_mask_rejected_even_when_replayed_stably(models):
    def allow_next_tick(layer, args):
        args[1][..., 0, 4] = True

    with models["xr"].blocks[0].register_forward_pre_hook(allow_next_tick):
        with pytest.raises(ValueError, match="independent"):
            pool.Engine(models).encode(packet([8]))


@pytest.mark.parametrize("lengths", ([8], [4, 8]))
def test_late_tick_or_padding_leak_into_short_prefix_is_rejected(models, lengths):
    def leak(model, args, result):
        result[0][0, 0, 0].add_(args[0][0, -1, 0])

    with models["x"].register_forward_hook(leak):
        with pytest.raises(ValueError, match="prefix"):
            pool.Engine(models).encode(packet(lengths))


@pytest.mark.parametrize("mode", ("flip", "tiny", "padding", "nan"))
def test_corruption_fails_before_export(monkeypatch, mode, models):
    original = pool._run
    calls = 0

    def changed(*args):
        nonlocal calls
        calls += 1
        result = original(*args)
        if mode == "flip" and calls <= 2:
            result[0, 0, 0, 0] = -0.0 if calls == 2 else 0.0
        elif mode == "tiny" and calls == 2:
            result[0, 0, 0, 0] = np.nextafter(result[0, 0, 0, 0], np.float32(np.inf))
        elif mode == "padding":
            result[0, 0, -1, 0] = 1
        elif mode == "nan":
            result[0, 0, 0, 0] = np.nan
        return result

    monkeypatch.setattr(pool, "_run", changed)
    with pytest.raises(ValueError, match="replay|padded"):
        pool.Engine(models).encode(packet([4, 8]))


def test_numpy_reader_binds_every_shape_byte_count_and_flag():
    data = packet([4, 8], 512)
    values = {key: np.zeros((2, 2560), np.float32) for key in pool.KEYS}
    evidence = {
        "rows": 2, "frames": 12, "batches": 1, "padding_frames": 4, "prefix_frames": 8,
        "one_tick_rows": 1, "future_rows": 1, "input_sha": pool.fingerprint(data),
        "output_sha": pool.fingerprint(values), "states_sha": "1" * 64,
        "mask": True, "replay": True, "future": True, "pool_replay": True, "padding": True,
    }
    pool.verify(evidence, 2, 12, values, data)
    for field in evidence:
        bad = {k: v for k, v in evidence.items() if k != field}
        with pytest.raises(ValueError):
            pool.verify(bad, 2, 12)
    for patch in (
        {"mask": 1}, {"future": False}, {"batches": 0}, {"prefix_frames": 12},
        {"frames": True}, {"padding_frames": 0}, {"one_tick_rows": 2}, {"states_sha": "a"},
    ):
        with pytest.raises(ValueError):
            pool.verify(evidence | patch, 2, 12, values, data)
    for bad in (
        values | {"xr12": values["x12"]},
        values | {"x15": values["x15"].astype(np.float64)},
        values | {"x12": np.zeros((2, 2559), np.float32)},
        values | {"xr8": np.full((2, 2560), np.nan, np.float32)},
    ):
        with pytest.raises(ValueError):
            pool.validate(bad, 2)
    values["x8"][0, 0] = -0.0
    with pytest.raises(ValueError, match="pooled bytes"):
        pool.verify(evidence, 2, 12, values)
    data["frames"][0, 0] += 1
    with pytest.raises(ValueError, match="packet"):
        pool.verify(evidence, 2, 12, packet=data)
