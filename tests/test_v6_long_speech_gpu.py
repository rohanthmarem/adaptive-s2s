from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from adaptive_s2s import gated_wave as wave
from adaptive_s2s.listener_reference import pool
from adaptive_s2s.voice_directions import direction
from scripts import v6_long_speech_gpu as gpu

SHAPE = wave.Geometry(
    stem=12,
    width=16,
    heads=2,
    groups=4,
    kernel=8,
    buckets=16,
    distance=32,
    rank=2,
    taps=(4, 8, 16, 24),
)


@pytest.fixture
def models():
    with torch.random.fork_rng():
        torch.manual_seed(929)
        output = {
            name: wave.GatedContext(replace(SHAPE, taps=taps), causal=True)
            .requires_grad_(False)
            .eval()
            for name, taps in gpu.TAPS.items()
        }
        return output


@pytest.fixture
def samples():
    return np.random.default_rng(451).normal(size=(20, SHAPE.stem)).astype(np.float16)


def test_top_is_a_unit_direction_per_frame_before_pooling(models, samples):
    features = gpu.encode(models, samples, "cpu")
    assert list(features) == list(gpu.NAMES)
    assert all(v.shape == (32,) and v.dtype == np.float32 for v in features.values())
    for name, model in models.items():
        layers = model(torch.from_numpy(samples).float()[None])
        for tag, x in zip(gpu.KEYS[name], layers, strict=True):
            target = direction(x) if tag == "pair24" else x
            expected = pool(target[0].numpy(), np.array([len(samples)]))
            np.testing.assert_allclose(features[tag], expected[0], rtol=2e-5, atol=1e-6)
            if tag == "pair24":
                assert not np.allclose(
                    features[tag], pool(x[0].numpy(), np.array([len(samples)]))[0]
                )


def test_rolled_chunks_match_including_current_full_tick_and_reset(models, samples):
    outputs = gpu.encode(models, samples, "cpu")
    for key, model in models.items():
        cache = None
        h = []
        for frame in torch.from_numpy(samples).float().split(4):
            values, cache = model.step(frame[None], cache)
            h.append(values)
        for name, column in zip(gpu.KEYS[key], zip(*h, strict=True), strict=True):
            all_ticks = torch.cat(column, 1)
            current = direction(all_ticks) if name == "pair24" else all_ticks
            np.testing.assert_allclose(
                pool(current[0].numpy(), np.array([len(samples)]))[0],
                outputs[name],
                rtol=5e-5,
                atol=1e-5,
            )
    gpu.encode(models, -samples, "cpu")
    for name, y in gpu.encode(models, samples, "cpu").items():
        np.testing.assert_array_equal(y, outputs[name])


@pytest.mark.parametrize(
    "error",
    [
        "empty",
        "dtype",
        "width",
        "rank",
        "ticks",
        "nan",
        "too_long",
        "missing",
        "extra",
        "unfrozen",
        "unrestricted",
        "wrong_layer",
        "training",
    ],
)
def test_invalid_states(models, samples, error):
    if error == "empty":
        samples = samples[:0]
    if error == "dtype":
        samples = samples.astype(np.float32)
    if error == "width":
        samples = samples[:, 1:]
    if error == "rank":
        samples = samples[None]
    if error == "ticks":
        samples = samples[1:]
    if error == "nan":
        samples[1, 1] = np.nan
    if error == "too_long":
        samples = np.zeros((1126 * 4, SHAPE.stem), np.float16)
    if error == "missing":
        del models["raw"]
    if error == "extra":
        models["test"] = models["raw"]
    if error == "unfrozen":
        models["raw"].requires_grad_(True)
    if error == "unrestricted":
        models["raw"].causal = False
    if error == "wrong_layer":
        models["raw"].shape = replace(SHAPE, taps=(8, 12, 16))
    if error == "training":
        models["raw"].train()
    with pytest.raises(ValueError):
        gpu.encode(models, samples, "cpu")


@pytest.mark.parametrize(
    "error",
    [
        "empty",
        "short",
        "dtype",
        "extra",
        "nonfinite",
        "wrong",
        "negative_width",
        "missing",
        "unlabelled",
        "first",
    ],
)
def test_invalid_return_is_rejected(error):
    packed = {k: np.zeros((280, 2048), np.float32) for k in gpu.NAMES}
    proof = {k: np.zeros((3, 2048), np.float32) for k in gpu.NAMES}
    gpu.validate(packed, proof)
    if error == "empty":
        packed = {}
    if error == "short":
        packed["wf8"] = packed["wf8"][:-1]
    if error == "dtype":
        packed["wf8"] = packed["wf8"].astype(np.float16)
    if error == "extra":
        packed["labels"] = packed["wf8"]
    if error == "nonfinite":
        packed["pair24"][0, 4] = np.inf
    if error == "wrong":
        proof["raw4"] = packed["wf8"]
    if error == "negative_width":
        proof["wf4"] = proof["wf4"][:, 1:]
    if error == "missing":
        del proof["wf4"]
    if error == "unlabelled":
        packed["wf16"][0, 1028] = -1
    if error == "first":
        packed["pair24"][1, :1024] = 1
    with pytest.raises(ValueError):
        gpu.validate(packed, proof)


def test_full_repeat_requires_bits_in_every_branch(models, samples):
    first = gpu.encode(models, samples, "cpu")
    assert gpu.compare(first, first, 0) == 0
    alt = {k: v.copy() for k, v in first.items()}
    alt["raw8"][0] += 0.002
    assert gpu.compare(first, alt, 0.003) == pytest.approx(0.002, abs=1e-6)
    with pytest.raises(ValueError):
        gpu.compare(first, alt, 0)
    alt["wf16"][2] = np.nan
    with pytest.raises(ValueError):
        gpu.compare(first, alt, 0.003)
    del alt["raw8"]
    with pytest.raises(ValueError):
        gpu.compare(first, alt, 0.003)
