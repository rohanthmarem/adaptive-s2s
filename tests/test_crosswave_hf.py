import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from adaptive_s2s import crosswave as wave
from adaptive_s2s import crosswave_hf as hf
from adaptive_s2s import crosswave_weights as weights

SHAPE = wave.Geometry(stem=8, width=16, heads=4, groups=4, taps=(1, 2, 3, 4), rank=2)


@pytest.fixture
def original():
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    torch.manual_seed(291123)
    cfg = Wav2Vec2Config(
        hidden_size=16,
        intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        conv_dim=[8] * 7,
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        conv_bias=True,
        num_conv_pos_embeddings=128,
        num_conv_pos_embedding_groups=4,
        mask_time_prob=0.0,
        layerdrop=0.0,
    )
    model = Wav2Vec2Model(cfg).eval().requires_grad_(False)
    for layer in model.feature_extractor.conv_layers:
        layer.conv.bias.normal_(0, 0.2)
    model.feature_projection.projection.bias.normal_(0, 0.2)
    model.encoder.pos_conv_embed.conv.bias.normal_(0, 0.2)
    model.encoder.layer_norm.bias.fill_(7)
    return model


def renamed(state, legacy):
    before = weights.positional_keys(state)
    after = weights.LEGACY if legacy else weights.MODERN
    result = dict(state)
    for src, name in zip(before, after, strict=True):
        result[weights.POSITION + name] = result.pop(src)
    return result


def test_independent_untruncated_transformers_teacher_matches_all_pre_stack_taps(original):
    pcm = torch.randn(2, 80 * 320) * 0.06
    expected = []

    def record(module, args):
        expected.append(args[0].clone())

    hooks = [layer.register_forward_pre_hook(record) for layer in original.encoder.layers[1:]]
    try:
        original(F.pad(pcm, (80, 0)) * 32)
    finally:
        for handle in hooks:
            handle.remove()
    assert len(expected) == 4
    assert abs(expected[-1].mean()) < 2
    for legacy in (True, False):
        state = renamed(original.state_dict(), legacy)
        stem = wave.Stem.from_ssl(state, SHAPE)
        teacher = wave.Context.from_ssl(state, SHAPE)
        prefix = hf.reference_model(state, SHAPE)
        frames, captured = hf.reference(prefix, pcm, SHAPE.taps)
        observed = stem.features(pcm)[0]
        torch.testing.assert_close(observed, frames, rtol=0, atol=2e-5)
        for actual in (teacher(observed), captured):
            for tap, target in zip(actual, expected, strict=True):
                torch.testing.assert_close(tap, target, rtol=0, atol=2e-5)
        full_weight = original.encoder.pos_conv_embed.conv.weight
        torch.testing.assert_close(teacher.position.weight, full_weight, rtol=1e-6, atol=1e-7)
        bias = original.encoder.pos_conv_embed.conv.bias
        assert torch.equal(wave.raw(teacher).position.bias, bias)


def test_pinned_checks_cover_both_lengths_and_adapter_updates(original):
    plan = json.loads(hf.PLAN.read_bytes())
    state = renamed(original.state_dict(), True)
    teacher = wave.Context.from_ssl(state, SHAPE)
    adapter = wave.convert(teacher).adaptation()
    for key, tensor in adapter.items():
        if key.endswith("up.weight"):
            tensor.normal_(0, 0.01)
    result = hf.compare(state, SHAPE, plan["checks"], adapter)
    assert result["parameters"]["trainable"] == sum(t.numel() for t in adapter.values())
    assert set(result["checks"]) == {"48", "260"}
    for report in result["checks"].values():
        for name in ("reset", "reloaded", "future", "waveform_reset"):
            assert report[name] and max(report[name]) == 0
        for name in ("teacher", "teacher_padded", "single", "cached", "merged", "prefix"):
            assert len(report[name]) == 4
        assert len(report["waveform"]) == 3


@pytest.mark.parametrize(
    "missing",
    [
        "encoder.layers.3.attention.q_proj.bias",
        "encoder.layers.2.final_layer_norm.weight",
        "encoder.layers.0.feed_forward.intermediate_dense.bias",
        "feature_projection.projection.bias",
        "encoder.pos_conv_embed.conv.bias",
    ],
)
def test_context_rejects_missing_bias_or_normalization(original, missing):
    state = original.state_dict()
    state.pop(missing)
    with pytest.raises(ValueError, match="Invalid XLS-R weight"):
        wave.Context.from_ssl(state, SHAPE)


def test_stem_rejects_dropped_bias_group_norm_and_nonfinite_weights(original):
    for key in (
        "feature_extractor.conv_layers.0.conv.bias",
        "feature_extractor.conv_layers.6.layer_norm.weight",
        "feature_extractor.conv_layers.5.layer_norm.bias",
    ):
        state = original.state_dict()
        value = state.pop(key)
        for invalid in (None, value[:-1], value.half(), value * torch.nan):
            with pytest.raises(ValueError, match="Invalid XLS-R weight"):
                wave.Stem.from_ssl({**state, key: invalid}, SHAPE)


def test_ambiguous_or_malformed_position_rejected(original):
    state = renamed(original.state_dict(), True)
    g, v = weights.positional_keys(state)
    for extra in (
        {g: state[g][0]},
        {v: state[v][:, :, :-1]},
        {v: torch.zeros_like(state[v])},
        {g: state[g] * torch.nan},
        {weights.POSITION + weights.MODERN[0]: state[g]},
        {weights.POSITION + "weight": state[v]},
    ):
        with pytest.raises(ValueError):
            wave.Context.from_ssl({**state, **extra}, SHAPE)
    state.pop(v)
    with pytest.raises(ValueError):
        wave.Context.from_ssl(state, SHAPE)


def config():
    return {
        "architectures": ["Wav2Vec2ForPreTraining"],
        "model_type": "wav2vec2",
        "conv_dim": [512] * 7,
        "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
        "conv_stride": [5, 2, 2, 2, 2, 2, 2],
        "conv_bias": True,
        "feat_extract_norm": "layer",
        "feat_extract_activation": "gelu",
        "num_feat_extract_layers": 7,
        "hidden_size": 1280,
        "intermediate_size": 5120,
        "num_attention_heads": 16,
        "num_hidden_layers": 48,
        "num_conv_pos_embeddings": 128,
        "num_conv_pos_embedding_groups": 16,
        "do_stable_layer_norm": True,
        "layer_norm_eps": 1e-5,
        "hidden_act": "gelu",
        "torch_dtype": "float32",
    }


def test_model_and_plan_pins_match():
    path = Path("experiments/encoder_v6/crosswave_plan.json")
    assert path == hf.PLAN
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hf.PLAN_SHA
    plan = json.loads(path.read_bytes())
    base = plan["base"]
    assert weights.REVISION == base["revision"]
    assert weights.FILES == {
        base["filename"]: (base["bytes"], base["sha"]),
        base["config_file"]: (base["config_bytes"], base["config_sha"]),
    }
    assert list(wave.Geometry().primary) == plan["context"]["primary_taps"]
    assert list(wave.Geometry().taps) == plan["context"]["taps"]
    weights.validate_config(config())
    for invalid in (
        {"conv_bias": False},
        {"feat_extract_norm": "group"},
        {"do_stable_layer_norm": False},
        {"num_conv_pos_embeddings": 129},
        {"hidden_act": "silu"},
        {"num_hidden_layers": 18},
    ):
        with pytest.raises(ValueError):
            weights.validate_config({**config(), **invalid})


def point_to_fixture(tmp_path, monkeypatch, state):
    (tmp_path / weights.CONFIG).write_text(json.dumps(config()))
    torch.save(state, tmp_path / weights.CHECKPOINT)
    for name in (weights.CONFIG, weights.CHECKPOINT):
        data = (tmp_path / name).read_bytes()
        monkeypatch.setitem(weights.FILES, name, (len(data), hashlib.sha256(data).hexdigest()))


def test_local_only_weights_only_checked_loader(original, monkeypatch, tmp_path):
    bare = original.state_dict()
    wrapped = {"wav2vec2." + key: value for key, value in bare.items()}
    wrapped["project_q.bias"] = torch.randn(3)
    point_to_fixture(tmp_path, monkeypatch, wrapped)
    load = torch.load
    calls = []

    def recording(path, **kwargs):
        calls.append((path, kwargs))
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", recording)
    state = weights.read_checkpoint(tmp_path)
    assert calls == [
        (tmp_path / weights.CHECKPOINT, {"map_location": "cpu", "weights_only": True, "mmap": True})
    ]
    assert state.keys() == bare.keys()
    assert all(torch.equal(value, bare[key]) for key, value in state.items())
    for bad in (bare, {**wrapped, **bare}):
        point_to_fixture(tmp_path, monkeypatch, bad)
        with pytest.raises(ValueError, match="backbone"):
            weights.read_checkpoint(tmp_path)


@pytest.mark.parametrize("name", [weights.CONFIG, weights.CHECKPOINT])
@pytest.mark.parametrize("truncate", [False, True])
def test_tampered_input_stops_before_deserialization(monkeypatch, tmp_path, name, truncate):
    point_to_fixture(tmp_path, monkeypatch, {"wav2vec2.value": torch.ones(1)})
    path = tmp_path / name
    data = path.read_bytes()
    path.write_bytes(data[:-1] if truncate else data[:-1] + bytes([data[-1] ^ 1]))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match="Wrong size" if truncate else "Wrong hash"):
        weights.read_checkpoint(tmp_path)


def test_pinned_gate_fails_closed_for_nonfinite_missing_and_oversized_errors():
    ok = torch.ones(3)
    for alternative in ((), (ok * torch.nan,), (ok * 1.1,), (ok[1:],), (ok.double(),)):
        with pytest.raises(ValueError):
            hf.gaps((ok,), alternative, 0.003)
