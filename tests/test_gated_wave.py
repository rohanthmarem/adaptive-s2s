from dataclasses import replace

import pytest
import torch

from adaptive_s2s import gated_wave as wave


def geometry():
    return wave.Geometry(
        stem=12,
        width=16,
        heads=4,
        groups=4,
        kernel=8,
        buckets=12,
        distance=24,
        taps=(1, 2, 3),
        rank=2,
    )


@pytest.fixture()
def teacher():
    torch.manual_seed(721)
    return wave.GatedContext(geometry()).eval().requires_grad_(False)


def test_relative_buckets_distinguish_past_and_future_without_overflow():
    k = wave.buckets(torch.tensor([-1000, -24, -3, -2, -1, 0, 1, 2, 3, 24, 1000]), geometry())
    assert k.tolist() == [5, 5, 3, 2, 1, 0, 7, 8, 9, 11, 11]


@pytest.mark.parametrize(
    "kw",
    [
        {"width": 17},
        {"taps": (1, 1)},
        {"taps": (0,)},
        {"taps": ()},
        {"rank": -1},
        {"heads": 0},
        {"groups": 3},
        {"kernel": 7},
        {"buckets": 10},
        {"distance": 2},
    ],
)
def test_invalid_shapes(kw):
    with pytest.raises(ValueError):
        replace(geometry(), **kw)


def test_offline_convolution_and_relative_gates_match_independent_transformers_implementation():
    from transformers import WavLMConfig, WavLMModel

    torch.manual_seed(174)
    config = WavLMConfig(
        hidden_size=16,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        conv_dim=[12],
        conv_stride=[2],
        conv_kernel=[3],
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        conv_bias=False,
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=4,
        num_buckets=12,
        max_bucket_distance=24,
        mask_time_prob=0.0,
        layerdrop=0.0,
    )
    ref = WavLMModel(config).eval()
    weights = ref.state_dict()
    converted = wave.GatedContext.from_ssl(weights, geometry())
    x = torch.randn(2, 32, 12)
    with torch.no_grad():
        projected = ref.feature_projection(x)[0]
        reference = []
        handles = [
            block.register_forward_hook(lambda module, args, out: reference.append(out[0]))
            for block in ref.encoder.layers[:3]
        ]
        ref.encoder(projected)
        for h in handles:
            h.remove()
        actual = converted(x)
    assert len(actual) == len(reference) == 3
    for one, two in zip(actual, reference, strict=True):
        torch.testing.assert_close(one, two, atol=2e-6, rtol=1e-5)
    root = "encoder.pos_conv_embed.conv."
    for index, old in enumerate(("weight_g", "weight_v")):
        key = root + "parametrizations.weight.original" + str(index)
        if key in weights:
            weights[root + old] = weights.pop(key)
    restored = wave.GatedContext.from_ssl(weights, geometry())
    assert all(torch.equal(a, b) for a, b in zip(actual, restored(x), strict=True))
    weights.pop("encoder.layers.1.attention.k_proj.bias")
    with pytest.raises(ValueError):
        wave.GatedContext.from_ssl(weights, geometry())


def test_padding_is_inert_for_teacher_and_student(teacher):
    for model in (teacher, wave.convert(teacher)):
        x = torch.randn(2, 32, 12)
        lengths = torch.tensor([12, 32])
        y = model(x, lengths)
        x[0, 12:] = 1000.0
        z = model(x, lengths)
        for a, b, c in zip(y, z, model(x[:1, :12]), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(a[:1, :12], c, rtol=1e-5, atol=1e-6)
            assert torch.count_nonzero(a[0, 12:]) == 0


def test_all_causal_features_match_streams_and_ignore_later_ticks(teacher):
    x = torch.randn(2, 48, 12)
    frozen = teacher(x)
    model = wave.convert(teacher).eval()
    result = model(x)
    state = None
    saved = []
    for tick in x.split(4, dim=1):
        out, state = model.step(tick, state)
        saved.append(out)
    assert state.offset == 48
    assert state.tail.shape == (2, 16, 4)
    assert all(k.shape == v.shape == (2, 4, 48, 4) for k, v in state.layers)
    erased = x.clone()
    erased[:, 20:] = 0
    after = model(erased)
    assert not torch.allclose(frozen[0][:, :20], teacher(erased)[0][:, :20])
    for a, b, streams in zip(result, after, zip(*saved, strict=True), strict=True):
        torch.testing.assert_close(a, torch.cat(streams, 1), atol=2e-6, rtol=1e-5)
        assert torch.equal(a[:, :20], b[:, :20])
    _, one = model.step(x[:, :4])
    _, two = model.step(x[:, 4:8], one)
    assert one.offset == 4 and two.offset == 8
    assert torch.equal(one.tail, model.step(x[:, :4])[1].tail)


def test_frozen_paths_trainable_paths_and_restore(teacher):
    original = {k: v.clone() for k, v in teacher.state_dict().items()}
    m = wave.convert(teacher)
    values = dict(m.named_parameters())
    tuned = {k: v for k, v in values.items() if v.requires_grad}
    assert len([k for k in tuned if k.endswith("up.weight")]) == 18
    assert "position.weight" in tuned and "bias.weight" in tuned
    assert all(
        (
            "gate" in k
            or "norm" in k
            or "position." in k
            or k == "bias.weight"
            or k.endswith(("up.weight", "down.weight"))
        )
        for k in tuned
    )
    opt = torch.optim.AdamW(tuned.values(), lr=0.001)
    x = torch.randn(2, 24, 12)
    for _ in range(2):
        opt.zero_grad()
        error = sum((t - o).square().mean() for t, o in zip(m(x), teacher(x), strict=True))
        error.backward()
        assert all(t.grad is not None and t.grad.isfinite().all() for t in tuned.values())
        opt.step()
    assert all(t.grad.abs().max() > 0 for t in tuned.values())
    assert all(torch.equal(original[k], v) for k, v in teacher.state_dict().items())
    clone = wave.convert(teacher)
    wave.load_adaptation(clone, tuned)
    assert all(torch.equal(a, b) for a, b in zip(m(x), clone(x), strict=True))
    merged = wave.merge(clone)
    for a, b in zip(m(x), merged(x), strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-5)
    assert not any(p.requires_grad for p in merged.parameters())
    with pytest.raises(ValueError):
        wave.load_adaptation(m, dict(list(tuned.items())[1:]))


def test_incompatible_state_and_tick_alignment_rejected(teacher):
    x = torch.randn(2, 8, 12)
    m = wave.convert(teacher)
    with pytest.raises(ValueError):
        teacher.step(x[:, :4])
    with pytest.raises(ValueError):
        wave.convert(m)
    with pytest.raises(ValueError):
        m.step(x)
    _, s = m.step(x[:, :4])
    for state in [
        replace(s, offset=8),
        replace(s, layers=s.layers[:-1]),
        replace(s, tail=s.tail[:1]),
    ]:
        with pytest.raises(ValueError):
            m.step(x[:, :4], state)
    for n in [[0, 4], [4, 12], [4, 7], [4], [4.0, 8.0]]:
        with pytest.raises(ValueError):
            m(x, torch.tensor(n))
    for bad in [x[:, :5], x[:, :0], x[:, :, :8], x[0]]:
        with pytest.raises(ValueError):
            m(bad)
