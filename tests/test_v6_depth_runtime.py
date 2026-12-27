import itertools

import numpy as np
import pytest
import torch

from adaptive_s2s.affect_depth import DepthReader, pool_ticks
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_depth_runtime as run


def example():
    torch.manual_seed(4)
    cfg = EncoderConfig(width=16, heads=2, layers=5, pool_width=8)
    model = StreamingAffect(cfg).eval()
    with torch.no_grad():
        model.pool.output.bias.fill_(2)
        model.pool.output.weight.fill_(0.2)
    heads = {
        f"{view}.{name}.{field}": np.random.default_rng(j).normal(size=shape).astype(np.float32)
        for view in ("middle", "last")
        for j, name in enumerate(("actor", "listener"))
        for field, shape in (("weight", (8, 32)), ("bias", (8,)))
    }
    cal = {"temperature": 3.5, "bias": list(np.arange(0, 0.8, 0.1)), "listener_weight": 0.72}
    state = {"config": vars(cfg), "weights": model.state_dict(), "rank_fusion": {"unused": True}}
    return state, model, heads, cal


@pytest.mark.parametrize(("view", "layers"), [("middle", 4), ("last", 5)])
@torch.inference_mode()
def test_compatible_checkpoint_matches_masked_features_and_deployed_calibration(view, layers):
    state, model, heads, cal = example()
    compiled = run.package(state, heads, view, cal)
    runtime = AffectRuntime.from_checkpoint(compiled)
    assert runtime.model.cfg.layers == len(runtime.model.layers) == layers
    assert runtime.model.pool.adapter is None and runtime.rank_fusion is None
    x = torch.randn(3, 44, 42)
    n = torch.tensor([11, 1, 7])
    mask = torch.arange(11) < n[:, None]
    expected = DepthReader(model)(x)[0][view]
    pooled = pool_ticks(expected, n)
    actor, heard = [
        torch.nn.functional.linear(
            pooled,
            torch.from_numpy(heads[f"{view}.{k}.weight"]),
            torch.from_numpy(heads[f"{view}.{k}.bias"]),
        )
        for k in ("actor", "listener")
    ]
    ref = torch.softmax(
        torch.lerp(actor, heard, cal["listener_weight"]) / cal["temperature"]
        + torch.tensor(cal["bias"], dtype=torch.float32),
        1,
    )
    values, cache = runtime.model.encode(x[:, :4])
    tail, cache = runtime.model.encode(x[:, 4:], cache)
    stream = torch.cat([values, tail], 1)
    torch.testing.assert_close(expected, stream)
    torch.testing.assert_close(pooled, runtime.model.pool(stream, mask))
    torch.testing.assert_close(ref, runtime.probabilities(stream, mask))
    assert len(cache) == layers
    assert len(model.layers) == 5 and model.pool.adapter is not None
    assert state["config"]["layers"] == 5 and model.pool.output.bias.min() == 2


def test_package_rejects_mismatched_selection_and_nonfinite_weights():
    state, _, heads, cal = example()
    with pytest.raises(ValueError):
        run.package(state, heads, "blend", cal)
    heads["middle.actor.bias"][0] = np.nan
    with pytest.raises(ValueError):
        run.package(state, heads, "middle", cal)
    with pytest.raises(ValueError):
        run.package(state, heads, "last", cal | {"temperature": 0})


def test_every_setting_sees_identical_files_in_balanced_blocks():
    blocks = list(run.blocks(96, 8, 773))
    assert len(blocks) == 12
    assert sorted(np.concatenate([indices for indices, _ in blocks])) == list(range(96))
    for start in (0, 6):
        assert {order for _, order in blocks[start : start + 6]} == set(
            itertools.permutations(run.ARMS)
        )
    with pytest.raises(ValueError):
        list(run.blocks(95, 8, 773))


def test_timing_uses_paired_audio_durations_and_preserves_whole_cycles():
    parent = np.arange(1, 25, dtype=float)
    report = run.relative(parent * 0.75, parent)
    np.testing.assert_allclose([report["ratio"], *report["interval"]], 0.75)
    with pytest.raises(ValueError):
        run.relative(parent[:-1], parent)
    with pytest.raises(ValueError):
        run.relative(parent, -parent)
    with pytest.raises(ValueError):
        run.relative(parent[:11], parent[:11])


@torch.inference_mode()
def test_replay_respects_file_order_and_complete_prefixes():
    state, _, heads, cal = example()
    model = AffectRuntime.from_checkpoint(run.package(state, heads, "middle", cal))
    rng = np.random.default_rng(32)
    audio = [rng.normal(size=(n, 1280)).astype(np.float32) for n in (3, 5)]
    meter = run.Playback(model, [3, 5])
    meter.play([1], [audio[1]])
    with pytest.raises(ValueError):
        meter.summary()
    with pytest.raises(ValueError):
        meter.play([1], [audio[1]])
    with pytest.raises(ValueError):
        meter.play([0], [audio[1]])
    meter.play([0], [audio[0]])
    assert meter.summary()["ticks"] == 8 and len(meter.costs) == 2
    for i, x in enumerate(audio):
        direct = model.stream().complete(x.reshape(-1)).predict(len(x))
        np.testing.assert_allclose(np.exp(meter.live[i]), list(direct["probs"].values()), atol=1e-5)
    assert len(meter.ends) == 2


def test_avoid_partial_or_changed_graph(monkeypatch):
    monkeypatch.setattr(run, "metadata", lambda: {"components": "pinned"})
    expected = {
        "inputs": {"components": "pinned"},
        "seed": run.SEED,
        "per_block": run.BLOCK,
        "models": {k: {"files": {}} for k in run.ARMS},
    }
    monkeypatch.setattr(run, "identities", lambda path: {"file": "changed"})
    with pytest.raises(ValueError, match="Unexpected graph"):
        run.replay_models(expected)
    with pytest.raises(ValueError, match="protocol changed"):
        run.replay_models(expected | {"inputs": {}})
