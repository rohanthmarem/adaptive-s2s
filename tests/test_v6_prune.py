import dataclasses

import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts.v6_prune import agreement, audit, export, greedy, route, windows


def toy():
    torch.manual_seed(33)
    model = StreamingAffect(EncoderConfig(width=16, layers=4, heads=2)).eval()
    with torch.no_grad():
        for p in model.layers[1].parameters():
            p.zero_()
    return model, torch.randn(7, 40, 42)


def test_greedy_finds_identity_and_retains_order_without_changing_parent():
    model, batch = toy()
    ref = model.encode(batch)[0]
    keep, history = greedy(model, batch, 3, 3)
    assert keep == [0, 2, 3] and len(history) == 1 and history[0]["removed"] == 1
    torch.testing.assert_close(ref, model.encode(batch)[0])
    torch.testing.assert_close(route(model, batch, keep, 3), ref)
    for bad in ([], [0, 2, 1], [1, 1, 2], [-1, 0], [4]):
        with pytest.raises(ValueError):
            route(model, batch, bad, 1)
    assert len(model.layers) == 4


def test_shorter_export_is_exact_and_streamable(tmp_path):
    model, x = toy()
    name = tmp_path / "encoded.pt"
    old = {"weights": model.state_dict(), "config": dataclasses.asdict(model.cfg),
           "pretraining": {"index_sha": "index"}}
    export(old, [0, 3], "parent", name)
    new = torch.load(name, map_location="cpu", weights_only=True)
    child = StreamingAffect(EncoderConfig(**new["config"])).eval()
    child.load_state_dict(new["weights"])
    assert new["pretraining"]["index_sha"] == "index" and len(child.layers) == 2
    assert new["pruning"]["blocks"] == [0, 3] and new["pruning"]["parent"] == "parent"
    a, cache = child.encode(x[:, :12])
    b, _ = child.encode(x[:, 12:], cache)
    torch.testing.assert_close(torch.cat((a, b), 1), route(model, x, [0, 3], 3), atol=2e-6, rtol=1e-5)
    report = audit(model, x, {"prefix": [0, 1], "chosen": [0, 3]}, 3)
    assert set(report) == {"prefix", "chosen"}
    assert old["config"]["layers"] == 4
    with pytest.raises(ValueError, match="duplicate"):
        export(old, [0, 3], "parent", name)


def test_search_does_not_see_audit_windows_and_offset_does_not_change_score():
    import numpy as np

    sample = np.zeros((6, 3, 4, 42), np.int8)
    sample[:, 0, 0, 0] = np.arange(6)
    fit, test = windows(sample, 2, 4, seed=5)
    assert not set(fit[:, 0, 0].tolist()).intersection(test[:, 0, 0].tolist())
    values = torch.randn((5, 10, 6))
    metric = agreement(values, 2 * values + 5)
    assert metric["score"] == pytest.approx(1., abs=2e-6)
    assert agreement(values, -values)["score"] == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        windows(sample, 5, 2, seed=5)
