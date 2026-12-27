import pytest
import torch
from torch.nn.functional import layer_norm

from adaptive_s2s.affect_depth import DepthReader, pool_ticks
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def network(depth=5):
    with torch.random.fork_rng():
        torch.manual_seed(121)
        return StreamingAffect(EncoderConfig(width=16, layers=depth, heads=2)).eval()


def test_full_depth_matches_the_existing_encoder_and_both_caches():
    model = network()
    probe = DepthReader(model)
    x = torch.randn(2, 36, 42)
    actual, cache = probe(x)
    assert probe.depths == (2, 4, 5)
    expected, states = model.encode(x)
    torch.testing.assert_close(actual["last"], expected)
    torch.testing.assert_close(states, cache)
    torch.testing.assert_close(actual["blend"], (actual["early"] + actual["middle"] + expected) / 3)
    small = DepthReader(model, "early")
    assert len(small.layers) == 2
    assert sum(p.numel() for p in small.parameters()) < sum(p.numel() for p in probe.parameters())
    early, prefix = small(x)
    assert set(early) == {"early"}
    torch.testing.assert_close(early["early"], actual["early"])
    torch.testing.assert_close(prefix, cache[:2])


@pytest.mark.parametrize("exit", ["early", "middle", "last", "blend", None])
def test_past_states_do_not_depend_on_future_pcm_or_chunk_sizes(exit):
    reader = DepthReader(network(6), exit)
    x = torch.randn(2, 48, 42)
    whole, _ = reader(x)
    parts = []
    cache = None
    for chunk in x.split((4, 24, 8, 12), 1):
        result, cache = reader(chunk, cache)
        parts.append(result)
    y = x.clone()
    y[:, 20:] = torch.randn_like(y[:, 20:]) * 20
    another, _ = reader(y)
    for key, expected in whole.items():
        torch.testing.assert_close(expected, torch.cat([p[key] for p in parts], 1))
        torch.testing.assert_close(expected[:, :5], another[key][:, :5])


def test_padding_cannot_move_a_utterance_statistic():
    values = torch.randn(2, 12, 7)
    ticks = torch.tensor([1, 8])
    before = pool_ticks(values, ticks)
    for i, n in enumerate(ticks.tolist()):
        v = values[i, :n]
        wanted = torch.cat((v.mean(0), (v.var(0, correction=0) + 1e-5).sqrt()))
        torch.testing.assert_close(before[i], layer_norm(wanted, (14,)))
        values[i, n:] = torch.nan
    torch.testing.assert_close(before, pool_ticks(values, ticks))


def test_mistakes_fail_at_the_stream_boundary():
    net = network()
    with pytest.raises(ValueError):
        DepthReader(net.train())
    with pytest.raises(ValueError):
        DepthReader(network(2))
    with pytest.raises(ValueError):
        DepthReader(net.eval(), "invalid")
    reader = DepthReader(net.eval())
    with pytest.raises(ValueError):
        reader(torch.zeros(2, 13, 42))
    with pytest.raises(ValueError):
        reader(torch.zeros(2, 12, 42), ())
    for lengths in [
        torch.tensor([2]),
        torch.tensor([2, 4]),
        torch.tensor([1, 0]),
        torch.tensor([1.0, 2.0]),
    ]:
        with pytest.raises(ValueError):
            pool_ticks(torch.zeros(2, 3, 5), lengths)


def test_statistics_equal_unweighted_release_at_full_depth():
    from scripts.v6_transfer_body import pooled

    model = network(6)
    x = torch.randn(3, 28, 42)
    lengths = torch.tensor([7, 3, 1])
    last = DepthReader(model)(x)[0]["last"]
    expected = pooled(model, "uniform")(
        model.encode(x)[0], torch.arange(7)[None, :] < lengths[:, None]
    )
    torch.testing.assert_close(pool_ticks(last, lengths), expected, atol=2e-5, rtol=2e-5)


def test_depth_order_batching_and_selection_match_the_protocol(monkeypatch):
    from pathlib import Path

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts import v6_affect_depth as trial

    trial.check()
    model = DepthReader(network(5))
    rows = [
        np.random.default_rng(i).normal(size=(n * 4, 42)).astype(np.float32)
        for i, n in enumerate([8, 2, 11, 3, 3])
    ]
    small = trial.extract(model, rows, limit=1)
    both = trial.extract(model, rows, limit=64)
    for key in small:
        np.testing.assert_allclose(small[key], both[key], atol=1e-5, rtol=1e-5)
    grid = [
        {"loss": float(i), "view": name, "l2": l2}
        for i, name in enumerate(trial.VIEWS)
        for l2 in (0.001, 0.01, 0.1)
    ]
    grid[4]["loss"] = -2
    grid[10]["loss"] = -3
    assert trial.choose(grid) == {
        "early": 0,
        "middle": 4,
        "last": 6,
        "blend": 10,
        "exit": 4,
        "select": 10,
    }
    for bad in (grid[:-1], grid[::-1], [grid[0] | {"loss": np.nan}, *grid[1:]]):
        with pytest.raises(ValueError):
            trial.choose(bad)


def test_majority_requires_over_half_even_when_abstentions_are_present(monkeypatch):
    from pathlib import Path

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts.v6_affect_depth_score import measure

    scores = np.array([[4, 0], [0, 4], [4, 0], [4, 0]], dtype=float)
    votes = np.array([[0.5, 0.5], [0.2, 0.8], [0.8, 0.2], [0, 0]])
    metrics = measure(
        scores, scores, votes, np.array([0, 1, 1, 0]), np.array([False, True, False, False])
    )
    assert np.isfinite(metrics["listener_ce"]).tolist() == [True, True, True, False]
    np.testing.assert_array_equal(metrics["majority_accuracy"], [np.nan, 1, np.nan, np.nan])
    assert metrics["expected_agreement"][0] == pytest.approx(0.5)
    assert metrics["actor_accuracy"].tolist() == [1, 1, 0, 1]
    with pytest.raises(ValueError):
        measure(scores, scores, votes, np.array([0, 1, 1, 0]), np.array([False, True, True, True]))


def test_cluster_interval_is_paired_and_clip_weighted(monkeypatch):
    from pathlib import Path

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts.v6_affect_depth_score import Resampling

    actors = np.array(["a", "a", "a", "b"])
    paired = Resampling(actors, np.random.default_rng(123))
    values = np.array([0.1, 0.2, 0.3, 0.6])
    est, dist = paired.draw(values)
    assert est == pytest.approx(0.3)
    assert np.unique(dist.round(6)).tolist() == [0.2, 0.3, 0.6]
    np.testing.assert_array_equal(paired.draw(values - values)[1], np.zeros(len(dist)))
    with pytest.raises(ValueError):
        paired.draw(values[:2])


def test_source_comparison_averages_domain_risks_before_italian_transfer(monkeypatch):
    from pathlib import Path

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts.v6_affect_depth_score import Population, comparisons

    values = {"base": {}, "blend": {}}
    cohorts = {}
    for key, n, delta in [("cremad", 8, 0.2), ("ravdess", 4, -0.4), ("italian", 12, 0.9)]:
        actors = np.arange(n) % 2
        cohorts[key] = Population(actors, actors, np.eye(2)[actors], actors == 0, actors == 0)
        values["base"][key] = {"listener_ce": np.ones(n)}
        values["blend"][key] = {"listener_ce": np.full(n, 1 + delta)}
    pair = comparisons([("blend", "base")], values, cohorts)["blend-base"]
    assert pair["source_risk"]["value"] == pytest.approx(-0.1)
    assert pair["source_risk"]["ci"] == pytest.approx([-0.1, -0.1])
    assert pair["italian"]["listener_ce"]["value"] == pytest.approx(0.9)
    assert pair["ravdess"]["listener_ce"]["actors_lower"] == 2
