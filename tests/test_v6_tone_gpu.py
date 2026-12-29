import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from inkling_duplex.tone_readout import ToneReadout
from scripts import v6_tone_gpu as worker


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(29, 6)
        self.head = nn.Linear(6, 29, bias=False)
        self.head.weight = self.embedding.weight
        self.requests = []

    def model(self, inputs_embeds, *, use_cache, cache=None):
        self.requests.append((use_cache, *inputs_embeds.shape[:2]))
        all_states = inputs_embeds.float().cumsum(1)
        if cache is not None:
            all_states += cache
        return SimpleNamespace(
            last_hidden_state=all_states.half(), cache=all_states[:, -1:] if use_cache else None
        )

    def get_output_embeddings(self):
        return self.head

    def get_input_embeddings(self):
        return self.embedding


@pytest.fixture()
def small():
    with torch.random.fork_rng():
        torch.manual_seed(13)
        lm = Causal().requires_grad_(False).half().eval()
    plan = json.loads(Path("experiments/encoder_v6/tone_readout_plan.json").read_bytes())
    cfg = plan["training"] | plan["intervention"] | plan["checks"]
    cfg.update(
        width=6,
        rank=2,
        size=7,
        vocab=29,
        reserved_start=26,
        pad=28,
        stops=[27, 28],
        cap=5,
        prompt=6,
        epochs=2,
        teacher_pack=4,
        head_chunk=21,
        micro_groups=2,
        parameters=36,
    )
    start = ToneReadout(6, 2, 7, 91)
    initial = {k: t.clone() for k, t in start.state_dict().items()}
    support = torch.tensor([4, 6, 1, 3, 5, 17, 9])
    q = torch.tensor([[7, 20, 3, 5, -1, -1], [8, 11, 19, -1, -1, -1], [1, 13, 1, -1, -1, -1]])
    targets = (
        torch.tensor(
            [[[4, 6, 27, -1, -1], [4, 1, 27, -1, -1], [5, 17, 27, -1, -1], [9, 4, 5, 17, 27]]]
        )
        .expand(3, -1, -1)
        .clone()
    )
    targets[1, 0, 1] = 4
    shuffled = torch.tensor([[2, 0, 3, 1], [0, 3, 2, 1], [1, 3, 2, 0]])
    return lm, cfg, initial, support, {"prompts": q, "targets": targets, "shuffled": shuffled}


def test_start_and_bypass_are_exact_and_initial_is_portable(small):
    lm, cfg, start, _support, _batch = small
    for arm in worker.ARMS:
        layer = worker.restore(start, arm, cfg, "cpu")
        assert layer.static == (arm == "static")
        assert torch.equal(layer.A, start["A"]) and layer.A.data_ptr() != start["A"].data_ptr()
        torch.testing.assert_close(
            layer(lm.embedding(torch.tensor([2, 3]))), torch.zeros((2, 4, 7)), atol=0, rtol=0
        )
    assert worker.restore(start, "zero", cfg, "cpu") is None
    with pytest.raises(ValueError):
        worker.restore(start, "unknown", cfg, "cpu")


def test_only_the_designated_training_control_reorders_conditions(small):
    _lm, _cfg, _init, _support, batch = small
    ids = torch.tensor([2, 0])
    candidates = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) / -9
    for arm in worker.ARMS:
        conditional = worker.reorder(candidates, batch["shuffled"][ids], arm)
        expected = (
            candidates
            if arm != "shuffled"
            else torch.stack([candidates[i, j] for i, j in enumerate(batch["shuffled"][ids])])
        )
        assert torch.equal(conditional, expected)


def test_fresh_optimizer_ignores_smoke_and_other_arms(small, tmp_path):
    model, cfg, start, support, batch = small
    expected = worker.audit.model_hash(model)
    corpus = worker.teacher(model, batch, support, cfg)
    stats = worker.smoke(corpus, start, cfg)
    assert stats["end"] < stats["start"] and not start["B"].any()
    fitted = []
    for arm in (*worker.ARMS, "context"):
        path = tmp_path / str(len(fitted))
        live, proof = worker.fit(corpus, batch["shuffled"], start, arm, cfg, path)
        assert live.B.abs().max() > 0 and not start["B"].any()
        assert len(proof["loss"]) == 2 and proof["steps"] == 4
        assert proof["seen"] == 6 and proof["replay"] is True
        assert proof["weight"] == (0 if arm == "diagonal" else 1.25)
        fitted.append(worker.audit.model_hash(live))
    assert len(set(fitted)) == 4 and fitted[-1] == fitted[0]
    assert expected == worker.audit.model_hash(model)


def test_training_visits_whole_quartets_and_last_partial_batch():
    for n in [1, 2, 3, 271]:
        rounds = worker.schedule(n, 4, 5, 7)
        assert len(rounds) == 5
        for order in rounds:
            assert sorted(torch.cat(order).tolist()) == list(range(n))
            assert all(1 <= len(group) <= 4 for group in order)
        if n > 2:
            assert any(
                not torch.equal(torch.cat(order), torch.cat(rounds[0])) for order in rounds[1:]
            )


def test_scores_follow_query_and_reference_order(small):
    lm, cfg, start, support, batch = small
    layer = worker.restore(start, "context", cfg, "cpu")
    with torch.no_grad():
        layer.B.copy_(torch.arange(14, dtype=torch.float32).reshape(7, 2) / 4)
    cache_a = worker.teacher(lm, batch, support, cfg)
    perm = [2, 1, 0, 3]
    other = dict(batch, targets=batch["targets"][:, perm])
    cache_b = worker.teacher(lm, other, support, cfg)
    values = worker.score(cache_a, layer, cfg)
    changed = worker.score(cache_b, layer, cfg)
    assert values.shape == (3, 4, 4, 5) and values.dtype == np.float32
    assert (values <= 1e-5).all() and np.allclose(values[:, :, perm], changed)
    assert not np.array_equal(values[:, 0], values[:, 1])


def test_generation_matches_unbatched_and_excludes_teacher(small):
    lm, cfg, init, support, batch = small
    layers = {}
    for n, arm in enumerate(worker.ARMS):
        layer = worker.restore(init, arm, cfg, "cpu")
        with torch.no_grad():
            layer.B.copy_(torch.arange(14, dtype=torch.float32).reshape(7, 2) * (n + 3))
        layers[arm] = layer
    predicted = worker.greedy(lm, layers, batch["prompts"][1], support, cfg)
    assert lm.requests[0] == (True, 17, 3) and all(x == (True, 17, 1) for x in lm.requests[1:])
    assert set(predicted) == set(worker.OUTPUTS)
    for arm in worker.OUTPUTS:
        assert predicted[arm].dtype == np.int64 and predicted[arm].shape == (4, 5)
        for k in range(4):
            tokens = [8, 11, 19]
            answer = []
            for i in range(cfg["cap"]):
                h = lm.embedding(torch.tensor(tokens)).float().sum(0, keepdim=True).half()
                z = lm.head(h).float()
                if arm != "zero":
                    z[:, support] += layers[arm](h)[:, k]
                token = int(z[0].argmax())
                tokens.append(token)
                answer.append(token)
                if token in cfg["stops"]:
                    break
            assert predicted[arm][k].tolist() == answer + [-1] * (cfg["cap"] - len(answer))


def test_greedy_stops_at_either_delimiter_and_returns_leftmost_tie(small):
    lm, cfg, init, support, batch = small
    layers = {a: worker.restore(init, a, cfg, "cpu") for a in worker.ARMS}
    with torch.no_grad():
        lm.embedding.weight.fill_(1)
        lm.embedding.weight[27:] = 2
    result = worker.greedy(lm, layers, batch["prompts"][1], support, cfg)
    assert all(v.tolist() == [[27, -1, -1, -1, -1]] * 4 for v in result.values())
    with torch.no_grad():
        lm.embedding.weight[28] = 3
    assert (
        worker.greedy(lm, layers, batch["prompts"][2], support, cfg)["zero"].tolist()
        == [[28, -1, -1, -1, -1]] * 4
    )


@pytest.mark.parametrize(
    "broken",
    [
        "wrong_type",
        "empty",
        "misplaced",
        "non_stop",
        "mutated",
        "negative",
        "dupe",
        "missing",
        "gap",
        "adjacent_stop",
        "out_of_range",
        "bad_shuffle",
        "map",
        "wrong_support",
        "nondeterministic",
    ],
)
def test_anonymous_token_guards(small, broken):
    _lm, cfg, start, support, batch = small
    initial = dict(start, support=support)
    if broken == "wrong_type":
        batch["prompts"] = batch["prompts"].int()
    if broken == "empty":
        batch["prompts"][0] = -1
    if broken == "misplaced":
        batch["targets"][1, 1, 1] = -1
    if broken == "non_stop":
        batch["targets"][1, 1, 2] = 12
    if broken == "mutated":
        batch["targets"][2, 2, 0] = 29
    if broken == "negative":
        batch["targets"][1, 2, 0] = -2
    if broken == "dupe":
        batch["targets"][0, 2] = batch["targets"][0, 0]
    if broken == "missing":
        del batch["shuffled"]
    if broken == "gap":
        batch["prompts"][0, 0] = -1
    if broken == "adjacent_stop":
        batch["targets"][0, 3, 2] = 27
    if broken == "out_of_range":
        batch["prompts"][0, 0] = 30
    if broken == "bad_shuffle":
        batch["shuffled"][0] = 1
    if broken == "map":
        batch["order"] = batch["shuffled"]
    if broken == "wrong_support":
        initial["support"][0] = 27
    if broken == "nondeterministic":
        initial["B"][0, 0] = 0.1
    with pytest.raises(ValueError):
        worker.validate(batch, "train", cfg)
        worker.initial(initial, cfg)


def test_reject_dev_with_training_code_mapping(small):
    _, cfg, start, support, batch = small
    worker.validate(batch, "train", cfg)
    assert torch.equal(worker.initial(dict(start, support=support), cfg)[1], support)
    with pytest.raises(ValueError):
        worker.validate(batch, "dev", cfg)
    worker.validate({k: batch[k] for k in ("prompts", "targets")}, "dev", cfg)


def test_reloads_trained_weights_and_replays_all_grids(monkeypatch, tmp_path, small):
    lm, cfg, initial, support, train = small
    dev = {k: v.clone() for k, v in train.items() if k != "shuffled"}
    dev["prompts"][:, 0] += 1
    monkeypatch.setattr(worker, "settings", lambda *args: cfg)
    monkeypatch.setattr(worker, "compile_inputs", lambda *args: (initial, support, train, dev))
    record = worker.experiment(lm, {}, {}, tmp_path, tmp_path)
    assert record["greedy_replay"] and record["unchanged"]
    assert len({s["final"] for s in record["training"].values()}) == 4
    assert {path.name for path in tmp_path.iterdir()} == worker.ARTIFACTS
    assert record["batches"]["dev"]["queries"] == 3
    assert record["batches"]["train"]["tokens"] == int((train["targets"] >= 0).sum())
    for arm in worker.OUTPUTS:
        with np.load(tmp_path / (arm + ".npz"), allow_pickle=False) as scores:
            assert scores["generated"].shape == (3, 4, 5)
            assert scores["token_logp"].shape == (3, 4, 4, 5)
            assert np.isfinite(scores["token_logp"]).all()
            if arm == "zero":
                assert (scores["generated"] == scores["generated"][:, :1]).all()
                assert (scores["token_logp"] == scores["token_logp"][:, :1]).all()
