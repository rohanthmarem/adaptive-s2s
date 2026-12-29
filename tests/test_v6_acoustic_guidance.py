from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inkling_duplex import acoustic_generation as decode
from inkling_duplex import acoustic_guidance as guide
from inkling_duplex.timed_bridge import TimedBridge
from inkling_duplex.utterance_bridge import SlotConfig


def test_band_is_relative_to_foreground_probability_not_reference_probability():
    z = torch.tensor([[0.6, 0.36, 0.04], [0.4, 0.4, 0.2]], dtype=torch.float64).log()
    r = torch.tensor([[0.93, 0.0699, 0.0001], [0.6, 0.38, 0.02]], dtype=torch.float64).log()
    rule = guide.Rule()
    all_logits = rule.scores(z, r, False)
    restricted = rule.scores(z, r, True)
    assert all_logits.dtype == restricted.dtype == torch.float32
    expected = torch.softmax(z, -1) ** 2 / torch.softmax(r, -1)
    torch.testing.assert_close(
        torch.softmax(all_logits, -1), (expected / expected.sum(-1, keepdim=True)).float()
    )
    assert all_logits.argmax(-1).tolist() == [2, 2]
    assert restricted.argmax(-1).tolist() == [1, 2]
    assert torch.isfinite(restricted).all()
    assert torch.softmax(restricted, -1)[0, 2] == 0
    assert torch.equal(restricted[1], all_logits[1])


def test_contrast_is_invariant_to_independent_prefix_offsets_and_equal_views():
    torch.manual_seed(812)
    x, y = torch.randn(2, 3, 15)
    rule = guide.Rule()
    for greedy in [True, False]:
        p = rule.scores(x, y, greedy)
        q = rule.scores(x + 21, y - 40, greedy)
        torch.testing.assert_close(p.softmax(-1), q.softmax(-1), atol=1e-6, rtol=5e-6)
        assert torch.equal(guide.Rule(0).scores(x, y, greedy).argmax(-1), x.argmax(-1))
    assert torch.equal(rule.scores(x, x, False), x)


@pytest.mark.parametrize(
    ("gain", "relative"),
    [(-1, 0.1), (float("nan"), 0.1), (1, 0), (1, 1.01), (float("inf"), 0.1), (1, float("nan"))],
)
def test_rule_rejects_invalid_parameters(gain, relative):
    with pytest.raises(ValueError):
        guide.Rule(gain, relative)


def test_malformed_or_nonfinite_scores_are_refused():
    x = torch.ones(2, 5)
    for y in [x[0], x.long(), x[:, :-1]]:
        with pytest.raises(ValueError):
            guide.Rule().scores(x, y, True)
    for y in (x * float("nan"), x * float("inf")):
        with pytest.raises(FloatingPointError):
            guide.Rule().scores(y, x, False)
        with pytest.raises(FloatingPointError):
            guide.Rule().scores(x, y, True)


def streams():
    torch.manual_seed(993)
    slots = torch.randn(2, 2, 10)
    slots[:, :, -3] = 0.32
    slots[:, :, -4] = slots[:, :, -3].cumsum(1)
    slots[1, 1] = 0
    prefix = torch.tensor([[3, 9, 9, 1], [4, 9, 2, 1]])
    anchor = (
        TimedBridge.from_chunks(SlotConfig(10, 1, 8, 6, 9), slots, 0.6).requires_grad_(False).eval()
    )
    return prefix, slots, anchor


@pytest.mark.parametrize("extra", [0, 5])
def test_counterfactuals_change_only_prespecified_audio_slots(extra):
    ids, x, b = streams()
    padded = torch.cat((x[:, :, :-4], torch.ones(2, 2, extra), x[:, :, -4:]), dim=-1)
    padded[1, 1] = 0
    embeddings = torch.randn(2, 4, 6)
    neutral = x.clone()
    neutral[..., :-4] = b.center[:-4]
    neutral[1, 1] = 0
    for mode, expected in [
        ("clock", b.inject(ids, embeddings, neutral)),
        ("audio", b.inject(ids, embeddings, x)),
        ("silent", b.inject(ids, embeddings, x, True)),
    ]:
        result = guide.Reference(b, mode).inject(ids, embeddings, padded)
        assert torch.equal(expected, result)
        assert torch.equal(result[ids != 9], embeddings[ids != 9])
    altered = padded.clone()
    altered[0, :, :-4] += 20
    ref = guide.Reference(b)
    assert torch.equal(ref.inject(ids, embeddings, altered), ref.inject(ids, embeddings, padded))
    altered[1, 1, 0] = 1
    with pytest.raises(ValueError):
        ref.inject(ids, embeddings, altered)
    with pytest.raises(ValueError):
        guide.Reference(b, "all")
    with pytest.raises(ValueError):
        ref.inject(ids, embeddings, x, True)
    with pytest.raises(ValueError):
        ref.inject(ids, embeddings, torch.cat((x[:, :, :1], x), dim=-1))


class Toy:
    def __init__(self):
        self.emb = nn.Embedding(14, 6)
        self.head = nn.Linear(6, 14, bias=False)
        self.events = []

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def model(self, inputs_embeds, use_cache, cache=None):
        if cache is None:
            cache = {"past": 0}
        self.events.append((id(cache), inputs_embeds.clone()))
        history = inputs_embeds.cumsum(1) + cache["past"]
        cache["past"] = history[:, -1:]
        return SimpleNamespace(last_hidden_state=history, cache=cache if use_cache else None)


def test_greedy_branches_read_the_same_emitted_tokens_with_independent_cache_histories():
    ids, x, anchor = streams()
    toy = Toy()
    model = guide.GuidedLM(toy, guide.Rule(), True)
    pair = guide.Branches(anchor, guide.Reference(anchor))
    tokens, sizes = decode.greedy_tokens(model, ids, 0, [13], 5, pair, x)
    assert 1 < sizes.max() <= 5
    assert len(toy.events) == 2 * int(sizes.max())
    assert len({i for i, _ in toy.events}) == 2
    assert not torch.equal(toy.events[0][1], toy.events[1][1])
    for step in range(1, int(sizes.max())):
        left, right = toy.events[step * 2 : step * 2 + 2]
        assert left[0] == toy.events[0][0] != toy.events[1][0] == right[0]
        assert torch.equal(left[1], right[1])
        live = sizes >= step
        assert torch.equal(left[1][live, 0], toy.emb(tokens[live, step - 1]))


@pytest.mark.parametrize("gain", [0, 1])
def test_full_vocabulary_sequence_scores_share_exact_teacher_prefix(gain):
    ids, x, anchor = streams()
    toy = Toy()
    rule = guide.Rule(gain)
    model = guide.GuidedLM(toy, rule, False)
    weak = guide.Reference(anchor)
    bridge = guide.Branches(anchor, weak)
    ids[1, -1] = 0
    answers = torch.tensor([[2, 3, 4], [5, 6, 0]])
    actual = decode.sequence_log_probabilities(model, ids, answers, 0, bridge, x, chunk=2)
    expected = []
    for row in range(2):
        query = ids[row : row + 1, ids[row] != 0]
        target = answers[row][answers[row] != 0]
        emb = toy.emb(query)
        p = anchor.inject(query, emb, x[row : row + 1]).sum(1)
        r = weak.inject(query, emb, x[row : row + 1]).sum(1)
        terms = []
        for item in target:
            terms.append((toy.head(p) * (1 + gain) - gain * toy.head(r)).log_softmax(-1)[0, item])
            p = p + toy.emb(item)
            r = r + toy.emb(item)
        expected.append(torch.stack(terms).mean())
    torch.testing.assert_close(actual, torch.stack(expected))
    if not gain:
        earlier = decode.sequence_log_probabilities(toy, ids, answers, 0, anchor, x, chunk=2)
        assert torch.equal(actual, earlier)


def test_cache_sharing_or_wrong_execution_mode_fails_closed():
    lm = Toy()

    def alias(**kwargs):
        return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"], cache=lm)

    lm.model = alias
    guided = guide.GuidedLM(lm, guide.Rule(), True)
    states = torch.randn(3, 2, 12)
    with pytest.raises(RuntimeError):
        guided.model(inputs_embeds=states, use_cache=True)
    for state in ((lm, lm), (lm,), lm):
        with pytest.raises(ValueError):
            guided.model(inputs_embeds=states, use_cache=True, cache=state)
    with pytest.raises(ValueError):
        guided.model(inputs_embeds=states, use_cache=False)
