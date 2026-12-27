import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import reasoning_prosem_contrasts as prompt
from scripts import v6_binding_data as data
from scripts import v6_binding_gpu as fit
from scripts import v6_binding_report as report


def render(system, text, count):
    start, pad, end = data.CFG["audio_start_pad_end"]
    return [
        22 if "HK" in system else 15,
        *([start] + [pad] * count + [end] if count else []),
        len(text),
        9,
    ]


def pairs(n=9):
    return {"pairs": torch.arange(2 * n).reshape(n, 2), "n": 2 * n}


def test_balanced_prompt_coverage_seed_and_fixed_control():
    rows = pairs(343)
    for epoch in (1, 2):
        balanced = fit.schedule(rows["pairs"], epoch, "balanced", data.SPEC["train"])
        fixed = fit.schedule(rows["pairs"], epoch, "first_twice", data.SPEC["train"])
        shuffled = fit.schedule(rows["pairs"], epoch, "scrambled", data.SPEC["train"])
        assert len(balanced) == len(fixed) == len(shuffled) == 1372
        assert len({x[0] for x in balanced}) == 2
        assert {x[1] for x in fixed} == {0}
        for i, (variant, order, record, sound, target) in enumerate(balanced):
            pair = i // 4
            assert variant == prompt.train_variant(pair, epoch)
            assert sound == record == i // 2
            assert order == i % 2
            label = prompt.WH if record % 2 == 0 else prompt.YN
            assert target == prompt.target(label, variant, order)
            assert fixed[i] == (variant, 0, record, record, prompt.target(label, variant, 0))
            assert shuffled[i][:3] == balanced[i][:3]
            assert shuffled[i][-1] == target
            assert shuffled[i][3] // 2 == pair
        assert sum(s != r for _, _, r, s, _ in shuffled) == 171 * 4
        assert sorted(x[3] for x in shuffled) == sorted(x[3] for x in balanced)
    with pytest.raises(ValueError):
        fit.schedule(rows["pairs"], 0, "balanced", data.SPEC["train"])
    with pytest.raises(ValueError):
        fit.schedule(rows["pairs"], 1, "mixed", data.SPEC["train"])


def test_prompts_identical_within_transcript_without_target_access():
    texts = ["어디 가요", "어디 가요", "언제 가요", "언제 가요"]
    table = data.table(texts, "test", render)
    assert len(table) == len(data.variants("test")) * 4
    for key, row in table.items():
        assert row.shape[:2] == (4, 2)
        assert np.array_equal(row[0], row[1])
        assert np.array_equal(row[2], row[3])
        if key.startswith("audio."):
            assert np.all((row == data.CFG["audio_start_pad_end"][1]).sum(-1) == 8)
        else:
            assert not (row == data.CFG["audio_start_pad_end"][1]).any()
    with pytest.raises(ValueError):
        data.table(texts, "test", lambda system, text, n: render(system, text, 0))
    with pytest.raises(ValueError):
        data.table(["어디 가요 wh"], "train", render)
    with pytest.raises(ValueError):
        data.annotations("MALE", "test", [], {})


def test_disjoint_split_inventory_and_held_targets_excluded():
    text = ["가", "가", "나", "나"]
    table = data.table(text, "test", render)
    table.update({name: np.zeros((4, 8, 8), np.uint8) for name in fit.CODE_FIELDS})
    fit.validate(table, "test", 4, data.CFG)
    for bad in (
        {"groups": np.arange(4)},
        {"labels": np.array([2, 1, 2, 1])},
        {"pairs": pairs(2)["pairs"].numpy()},
        {"id": np.arange(4)},
    ):
        with pytest.raises(ValueError):
            fit.validate(table | bad, "test", 4, data.CFG)
    for key in fit.CODE_FIELDS:
        with pytest.raises(ValueError):
            fit.validate(table | {key: np.full((4, 8, 8), 128, np.uint8)}, "test", 4, data.CFG)
        with pytest.raises(ValueError):
            fit.validate(table | {key: np.zeros((4, 8, 8))}, "test", 4, data.CFG)
    table["audio.legacy"][0, 0, 2] = data.CFG["pad"]
    with pytest.raises(ValueError):
        fit.validate(table, "test", 4, data.CFG)


def test_score_is_native_and_all_four_predictions_must_hold():
    variant = "test_both"
    a, b = prompt.choices(variant)
    logits = np.array([[[3.0, 0.0], [0.0, 2.0]], [[0.0, 2.0], [3.0, 0.0]]] * 4, np.float32)
    top = np.array([[a, b], [b, a]] * 4)
    top[1, 1] = 111
    logits[2:4] = logits[2:4, ::-1]
    top[2:4] = top[2:4, ::-1]
    logits[4, 1] = [1, 1]
    top[4, 1] = a
    pair = pairs(4)["pairs"].numpy()
    result = report.audit(variant, pair, logits, top)
    assert result["native"].tolist() == [False, False, False, True]
    assert result["restricted"].tolist() == [True, False, False, True]
    assert result["swapped"].tolist() == [False, True, False, False]
    assert result["hits"].tolist() == [3, 0, 3, 4]
    assert result["report"]["ordered"] == 0.75
    top[0, 0] = b
    with pytest.raises(ValueError):
        report.audit(variant, pair, logits, top)


def test_lexicographic_dev_selection_without_pair_ranking_shortcuts():
    curve = [(11, 19, 187), (12, 12, 137), (12, 15, 135), (12, 15, 135)]
    assert fit.select(curve) == 3
    assert fit.select(curve + [(12, 15, 136)]) == 5
    assert fit.select(curve + [(12, 16, 122)]) == 5
    with pytest.raises(ValueError):
        fit.select([])


class TinyCore(torch.nn.Module):
    def forward(self, inputs_embeds, use_cache=False):
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyCore()
        self.embed = torch.nn.Embedding(91, 12)
        self.head = torch.nn.Linear(12, 91, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def test_vocabulary_loss_gradients_and_teacher_forcing():
    from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge

    torch.manual_seed(381)
    lm = TinyLM().eval().requires_grad_(False)
    cfg = {"batch": 8, "microbatch": 2, "pad": 88}
    x = torch.randn(8, 2, 8)
    ids = torch.tensor([[61, 62, 62, 63, 8, 15, 88]] * 8)
    gold = torch.tensor([39, 42, 42, 39, 47, 49, 49, 47])
    bridge = UtteranceBridge.create(SlotConfig(8, 2, 8, 12, 62), x, None, 0.2)
    serial = copy.deepcopy(bridge)
    optimizer = torch.optim.SGD(bridge.parameters(), lr=0.05)
    baseline = torch.optim.SGD(serial.parameters(), lr=0.05)
    expected = fit.logits(lm, ids, x, serial, cfg)
    assert expected.shape == (8, 91)
    raw = lm.get_input_embeddings()(ids)
    raw = serial.inject(ids, raw, x)
    torch.testing.assert_close(expected, lm.head(raw.cumsum(1)[:, 5]))
    reference = torch.nn.functional.cross_entropy(expected, gold)
    reference.backward()
    torch.nn.utils.clip_grad_norm_(serial.parameters(), 1.0, error_if_nonfinite=True)
    baseline.step()
    actual = fit.update(lm, bridge, ids, x, gold, cfg, optimizer)
    assert actual == pytest.approx(reference.item(), rel=1e-5)
    for p, q in zip(bridge.parameters(), serial.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-5)
    assert all(p.grad is None for p in lm.parameters())


def test_oracle_hint_is_computed_only_in_scorer():
    h = np.arange(12).reshape(3, 2, 2)
    b = h + 100
    labels = np.array([prompt.WH, prompt.YN, prompt.WH])
    expected = report.hinted(h, b, labels)
    np.testing.assert_array_equal(expected[0], h[0])
    np.testing.assert_array_equal(expected[1], b[1])
    np.testing.assert_array_equal(expected[2], h[2])
    with pytest.raises(ValueError):
        report.hinted(h, b, labels[:2])


def test_real_tiny_qwen_two_sources_all_interventions(tmp_path):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from adaptive_s2s.utterance_tokens import ProductVocabulary
    from scripts import v6_prosem_audio as audio

    torch.set_num_threads(1)
    torch.manual_seed(202)
    model = (
        Qwen3_5ForCausalLM(
            Qwen3_5TextConfig(
                vocab_size=96,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_key_heads=1,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                layer_types=["linear_attention", "full_attention"],
            )
        )
        .eval()
        .requires_grad_(False)
    )
    saved = {key: val.clone() for key, val in model.state_dict().items()}
    rng = np.random.default_rng(77777)
    plan = copy.deepcopy(data.SPEC)
    plan["qwen"].update(
        embedding_dimension=32,
        projector_hidden=12,
        audio_start_pad_end=[66, 67, 68],
        pad=0,
        epochs=2,
        batch=6,
        microbatch=3,
        evaluation_batch=4,
    )
    plan["train"].update(updates_per_epoch=2)
    plan["dataset"]["splits"] = {k: {"rows": 4, "wh_yn": 2} for k in ("train", "dev", "test")}
    manifest = {"inputs": {}, "vocabularies": {}}
    for source in plan["dataset"]["speakers"]:
        for kind in fit.CODE_FIELDS:
            name = data.vocab_name(source, kind)
            d = 32 if kind == "wide" else 16
            dictionary = ProductVocabulary(
                np.zeros(d, np.float32),
                np.ones(d, np.float32),
                rng.permutation(d),
                rng.normal(size=(8, 128, d // 8)).astype(np.float32),
            )
            manifest["vocabularies"][name] = audio.publish(tmp_path / name, dictionary.state())
        for part in ("train", "dev", "test"):
            name = data.name(source, part)
            rows = {kind: rng.integers(0, 128, (4, 8, 8), np.uint8) for kind in fit.CODE_FIELDS}
            rows["small"][:, :, :4] = rows["pq"][:, :, :4]
            if part != "test":
                rows["pairs"] = np.array([[1, 3], [2, 0]], np.int64)
            for role in fit.roles(part):
                for k, variant in enumerate(fit.variants(part)):
                    block = [66, *([67] * 8), 68] if role == "audio" else []
                    prompts = [
                        [[1, k + 2, 3 + order, *block, record % 2 + 7, 12, 0] for order in (0, 1)]
                        for record in range(4)
                    ]
                    rows[role + "." + variant] = np.array(prompts, np.int32)
            manifest["inputs"][name] = {
                "name": name,
                "sha": audio.publish(tmp_path / name, rows),
                "rows": 4,
            }
    for study in plan["jobs"]:
        path = tmp_path / study
        path.mkdir()
        records = fit.experiment(model, plan, manifest, study, tmp_path, path)
        assert len(records) == len(plan["jobs"][study]) * 2
        for source in plan["dataset"]["speakers"]:
            for name in report.inventory(study):
                key = source + "_" + name
                with np.load(path / (key + ".npz"), allow_pickle=False) as got:
                    assert set(got.files) == {
                        v + t for v in fit.variants("test") for t in ("", ".top")
                    }
                    for v in fit.variants("test"):
                        assert got[v].shape == (4, 2, 2)
                        report.audit(v, np.array([[1, 3], [2, 0]]), got[v], got[v + ".top"])
                        if name in ("text", "wh", "yn", "zero"):
                            np.testing.assert_array_equal(got[v][0], got[v][2])
                if name in plan["jobs"][study]:
                    assert records[key]["target"] != source
                    assert records[key]["epoch"] in (1, 2)
                    assert records[key]["replay"] == 0.0
                    assert len(records[key]["loss"]) == 2
            if study == "mechanism":
                assert (
                    records[source + "_mix"]["parameters"]
                    == records[source + "_fixed"]["parameters"]
                )
    assert all(torch.equal(t, saved[k]) for k, t in model.state_dict().items())


def test_exactly_half_the_words_or_noisy_training_inputs_cannot_change_pitch_control():
    raw = torch.randint(0, 128, (8, 8, 8), dtype=torch.uint8)
    spec = data.SPEC["arms"]["pitch"]
    ids = fit.inputs_for({"small": raw}, spec)
    assert torch.count_nonzero(ids[:, :, :4]) == 0
    assert raw[:, :, :4].any()
    torch.testing.assert_close(raw[:, :, 4:], ids[:, :, 4:])
    other = raw.clone()
    other[:, :, :4] = (raw[:, :, :4] + 13) % 128
    torch.testing.assert_close(fit.inputs_for({"small": other}, spec), ids)
