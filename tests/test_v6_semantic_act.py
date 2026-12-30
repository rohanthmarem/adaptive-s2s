from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_semantic_act as model
from scripts import v6_semantic_act_encoder as nli


def conversation(history, query):
    return (("system", "Choose"), ("user", history), ("assistant", "Right"), ("user", query))


def bank_training():
    return [
        conversation(f"Intro. {order}. {phrase} {status}.", phrase)
        for phrase in ("Green hill", "Red flower")
        for order in ("Discuss", "Confirm", "Inspect")
        for status in ("remains", "opened", "closed")
    ]


def test_quote_free_evidence_keeps_contractions_and_multiple_occurrences():
    history = "Don't remove green hills. “Green hill” isn't open; GREEN HILL is far."
    first = conversation(history, "green HILL!")
    second = conversation(history.replace("“", "").replace("”", "").replace("'", "’"), "Green hill")
    _, (global_units, local) = model.views(first)
    assert model.views(first) == model.views(second)
    assert global_units[0] == "Don't remove green hills."
    assert local == ("it isn't open.", "it is far.")
    assert model.views(conversation("green hill beats green hill", "green hill"))[1][1] == ("it beats it.",)
    assert not model.views(conversation(history, "green hilltop"))[1][1]


def test_no_implicit_labels_or_context_fields():
    msg = conversation("Birds are here", "Birds")
    modified = (("system", "Different"), msg[1], ("assistant", "Other"), msg[3])
    assert model.views(msg) == model.views(modified)
    for broken in (
        msg[:-1], msg + (("key", "3"),), msg[::-1], msg[:-1] + (("user", " "),),
        msg[:-1] + (("user", "x", 0),), conversation("...", "x"), conversation("ok", "?!"),
        conversation("A\0B", "A"),
    ):
        with pytest.raises(ValueError):
            model.views(broken)


def test_references_use_within_query_variation_and_ignore_fixed_or_item_specific_units():
    rows = bank_training()
    banks = model.references(rows)
    assert banks == (("Confirm.", "Discuss.", "Inspect."), ("it closed.", "it opened.", "it remains."))
    assert model.references(reversed(rows)) == banks == model.unpack_banks(model.pack_banks(banks))
    with pytest.raises(ValueError):
        model.references(rows[:9])
    with pytest.raises(ValueError):
        model.references(rows[:9] + rows[9:12])
    with pytest.raises(ValueError):
        model.unpack_banks(np.ones((2, 2), np.uint8))


def test_response_pooling_is_explicit_and_has_a_missing_value():
    bank = model.references(bank_training())[0]
    outputs = {"a": np.full((3, 3), -0.5), "b": np.ones((3, 3))}
    pooled = model.pooled(("a", "b"), bank, lambda unit, refs: outputs[unit])
    assert np.array_equal(pooled[:9], np.full(9, 0.25))
    assert np.array_equal(pooled[9:], np.ones(9))
    assert not model.pooled((), bank, None).any()
    assert model.lexical("Confirm.", bank)[0].tolist() == [1.0, 0.0, 1.0]
    for wrong in (np.ones((3, 4)), np.full((3, 3), np.nan), np.full((3, 3), 2)):
        with pytest.raises(ValueError):
            model.pooled(("a",), bank, lambda *_: wrong)


def test_products_learn_the_joint_intervention_and_allow_a_permuted_action_code():
    bits = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    x = np.repeat(bits[:, :, None], model.WIDTH, axis=2)
    y = np.array([[3, 2, 1], [3, 0, 1], [3, 0, 1], [3, 2, 1]])
    state = model.fit_head(x, y, np.ones(4))
    table = model.apply_head(state, x)
    assert np.array_equal(model.p60.choose(table), y)
    additive = model.fit_head(x, y, np.ones(4), product=False)
    decisions = model.p60.choose(model.apply_head(additive, x, product=False))
    assert (decisions[:, 1] == -1).all()
    for mass in (np.zeros(4), np.ones(3), np.full(4, np.inf)):
        with pytest.raises(ValueError):
            model.fit_head(x, y, mass)


class Tokens:
    def token_to_id(self, token):
        return {"[CLS]": 1, "[SEP]": 2, "[PAD]": 0}[token]

    def encode(self, premise, hypothesis, *, add_special_tokens):
        assert add_special_tokens
        a = [1, 7 + len(premise), 2]
        b = [3] * len(hypothesis.split()) + [2]
        return SimpleNamespace(
            ids=a + b, attention_mask=[1] * (len(a) + len(b)), type_ids=[0] * len(a) + [1] * len(b), overflowing=[],
        )


@pytest.mark.parametrize("compiled", [False, True])
def test_pair_api_preserves_framing_without_any_default_padding_or_truncation(compiled):
    calls = []
    if compiled:
        def pair(value, *, add_special_tokens, padding, truncation):
            assert value == ("Text", "Test pair") and padding is truncation is None
            return Tokens().encode(*value, add_special_tokens=add_special_tokens)

        engine = SimpleNamespace(token_to_id=Tokens().token_to_id, encode=pair)
        config = SimpleNamespace(compile=lambda: engine)
    else:
        config = Tokens()
        config.no_padding = lambda: calls.append("padding")
        config.no_truncation = lambda: calls.append("truncation")
    api = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: config), set_max_threads=calls.append)
    codec = nli._PairTokenizer(api)
    assert codec.token_to_id("[SEP]") == 2
    assert codec.encode("Text", "Test pair", add_special_tokens=True).ids == [1, 11, 2, 3, 3, 2]
    assert calls == ([1] if compiled else ["padding", "truncation"])


class Session:
    names = ("attention_mask", "input_ids", "token_type_ids")

    def __init__(self):
        self.inputs = []

    def get_inputs(self):
        return [SimpleNamespace(name=name, type="tensor(int64)") for name in self.names]

    def get_outputs(self):
        return ["logits"]

    def run(self, outputs, inputs):
        assert outputs is None and set(inputs) == set(self.names)
        self.inputs.append(inputs)
        return [np.tile(np.array([-2, 0, 2], np.float32), (3, 1))]


def test_fixed_per_unit_nli_batches_are_independent_of_cache_order(monkeypatch):
    session = Session()
    monkeypatch.setattr(nli, "_runtime", lambda: (Tokens(), session))
    encoder = nli.Encoder()
    bank = ("One.", "Two words.", "Third is long.")
    first = encoder("Test", bank)
    encoder("Neighbor with more tokens", bank)
    assert np.allclose(first, np.tanh(np.array([-.5, 0, .5])))
    assert not first.flags.writeable
    assert encoder("Test", bank) is first
    encoder("Test", bank[::-1])
    encoder.clear()
    assert np.array_equal(first, encoder("Test", bank))
    assert encoder.stats()["pairs"] == 12 and encoder.stats()["hits"] == 1
    a, _, _, b = session.inputs
    for name in session.names:
        assert a[name].dtype == np.int64 and np.array_equal(a[name], b[name])
    assert a["input_ids"].shape == (3, 7)
    assert a["attention_mask"].sum(axis=1).tolist() == [5, 6, 7]
    assert np.array_equal(a["attention_mask"], a["input_ids"] != 0)
    assert a["token_type_ids"][0].tolist() == [0, 0, 0, 1, 1, 0, 0]


def test_fail_closed_on_unknown_graph_overflow_or_invalid_logits(monkeypatch):
    session = Session()
    monkeypatch.setattr(nli, "_runtime", lambda: (Tokens(), session))
    session.names = ("input_ids",)
    with pytest.raises(ValueError):
        nli.Encoder()
    session.names = ("input_ids", "attention_mask")
    encoder = nli.Encoder()
    with pytest.raises(ValueError):
        encoder("Test", ("X", "Y", "very " * 510))
    with pytest.raises(ValueError):
        encoder("Test", ("X", "X", "Y"))
    assert not session.inputs
    for wrong in (np.ones((3, 2)), np.full((3, 3), np.nan), np.ones((3, 3), np.int64)):
        monkeypatch.setattr(session, "run", lambda *_: [wrong])
        with pytest.raises(ValueError):
            encoder("Test", ("A", "B", "C"))
    assert not encoder.stats()["hits"]


def test_asset_binding_rejects_wrong_class_order_and_mutated_files(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    graph = root / nli.WEIGHTS
    graph.write_bytes(b"fixture")
    labels = ["x", "y", "z"]
    config = root / "config.json"
    config.write_text(json.dumps({"id2label": {str(i): k for i, k in enumerate(labels)}}))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (graph, config)}
    spec = {"model": {"onnx_bytes": 7, "files": files, "classes": labels}}
    monkeypatch.setattr(nli, "ROOT", root)
    monkeypatch.setattr(nli, "protocol", lambda: spec)
    assert nli.verify_assets() == files
    labels.reverse()
    with pytest.raises(ValueError, match="label order"):
        nli.verify_assets()
    labels.reverse()
    graph.write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset"):
        nli.verify_assets()
    graph.write_bytes(b"x")
    with pytest.raises(ValueError, match="size"):
        nli.verify_assets()
