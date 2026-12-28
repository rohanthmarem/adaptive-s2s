import dataclasses
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from inkling_duplex.apple_generation import audio_span
from inkling_duplex.delivery_tokens import SLOTS, DeliveryTokens
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_END_ID as END
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_PAD_ID as PAD
from inkling_duplex.qwen_audio_bridge import QWEN35_AUDIO_START_ID as START
from inkling_duplex.qwen_audio_runtime import render_audio_prompt
from inkling_duplex.spoken_history import (
    DialogueDecoder,
    Exchange,
    HeardHistory,
    InvalidDialogue,
    pack_dialogue,
    projected_spans,
)

BAND = [START, *([PAD] * SLOTS), END]
TURNS = (Exchange("Save blue", "Got it.", 3), Exchange("Wait", "Okay.", 1))
SYSTEM = "Listen."


class Vocab:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "".join(m["role"] + ">" + m["content"] + "\n" for m in messages) + "assistant>"

    def encode(self, s, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, s))


def encode(prior=TURNS, mode="audio", text="Again?", current=2, budget=256, vocab=None):
    return pack_dialogue(vocab or Vocab(), SYSTEM, prior, text, current, mode, budget)


def test_new_call_starts_with_exact_legacy_tokens():
    bare = render_audio_prompt(
        Vocab(),
        system_prompt=SYSTEM,
        history=[],
        user_text="Again?",
        num_audio_tokens=SLOTS,
        audio_ids=(START, PAD, END),
    )
    for mode in ("off", "words", "audio"):
        sample = encode((), mode)
        assert sample.codes == (2,)
        assert sample.exchanges == 0
        assert list(sample.ids) == bare
        assert sample == encode(TURNS, "off")


def test_last_question_contains_current_audio_in_all_modes():
    for mode, codes in [("off", (2,)), ("words", (2,)), ("audio", (3, 1, 2))]:
        sample = encode(mode=mode)
        assert sample.codes == codes
        assert sample.exchanges == (0 if mode == "off" else 2)
        rendered = "".join(chr(c) if c < 128 else "" for c in sample.ids)
        same = "user>Save blue\nassistant>Got it.\nuser>Wait\nassistant>Okay.\n"
        assert (
            rendered
            == "system>Listen.\n" + (same if mode != "off" else "") + "user>Again?\nassistant>"
        )
        assert [c for c in sample.ids if c in BAND] == BAND * len(codes)
        assert sample.ids[-(len("Again?\nassistant>") + len(BAND)) :] == tuple(
            BAND + list(map(ord, "Again?\nassistant>"))
        )


def test_whole_exchanges_are_trimmed_from_oldest_with_codes():
    for mode in ("words", "audio"):
        target = encode(TURNS[1:], mode)
        assert encode(mode=mode, budget=len(target.ids)) == target
        assert encode(mode=mode, budget=len(target.ids) - 1) == encode((), mode)
        assert encode(mode=mode, budget=len(encode(mode=mode).ids)) == encode(mode=mode)
        with pytest.raises(InvalidDialogue):
            encode(mode=mode, budget=len(encode((), mode).ids) - 1)


@pytest.mark.parametrize(
    "wrong",
    ["", "\n ", "<|im_start|>", "x|>", "<think>a", "</think>", "__PHASE6_AUDIO_SLOT__", 100, None],
)
def test_reserved_or_empty_words_never_become_context(wrong):
    for call in [
        lambda: encode(text=wrong),
        lambda: encode((Exchange(wrong, "Okay.", 1),)),
        lambda: encode((Exchange("Test", wrong, 1),)),
    ]:
        with pytest.raises(InvalidDialogue):
            call()


@pytest.mark.parametrize("bad", [-1, 5, False, 2.0, None])
def test_slot_bounds_and_mode_are_enforced(bad):
    with pytest.raises(InvalidDialogue):
        encode(current=bad)
    with pytest.raises(InvalidDialogue):
        encode((Exchange("a", "b", bad),))
    with pytest.raises(InvalidDialogue):
        encode(mode="label")


def test_rejects_rogue_audio_ids_or_missing_markers_in_template():
    vocab = Vocab()
    vocab.encode = lambda text, **k: [PAD] + list(map(ord, text))
    with pytest.raises(InvalidDialogue):
        encode(vocab=vocab)
    vocab = Vocab()
    vocab.apply_chat_template = lambda *a, **kw: "user>"
    with pytest.raises(InvalidDialogue):
        encode(vocab=vocab)
    with pytest.raises(InvalidDialogue):
        encode((SimpleNamespace(user="x", answer="y", code=1),))


def test_keeps_only_confirmed_exchanges_no_samples_or_cues():
    history = HeardHistory()
    assert history.confirm(None) == ()
    history.offer(TURNS[0])
    assert history.confirm("Got it.") == TURNS[:1]
    history.offer(TURNS[1])
    assert history.confirm("Okay.") == TURNS
    last = Exchange("Blue?", "Blue.", 4)
    history.offer(last)
    assert history.confirm("Blue.") == (TURNS[-1], last)
    assert set(dataclasses.asdict(last)) == {"user", "answer", "code"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        last.user = "tamper"


@pytest.mark.parametrize("spoken", [None, "", "Got", "Okay.", "Got another one."])
def test_gap_or_barge_discards_pending_and_earlier_context(spoken):
    h = HeardHistory()
    h.offer(TURNS[1])
    h.confirm("Okay.")
    h.offer(TURNS[0])
    assert h.confirm(spoken) == ()
    assert h.confirm("Got it.") == ()
    h.offer(TURNS[1])
    assert h.confirm("Okay.") == TURNS[1:]


def test_repeated_heard_text_cannot_reconfirm_a_result():
    h = HeardHistory()
    h.offer(TURNS[0])
    assert h.confirm("Got it.") == TURNS[:1]
    assert h.confirm("Got it.") == ()
    h.offer(TURNS[1])
    with pytest.raises(RuntimeError):
        h.offer(TURNS[0])
    h.clear()
    assert h.confirm("Okay.") == ()


def test_each_span_reproduces_the_existing_injector_independently():
    table = DeliveryTokens(16, 0.02)
    for mode in ("off", "words", "audio"):
        example = encode(mode=mode)
        p = torch.tensor([example.ids])
        w = torch.eye(5)[list(example.codes)]
        spans = projected_spans(p, 16, table, w)
        assert [(i, a.shape) for i, a in spans] == [
            (i + 1, (1, SLOTS, 16)) for i, c in enumerate(example.ids) if c == START
        ]
        for (_, x), row in zip(spans, w, strict=True):
            one = torch.tensor([[11, *BAND, 19]])
            _, expected = audio_span(one, 16, table, row[None])
            torch.testing.assert_close(
                torch.from_numpy(x), torch.from_numpy(expected), rtol=0, atol=0
            )
        zeros = projected_spans(p, 16, table, w, True)
        assert all(not x.any() for _, x in zeros)


@pytest.mark.parametrize(
    "bad",
    [
        [END, *BAND],
        [*BAND, *BAND],
        [*BAND, PAD],
        [START, PAD, END],
        [*BAND[:-1], 7, END],
        [*BAND, START],
        [*BAND, -1],
        [],
        [1, 2],
    ],
)
def test_rejects_ambiguous_spans(bad):
    with pytest.raises(ValueError):
        projected_spans(torch.tensor([bad]), 3, DeliveryTokens(3, 0.2), torch.eye(5)[:1])


def test_projection_fails_closed_on_invalid_state():
    table = DeliveryTokens(3, 0.2)
    source = torch.tensor([[*BAND, 99, *BAND]])
    slots = torch.eye(5)[:2]
    for bad in [source[0], source.expand(2, -1), source.float()]:
        with pytest.raises(ValueError):
            projected_spans(bad, 3, table, slots)
    with pytest.raises(ValueError):
        projected_spans(source, 4, table, slots)
    with pytest.raises(ValueError):
        projected_spans(source, 3, table, torch.zeros_like(slots))
    with pytest.raises(ValueError):
        projected_spans(source, 3, table, None)
    with torch.no_grad():
        table.codes[0].fill_(torch.nan)
    with pytest.raises(ValueError):
        projected_spans(source, 3, table, slots)


def test_decoder_replaces_only_audio_pad_positions(monkeypatch):
    xp = SimpleNamespace(array=np.array, concatenate=np.concatenate)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=xp))
    monkeypatch.setitem(sys.modules, "mlx.core", xp)
    table = DeliveryTokens(4, 0.2)
    s = encode()
    ids = torch.tensor([s.ids])
    w = torch.eye(5)[list(s.codes)]

    def embed(t):
        return np.repeat(t[:, :, None], 4, axis=-1).astype(np.float32)

    text = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed),
        args=SimpleNamespace(hidden_size=4, vocab_size=START + 1000, tie_word_embeddings=False),
        lm_head=None,
    )
    model = DialogueDecoder(SimpleNamespace(language_model=text))
    x, y = model.prefix(ids, 0, table, w)
    assert x.dtype == np.int32
    np.testing.assert_array_equal(x, ids.numpy())
    np.testing.assert_array_equal(y[x != PAD], embed(x)[x != PAD])
    np.testing.assert_array_equal(
        y[x == PAD].reshape(len(w), SLOTS, 4), table(w).detach().half().numpy()
    )
    for bad in [torch.tensor([[0, *s.ids]]), torch.tensor([[START + 1000, *s.ids]])]:
        with pytest.raises(ValueError):
            model.prefix(bad, 0, table, w)
