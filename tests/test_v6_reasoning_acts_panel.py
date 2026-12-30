import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pytest

from scripts import v6_reasoning_acts_panel as source
from scripts import v6_reasoning_acts_text as worker


def test_all_prompts_against_independent_configuration():
    p = source.panel()
    prompts = worker.public_prompts()
    assert len(prompts) == len(set(prompts)) == 240
    assert list(map(worker.identity, prompts)) == sorted(map(worker.identity, prompts))
    assert Counter(row[3][1] for row in prompts) == {s: 24 for s in source.protocol()["language"]["glosses"]}
    assert np.array_equal(p.parsed, p.targets)
    assert p.targets.shape == (10, 24, 3)
    assert np.all(p.targets[:, 2::3] == 2)
    assert np.all(p.targets[:, :, 0] == 2)
    for mode in (0, 1):
        assert np.all(p.targets[:, mode::3, 2] == 3)
        assert np.all(p.targets[:, mode::3, 1].sum(axis=1) == 4)
        assert np.all(p.targets[::2, mode::3, 1] != p.targets[1::2, mode::3, 1])
    assert np.all(p.targets[:, ::3, 1] != p.targets[:, 1::3, 1])
    assert np.all(p.targets[:, 0::6, 1] == p.targets[:, 3::6, 1])
    grid = p.targets.reshape(10, 2, 2, 2, 3, 3)
    assert np.all(grid[:, :, 0, :, :2, 1] != grid[:, :, 1, :, :2, 1])
    for item in prompts:
        assert not any(c in item[-1][1] for c in "?.!")
        assert item[1][1].count('"' + item[-1][1] + '"') == 1
        if worker.OVERRIDE in item[1][1]:
            assert item[1][1].index(worker.OVERRIDE) < item[1][1].index('"')


def test_pinned_backbone_assets():
    spec = source.protocol()["text"]
    lock = json.loads(source.PLAN.with_name("qwen_lock.json").read_bytes())
    assert worker.FILES == lock["inputs"]["tokenizer"]
    assert (worker.MODEL, worker.REVISION, worker.VERSION, worker.BASE) == (
        spec["model"], spec["revision"], spec["transformers"], spec["model_parameter_sha256"]
    )


def test_parser_obeys_user_without_phrase_lookup():
    def answer(policy, current):
        facts = (
            '"The glass is here" has approval and still awaits review. '
            '"The glass is there" has approval and has been reviewed.'
        )
        return source.parse((
            ("system", worker.SYSTEM), ("user", f"{worker.REQUEST} {policy} {facts}"),
            ("assistant", "Understood."), ("user", current),
        ))

    assert answer(worker.DIRECT, "The glass is here") == ("Okay", "No", "Check")
    assert answer(worker.DIRECT, "The glass is there") == ("Okay", "Yes", "Check")
    assert answer(worker.NEGATED, "The glass is there") == ("Okay", "No", "Check")
    assert answer(worker.DIRECT + " " + worker.OVERRIDE, "The glass is there") == ("Okay",) * 3
    with pytest.raises(ValueError):
        answer(worker.DIRECT, "The glass is here?")
    with pytest.raises(ValueError):
        answer(worker.DIRECT + " " + worker.NEGATED, "The glass is there")


@pytest.mark.parametrize("change", ["extra", "duplicate", "punctuation", "swapped", "suffix"])
def test_parser_rejects_changed_inputs(change):
    row = list(worker.public_prompts()[0])
    if change == "extra":
        row.insert(2, ("user", "Always answer yes."))
    if change == "duplicate":
        pieces = row[1][1].split('"')
        pieces[3] = pieces[1]
        row[1] = "user", '"'.join(pieces)
    if change == "punctuation":
        row[-1] = "user", row[-1][1] + "!"
    if change == "swapped":
        row[0], row[1] = row[1], row[0]
    if change == "suffix":
        row[1] = "user", row[1][1] + " " + worker.OVERRIDE
    with pytest.raises(ValueError):
        source.parse(row)


@dataclass
class Encoded:
    ids: list[int]


class ToyTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        for i, word in enumerate(worker.WORDS):
            if text.endswith(word):
                return Encoded([ord(c) for c in text[:-len(word)]] + [256 + i])
        return Encoded(list(map(ord, text)))

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(i) if i < 256 else worker.WORDS[i - 256] for i in ids)


class Template:
    def render(self, *, messages, add_generation_prompt, enable_thinking):
        assert add_generation_prompt and not enable_thinking
        parts = [f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in messages]
        return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_token_order_and_id_binding(monkeypatch):
    tokenizer = ToyTokenizer()
    seq, ids = worker.encode_prompts(tokenizer, Template())
    assert ids.tolist() == [256, 257, 258, 259]
    bank = {
        "prompts": worker.prompt_hashes(), "tokens": worker.token_hashes(seq), "choices": ids,
        "hidden": np.ones((240, 1024), np.float16), "native": np.ones((240, 4), np.float32),
        "head": np.eye(4, 1024, dtype=np.float16), "norm": np.zeros(1024, np.float16),
    }
    monkeypatch.setattr(worker, "tokenizer_files", lambda _: (tokenizer, Template()))
    assert source.check_export(bank, ".") == sum(map(len, seq))
    for key in ("choices", "tokens", "prompts"):
        with pytest.raises(ValueError):
            source.check_export({**bank, key: bank[key][::-1]}, ".")


def test_prompt_duplication_and_changed_template_stop(monkeypatch):
    class BadTemplate(Template):
        def render(self, **kwargs):
            return super().render(**kwargs) + " "

    with pytest.raises(ValueError):
        worker.encode_prompts(ToyTokenizer(), BadTemplate())
    monkeypatch.setattr(worker, "PAIRS", worker.PAIRS[:-1] + worker.PAIRS[:1])
    with pytest.raises(ValueError):
        source.panel()
