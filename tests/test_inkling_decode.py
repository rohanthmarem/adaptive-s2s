import pytest

from inkling_duplex.llm import END, END_SAMPLING, MODEL, SYSTEM, TEXT, THINKING, USER, TinkerInkling


def test_tinker_control_tags_are_single_tokens_but_their_names_are_text():
    pytest.importorskip("tml_renderers")
    llm = TinkerInkling()
    for marker, token_id in (
        (USER, 200000),
        (MODEL, 200001),
        (SYSTEM, 200002),
        (TEXT, 200004),
        (END_SAMPLING, 200006),
        (THINKING, 200008),
        (END, 200010),
    ):
        assert llm.tokenize(marker) == [token_id]
    text = "An unused audio file named message_user or <|unknown|>."
    assert llm.tokenize(text) == llm._ensure_tokenizer().encode_ordinary(text)


def test_tinker_matches_official_inkling_renderer_on_heldout_prompts():
    pytest.importorskip("tml_renderers")
    pytest.importorskip("tinker")
    from scripts.pilot_dataset import build_heldout_eval_rows, make_inkling2_renderer, render_inkling2_prompt_tokens

    renderer = make_inkling2_renderer()
    llm = TinkerInkling(tokenizer=renderer.tokenizer)
    for row in build_heldout_eval_rows():
        prompt, _ = row.render_inkling()
        assert llm.tokenize(prompt) == render_inkling2_prompt_tokens(renderer, row)


def test_tinker_accepts_a_tokenizer_with_wrapped_special_names():
    class WrappedTokenizer:
        special_tokens = {TEXT: 99}

        def encode_special(self, name):
            return self.special_tokens[name]

        def encode_ordinary(self, text):
            return list(text.encode())

    llm = TinkerInkling(tokenizer=WrappedTokenizer())
    assert llm.tokenize(f"a{TEXT}{TEXT}b") == [97, 99, 99, 98]
