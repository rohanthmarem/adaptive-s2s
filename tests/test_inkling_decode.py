import json

import httpx
import pytest

from inkling_duplex.llm import (
    END,
    END_SAMPLING,
    MODEL,
    RANKING_GUIDANCE,
    SYSTEM,
    TEXT,
    THINKING,
    USER,
    Inkling,
    StreamStats,
    TinkerInkling,
    Turn,
    render_prompt,
)


def test_stream_reports_cached_prompt_and_decode_timings_before_stopping():
    timings = {"cache_n": 143, "prompt_n": 50, "prompt_ms": 370, "predicted_n": 2, "predicted_ms": 67}

    def server(request):
        assert not json.loads(request.content)["cache_prompt"]
        chunks = [
            {"content": "Yes", "tokens": [10]},
            {"content": "", "tokens": [200006], "timings": timings, "stop": True},
        ]
        return httpx.Response(200, text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks))

    llm = Inkling(ban_thinking=False)
    llm._stop_ids = {200006}
    llm.client.close()
    with httpx.Client(transport=httpx.MockTransport(server)) as llm.client:
        stats = StreamStats()
        assert list(llm.stream("test", stats, cache_prompt=False)) == ["Yes"]
    assert stats.server_timings == timings
    assert stats.tokens == 1
    assert stats.token_times == [stats.first_token_s]
    assert stats.total_s >= stats.first_token_s > 0


@pytest.mark.parametrize("tagged", [True, False])
def test_prime_matches_the_stable_part_of_a_rendered_turn(tagged):
    system = "Speak briefly." + (RANKING_GUIDANCE if tagged else "")
    history = [Turn("user", "Hi"), Turn("assistant", "Hello!")]
    text = 'The "café" meeting is tomorrow'
    suffix = f"{json.dumps(text, ensure_ascii=False)} w1-w5 urgency=high evidence=good" if tagged else ""
    prompt = render_prompt(system, history + [Turn("user", text, suffix)])
    expected = prompt[: prompt.index(" tomorrow")]
    lora = [{"id": 0, "scale": 1.0}]

    def server(request):
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(body["content"].encode())})
        assert body["lora"] == lora and body["id_slot"] == 1
        assert bytes(body["prompt"][:-4]).decode() == expected
        return httpx.Response(200, json={})

    llm = Inkling(slot=1, lora=lora)
    llm.client.close()
    with httpx.Client(transport=httpx.MockTransport(server)) as llm.client:
        assert llm.prime(system, turns=history, partial_user=text) == len(expected.encode())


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
        def __init__(self):
            self.special_tokens = {TEXT: 99}

        def encode_special(self, name):
            return self.special_tokens[name]

        def encode_ordinary(self, text):
            return list(text.encode())

    llm = TinkerInkling(tokenizer=WrappedTokenizer())
    assert llm.tokenize(f"a{TEXT}{TEXT}b") == [97, 99, 99, 98]
