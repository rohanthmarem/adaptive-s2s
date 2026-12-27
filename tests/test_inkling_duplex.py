import numpy as np
import pytest

from inkling_duplex.engine import DuplexEngine, Settings, is_backchannel, spoken_text, Reply, Chunk
from inkling_duplex.fdb import took_turn
from inkling_duplex.floor import Decision, normalize, render_floor_prompt
from inkling_duplex.llm import Turn, render_prompt
from inkling_duplex.phrases import PhraseSplitter
from inkling_duplex.speech import INPUT_RATE, OUTPUT_RATE, VAD_FRAME

FRAME_S = VAD_FRAME / INPUT_RATE


class ScriptedVad:
    def __init__(self, spans):
        self.spans = spans

    def frame_probabilities(self, audio16):
        count = len(audio16) // VAD_FRAME
        t = (np.arange(count) + 0.5) * FRAME_S
        return np.array([1.0 if any(a <= x < b for a, b in self.spans) else 0.0 for x in t], dtype=np.float32)


class ScriptedTurnEnd:
    def __init__(self, complete_after):
        self.complete_after = complete_after

    def probability(self, audio16):
        return 0.9 if len(audio16) / INPUT_RATE >= self.complete_after else 0.05


class ScriptedRecognizer:
    def __init__(self, by_length):
        self.by_length = by_length

    def transcribe(self, audio16):
        seconds = len(audio16) / INPUT_RATE
        text = ""
        for threshold, words in self.by_length:
            if seconds >= threshold:
                text = words
        return text


class SilentVoice:
    def synthesize(self, text):
        return np.full(int(0.4 * OUTPUT_RATE * max(1, len(text.split()))), 0.1, dtype=np.float32)


class CannedLlm:
    def __init__(self, reply="Sure, here is a thought. And another one follows here."):
        self.reply = reply
        self.prompts = []

    def stream(self, prompt, stats=None):
        self.prompts.append(prompt)
        for word in self.reply.split(" "):
            yield word + " "


def engine(spans, complete_after, transcripts, settings=None, llm=None):
    return DuplexEngine(
        ScriptedRecognizer(transcripts), ScriptedVad(spans), ScriptedTurnEnd(complete_after), SilentVoice(), llm or CannedLlm(), settings or Settings()
    )


def silence(seconds):
    return np.zeros(int(seconds * INPUT_RATE), dtype=np.float32)


def test_mid_sentence_pause_does_not_take_turn():
    result = engine([(0.2, 2.0), (3.5, 5.0)], complete_after=100, transcripts=[(0, "I might consider a")]).run(silence(6.0))
    assert result.replies == []
    assert np.abs(result.output).max() == 0


def test_complete_turn_gets_one_reply_after_endpoint():
    result = engine([(0.2, 2.0)], complete_after=1.5, transcripts=[(0, "What should I cook tonight?")]).run(silence(8.0))
    assert len(result.replies) == 1
    reply = result.replies[0]
    assert reply.first_audio_at >= 2.0
    assert reply.user_text == "What should I cook tonight?"
    assert np.abs(result.output[int(reply.first_audio_at * OUTPUT_RATE) + 10]) > 0


def test_long_silence_forces_endpoint_even_if_incomplete():
    result = engine([(0.2, 2.0)], complete_after=100, transcripts=[(0, "so yeah")], settings=Settings(max_silence_s=1.0)).run(silence(5.0))
    assert len(result.replies) == 1


def test_interruption_cuts_agent_and_answers_new_question():
    transcripts = [(0, "How do I save money?"), (0.3, "Actually what goals should I set")]
    eng = engine([(0.2, 2.0), (5.0, 7.0)], complete_after=1.5, transcripts=transcripts, llm=CannedLlm("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."))
    result = eng.run(silence(14.0))
    assert len(result.replies) == 2
    first, second = result.replies
    assert first.interrupted_at is not None and 5.0 < first.interrupted_at < 6.5
    assert first.end <= first.interrupted_at + 1e-6
    assert second.first_audio_at > 7.0
    assert result.history[1].text.endswith("—")


def test_backchannel_while_agent_speaks_is_ignored():
    transcripts = [(0, "Tell me a story about a dragon"), (0.3, "mm-hmm")]
    eng = engine([(0.2, 2.0), (5.0, 5.5)], complete_after=0.0, transcripts=transcripts, llm=CannedLlm("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."))
    result = eng.run(silence(14.0))
    assert len(result.replies) == 1
    assert result.replies[0].interrupted_at is None


def test_is_backchannel():
    assert is_backchannel("Mm-hmm.")
    assert is_backchannel("yeah okay")
    assert not is_backchannel("Actually, wait")
    assert not is_backchannel("")


def test_phrase_splitter_emits_first_clause_early_and_keeps_all_text():
    splitter = PhraseSplitter()
    text = "Well, the capital is Canberra, which was a compromise. Sydney and Melbourne both wanted it. That is why."
    out = []
    for ch in text:
        out += splitter.feed(ch)
    out += splitter.flush()
    assert out[0] == "Well, the capital is Canberra,"
    assert " ".join(out) == text


def test_render_prompt_forces_direct_answer():
    prompt = render_prompt("Be brief.", [Turn("user", "Hi")])
    assert prompt.endswith("<|message_model|><|content_text|>")
    assert "Thinking effort level: 0" in prompt


def test_took_turn_matches_official_thresholds():
    assert not took_turn([])
    assert not took_turn([{"timestamp": [1.0, 1.5]}, {"timestamp": [1.5, 1.8]}])
    assert took_turn([{"timestamp": [1.0, 2.1]}])
    assert took_turn([{"timestamp": [1.0, 1.1]}] * 4)


def test_spoken_text_counts_only_played_words():
    chunk = Chunk("one two three four", 1.0, np.zeros(4 * OUTPUT_RATE, dtype=np.float32))
    reply = Reply("q", 0.0, [chunk], {}, 1)
    assert spoken_text(reply, 3.0) == "one two"


def test_echo_of_own_voice_does_not_interrupt():
    from inkling_duplex.turns import is_echo

    assert is_echo("here is a thought", "Sure, here is a thought.")
    assert not is_echo("wait stop please", "Sure, here is a thought.")


def test_backchannel_emitted_during_long_user_turn_when_enabled():
    eng = engine([(0.2, 3.0), (3.5, 6.0)], complete_after=100, transcripts=[(0, "and then we went to the store")], settings=Settings(backchannel=True, max_silence_s=10))
    result = eng.run(silence(7.0))
    assert result.replies == []
    assert any(e["type"] == "backchannel" for e in result.events)


def test_statement_waits_longer_than_question():
    patient = Settings(statement_silence_s=1.2)
    statement = engine([(0.2, 2.0), (2.9, 4.0)], complete_after=1.0, transcripts=[(0, "I've been thinking about switching jobs lately.")], settings=patient).run(silence(4.5))
    assert statement.replies == []
    question = engine([(0.2, 2.0)], complete_after=1.0, transcripts=[(0, "Should I switch jobs?")], settings=patient).run(silence(4.0))
    assert len(question.replies) == 1
    assert question.replies[0].endpoint_at < 2.6


def test_zero_cost_scale_replies_at_endpoint():
    result = engine([(0.2, 2.0)], complete_after=1.5, transcripts=[(0, "What now?")], settings=Settings(cost_scale=0.0)).run(silence(5.0))
    reply = result.replies[0]
    assert reply.first_audio_at == pytest.approx(reply.endpoint_at)


def test_speculation_starts_reply_at_endpoint_without_waiting_for_generation():
    settings = Settings(statement_silence_s=1.2, speculate=True)
    result = engine([(0.2, 2.0)], complete_after=1.0, transcripts=[(0, "I had a rough day.")], settings=settings).run(silence(6.0))
    reply = result.replies[0]
    assert reply.costs["speculated"]
    assert reply.first_audio_at == pytest.approx(reply.endpoint_at, abs=0.05)
    assert any(e["type"] == "candidate" for e in result.events)


def test_speculation_discarded_when_user_keeps_talking():
    settings = Settings(statement_silence_s=1.2, speculate=True)
    result = engine([(0.2, 2.0), (2.8, 3.5)], complete_after=1.0, transcripts=[(0, "I had a rough day."), (3.0, "I had a rough day. My cat is sick.")], settings=settings).run(silence(7.0))
    assert len(result.replies) == 1
    assert result.replies[0].user_text == "I had a rough day. My cat is sick."


def test_question_waits_for_question_silence():
    settings = Settings(statement_silence_s=1.2, question_silence_s=0.6)
    early = engine([(0.2, 2.0), (2.5, 3.5)], complete_after=1.0, transcripts=[(0, "Can you suggest a movie?")], settings=settings).run(silence(4.0))
    assert early.replies == []
    late = engine([(0.2, 2.0)], complete_after=1.0, transcripts=[(0, "Can you suggest a movie?")], settings=settings).run(silence(4.0))
    assert 2.55 <= late.replies[0].endpoint_at < 2.9


def test_short_opening_sentence_is_spoken_immediately():
    splitter = PhraseSplitter()
    assert splitter.feed("Good question. Think about ") == ["Good question."]


def test_asr_padding_rounds_up_to_two_second_buckets():
    from inkling_duplex.speech import pad_to_bucket

    assert len(pad_to_bucket(np.ones(int(2.1 * INPUT_RATE)))) == 4 * INPUT_RATE
    assert len(pad_to_bucket(np.ones(10))) == 2 * INPUT_RATE
    assert pad_to_bucket(np.ones(3 * INPUT_RATE))[: 3 * INPUT_RATE].min() == 1


def test_curly_quotes_become_plain():
    from inkling_duplex.phrases import plain_typography, speakable

    assert plain_typography("I can’t “help”") == 'I can\'t "help"'
    assert speakable("**I can’t**") == "I can't"


def test_interrupting_turn_uses_barge_patience():
    settings = Settings(statement_silence_s=1.2, question_silence_s=0.6, barge_patience_s=0.3)
    transcripts = [(0, "How do I save money?"), (0.3, "Let's talk about laptops instead.")]
    eng = engine([(0.2, 2.0), (5.0, 7.0)], complete_after=1.0, transcripts=transcripts, settings=settings, llm=CannedLlm("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."))
    result = eng.run(silence(10.0))
    assert len(result.replies) == 2
    assert result.replies[1].endpoint_at < 7.55


def test_partial_events_fire_while_user_speaks():
    from inkling_duplex.llm import stable_prefix

    result = engine([(0.2, 3.5)], complete_after=100, transcripts=[(0, "and so")], settings=Settings(partial_every_s=1.0, max_silence_s=10)).run(silence(4.0))
    assert result.replies == []
    assert stable_prefix("what is the capi") == "what is the"
    assert stable_prefix("what") == ""


def test_short_mistaken_reply_does_not_unlock_barge_patience():
    settings = Settings(statement_silence_s=1.2, question_silence_s=0.6, barge_patience_s=0.3)
    eng = engine([(0.2, 1.4), (2.3, 3.2)], complete_after=1.0, transcripts=[(0, "What are you up to?")], settings=settings, llm=CannedLlm("One two three four five six seven eight nine ten."))
    result = eng.run(silence(3.7))
    assert result.replies[0].interrupted_at is not None
    assert len(result.replies) == 1


def test_first_phrase_word_cap_cuts_long_opening_clause():
    splitter = PhraseSplitter(first_max_words=4)
    text = "A good place to start is building an emergency fund, then paying down debt. Pick goals that motivate you."
    out = []
    for ch in text:
        out += splitter.feed(ch)
    out += splitter.flush()
    assert out[0] == "A good place to"
    assert " ".join(out) == text
    assert PhraseSplitter(first_max_words=4).feed("Sure, ") == []
    assert PhraseSplitter(first_max_words=4).feed("Yes, sure. Let me ") == ["Yes, sure."]


class ScriptedFloor:
    def __init__(self, choose):
        self.choose = choose
        self.calls = []
        self.primed = 0

    def prime(self, history):
        self.primed += 1

    def decide(self, history, heard, agent_active, agent_said="", silence=0.0):
        self.calls.append((heard, agent_active, round(silence, 2), agent_said))
        action = self.choose(heard, agent_active, silence)
        return Decision(action, {action: 1.0})


def model_engine(spans, transcripts, choose, llm=None, **settings):
    floor = ScriptedFloor(choose)
    eng = DuplexEngine(
        ScriptedRecognizer(transcripts), ScriptedVad(spans), ScriptedTurnEnd(0.0), SilentVoice(), llm or CannedLlm(), Settings(floor="model", **settings), floor=floor
    )
    return eng, floor


def test_model_floor_listens_through_pause_and_responds_when_it_says_so():
    transcripts = [(0, "I might consider a"), (3.0, "I might consider a role in tech.")]
    choose = lambda heard, active, silence: "respond" if heard.endswith(".") else "listen"
    eng, floor = model_engine([(0.2, 2.0), (3.0, 4.5)], transcripts, choose)
    result = eng.run(silence(9.0))
    assert len(result.replies) == 1
    assert result.replies[0].user_text == "I might consider a role in tech."
    assert result.replies[0].endpoint_at >= 4.5
    assert any(c[0] == "I might consider a" for c in floor.calls)


def test_model_floor_ignores_smart_turn_and_times_out_at_max_silence():
    eng, floor = model_engine([(0.2, 2.0)], [(0, "so yeah")], lambda *a: "listen", max_silence_s=1.0)
    result = eng.run(silence(5.0))
    assert len(result.replies) == 1
    assert result.replies[0].endpoint_at >= 3.0


def test_model_floor_decides_barge_in_from_meaning():
    long = CannedLlm("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen.")
    choose = lambda heard, active, silence: ("yield" if "price" in heard else "keep") if active else "respond"
    eng, floor = model_engine([(0.2, 2.0), (5.0, 7.0)], [(0, "Tell me a story"), (0.3, "Wait what about the price")], choose, llm=long)
    result = eng.run(silence(14.0))
    assert result.replies[0].interrupted_at is not None
    talking = [c for c in floor.calls if c[1]]
    assert talking and talking[0][3] != ""

    keep_llm = CannedLlm("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen.")
    eng, floor = model_engine([(0.2, 2.0), (5.0, 5.6)], [(0, "Tell me a story"), (0.3, "yeah totally agreed")], choose, llm=keep_llm)
    result = eng.run(silence(14.0))
    assert len(result.replies) == 1 and result.replies[0].interrupted_at is None


def test_model_floor_requires_controller():
    with pytest.raises(ValueError):
        DuplexEngine(ScriptedRecognizer([]), ScriptedVad([]), ScriptedTurnEnd(0), SilentVoice(), CannedLlm(), Settings(floor="model"))


def test_floor_prompt_lists_only_allowed_actions_and_probs_normalize():
    talking = render_floor_prompt([Turn("user", "Hi")], "wait", True, "Sure, so", 0.0)
    silent = render_floor_prompt([], "I think", False, "", 0.6)
    assert talking.endswith("<|message_model|><|content_text|>")
    assert "Allowed: yield, keep." in talking and "User: Hi" in talking
    assert "Allowed: respond, listen, mm-hmm." in silent and "Silence since then: 0.6 s." in silent
    probs = normalize({"respond": -0.1, "listen": -2.0, "mm-hmm": -30.0})
    assert abs(sum(probs.values()) - 1) < 1e-9 and probs["respond"] > 0.8


def test_model_floor_is_not_asked_before_minimum_silence():
    eng, floor = model_engine([(0.2, 2.0), (2.4, 4.0)], [(0, "I need a book."), (2.5, "I need a book. Maybe a mystery.")], lambda *a: "respond", floor_min_silence_s=0.6)
    result = eng.run(silence(7.0))
    assert len(result.replies) == 1
    assert result.replies[0].user_text == "I need a book. Maybe a mystery."
    assert all(call[2] >= 0.6 for call in floor.calls)


def test_thinking_stripper_removes_leaked_thinking_before_tts():
    from inkling_duplex.engine import generate_reply
    from inkling_duplex.llm import ThinkingStripper

    stripper = ThinkingStripper()
    out = ""
    for chunk in ["<|content_", "thinking|>internal ", "thought here<|content", "_text|>Sure, ", "Friday works."]:
        out += stripper.feed(chunk)
    out += stripper.flush()
    assert out == "Sure, Friday works."

    class LeakyLlm:
        def stream(self, prompt, stats=None):
            for p in ["<|content_thinking|>checking tone", "<|content_text|>Would Friday ", "actually work?"]:
                yield p

    phrases = []
    generate_reply(LeakyLlm(), Settings(), [Turn("user", "Friday works")], lambda phrase, _: phrases.append(phrase))
    assert phrases == ["Would Friday actually work?"]


def test_duplex_engine_wires_causal_prosody_and_style_without_leaking_tags():
    from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer, ProsodyQuantiles

    llm = CannedLlm("Would Friday actually work, or is another day easier?")
    seen_styles = []

    class StyleVoice:
        def synthesize(self, text, style=None):
            seen_styles.append(style)
            return np.full(int(0.4 * OUTPUT_RATE), 0.1, dtype=np.float32)

    class WordRecognizer:
        def transcribe(self, audio16):
            return "Friday works"

        def words(self, audio16):
            return [("Friday", 0.0, 0.45), ("works", 0.45, 1.25)]

    # Build a rising-pitch voiced chirp inside (0.2, 1.45)
    audio = np.zeros(int(5.0 * INPUT_RATE), dtype=np.float32)
    t = np.arange(int(1.25 * INPUT_RATE), dtype=np.float32) / INPUT_RATE
    f_t = 140.0 * ((230.0 / 140.0) ** (t / 1.25))
    phase = 2.0 * np.pi * np.cumsum(f_t) / INPUT_RATE
    audio[int(0.2 * INPUT_RATE) : int(1.45 * INPUT_RATE)] = 0.25 * (0.6 * np.sin(phase) + 0.3 * np.sin(2 * phase))

    eng = DuplexEngine(
        WordRecognizer(),
        ScriptedVad([(0.2, 1.45)]),
        ScriptedTurnEnd(1.0),
        StyleVoice(),
        llm,
        Settings(use_prosody=True),
        prosody=CausalProsodyAnalyzer(quantiles=ProsodyQuantiles()),
    )
    result = eng.run(audio)
    assert len(result.replies) == 1
    assert '"Friday works" w1-w2 terminal=rise' in llm.prompts[0]
    assert seen_styles and seen_styles[0] is not None and seen_styles[0].clarify_hint is True


def test_live_converse_nonblocking_deduplicates_asr_and_tracks_played_history():
    import queue as qmod
    import threading
    from inkling_duplex.live import LiveComponents, Player, converse

    class ScriptedSource:
        def __init__(self, total_s=3.5):
            self.n = int(total_s / FRAME_S)
            self.frames = qmod.Queue()

        def start(self, player: Player, recorder: list):
            def feed():
                for _ in range(self.n):
                    self.frames.put(np.zeros(VAD_FRAME, dtype=np.float32))
                    recorder.append(player.pull(int(FRAME_S * OUTPUT_RATE)))
                self.frames.put(None)

            threading.Thread(target=feed, daemon=True).start()

    class CountingRecognizer:
        def __init__(self):
            self.calls = 0

        def transcribe(self, audio16):
            self.calls += 1
            return "Friday works"

        def words(self, audio16):
            self.calls += 1
            return [("Friday", 0.0, 0.35), ("works", 0.35, 0.70)]

    class FrameVad:
        def __init__(self, spans):
            self.spans = spans
            self.i = 0

        def feed(self, frame):
            t = (self.i + 0.5) * FRAME_S
            self.i += 1
            return 1.0 if any(a <= t < b for a, b in self.spans) else 0.0

    rec = CountingRecognizer()
    llm = CannedLlm("Great, let's pencil in Friday.")
    components = LiveComponents(
        recognizer=rec,
        vad=FrameVad([(0.2, 1.0)]),
        turn_end=ScriptedTurnEnd(0.6),
        voice=SilentVoice(),
        llm=llm,
    )
    summary = converse(
        ScriptedSource(total_s=3.5),
        Settings(statement_silence_s=0.4, speculate=True, partial_every_s=0.5),
        llm_url="unused",
        components=components,
    )
    assert summary["latency"]["asr_calls"] >= 1
    assert summary["latency"]["asr_cache_hits"] >= 1
    assert len(summary["history"]) == 2
    assert summary["history"][0]["text"] == "Friday works"


def test_inkling_stream_stops_on_special_token_ids_and_markers():
    import json
    from inkling_duplex.llm import END, END_SAMPLING, Inkling

    class FakeResp:
        def __init__(self, lines):
            self._lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            return iter(self._lines)

    class FakeClient:
        def __init__(self, lines):
            self._lines = lines

        def stream(self, method, url, json=None):
            return FakeResp(self._lines)

    # Case 1: llama-server without --special emits empty content + token ID 200006 (<|content_model_end_sampling|>)
    llm = Inkling("http://unused", ban_thinking=False)
    llm._stop_ids = {200006, 200010, 200000, 200001}
    sse_lines = [
        "data: " + json.dumps({"content": "Got it, ", "tokens": [10], "stop": False}),
        "data: " + json.dumps({"content": "all set.", "tokens": [11], "stop": False}),
        "data: " + json.dumps({"content": "", "tokens": [200006], "stop": False}),
        "data: " + json.dumps({"content": "Runaway second turn.", "tokens": [12], "stop": True}),
    ]
    llm.client = FakeClient(sse_lines)
    assert llm.complete("prompt") == "Got it, all set."

    # Case 2: llama-server with --special emits control marker in content
    sse_lines_special = [
        "data: " + json.dumps({"content": "All set." + END_SAMPLING + END + "Runaway", "tokens": [11], "stop": False}),
    ]
    llm.client = FakeClient(sse_lines_special)
    assert llm.complete("prompt") == "All set."


def test_tinker_inkling_hosted_client_strips_stop_tokens_and_works_with_duplex():
    from types import SimpleNamespace
    from inkling_duplex.llm import END_SAMPLING, TinkerInkling, Turn, render_prompt

    class FakeTok:
        def encode(self, text, allowed_special="all"):
            return [1, 2, 3]

        def decode(self, ids):
            return {10: "Sounds good, ", 11: "let's lock that in."}.get(ids[0], "") if len(ids) == 1 else "".join(
                {10: "Sounds good, ", 11: "let's lock that in.", 200006: END_SAMPLING, 99: "Runaway"}.get(i, "") for i in ids
            )

    class FakeFuture:
        def __init__(self, val):
            self._val = val

        def result(self):
            return self._val

    class FakeSampler:
        def __init__(self):
            self.calls = 0

        def sample(self, prompt, num_samples, sampling_params):
            self.calls += 1
            return FakeFuture(SimpleNamespace(sequences=[SimpleNamespace(tokens=[10, 11, 200006, 99])]))

    sampler = FakeSampler()
    llm = TinkerInkling(client=sampler, tokenizer=FakeTok())
    prompt = render_prompt("Reply briefly.", [Turn("user", "Friday works.")])
    assert llm.complete(prompt) == "Sounds good, let's lock that in."
    assert sampler.calls == 1

    # Verify real H200kBaseChatTokenizer special-token encoding when tml_renderers is installed
    real_llm = TinkerInkling(client=sampler)
    toks = real_llm.tokenize(prompt)
    assert 200000 in toks and 200001 in toks and 200004 in toks and 200010 in toks



def test_drain_keeps_last_reply_beyond_the_input_recording():
    def run(drain):
        chat = engine([(0.2, 1.5)], 0.6, [(0, "Hello there")], Settings(cost_scale=0))
        return chat.run(silence(2), drain=drain)

    clipped = run(False)
    full = run(True)
    assert len(clipped.output) == 2 * OUTPUT_RATE
    assert len(full.output) == int(full.replies[-1].end * OUTPUT_RATE)
    assert np.any(full.output[len(clipped.output):])


def resumed_source():
    import queue

    class Source:
        def __init__(self):
            self.frames = queue.Queue()

        def start(self, player, recorder):
            audio = silence(5)
            for start, end in ((0.2, 1.5), (2.0, 3.4)):
                span = audio[int(start * INPUT_RATE):int(end * INPUT_RATE)]
                span[:] = 0.25 * np.sin(2 * np.pi * 180 * np.arange(len(span)) / INPUT_RATE)
            for i in range(0, len(audio) - VAD_FRAME, VAD_FRAME):
                self.frames.put(audio[i:i + VAD_FRAME])
            self.frames.put(None)

    return Source()


@pytest.mark.parametrize("speculate", [False, True])
def test_live_primes_only_completed_released_history(speculate, monkeypatch):
    import concurrent.futures
    from inkling_duplex.live import LiveComponents, converse
    from inkling_duplex.speech import EnergyVoiceActivity, StaticTurnEnd

    class ImmediateExecutor(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(fn(*args, **kwargs))
            return future

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", ImmediateExecutor)
    primed = []

    class RecordingLlm(CannedLlm):
        def prime(self, system, effort, turns=None, partial_user=""):
            if turns is not None and not partial_user:
                primed.append([turn.text for turn in turns])

    llm = RecordingLlm()
    components = LiveComponents(
        recognizer=ScriptedRecognizer([(0, "Friday"), (2, "Friday works")]),
        vad=EnergyVoiceActivity(), turn_end=StaticTurnEnd(), voice=SilentVoice(), llm=llm,
    )
    result = converse(resumed_source(), Settings(statement_silence_s=1.0, speculate=speculate), "unused", components=components)
    assert result["history"][-1]["text"] == llm.reply
    assert primed == [["Friday works", llm.reply]]


def test_live_rank_history_excludes_discarded_speculation():
    import torch
    from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer, CausalProsodyStudent
    from inkling_duplex.live import LiveComponents, converse
    from inkling_duplex.speech import EnergyVoiceActivity, StaticTurnEnd

    student = CausalProsodyStudent(with_ranking_head=True).eval()
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.zero_()
        student.ranking_head.proj.bias[0] = 3.0
    analyzer = CausalProsodyAnalyzer(student)
    components = LiveComponents(
        recognizer=ScriptedRecognizer([(0, "Friday"), (2, "Friday works")]),
        vad=EnergyVoiceActivity(),
        turn_end=StaticTurnEnd(),
        voice=SilentVoice(),
        llm=CannedLlm(),
        prosody=analyzer,
    )
    result = converse(resumed_source(), Settings(statement_silence_s=1.0, speculate=True), "unused", components=components)
    assert sum(e["type"] == "candidate" for e in result["events"]) == 2
    assert analyzer.state.speaker_turns_seen == 1
    assert result["history"][0]["text"] == "Friday works"
    assert "hesitation=high" in result["history"][0]["cue_suffix"]


@pytest.mark.parametrize("speculate", [False, True])
def test_released_acoustic_ticks_retain_the_input_sample_clock(monkeypatch, speculate):
    from types import SimpleNamespace
    from inkling_duplex import live
    from inkling_duplex.speech import EnergyVoiceActivity, StaticTurnEnd

    def preview(analyzer, pcm, text, words, *, affect_stream=None):
        nonzero = np.flatnonzero(pcm)
        units = {"first": int(nonzero[0]), "last": int(nonzero[-1])}
        return SimpleNamespace(formatted=text, style=None, acoustic_units=units), None

    monkeypatch.setattr(live, "preview_prosody", preview)
    components = live.LiveComponents(
        recognizer=ScriptedRecognizer([(0, "Friday"), (2, "Friday works")]),
        vad=EnergyVoiceActivity(), turn_end=StaticTurnEnd(), voice=SilentVoice(),
        llm=CannedLlm(), prosody=SimpleNamespace(),
    )
    result = live.converse(
        resumed_source(), Settings(statement_silence_s=1.0, speculate=speculate), "unused", components=components
    )
    rows = [e for e in result["events"] if e.get("acoustic_units")]
    assert len(rows) == 1
    event = rows[0]
    start = event["audio_start_sample"]
    assert start + event["acoustic_units"]["first"] == int(.2 * INPUT_RATE) + 1
    assert start + event["acoustic_units"]["last"] == int(3.4 * INPUT_RATE) - 1
