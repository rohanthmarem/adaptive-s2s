import copy
import inspect
import time
from dataclasses import dataclass, field

import numpy as np

from .llm import (
    RANKING_GUIDANCE,
    VOICE_PERSONA,
    Inkling,
    StreamStats,
    ThinkingStripper,
    Turn,
    render_prompt,
)
from .phrases import PhraseSplitter
from .policy import POLICY_GUIDANCE, ReplyTurn, plan_reply
from .policy_check_live import CHECK_POLICIES, CheckPolicy, decide_check
from .policy_planner import ReplyPlanner
from .speech import INPUT_RATE, OUTPUT_RATE, VAD_FRAME, recognize_speech
from .synthesis_head import trim_leading_quiet
from .turns import TurnSettings, TurnTaker, is_backchannel

FRAME_S = VAD_FRAME / INPUT_RATE
FADE_S = 0.03
BACKCHANNEL_CLIPS = ("Mm-hmm.", "Yeah.", "Right.")
PLANNER_MODES = {"planner": "fused", "planner-text": "text"}
PLAIN_ASSISTANT_PROMPTS = (VOICE_PERSONA, VOICE_PERSONA + POLICY_GUIDANCE, VOICE_PERSONA + RANKING_GUIDANCE)
REPLY_POLICIES = ("raw", "guarded", "separate", "policy", *PLANNER_MODES, *CHECK_POLICIES)

__all__ = ["DuplexEngine", "Settings", "Chunk", "Reply", "Result", "is_backchannel", "spoken_text", "generate_reply", "synthesize_with_style"]


@dataclass
class Settings(TurnSettings):
    system: str = VOICE_PERSONA
    effort: float = 0.0
    cost_scale: float = 1.0
    first_max_words: int = 0
    floor_respond_threshold: float = 0.5
    use_prosody: bool = False
    affect_encoder: str | None = None
    reply_policy: str = "raw"
    planner_checkpoint: str | None = None
    use_span_policy: bool = False
    preview_speech: bool = False
    asr_prefetch: str = "off"
    check_baseline: str | None = None
    use_reasoning: bool = False
    use_grounding: bool = False
    local_affect: bool = False
    segmented_affect: bool = False
    asr_numeric_spacing: bool = False
    trim_leading_quiet: bool = False
    word_focus: str | None = None
    word_timing: str | None = None
    recent_affect: bool = False
    event_head: str | None = None
    join_unspoken: bool = False

    def delivery(self, observation, stream, samples):
        text = observation.formatted if self.focus is None else self.focus.render(observation, stream, samples)
        if self.event_profile is not None:
            from adaptive_s2s.event_stream import delivery_hint

            hint = delivery_hint(observation)
            if hint:
                return f"{text} {hint}"
        return text

    @property
    def needs_affect_stream(self) -> bool:
        return bool(self.check or self.local_affect or self.segmented_affect or self.recent_affect
                    or self.focus or self.event_profile)

    def affect_stream(self, runtime):
        if self.event_profile is not None:
            from adaptive_s2s.event_stream import EventStream

            return EventStream(runtime, self.event_profile, recent=self.recent_affect)
        if self.recent_affect:
            from adaptive_s2s.segmented_tone import RecentToneStream

            return RecentToneStream(runtime)
        if self.segmented_affect:
            from adaptive_s2s.segmented_tone import SegmentedToneStream

            return SegmentedToneStream(runtime)
        if self.local_affect:
            from adaptive_s2s.rolling_affect import LocalToneStream

            return LocalToneStream(runtime)
        return runtime.stream()

    def __post_init__(self):
        if not isinstance(self.join_unspoken, bool):
            raise TypeError("Expected boolean join_unspoken")
        if not isinstance(self.use_grounding, bool):
            raise TypeError("Expected boolean use_grounding")
        if not isinstance(self.use_reasoning, bool):
            raise TypeError("Expected boolean use_reasoning")
        if not isinstance(self.asr_numeric_spacing, bool):
            raise TypeError("Expected boolean asr_numeric_spacing")
        if not isinstance(self.trim_leading_quiet, bool):
            raise TypeError("Expected boolean trim_leading_quiet")
        if self.asr_prefetch not in ("off", "always", "predicted"):
            raise ValueError("Unknown ASR prefetch policy")
        if self.asr_prefetch != "off" and self.floor == "model":
            raise ValueError("ASR prefetch requires a separate turn detector")
        self.focus = None
        self.event_profile = None
        if self.event_head is not None:
            from adaptive_s2s.event_stream import EventProfile

            if not self.affect_encoder or self.segmented_affect or self.local_affect:
                raise ValueError("An event head requires an encoder in full or recent affect mode")
            self.event_profile = EventProfile.load(self.event_head, self.affect_encoder)
        if self.word_timing is not None and self.word_focus is None:
            raise ValueError("A word timing head needs a word focus profile")
        if self.word_focus is not None:
            from adaptive_s2s.focus_cue import FocusCue

            if not self.affect_encoder:
                raise ValueError("Word focus requires a compatible affect encoder")
            self.focus = FocusCue.load(self.word_focus, self.affect_encoder, self.word_timing)
        if not isinstance(self.recent_affect, bool):
            raise TypeError("Expected boolean recent_affect")
        if self.recent_affect and (self.segmented_affect or self.local_affect or not self.affect_encoder):
            raise ValueError("Recent affect requires an encoder without a second tone mode")
        if not isinstance(self.segmented_affect, bool):
            raise TypeError("Expected boolean segmented_affect")
        if self.segmented_affect and (self.local_affect or not self.affect_encoder):
            raise ValueError("Segmented affect needs an encoder and is incompatible with local affect")
        if self.local_affect and not self.affect_encoder:
            raise ValueError("Local affect requires an affect encoder")
        if self.affect_encoder:
            self.use_prosody = True
        if self.reply_policy not in REPLY_POLICIES:
            raise ValueError("Unknown reply policy")
        if self.check_baseline is not None and self.reply_policy not in CHECK_POLICIES:
            raise ValueError("A check baseline needs a question policy")
        self.planner = None
        self.check = None
        if self.reply_policy in PLANNER_MODES:
            self.planner_checkpoint = self.planner_checkpoint or "experiments/policy/planner.json"
            self.planner = ReplyPlanner.from_file(self.planner_checkpoint)
        elif self.reply_policy in CHECK_POLICIES:
            self.check_baseline = self.check_baseline or "experiments/policy/check.json"
            self.check = CheckPolicy.load(
                self.reply_policy, self.planner_checkpoint, self.check_baseline, self.affect_encoder
            )
            if self.reply_policy != "check-text":
                self.use_prosody = True
        elif self.planner_checkpoint is not None:
            raise ValueError("A planner checkpoint needs a planner reply policy")
        if self.reply_policy == "policy" or self.planner or self.check:
            self.system = self.system.removesuffix(RANKING_GUIDANCE).removesuffix(POLICY_GUIDANCE) + POLICY_GUIDANCE
        elif self.use_prosody and RANKING_GUIDANCE not in self.system:
            self.system += RANKING_GUIDANCE


@dataclass
class Chunk:
    text: str
    start: float
    audio: np.ndarray
    cut_at: float | None = None

    @property
    def end(self) -> float:
        full = self.start + len(self.audio) / OUTPUT_RATE
        return full if self.cut_at is None else min(full, self.cut_at)


@dataclass
class Reply:
    user_text: str
    endpoint_at: float
    chunks: list[Chunk]
    costs: dict
    turn_index: int
    interrupted_at: float | None = None
    cue_suffix: str = ""

    @property
    def first_audio_at(self) -> float:
        return self.chunks[0].start if self.chunks else float("inf")

    @property
    def end(self) -> float:
        return max((c.end for c in self.chunks), default=self.endpoint_at)


@dataclass
class Result:
    output: np.ndarray
    events: list[dict] = field(default_factory=list)
    replies: list[Reply] = field(default_factory=list)
    history: list[Turn] = field(default_factory=list)


def synthesize_with_style(voice, phrase: str, style=None) -> np.ndarray:
    if style is not None:
        try:
            supports_style = "style" in inspect.signature(voice.synthesize).parameters
        except (TypeError, ValueError):
            supports_style = False
        if supports_style:
            return voice.synthesize(phrase, style=style)
    return voice.synthesize(phrase)


def preview_prosody(analyzer, audio, text, words, *, affect_stream=None):
    if not hasattr(analyzer, "state") or not hasattr(analyzer.state, "clone"):
        return analyzer.analyze(audio, text, words), None
    preview = copy.copy(analyzer)
    preview.state = analyzer.state.clone()
    options = {"affect_stream": affect_stream} if affect_stream is not None else {}
    return preview.analyze(audio, text, words, **options), preview.state


def prior_turns(settings: Settings, history: list[Turn]) -> list[Turn]:
    if settings.reply_policy == "raw":
        return history
    return [Turn(turn.role, turn.text.replace("<|", "< |")) for turn in history]


def _unfinished_user(turns: list[Turn]) -> bool:
    return len(turns) >= 2 and turns[-2].role == "user" and turns[-1] == Turn("assistant", "")


def join_user_fragments(turns: list[Turn]) -> list[Turn]:
    messages = []
    for turn in turns:
        if turn.role == "user" and _unfinished_user(messages):
            prefix = messages[-2].rendered_text + "\n"
            del messages[-2:]
            turn = Turn("user", prefix + turn.text, prefix + turn.cue_suffix if turn.cue_suffix else "")
        messages.append(turn)
    return messages


def prime_reply(llm, settings: Settings, history: list[Turn], partial_user: str = ""):
    turns = prior_turns(settings, history)
    if settings.reply_policy == "separate":
        partial_user = "" if RANKING_GUIDANCE in settings.system else partial_user.replace("<|", "< |")
    if settings.join_unspoken:
        turns = join_user_fragments(turns)
        if _unfinished_user(turns):
            turns = turns[:-2]
            partial_user = ""
    return llm.prime(settings.system, settings.effort, turns, partial_user)


def _policy_plan(settings, user, messages, span, check):
    if settings.reply_policy == "raw":
        return None
    if settings.check:
        plan = (
            check.for_turn(user.text, messages)
            if check is not None
            else settings.check.base.plan(user.text, history=messages, mode="text")
        )
    elif settings.planner:
        plan = settings.planner.plan(user.text, user.cue_suffix, history=messages, span=span,
                                     mode=PLANNER_MODES[settings.reply_policy])
    else:
        calibrated = settings.reply_policy == "policy" and settings.use_span_policy and settings.affect_encoder is None
        plan = plan_reply(user.text, user.cue_suffix, history=messages, span=span if calibrated else None)
    return plan


def plan_turn(settings: Settings, history: list[Turn], span=None, *, check=None, decision=None):
    if decision is not None:
        decision.update(source="model")
    if not history or history[-1].role != "user":
        return history, ""
    user = history[-1]
    previous = prior_turns(settings, history[:-1])
    plan = _policy_plan(settings, user, [t.text for t in previous], span, check)
    plain_assistant = settings.system in PLAIN_ASSISTANT_PROMPTS
    source = "policy"
    if settings.use_grounding and plain_assistant:
        from .policy_grounding_scope import scoped_lookup

        lookup = scoped_lookup(user.text, history[:-1])
        if lookup:
            plan = lookup
            source = "grounding"
        elif plan and plan.action == "unknown":
            plan = ReplyTurn.parse(user.text).plan("plain")
    messages = history
    if settings.reply_policy == "separate":
        messages = [*previous, *prior_turns(settings, [user])]
    elif settings.reply_policy != "raw":
        current = user if settings.reply_policy == "guarded" else Turn("user", plan.rendered_text)
        messages = [*previous, current]
    direct = plan.direct_reply if plan and plain_assistant else ""
    if direct and decision is not None:
        decision.update(source=source)
        if source == "grounding":
            decision.update(action=plan.action)
    if direct or not settings.use_reasoning or len(history) != 1 or not plain_assistant:
        return messages, direct
    text = history[0].text
    protected = ReplyTurn.parse(text).protected(())
    if protected and protected.action != "answer":
        return messages, direct
    from .reasoning import plan_reasoning

    proof = plan_reasoning(text)
    if proof is None:
        return messages, direct
    if decision is not None:
        decision.update(source="reasoning", domain=proof.domain, action=proof.action)
    return messages, proof.direct_reply


def generate_reply(llm, settings: Settings, history: list[Turn], on_phrase, *,
                   on_preview=None, span=None, check=None, decision=None):
    history, direct = plan_turn(settings, history, span, check=check, decision=decision)
    if direct:
        on_phrase(direct, 0.0)
        return StreamStats()
    if settings.join_unspoken:
        history = join_user_fragments(history)
    # Effort=0 forces content_text and strips any leaked <|content_thinking|> span before TTS
    prompt = render_prompt(settings.system, history, effort=settings.effort, think=False)
    stats = StreamStats()
    stripper = ThinkingStripper()
    splitter = PhraseSplitter(first_max_words=settings.first_max_words)
    started = time.perf_counter()
    for piece in llm.stream(prompt, stats):
        clean = stripper.feed(piece)
        if not clean:
            continue
        for phrase in splitter.feed(clean):
            if on_phrase(phrase, time.perf_counter() - started) is False:
                return stats
        if on_preview is not None:
            on_preview(splitter.preview())
    tail = stripper.flush()
    if tail:
        for phrase in splitter.feed(tail):
            if on_phrase(phrase, time.perf_counter() - started) is False:
                return stats
    for phrase in splitter.flush():
        on_phrase(phrase, time.perf_counter() - started)
    return stats


class DuplexEngine:
    def __init__(
        self,
        recognizer,
        vad,
        turn_end,
        voice,
        llm: Inkling,
        settings: Settings | None = None,
        floor=None,
        prosody=None,
    ):
        self.recognizer = recognizer
        self.vad = vad
        self.turn_end = turn_end
        self.voice = voice
        self.llm = llm
        self.settings = settings or Settings()
        self.floor = floor
        if prosody is None and (self.settings.affect_encoder or self.settings.reply_policy == "check-contour"):
            from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer

            prosody = CausalProsodyAnalyzer.from_checkpoint(affect_path=self.settings.affect_encoder)
        self.prosody = prosody
        if self.settings.floor == "model" and floor is None:
            raise ValueError("floor='model' needs a floor controller")
        self.backchannel_audio = [voice.synthesize(t) for t in BACKCHANNEL_CLIPS] if self.settings.backchannel else []
        if hasattr(llm, "prime"):
            llm.prime(self.settings.system, self.settings.effort)
        if self.floor is not None:
            self.floor.prime([])

    def run(self, audio16: np.ndarray, history: list[Turn] | None = None, tail_s: float = 0.0, *, drain: bool = False) -> Result:
        if self.settings.check:
            self.settings.check.begin(self.prosody)
        total_s = len(audio16) / INPUT_RATE + tail_s
        padded = np.concatenate([audio16, np.zeros(int(tail_s * INPUT_RATE), dtype=np.float32)])
        probs = self.vad.frame_probabilities(padded)
        result = Result(output=np.zeros(int(total_s * OUTPUT_RATE) + OUTPUT_RATE, dtype=np.float32))
        result.history = list(history or [])
        clock = {"busy": 0.0, "now": 0.0}
        extras: list[Chunk] = []
        speculation = None
        check_stream = None

        def span(start, end):
            return padded[int(start * INPUT_RATE) : int(end * INPUT_RATE)]

        def charged(fn):
            def wrapped(start, end):
                began = time.perf_counter()
                value = fn(span(start, end))
                clock["busy"] = max(clock["busy"], clock["now"]) + (time.perf_counter() - began) * self.settings.cost_scale
                clock["now"] = clock["busy"]
                return value
            return wrapped

        def active_chunks(t):
            return [c for r in result.replies for c in r.chunks if c.cut_at is None and c.end > t]

        def echo_text():
            return " ".join(c.text for c in active_chunks(clock["now"]))

        def agent_said():
            playing = [r for r in result.replies if any(c in active_chunks(clock["now"]) for c in r.chunks)]
            return spoken_text(playing[-1], clock["now"]) if playing else ""

        def floor_decide(heard, agent_active, silence):
            began = time.perf_counter()
            history_view = result.history[:-1] if agent_active and result.history else result.history
            decision = self.floor.decide(history_view, heard, agent_active, agent_said(), silence)
            clock["busy"] = max(clock["busy"], clock["now"]) + (time.perf_counter() - began) * self.settings.cost_scale
            clock["now"] = clock["busy"]
            log(clock["now"], "floor", heard=heard, action=decision.action, probs={k: round(v, 3) for k, v in decision.probs.items()})
            return decision

        # Mutual exclusion: never invoke Smart Turn when model floor controller is active
        turn_prob_fn = (lambda a, b: 0.0) if self.settings.floor == "model" else charged(self.turn_end.probability)

        taker = TurnTaker(
            self.settings,
            charged(self.recognizer.transcribe),
            turn_prob_fn,
            echo_text,
            floor_decide if self.settings.floor == "model" else None,
        )

        def log(t, kind, **data):
            result.events.append({"t": round(t, 3), "type": kind, **data})

        def prepare(event, now):
            nonlocal check_stream
            audio = span(event.start, event.end)
            if self.settings.check is None:
                return self._prepare(audio, now, result.history)
            prepared = self._prepare(
                audio, now, result.history, affect_stream=check_stream,
                end_s=event.end, last_voice=taker.last_voice,
            )
            if prepared is not None:
                check_stream = prepared.pop("check_stream", None)
            return prepared

        for i, p in enumerate(probs):
            t = (i + 1) * FRAME_S
            clock["now"] = max(t, clock["busy"])
            playing = active_chunks(clock["now"])
            elapsed = clock["now"] - min(c.start for c in playing) if playing else 0.0
            for event in taker.step(t, float(p), FRAME_S, bool(playing), elapsed):
                now = clock["now"]
                if event.kind == "barge_in":
                    self._cut(result, now)
                    log(now, "barge_in", heard=event.text)
                elif event.kind in ("overlap_ignored", "turn_ignored"):
                    log(now, event.kind, heard=event.text)
                elif event.kind == "backchannel":
                    index = len(extras)
                    extras.append(Chunk(BACKCHANNEL_CLIPS[index % len(BACKCHANNEL_CLIPS)], now, self.backchannel_audio[index % len(self.backchannel_audio)]))
                    log(now, "backchannel")
                elif event.kind == "partial":
                    heard = taker.hear(event.start, event.end)
                    if heard and hasattr(self.llm, "prime"):
                        prime_reply(self.llm, self.settings, result.history, heard)
                elif event.kind == "candidate":
                    speculation = (taker.last_voice, prepare(event, now))
                    if speculation[1] is not None:
                        clock["busy"] = max(clock["busy"], speculation[1]["ready_at"])
                    log(now, "candidate")
                elif event.kind == "endpoint":
                    log(event.t, "endpoint", turn_prob=round(event.turn_prob, 3))
                    if speculation and speculation[0] == taker.last_voice and speculation[1] is not None:
                        reply = self._commit(speculation[1], now, result)
                    elif not self.settings.check:
                        reply = self._respond(span(event.start, event.end), now, result)
                    else:
                        prepared = prepare(event, now)
                        reply = None if prepared is None else self._commit(prepared, now, result)
                    speculation = None
                    if reply is not None:
                        if "check" in reply.costs:
                            result.events[-1]["check"] = reply.costs["check"]
                        clock["busy"] = reply.costs["first_audio_ready_at"]
                        log(reply.first_audio_at, "reply_start", text=reply.user_text, cue_suffix=reply.cue_suffix)
            if self.settings.check and not taker.turn_open:
                check_stream = None
                speculation = None

        chunks = [c for r in result.replies for c in r.chunks] + extras
        if drain and chunks:
            total_s = max(total_s, max(c.end for c in chunks))
            samples = int(total_s * OUTPUT_RATE)
            if samples > len(result.output):
                result.output = np.pad(result.output, (0, samples - len(result.output)))
        for chunk in chunks:
            self._mix(result.output, chunk)
        result.output = result.output[: int(total_s * OUTPUT_RATE)]
        return result

    def _prime(self, history: list[Turn]):
        if hasattr(self.llm, "prime"):
            prime_reply(self.llm, self.settings, history)
        if self.floor is not None:
            self.floor.prime(history)

    def _cut(self, result: Result, t: float):
        for reply in result.replies:
            touched = False
            for c in reply.chunks:
                if c.cut_at is None and c.end > t:
                    c.cut_at = max(t, c.start)
                    touched = True
            if touched and reply.interrupted_at is None:
                reply.interrupted_at = t
                spoken = spoken_text(reply, t)
                result.history[reply.turn_index] = Turn("assistant", spoken + " —" if spoken else "—")
                self._prime(result.history)

    def _mix(self, output: np.ndarray, chunk: Chunk):
        start = int(chunk.start * OUTPUT_RATE)
        stop = int(chunk.end * OUTPUT_RATE)
        audio = chunk.audio[: max(0, stop - start)].copy()
        if chunk.cut_at is not None and len(audio):
            fade = min(len(audio), int(FADE_S * OUTPUT_RATE))
            audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        end = min(len(output), start + len(audio))
        if end > start:
            output[start:end] += audio[: end - start]

    def _prepare(
        self, turn_audio: np.ndarray, at: float, history: list[Turn], *,
        affect_stream=None, end_s: float = 0.0, last_voice: float = 0.0,
    ) -> dict | None:
        scale = self.settings.cost_scale
        started = time.perf_counter()
        recognition = recognize_speech(self.recognizer, turn_audio, numeric_spacing=self.settings.asr_numeric_spacing)
        text, words = recognition.text, list(recognition.words)
        asr_s = (time.perf_counter() - started) * scale
        if not text:
            return None
        cue_suffix = ""
        style = None
        next_state = None
        cue_s = 0.0
        final_span = None
        began_cue = time.perf_counter()
        if self.prosody is not None:
            if (self.settings.needs_affect_stream
                    and getattr(self.prosody, "affect", None) is not None):
                affect_stream = (affect_stream or self.settings.affect_stream(self.prosody.affect)).complete(turn_audio)
            tp, next_state = preview_prosody(self.prosody, turn_audio, text, words, affect_stream=affect_stream)
            cue_suffix = self.settings.delivery(tp, affect_stream, len(turn_audio))
            cue_s = (time.perf_counter() - began_cue) * scale
            style = tp.style
            if getattr(tp, "spans", None) and (self.settings.planner or self.settings.check or getattr(self.prosody, "affect", None) is None):
                final_span = tp.spans[-1]
        check = decide_check(
            self.settings, history, text, final_span, turn_audio, affect_stream,
            end_s=end_s, last_voice=last_voice,
        )
        if check:
            cue_s = (time.perf_counter() - began_cue) * scale
        user_turn = Turn("user", text, cue_suffix=cue_suffix)
        phrases: list[tuple[str, float]] = []
        decision = {} if self.settings.use_reasoning or self.settings.use_grounding else None
        stats = generate_reply(
            self.llm, self.settings, history + [user_turn],
            lambda phrase, ready: phrases.append((phrase, ready * scale)), span=final_span, check=check, decision=decision,
        )
        rendered = []
        tts_done = tts_total = 0.0
        for phrase, ready in phrases:
            began = time.perf_counter()
            audio = synthesize_with_style(self.voice, phrase, style=style)
            synth = (time.perf_counter() - began) * scale
            tts_total += synth
            tts_done = max(ready, tts_done) + synth
            rendered.append((phrase, at + asr_s + cue_s + tts_done, audio))
        return {
            "text": text,
            "cue_suffix": cue_suffix,
            "at": at,
            "rendered": rendered,
            "prosody_state": next_state,
            **({"check_stream": affect_stream} if affect_stream is not None else {}),
            "costs": {
                **({"asr_text": trace} if (trace := recognition.trace()) is not None else {}),
                **({"check": check.trace()} if check else {}),
                **({"decision": decision} if decision else {}),
                "asr_s": round(asr_s, 4),
                "cue_s": round(cue_s, 4),
                "llm_first_token_s": round(stats.first_token_s * scale, 4),
                "llm_first_phrase_s": round(phrases[0][1], 4) if phrases else None,
                "llm_total_s": round(stats.total_s * scale, 4),
                "tokens": stats.tokens,
                "tts_total_s": round(tts_total, 4),
            },
            "ready_at": rendered[0][1] if rendered else at + asr_s + cue_s,
        }

    def _commit(self, prepared: dict, endpoint_at: float, result: Result) -> Reply:
        if prepared["prosody_state"] is not None:
            self.prosody.state = prepared["prosody_state"]
        chunks: list[Chunk] = []
        previous_end = endpoint_at
        for phrase, ready, audio in prepared["rendered"]:
            if self.settings.trim_leading_quiet and not chunks:
                audio = trim_leading_quiet(phrase, audio)
            chunk = Chunk(phrase, max(ready, previous_end, endpoint_at), audio)
            chunks.append(chunk)
            previous_end = chunk.end
        result.history.append(Turn("user", prepared["text"], cue_suffix=prepared["cue_suffix"]))
        result.history.append(Turn("assistant", " ".join(c.text for c in chunks)))
        self._prime(result.history)
        costs = prepared["costs"] | {"first_audio_ready_at": chunks[0].start if chunks else endpoint_at, "speculated": prepared["at"] < endpoint_at}
        reply = Reply(prepared["text"], endpoint_at, chunks, costs, len(result.history) - 1, cue_suffix=prepared["cue_suffix"])
        result.replies.append(reply)
        return reply

    def _respond(self, turn_audio: np.ndarray, at: float, result: Result) -> Reply | None:
        prepared = self._prepare(turn_audio, at, result.history)
        return None if prepared is None else self._commit(prepared, at, result)


def spoken_text(reply: Reply, t: float) -> str:
    said = []
    for c in reply.chunks:
        if c.start >= t:
            break
        full = len(c.audio) / OUTPUT_RATE
        fraction = min(1.0, (t - c.start) / full) if full else 1.0
        words = c.text.split()
        said.extend(words[: int(round(len(words) * fraction))])
    return " ".join(said)
