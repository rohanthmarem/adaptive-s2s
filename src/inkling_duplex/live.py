import argparse
import concurrent.futures
import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .endpoint_audio import AudioReply, EndpointAudio, validate_audio_reply
from .engine import (
    BACKCHANNEL_CLIPS,
    REPLY_POLICIES,
    Settings,
    generate_reply,
    preview_prosody,
    prime_reply,
    synthesize_with_style,
)
from .fdb import load_settings
from .floor import FloorController
from .llm import Inkling, Turn
from .policy_check_live import decide_check
from .speech import (
    INPUT_RATE,
    OUTPUT_RATE,
    VAD_FRAME,
    PhraseSynthesis,
    RecognizedSpeech,
    Recognizer,
    TurnEnd,
    Voice,
    VoiceActivity,
    recognize_speech,
    to_rate,
    warm_recognizer,
)
from .streaming_asr import StreamingAdapter
from .synthesis_head import trim_leading_quiet
from .turn_capture import TurnCapture
from .turns import TurnTaker

FRAME_S = VAD_FRAME / INPUT_RATE
RING_S = 60
DUCK_GAIN = 0.2


class Player:
    """Thread-safe audio playback queue tracking played vs. merely-enqueued words."""

    def __init__(self):
        self.lock = threading.Lock()
        self.queue: deque = deque()
        self.played: list[tuple[str, int, int]] = []
        self._turn_played_words: list[str] = []
        self._ducked: bool = False

    def start_turn(self):
        with self.lock:
            self._turn_played_words.clear()
            self._ducked = False

    def duck(self, enable: bool = True):
        with self.lock:
            self._ducked = enable

    def enqueue(self, audio: np.ndarray, text: str):
        with self.lock:
            self.queue.append([audio, text, 0])

    def pull(self, count: int) -> np.ndarray:
        out = np.zeros(count, dtype=np.float32)
        filled = 0
        with self.lock:
            gain = DUCK_GAIN if self._ducked else 1.0
            while filled < count and self.queue:
                item = self.queue[0]
                audio, text, pos = item
                take = min(count - filled, len(audio) - pos)
                out[filled : filled + take] = audio[pos : pos + take] * gain
                item[2] += take
                filled += take
                if item[2] >= len(audio):
                    self.played.append((text, len(audio), len(audio)))
                    if text:
                        self._turn_played_words.extend(text.split())
                    self.queue.popleft()
        return out

    @property
    def active(self) -> bool:
        with self.lock:
            return bool(self.queue)

    def current_text(self) -> str:
        with self.lock:
            return " ".join(item[1] for item in self.queue if item[1])

    def spoken_text(self) -> str:
        """Words actually rendered to speaker so far in the current assistant turn."""
        with self.lock:
            words = list(self._turn_played_words)
            if self.queue:
                audio, text, pos = self.queue[0]
                if text and pos > 0:
                    w = text.split()
                    words.extend(w[: int(round(len(w) * pos / max(1, len(audio))))])
            return " ".join(words)

    def cut(self) -> str:
        with self.lock:
            spoken = list(self._turn_played_words)
            if self.queue:
                audio, text, pos = self.queue[0]
                if text and pos > 0:
                    w = text.split()
                    spoken.extend(w[: int(round(len(w) * pos / max(1, len(audio))))])
            self.queue.clear()
            self._turn_played_words.clear()
            self._ducked = False
            return " ".join(spoken)


def should_prefetch(policy: str, probability: float | None) -> bool:
    return policy == "always" or policy == "predicted" and probability is not None and probability >= 0.6


class SharedASR:
    """Deduplicates ASR across TurnTaker, FloorController, Prosody, and Reply generation."""

    def __init__(self, recognizer, on_timing=None, *, numeric_spacing: bool = False):
        self.recognizer = recognizer
        self.numeric_spacing = numeric_spacing
        self.on_timing = on_timing
        self._lock = threading.Lock()
        self._key: tuple[float, float] | None = None
        self._audio = None
        self._executor = None
        self._pending = None
        self.prefetches = 0
        self.prefetch_hits = 0
        self._recognized: RecognizedSpeech | None = None
        self.calls: int = 0
        self.cache_hits: int = 0

    def prefetch(self, start_s: float, end_s: float, audio16: np.ndarray) -> bool:
        with self._lock:
            if self._pending is not None and not self._pending[2].done():
                return False
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-asr")
            samples = audio16.copy()
            self._pending = (start_s, end_s), samples, self._executor.submit(self._decode, samples)
            self.prefetches += 1
            return True

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._pending = None

    def _decode(self, audio16):
        started = time.perf_counter()
        result = recognize_speech(self.recognizer, audio16, numeric_spacing=self.numeric_spacing)
        elapsed = time.perf_counter() - started
        if self.on_timing is not None:
            self.on_timing("asr", elapsed)
        self.calls += 1
        return result

    def recognize(self, start_s: float, end_s: float, audio16: np.ndarray) -> tuple[str, list[tuple[str, float, float]]]:
        result = self.recognition(start_s, end_s, audio16)
        return result.text, list(result.words)

    def recognition(
        self, start_s: float, end_s: float, audio16: np.ndarray, *, capture: TurnCapture | None = None
    ) -> RecognizedSpeech:
        key = (start_s, end_s)
        with self._lock:
            if self._recognized is not None and self._key == key and np.array_equal(self._audio, audio16):
                self.cache_hits += 1
                return self._recognized
            ready = None
            if self._pending is not None:
                prior, samples, future = self._pending
                self._pending = None
                if key == prior and np.array_equal(audio16, samples):
                    ready = future
                    self.prefetch_hits += 1
                else:
                    future.cancel()
            result = None
            if ready is None and capture is not None:
                started = time.perf_counter()
                result = capture.resolve(start_s, end_s, audio16)
                if self.on_timing is not None:
                    self.on_timing("streaming_asr_wait", time.perf_counter() - started)
            if result is None:
                if ready is None and self._executor is not None:
                    ready = self._executor.submit(self._decode, audio16)
                result = ready.result() if ready is not None else self._decode(audio16)
            self._key = key
            self._audio = audio16.copy()
            self._recognized = result
            return result


class FileSource:
    def __init__(self, path: Path, tail_s: float = 4.0, realtime: bool = True):
        audio, rate = sf.read(path, dtype="float32")
        self.audio = np.concatenate([to_rate(audio, rate, INPUT_RATE), np.zeros(int(tail_s * INPUT_RATE), dtype=np.float32)])
        self.frames: queue.Queue = queue.Queue()
        self.duration = len(self.audio) / INPUT_RATE
        self.realtime = realtime

    def start(self, player: Player, recorder: list):
        def feed():
            began = time.perf_counter()
            for i in range(len(self.audio) // VAD_FRAME):
                if self.realtime:
                    target = began + (i + 1) * FRAME_S
                    delay = target - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                self.frames.put(self.audio[i * VAD_FRAME : (i + 1) * VAD_FRAME])
                recorder.append(player.pull(int(FRAME_S * OUTPUT_RATE)))
            self.frames.put(None)

        threading.Thread(target=feed, daemon=True).start()


class MicSource:
    def __init__(self):
        self.frames: queue.Queue = queue.Queue()
        self.duration = float("inf")

    def start(self, player: Player, recorder: list):
        import sounddevice as sd

        def mic(indata, frames, at, status):
            self.frames.put(indata[:, 0].copy())

        def speaker(outdata, frames, at, status):
            outdata[:, 0] = player.pull(frames)

        self.streams = [
            sd.InputStream(samplerate=INPUT_RATE, channels=1, blocksize=VAD_FRAME, dtype="float32", callback=mic),
            sd.OutputStream(samplerate=OUTPUT_RATE, channels=1, blocksize=int(FRAME_S * OUTPUT_RATE), dtype="float32", callback=speaker),
        ]
        for stream in self.streams:
            stream.start()


@dataclass
class LiveComponents:
    recognizer: object
    vad: object
    turn_end: object | None
    voice: object
    llm: object
    floor: object | None = None
    prosody: object | None = None
    deadline: Callable[[float, float], float | None] | None = None
    audio_reply: AudioReply | None = None


def _latency_summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50_s": None, "p95_s": None, "max_s": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p50_s": round(float(np.percentile(arr, 50)), 4),
        "p95_s": round(float(np.percentile(arr, 95)), 4),
        "max_s": round(float(arr.max()), 4),
    }


def converse(
    source,
    settings: Settings,
    llm_url: str,
    log_path: Path | None = None,
    components: LiveComponents | None = None,
    *,
    audio_handoff=None,
    streaming_asr: StreamingAdapter | None = None,
) -> dict:
    capture = TurnCapture(streaming_asr) if streaming_asr is not None else None
    try:
        if capture is not None and settings.asr_prefetch != "off":
            raise ValueError("Streaming ASR and ASR prefetch cannot share a turn")
        return _converse(source, settings, llm_url, log_path, components, audio_handoff, capture)
    finally:
        if capture is not None:
            capture.close()


def _converse(source, settings: Settings, llm_url, log_path, components, audio_handoff, capture: TurnCapture | None):
    audio_reply = getattr(components, "audio_reply", None)
    if audio_reply is not None:
        validate_audio_reply(components, settings)
    if components is None:
        recognizer = Recognizer()
        vad = VoiceActivity()
        turn_end = None if settings.floor == "model" else TurnEnd()
        voice = Voice()
        warm_recognizer(recognizer, voice)
        llm = Inkling(llm_url, slot=0)
        floor = (
            FloorController(llm_url, slot=1, respond_threshold=settings.floor_respond_threshold)
            if settings.floor == "model"
            else None
        )
        prosody = None
        if settings.use_prosody:
            from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer

            prosody = CausalProsodyAnalyzer.from_checkpoint(affect_path=settings.affect_encoder)
    else:
        recognizer = components.recognizer
        vad = components.vad
        turn_end = None if settings.floor == "model" else components.turn_end
        voice = components.voice
        llm = components.llm
        floor = components.floor if settings.floor == "model" else None
        prosody = components.prosody

    if settings.floor == "model" and floor is None:
        raise ValueError("floor='model' needs a floor controller")
    affect = getattr(prosody, "affect", None)
    if settings.check:
        settings.check.begin(prosody)
    if settings.asr_prefetch == "predicted" and getattr(affect, "speaker_change", None) is None:
        raise ValueError("Predicted ASR prefetch requires an encoder with a speaker-change readout")
    if settings.asr_prefetch != "off":
        from .speech import MlxRecognizer, OnnxRecognizer

        if isinstance(recognizer, MlxRecognizer) and not isinstance(recognizer, OnnxRecognizer):
            raise ValueError("Use a CPU recognizer for concurrent ASR prefetch")

    if hasattr(llm, "prime"):
        llm.prime(settings.system, settings.effort)
    if floor is not None:
        floor.prime([])

    backchannels = [voice.synthesize(t) for t in BACKCHANNEL_CLIPS] if settings.backchannel else []
    if components is not None and not backchannels and hasattr(voice, "warm"):
        voice.warm()
    cancel_speech = getattr(voice, "cancel", None)
    player = Player()
    recorder: list = []
    ring = np.zeros(RING_S * INPUT_RATE, dtype=np.float32)
    written = 0
    affect_stream = None
    affect_start = None
    history: list[Turn] = []
    # Ready synthesized audio tuples: (reply_id, revision, audio, phrase)
    ready_audio = queue.Queue() if audio_handoff is None else audio_handoff(source)
    state_lock = threading.Lock()
    state: dict = {
        "reply": 0,
        "revision": 0,
        "first_audio": {},
        "endpoint": {},
        "last_voice_for_reply": {},
        "first_token": {},
        "held": None,
        "playing_since": None,
    }
    events: list[dict] = []
    timings: list[dict] = []
    started = time.perf_counter()

    def clock() -> float:
        return time.perf_counter() - started

    def record_timing(kind: str, seconds: float):
        timings.append(
            {
                "kind": kind,
                "input_t": round(written / INPUT_RATE, 3),
                "wall": round(clock(), 3),
                "seconds": round(seconds, 4),
            }
        )

    def timed(kind, fn, *args):
        began = time.perf_counter()
        value = fn(*args)
        record_timing(kind, time.perf_counter() - began)
        return value

    def span(start: float, end: float) -> np.ndarray:
        a, b = int(start * INPUT_RATE), int(end * INPUT_RATE)
        a = max(a, written - len(ring))
        return np.take(ring, np.arange(a, max(a, b)) % len(ring))

    shared_asr = SharedASR(recognizer, on_timing=record_timing, numeric_spacing=settings.asr_numeric_spacing)

    def hear_text(a: float, b: float) -> str:
        text, _ = shared_asr.recognize(a, b, span(a, b))
        return text

    def floor_decide(heard, agent_active, silence):
        prior = history[:-1] if agent_active and history else list(history)
        decision = timed("floor", floor.decide, prior, heard, agent_active, player.spoken_text(), silence)
        events.append({"t": round(written / INPUT_RATE, 3), "wall": round(clock(), 3), "type": "floor", "heard": heard, "action": decision.action})
        return decision

    def advance_affect(start):
        nonlocal affect_start, affect_stream
        if affect_start != start:
            affect_start = start
            affect_stream = settings.affect_stream(affect)
        offset = int(start * INPUT_RATE) + affect_stream.samples
        ticks = affect_stream.tick_samples
        available = (written - offset) // ticks * ticks
        if available > 0 and written - int(start * INPUT_RATE) <= len(ring):
            chunk = np.take(ring, np.arange(offset, offset + available) % len(ring))
            timed("affect", affect_stream.push, chunk)

    last_checked_voice = None

    def turn_prob_fn(start, end):
        nonlocal last_checked_voice
        if settings.floor == "model":
            return 0.0
        samples = span(start, end)
        if settings.asr_prefetch != "off" and not player.active and last_checked_voice != taker.last_voice:
            last_checked_voice = taker.last_voice
            probability = None
            if settings.asr_prefetch == "predicted":
                advance_affect(start)
                probability = timed("shift", affect_stream.change_probability)
            use = should_prefetch(settings.asr_prefetch, probability)
            submitted = use and shared_asr.prefetch(start, end, samples)
            events.append({"type": "asr_prefetch", "t": end, "wall": clock(), "change": probability, "started": submitted})
        return timed("turn", turn_end.probability, samples)

    taker = TurnTaker(
        settings,
        hear_text,
        turn_prob_fn,
        player.spoken_text,
        floor_decide if floor is not None else None,
        deadline=getattr(components, "deadline", None),
    )

    # Bounded workers for reply generation + TTS + async KV cache priming (never block capture loop)
    reply_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="inkling-reply")
    tts_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-tts")
    prime_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-prime")
    active_futures: list[concurrent.futures.Future] = []
    audio_failures = queue.SimpleQueue()

    def check_result(future):
        if not future.cancelled() and (error := future.exception()) is not None:
            audio_failures.put(error)

    def is_current(reply_id: int, revision: int) -> bool:
        with state_lock:
            return state["reply"] == reply_id and state["revision"] == revision

    def invalidate(reason: str = ""):
        with state_lock:
            state["revision"] += 1
            state["reply"] += 1
            state["held"] = None
            state.pop("turn_check", None)
        if cancel_speech is not None:
            cancel_speech()
        for fut in active_futures:
            fut.cancel()
        active_futures.clear()

    def schedule_prime(partial_user: str = ""):
        hist_snapshot = list(history)

        def _do():
            if hasattr(llm, "prime"):
                prime_reply(llm, settings, hist_snapshot, partial_user)
            if floor is not None and not partial_user:
                floor.prime(hist_snapshot)

        prime_pool.submit(_do)

    def start_reply(
        turn_audio: np.ndarray,
        start_s: float,
        end_s: float,
        prior: list[Turn],
        last_voice_key: float,
    ) -> tuple[int, int, str, str, object | None]:
        nonlocal affect_start, affect_stream
        recognition = shared_asr.recognition(start_s, end_s, turn_audio, capture=capture)
        text, words = recognition.text, list(recognition.words)
        if not text:
            return 0, 0, "", "", None
        next_state = None
        cue_suffix = ""
        style = None
        final_span = None
        aligned_units = None
        stream = affect_stream if start_s == affect_start else None
        began_cue = time.perf_counter()
        if prosody is not None:
            if settings.needs_affect_stream and affect is not None:
                stream = (stream or settings.affect_stream(affect)).complete(turn_audio)
                affect_start, affect_stream = start_s, stream
            tp, next_state = preview_prosody(prosody, turn_audio, text, words, affect_stream=stream)
            cue_suffix = settings.delivery(tp, stream, len(turn_audio))
            style = tp.style
            aligned_units = getattr(tp, "acoustic_units", None)
            if getattr(tp, "spans", None) and (settings.planner or settings.check or affect is None):
                final_span = tp.spans[-1]
        check = decide_check(
            settings, prior, text, final_span, turn_audio, stream, end_s=end_s, last_voice=last_voice_key,
        )
        if prosody is not None or check:
            record_timing("cue", time.perf_counter() - began_cue)
        decision = {} if settings.use_reasoning or settings.use_grounding else None

        with state_lock:
            state["reply"] += 1
            reply_id = state["reply"]
            revision = state["revision"]
            state["last_voice_for_reply"][reply_id] = last_voice_key
            state["turn_units"] = (reply_id, aligned_units, int(end_s * INPUT_RATE) - len(turn_audio))
            if (asr_text := recognition.trace()) is not None:
                state["turn_asr_text"] = (reply_id, asr_text)
            if decision is not None:
                state["turn_decision"] = (reply_id, decision)
            if check:
                state["turn_check"] = (reply_id, check.trace())

        user_turn = Turn("user", text, cue_suffix=cue_suffix)
        request = EndpointAudio.capture(turn_audio, text, prior) if audio_reply is not None else None

        def _run_llm():
            speech = PhraseSynthesis(
                tts_pool,
                synthesize=lambda phrase: timed("tts", synthesize_with_style, voice, phrase, style),
                publish=lambda phrase, audio: ready_audio.put((reply_id, revision, audio, phrase)),
                is_current=lambda: is_current(reply_id, revision),
                cancel=cancel_speech,
            )

            def _on_phrase(phrase: str, ready_s: float) -> bool:
                if not is_current(reply_id, revision):
                    return False
                with state_lock:
                    state["first_token"].setdefault(reply_id, ready_s)

                return speech.submit(phrase)

            try:
                if request is not None:
                    request.deliver(audio_reply, lambda: is_current(reply_id, revision), _on_phrase)
                else:
                    generate_reply(
                        llm, settings, prior + [user_turn], _on_phrase, span=final_span, check=check, decision=decision,
                        on_preview=speech.preview if settings.preview_speech and cancel_speech else None,
                    )
            finally:
                speech.finish()
            if is_current(reply_id, revision):
                ready_audio.put((reply_id, revision, None, ""))

        future = reply_pool.submit(_run_llm)
        if request is not None:
            future.add_done_callback(check_result)
        active_futures.append(future)
        return reply_id, revision, text, cue_suffix, next_state

    def release(reply_id: int, text: str, cue_suffix: str, t: float, audios: list[tuple[np.ndarray | None, str]], next_state):
        owner, asr_text = state.pop("turn_asr_text", (None, None))
        if owner == reply_id:
            events[-1]["asr_text"] = asr_text
        owner, units, start_sample = state.pop("turn_units", (None, None, None))
        if owner == reply_id and units is not None:
            events[-1]["acoustic_units"] = units
            events[-1]["audio_start_sample"] = start_sample
        owner, decision = state.pop("turn_decision", (None, None))
        if owner == reply_id:
            events[-1]["decision"] = decision
        owner, check = state.pop("turn_check", (None, None))
        if owner == reply_id:
            events[-1]["check"] = check
        if next_state is not None:
            prosody.state = next_state
        state["endpoint"][reply_id] = t
        player.start_turn()
        history.append(Turn("user", text, cue_suffix=cue_suffix))
        history.append(Turn("assistant", ""))
        for audio, phrase in audios:
            consume_reply(reply_id, audio, phrase)

    def consume_reply(reply_id: int, audio: np.ndarray | None, phrase: str):
        if audio is None:
            schedule_prime()
            return
        if settings.trim_leading_quiet and reply_id not in state["first_audio"]:
            audio = trim_leading_quiet(phrase, audio)
        state["first_audio"].setdefault(reply_id, written / INPUT_RATE)
        player.enqueue(audio, phrase)
        if history and history[-1].role == "assistant":
            history[-1] = Turn("assistant", (history[-1].text + " " + phrase).strip())
        print(f"[{written / INPUT_RATE:6.2f}s] agent: {phrase}", flush=True)

    try:
        source.start(player, recorder)
        while True:
            if not audio_failures.empty():
                raise audio_failures.get()
            try:
                frame = source.frames.get(timeout=0.05)
            except queue.Empty:
                frame = False
            if frame is None:
                break
            if frame is not False:
                position = written % len(ring)
                ring[position : position + len(frame)] = frame
                written += len(frame)
                t = written / INPUT_RATE
                if player.active and state.get("playing_since") is None:
                    state["playing_since"] = t
                if not player.active:
                    state["playing_since"] = None
                elapsed = t - state["playing_since"] if state.get("playing_since") is not None else 0.0
                vad_p = vad.feed(frame)
                # Early pre-ASR ducking when user speaks over active playback
                if player.active and taker.turn_open and taker.voiced >= settings.barge_in_s:
                    player.duck(True)
                elif not taker.turn_open:
                    player.duck(False)

                events_now = taker.step(t, vad_p, FRAME_S, player.active, elapsed)
                if capture is not None and taker.turn_open:
                    capture.advance(taker.turn_start, t, span)
                if affect is not None and taker.turn_open:
                    advance_affect(taker.turn_start)
                held = state["held"]
                if held and not held["released"] and taker.last_voice != held["key"]:
                    invalidate("user_resumed")

                for event in events_now:
                    now = clock()
                    events.append({"t": round(t, 3), "wall": round(now, 3), "type": event.kind, "heard": event.text})
                    if event.kind == "barge_in":
                        spoken = player.cut() if audio_handoff is not None else None
                        invalidate("barge_in")
                        if spoken is None:
                            spoken = player.cut()
                        if history and history[-1].role == "assistant":
                            history[-1] = Turn("assistant", (spoken + " —").strip() if spoken else "—")
                        schedule_prime()
                    elif event.kind == "overlap_ignored":
                        player.duck(False)
                    elif event.kind == "backchannel" and backchannels:
                        player.enqueue(backchannels[len(events) % len(backchannels)], "")
                    elif event.kind == "partial":
                        heard = hear_text(event.start, event.end)
                        if heard:
                            schedule_prime(partial_user=heard)
                    elif event.kind == "candidate":
                        audio_slice = span(event.start, event.end)
                        rid, rev, text, cue_suffix, next_state = start_reply(audio_slice, event.start, event.end, list(history), taker.last_voice)
                        if rid:
                            state["held"] = {
                                "id": rid,
                                "rev": rev,
                                "key": taker.last_voice,
                                "text": text,
                                "cue_suffix": cue_suffix,
                                "prosody_state": next_state,
                                "audios": [],
                                "released": False,
                            }
                    elif event.kind == "endpoint":
                        held = state["held"]
                        if (
                            held
                            and not held["released"]
                            and held["key"] == taker.last_voice
                            and is_current(held["id"], held["rev"])
                        ):
                            held["released"] = True
                            events[-1]["heard"] = held["text"]
                            events[-1]["cue_suffix"] = held["cue_suffix"]
                            release(held["id"], held["text"], held["cue_suffix"], t, held["audios"], held["prosody_state"])
                            continue
                        state["held"] = None
                        audio_slice = span(event.start, event.end)
                        rid, rev, text, cue_suffix, next_state = start_reply(audio_slice, event.start, event.end, list(history), taker.last_voice)
                        if not rid:
                            continue
                        events[-1]["heard"] = text
                        events[-1]["cue_suffix"] = cue_suffix
                        release(rid, text, cue_suffix, t, [], next_state)
                if settings.check and not taker.turn_open:
                    affect_start = affect_stream = None
                if capture is not None and not taker.turn_open:
                    capture.reset()

            while not ready_audio.empty():
                reply_id, revision, audio, phrase = ready_audio.get()
                if not is_current(reply_id, revision):
                    continue
                held = state["held"]
                if held and held["id"] == reply_id and not held["released"]:
                    held["audios"].append((audio, phrase))
                    continue
                consume_reply(reply_id, audio, phrase)

            for e in events[-3:]:
                if e.get("printed"):
                    continue
                e["printed"] = True
                if e["type"] in ("endpoint", "barge_in"):
                    print(f"[{e['t']:6.2f}s] {e['type']}: {e['heard']}", flush=True)
    finally:
        if capture is not None:
            capture.reset()
        invalidate("shutdown")
        reply_pool.shutdown(wait=audio_reply is not None, cancel_futures=True)
        tts_pool.shutdown(wait=audio_reply is not None, cancel_futures=True)
        prime_pool.shutdown(wait=False, cancel_futures=True)
        shared_asr.close()

    if not audio_failures.empty():
        raise audio_failures.get()
    endpoint_to_audio = [state["first_audio"][k] - state["endpoint"][k] for k in state["first_audio"] if k in state["endpoint"]]
    last_voice_to_audio = [
        state["first_audio"][k] - state["last_voice_for_reply"][k]
        for k in state["first_audio"]
        if k in state["last_voice_for_reply"]
    ]
    summary = {
        "events": events,
        **({"streaming_turns": capture.turns} if capture is not None else {}),
        **({"check": settings.check.identity()} if settings.check else {}),
        "timings": timings,
        "history": [t.__dict__ for t in history],
        "endpoint_to_audio_s": endpoint_to_audio,
        "last_voice_to_audio_s": last_voice_to_audio,
        "latency": {
            "endpoint_to_audio": _latency_summary(endpoint_to_audio),
            "last_voice_to_audio": _latency_summary(last_voice_to_audio),
            "asr_calls": shared_asr.calls,
            "asr_cache_hits": shared_asr.cache_hits,
            "asr_prefetches": shared_asr.prefetches,
            "asr_prefetch_hits": shared_asr.prefetch_hits,
            **({"streaming_asr": capture.counts} if capture is not None else {}),
        },
    }
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary, indent=2))
        sf.write(log_path.with_suffix(".wav"), np.concatenate(recorder) if recorder else np.zeros(1), OUTPUT_RATE)
    return summary


def wake_on_audio(source):
    from .handoff import FrameInbox, Publications

    if (
        not isinstance(source, MicSource)
        or hasattr(source, "streams")
        or not isinstance(source.frames, queue.Queue)
        or not source.frames.empty()
    ):
        raise ValueError("A fresh microphone source is required")
    source.frames = FrameInbox()
    return Publications(source.frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path)
    parser.add_argument(
        "--wake-on-audio", action=argparse.BooleanOptionalAction, default=False,
        help="Let confirmed replies with at least 900 ms of opening audio wake the microphone loop.",
    )
    parser.add_argument("--settings")
    parser.add_argument("--affect-encoder", type=Path)
    parser.add_argument("--event-head", help="Calibrated temporal cues for a matching int8 encoder")
    parser.add_argument("--word-timing", help="Use a matching tick alignment head for emphasis scores only")
    parser.add_argument("--word-focus", help="Optional word emphasis gate.json paired with the selected encoder")
    parser.add_argument("--recent-affect", action=argparse.BooleanOptionalAction,
                        help="Pool the last 1.28 seconds of encoder states for tone.")
    parser.add_argument("--join-unspoken", action=argparse.BooleanOptionalAction)
    parser.add_argument("--local-affect", action=argparse.BooleanOptionalAction)
    parser.add_argument("--segmented-affect", action=argparse.BooleanOptionalAction,
                        help="Reset the tone encoder every 3.84 seconds while retaining full-turn evidence.")
    parser.add_argument("--reply-policy", choices=REPLY_POLICIES)
    parser.add_argument("--planner-checkpoint")
    parser.add_argument("--check-baseline")
    parser.add_argument("--use-span-policy", action=argparse.BooleanOptionalAction)
    parser.add_argument("--preview-speech", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--trim-leading-quiet", action=argparse.BooleanOptionalAction,
        help="Skip up to 40 ms of quiet audio at the start of a reply. Keep acknowledgements and later pauses intact.",
    )
    parser.add_argument("--use-reasoning", action=argparse.BooleanOptionalAction)
    parser.add_argument("--use-grounding", action=argparse.BooleanOptionalAction,
                        help="Check factual requests in English sessions with full history and no tools or retrieval")
    parser.add_argument("--asr-prefetch", choices=["off", "always", "predicted"])
    parser.add_argument(
        "--asr-numeric-spacing", action=argparse.BooleanOptionalAction,
        help="Remove extra spaces in numbers only when the same ASR segment confirms the punctuation.",
    )
    parser.add_argument("--llm-url", default="http://127.0.0.1:8091")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.wake_on_audio and args.file:
        parser.error("--wake-on-audio requires microphone input")
    source = FileSource(args.file) if args.file else MicSource()
    options = json.loads(args.settings) if args.settings else {}
    if args.affect_encoder is not None:
        options["affect_encoder"] = str(args.affect_encoder)
    for name in (
        "reply_policy", "planner_checkpoint", "check_baseline", "use_span_policy", "preview_speech",
        "asr_prefetch", "asr_numeric_spacing", "use_reasoning", "use_grounding", "local_affect", "segmented_affect", "recent_affect", "trim_leading_quiet",
        "word_focus", "word_timing", "event_head", "join_unspoken",
    ):
        if (value := getattr(args, name)) is not None:
            options[name] = value
    settings = load_settings(json.dumps(options), use_prosody=True)
    handoff = {"audio_handoff": wake_on_audio} if args.wake_on_audio else {}
    summary = converse(source, settings, args.llm_url, args.log, **handoff)
    print(json.dumps(summary["latency"], indent=2))


if __name__ == "__main__":
    main()
