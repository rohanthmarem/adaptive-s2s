from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np

from .shared_ticks import TICK
from .spoken_reply import SpokenReply
from .tone_router import route_tone
from .turn_encoder import MAX_SAMPLES

CONTROLS = ("audio", "mix", "text", "neutral")
_MARKERS = ("<|", "|>", "<think>", "</think>", "__PHASE6_AUDIO_SLOT__")


def _digest(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def _usable(wave, text):
    return (
        isinstance(text, str)
        and text.strip()
        and not any(tag in text for tag in _MARKERS)
        and isinstance(wave, np.ndarray)
        and not np.ma.isMaskedArray(wave)
        and wave.dtype == np.float32
        and wave.ndim == 1
        and TICK <= len(wave) <= MAX_SAMPLES
        and np.isfinite(wave).all()
        and np.max(np.abs(wave)) >= 1e-5
    )


class ToneReplies:
    def __init__(
        self,
        worker,
        source,
        generator,
        render,
        vocab,
        stops,
        system,
        *,
        control="audio",
        audit=False,
    ):
        if control not in CONTROLS or (source is None and control in ("audio", "mix")):
            raise ValueError("A speech control needs a listener")
        if tuple(stops) != (248046, 248044):
            raise ValueError("Unexpected stop vocabulary")
        self.worker = worker
        self.source = source
        self.generator = generator
        self.render = render
        self.vocab = vocab
        self.special = frozenset(vocab.all_special_ids)
        self.stops = tuple(stops)
        self.system = system
        self.control = control
        self.audit = audit
        self.measurements = []
        self._generation = object()

    def invalidate(self):
        self._generation = object()

    def __call__(self, turn, current):
        return self._schedule(turn, current, None)

    def deliver_phrases(self, turn, current, submit):
        self._schedule(turn, current, submit)

    def _schedule(self, turn, current, submit):
        generation = self._generation

        def valid():
            return generation is self._generation and current()

        if valid():
            return self.worker.submit(self._reply, turn, valid, submit, perf_counter()).result()
        return None

    def _cue(self, turn, record):
        if self.control in ("text", "neutral"):
            return None if self.control == "text" else 0
        start = perf_counter()
        pcm = turn.samples
        stream, origin = self.source.take(pcm, turn.text)
        logits = stream.finish(pcm[len(pcm) // TICK * TICK :])
        if logits.shape != (1, 8):
            raise ValueError("Expected one turn of speech logits")
        route = route_tone(logits)
        record.update(tick_source=origin, encoder_finish_s=perf_counter() - start)
        if self.audit:
            record.update(speech_sha256=_digest(logits, "<f4"), code=int(route.codes[0]))
        return int(route.codes[0]) if self.control == "audio" else route.weights[0]

    def _reply(self, turn, current, submit, start):
        row = {
            "status": "revoked",
            "tick_source": "none",
            "control": self.control,
            "generated_count": 0,
            "first_token_s": None,
            "first_phrase_s": None,
            "phrases": 0,
            "limited": False,
            "incomplete": False,
        }
        tokens = []
        try:
            if not current():
                return None
            row["input_samples"] = len(turn.samples)
            if not _usable(turn.samples, turn.text):
                row["status"] = "invalid_input"
                return None
            prompt = self.render(
                system_prompt=self.system,
                history=[],
                user_text=turn.text.strip(),
                num_audio_tokens=0,
            )
            row["prompt_tokens"] = len(prompt)
            if not 1 <= len(prompt) <= 224:
                row["status"] = "invalid_input"
                return None
            if self.audit:
                row["prompt_sha256"] = _digest(prompt, "<i8")
            cue = self._cue(turn, row)
            if not current():
                return None
            with self.generator.stream(prompt, cue, self.stops, 192) as events:
                return self._consume(events, tokens, row, start, current, submit)
        except BaseException:
            row["status"] = "error"
            raise
        finally:
            if self.audit:
                row["token_sha256"] = _digest(tokens, "<i8")
            row["elapsed_s"] = perf_counter() - start
            self.measurements.append(row)

    def _consume(self, events, tokens, row, start, current, submit):
        splitter = SpokenReply()
        try:
            for event in events:
                if not current():
                    return None
                if not tokens:
                    row["first_token_s"] = perf_counter() - start
                token = int(event.token_id)
                tokens.append(token)
                row["generated_count"] = len(tokens)
                if not event.is_stop and (token in self.special or token >= 248044):
                    row["status"] = "blocked"
                    return None
                if submit is None and not event.finish_reason:
                    continue
                ids = tokens[:-1] if event.is_stop else tokens
                text = self.vocab.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                try:
                    phrases = splitter.feed(text, event.finish_reason)
                except ValueError:
                    row["status"] = "blocked"
                    return None
                row.update(limited=event.finish_reason == "length", incomplete=splitter.incomplete)
                if submit is None:
                    if not event.is_stop or not any(c.isalpha() for c in text):
                        row["status"] = "incomplete" if row["limited"] else "blocked"
                        return None
                    phrases = [text.strip()]
                for phrase in phrases:
                    if not current():
                        return None
                    ready = perf_counter() - start
                    if submit is not None and submit(phrase, ready) is False:
                        return None
                    if not row["phrases"]:
                        row["first_phrase_s"] = ready
                    row["phrases"] += 1
                if event.finish_reason:
                    if not current():
                        return None
                    row["status"] = (
                        "incomplete"
                        if row["limited"]
                        else ("candidate" if row["phrases"] else "empty")
                    )
                    return text.strip() if submit is None else None
            raise RuntimeError("Token iterator ended without a terminal decision")
        finally:
            splitter.cancel()
