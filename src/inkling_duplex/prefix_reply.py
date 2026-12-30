from __future__ import annotations

import hashlib
import re
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from . import reasoning_softprefix as p97
from .tone_reply import ToneReplies, _digest, _usable
from .turn_encoder import MAX_SAMPLES


STOPS = (p97.STOP, p97.PAD)
LIMIT = 40
RESERVED = re.compile(
    r"<\||\|>|__PHASE6_AUDIO_SLOT__|[<\[]\s*/?\s*(?:audio|speech|think(?:ing)?)(?:\b|_)", re.I
)


class AuditMismatch(ValueError):
    def __init__(self, message, **metrics):
        super().__init__(message)
        self.details = {"check": message, **metrics}


class JointInput:
    def __init__(self, listener):
        self.listener = listener
        self.backend = self.active = self.ready = None

    def attach(self, backend):
        if self.backend is not None:
            raise RuntimeError("Recognizer already attached")
        self.backend = backend
        return self

    def begin(self):
        if self.backend is None or self.active is not None:
            raise RuntimeError("Expected an idle attached recognizer")
        self.ready = None
        self.active = _Capture(self)
        return self.active

    def close(self):
        self.ready = None
        if self.active is not None:
            self.active.cancel()
        if self.backend is not None:
            backend, self.backend = self.backend, None
            backend.close()

    def take(self, turn, row, *, audit=False):
        ready, self.ready = self.ready, None
        if ready is None:
            raise ValueError("No unconsumed joint turn")
        pcm_sha, text, slots, timing = ready
        if (
            turn.previous is not None or not _usable(turn.samples, turn.text)
            or RESERVED.search(turn.text) or turn.text != text
            or _digest(turn.samples, "<f4") != pcm_sha
        ):
            raise ValueError("Recognizer, audio and turn do not match")
        row.update(timing, input_pcm_sha256=pcm_sha, input_samples=len(turn.samples),
                   asr_sha256=hashlib.sha256(text.encode()).hexdigest())
        if slots is not None:
            row["slots_sha256"] = _digest(slots.values.numpy(), "<f4")
            if audit:
                replay = p97.Utterance(self.listener)
                for i in range(0, len(turn.samples), 1603):
                    replay.push(turn.samples[i:i + 1603])
                if not torch.equal(replay.finish().values, slots.values):
                    raise AuditMismatch("Listener reset or chunking changed the prefix")
                row["listener_reset_equal"] = True
        return slots


class _Capture:
    def __init__(self, source):
        self.source = source
        self.audio = p97.Utterance(source.listener) if source.listener is not None else None
        self.asr = source.backend.begin()
        self.digest = hashlib.sha256()
        self.samples = 0
        self.emitted = []
        self.asr_s = self.listener_s = 0.0

    def _check(self):
        if self.source.active is not self:
            raise RuntimeError("Inactive recognition")

    def push(self, pcm):
        self._check()
        try:
            if (not isinstance(pcm, np.ndarray) or np.ma.isMaskedArray(pcm) or pcm.ndim != 1
                    or pcm.dtype != np.float32 or not len(pcm) or not np.isfinite(pcm).all()
                    or self.samples + len(pcm) > MAX_SAMPLES):
                raise ValueError("Expected finite mono 16 kHz PCM")
            self.samples += len(pcm)
            self.digest.update(np.ascontiguousarray(pcm, dtype="<f4"))
            start = perf_counter()
            self.asr.push(pcm.copy())
            self.asr_s += perf_counter() - start
            if self.audio is not None:
                start = perf_counter()
                group = self.audio.push(pcm)
                if group is not None:
                    self.emitted.append(group.values)
                self.listener_s += perf_counter() - start
        except BaseException:
            self.cancel()
            raise

    def finish(self):
        self._check()
        try:
            start = perf_counter()
            final = self.asr.finish()
            timing = dict(asr_push_s=self.asr_s, asr_finish_s=perf_counter() - start,
                          listener_push_s=self.listener_s, listener_finish_s=0.0)
            if final.status != "ok" or not final.speech or not final.speech.text.strip():
                return final
            ticks, tail = divmod(self.samples, p97.SAMPLES)
            if not ticks:
                raise ValueError("No complete 80 ms tick")
            slots = None
            if self.audio is not None:
                start = perf_counter()
                slots = self.audio.finish()
                complete, remainder = divmod(ticks, p97.STRIDE)
                if (
                    (self.audio.tick_count, self.audio.tail_samples) != (ticks, tail)
                    or slots.size(0) != 1 or slots.size(1) != complete + bool(remainder)
                    or slots.counts().item() != slots.size(1)
                    or (complete and not torch.equal(
                        torch.cat(self.emitted, dim=1), slots.values[:, :complete]
                    ))
                ):
                    raise ValueError("Partial, lost or revised speech slots")
                timing.update(ticks=ticks, ignored_tail_samples=tail, final_group_ticks=remainder or p97.STRIDE,
                              listener_finish_s=perf_counter() - start)
            self.source.ready = self.digest.hexdigest(), final.speech.text, slots, timing
            return final
        except BaseException:
            self.cancel()
            raise
        finally:
            self.source.active = None

    def cancel(self):
        if self.source.active is self:
            self.source.active = self.source.ready = None
            self.asr.cancel()


class Decision(NamedTuple):
    token_id: int
    is_stop: bool
    finish_reason: str | None


def decisions(ids):
    if (not 1 <= len(ids) <= LIMIT or any(t in STOPS for t in ids[:-1])
            or any(type(t) is not int or not 0 <= t < 248320 for t in ids)):
        raise ValueError("Expected original token IDs up to the first stop")
    for i, token in enumerate(ids, start=1):
        stop = token in STOPS
        yield Decision(token, stop, "stop" if stop else "length" if i == LIMIT else None)


class PrefixReplies(ToneReplies):
    def __init__(self, worker, source, generator, vocab, system, *, control, audit):
        if control not in ("audio", "text") or (control == "audio") != (source.listener is not None):
            raise ValueError("A listener belongs only to the audio control")
        super().__init__(worker, source, generator, p97.render, vocab, STOPS, system,
                         control=control, audit=audit)

    def _reply(self, turn, current, submit, start):
        row = dict(status="revoked", control=self.control, limited=False, incomplete=False,
                   phrases=0, first_phrase_s=None, generated_count=0)
        try:
            if not current() or submit is not None:
                return None
            slots = self.source.take(turn, row, audit=self.audit)
            count = 0 if slots is None else slots.size(1) + 1
            prompt = self.render(self.vocab, self.system, [], turn.text, count)
            row.update(prompt_tokens=len(prompt), prompt_sha256=_digest(prompt, "<i8"),
                       audio_tokens=count, tick_source="stream" if count else "none")
            if not current():
                return None
            before = None
            if self.audit and count:
                words = self.render(self.vocab, self.system, [], turn.text, 0)
                before = self.generator.generate(words, None, self.special)
            began = perf_counter()
            result = self.generator.generate(prompt, slots, self.special, audit=self.audit)
            ids = result.token_ids
            row.update(result.metrics, generated_count=len(ids), token_sha256=_digest(ids, "<i8"),
                       stop_id=ids[-1] if ids[-1] in STOPS else None)
            if self.audit:
                if before is not None:
                    after = self.generator.generate(words, None, self.special)
                    if before.token_ids != after.token_ids:
                        raise AuditMismatch("Speech state contaminated the text bypass")
                    row["text_reset_equal"] = True
                repeated = self.generator.generate(prompt, slots, self.special)
                if repeated.token_ids != ids:
                    raise AuditMismatch("New cache changed original greedy IDs")
                row["decoder_reset_equal"] = True
            approval = perf_counter()
            value = self._consume(decisions(ids), [], row, start, current, None)
            row.update(approval_s=perf_counter() - approval,
                       first_token_s=began - start + result.metrics["decoder_first_s"])
            if value is None:
                return None
            if RESERVED.search(value) or row["limited"] or row["incomplete"] or not current():
                row.update(status="blocked", phrases=0)
                return None
            row["approved_sha256"] = hashlib.sha256(value.encode()).hexdigest()
            return value
        except BaseException as error:
            row["status"] = "error"
            if isinstance(error, AuditMismatch):
                row["audit_failure"] = error.details
            raise
        finally:
            row["elapsed_s"] = perf_counter() - start
            self.measurements.append(row)
