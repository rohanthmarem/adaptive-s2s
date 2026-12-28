from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns, process_time_ns

import numpy as np

from adaptive_s2s.config import DEFAULT_POLICY
from adaptive_s2s.textutil import tokens
from adaptive_s2s.tts import SENTENCE_GAP
from adaptive_s2s.types import VoiceControls
from inkling_duplex.live import Player
from inkling_duplex.phrases import AMBIGUOUS_END
from inkling_duplex.speech import PhraseSynthesis
from inkling_duplex.synthesis_head import SILENT_PEAK, eligible_opening, trim_leading_quiet

from .protocol import CONDITIONS, RATE


def parts(text):
    return tuple(s for s in SENTENCE_GAP.split(text.strip()) if tokens(s))


def eligible(text, route):
    if route not in CONDITIONS["route"]:
        return False
    sentences = parts(text)
    if len(sentences) != CONDITIONS["calls"]:
        return False
    first, second = sentences
    return (
        len(first.split()) >= CONDITIONS["first_words_min"]
        and not AMBIGUOUS_END.search(first)
        and eligible_opening(first)
        and len(second) <= CONDITIONS["second_ascii_chars_max"]
        and all(re.fullmatch(CONDITIONS["sentence_fullmatch"], s) for s in sentences)
        and first + " " + second == text
    )


def gap(voice):
    controls = VoiceControls(voice=voice.voice, speed=voice.speed)
    return np.zeros(round(RATE * DEFAULT_POLICY.base_pause_ms * controls.pause_scale / 1000), dtype=np.float32)


def valid(pcm):
    return (
        isinstance(pcm, np.ndarray) and pcm.dtype == np.float32 and pcm.ndim == 1
        and pcm.size > 0 and bool(np.isfinite(pcm).all())
    )


@dataclass(frozen=True)
class Packet:
    sequence: int
    text: str
    audio: np.ndarray


@dataclass(frozen=True)
class Emission:
    wall: int
    cpu: int
    packet: Packet


class Owner:
    def __init__(self, key):
        self.key = key
        self.lock = Lock()
        self.player = Player()
        self.player.start_turn()
        self.held = []
        self.sent = []
        self.allowed = None
        self.failed = False
        self.done = False

    def active(self, key):
        with self.lock:
            return self.key == key and not self.failed and not self.done

    def authorize(self, key, *, confirmed=True, endpoint=True, floor=True, mic_pending=False):
        with self.lock:
            if self.key != key or self.failed or not (confirmed and endpoint and floor) or mic_pending:
                return False
            if self.allowed is None:
                self.allowed = perf_counter_ns()
                self._publish(self.held)
                self.held.clear()
            return True

    def _publish(self, packets):
        for packet in packets:
            self.player.enqueue(packet.audio, packet.text)
        wall, cpu = perf_counter_ns(), process_time_ns()
        self.sent.extend(Emission(wall, cpu, packet) for packet in packets)

    def offer(self, key, *packets):
        with self.lock:
            if key != self.key or self.failed or self.done:
                return False
            start = len(self.held) + len(self.sent)
            for seq, packet in enumerate(packets, start):
                if seq != packet.sequence or not valid(packet.audio):
                    raise ValueError("Invalid audio packet")
            if self.allowed is None:
                self.held.extend(packets)
            else:
                self._publish(packets)
            return True

    def complete(self, key):
        with self.lock:
            if self.key == key and not self.failed:
                self.done = True

    def invalidate(self, key, *, failed=False):
        with self.lock:
            if self.key != key:
                return None
            self.key = None
            self.failed = failed
            self.held.clear()
            return self.player.cut()

    def pull(self, key, count):
        with self.lock:
            if self.key != key or self.allowed is None or self.failed:
                return np.zeros(count, dtype=np.float32)
            return self.player.pull(count)


class Delivery:
    def __init__(self, voice, pool, arm, phrase, style, trim, owner, route="confirmed_direct"):
        self.voice = voice
        self.phrase = phrase
        self.arm = arm
        self.style = style
        self.trim = trim
        self.owner = owner
        self.key = owner.key
        self.route = route
        self.early = False
        self.opened = False
        self.submitted = False
        self.dispatched = PhraseSynthesis(pool, self.render, self.publish, self.current, voice.cancel)

    def current(self):
        return self.owner.active(self.key)

    def opening(self, pcm):
        return trim_leading_quiet(self.phrase, pcm) if self.trim else pcm

    def cancel(self):
        spoken = self.owner.invalidate(self.key)
        if spoken is not None:
            self.voice.cancel()
        return spoken

    def render(self, text):
        if self.arm == "A" or not self.submitted or text != self.phrase or not eligible(text, self.route):
            return self.voice.synthesize(text, style=self.style)
        first, second = parts(text)
        prefix = self.voice.synthesize(first, style=self.style)
        if not self.current():
            return None
        if not valid(prefix):
            raise ValueError("Missing prefix")
        pause = gap(self.voice)
        self.opened = bool(np.max(np.abs(prefix)) >= SILENT_PEAK)
        head = self.opening(prefix) if self.opened else prefix
        if self.opened and len(head) >= CONDITIONS["first_post_trim_samples_min"]:
            self.early = self.owner.offer(self.key, Packet(0, first, head), Packet(1, "", pause))
        if not self.current():
            return None
        suffix = self.voice.synthesize(second, style=self.style)
        if not self.current():
            return None
        if not valid(suffix):
            raise ValueError("Missing suffix")
        return suffix if self.early else np.concatenate((head, pause, suffix))

    def publish(self, text, pcm):
        if text != self.phrase:
            raise ValueError("Revised phrase")
        if self.early:
            packet = Packet(2, parts(text)[1], pcm)
        else:
            packet = Packet(0, text, pcm if self.opened else self.opening(pcm))
        self.owner.offer(self.key, packet)

    def run(self):
        try:
            self.submitted = True
            if self.dispatched.submit(self.phrase):
                self.dispatched.finish()
            self.owner.complete(self.key)
        except BaseException:
            self.owner.invalidate(self.key, failed=True)
            raise
        finally:
            self.dispatched = None
