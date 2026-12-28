from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import perf_counter_ns

import numpy as np

from inkling_duplex.endpoint_audio import AudioReply, EndpointAudio
from inkling_duplex.interruption import ClipKey
from inkling_duplex.live import Player
from scripts.synthesis_first_audio_v3.publication import Delivery, valid


class Speaker:
    def __init__(self, voice, pool: ThreadPoolExecutor, *, early=False):
        self.voice = voice
        self.pool = pool
        self.early = early
        self._change = Lock()
        self._output = Lock()
        self._turn = None

    def start(self, key: ClipKey, *, style=None, trim=False) -> Turn:
        if not isinstance(key, ClipKey) or key.phrase or key.sequence:
            raise ValueError("One whole reply per speaker turn")
        with self._change:
            previous = self._turn
            if previous is not None:
                last = previous.key
                if key == last or key.revision < last.revision or key.reply < last.reply:
                    raise ValueError("Stale or reused reply identity")
                previous._retire()
            turn = Turn(self, key, style, trim)
            with self._output:
                self._turn = turn
            return turn

    def transfer(self, output: np.ndarray) -> int:
        if output.ndim != 1 or output.dtype != np.float32 or not output.size or not output.flags.writeable:
            raise ValueError("Expected a writable mono float32 speaker buffer")
        with self._output:
            turn = self._turn
            if turn is None or turn.revoked or not turn.allowed:
                output.fill(0)
                return 0
            count = min(len(output), turn.queued - turn.handed)
            if count < len(output) and not turn.final_packet and (turn.handed or count):
                turn.stalls += 1
            try:
                output[:] = turn.player.pull(len(output))
            except BaseException as exc:
                turn.allowed = False
                turn.failed = True
                failure = exc
            else:
                turn.handed += count
                turn.completed = len(turn.player.played)
                return count
        turn.cancel()
        raise failure


class Turn:
    def __init__(self, speaker, key, style, trim):
        self.speaker = speaker
        self.key = key
        self.style = style
        self.trim = trim
        self.player = Player()
        self.player.start_turn()
        self.ready = Event()
        self.epoch = 0
        self.allowed = self.submitted = self.revoked = False
        self.done = self.failed = self.early = self.final_packet = False
        self.queued = self.handed = self.stalls = self.sequence = self.completed = 0
        self.first_ready_ns = self.final_ready_ns = None

    def _owned(self):
        return self.speaker._turn is self and not self.revoked and not self.failed

    def active(self, key):
        with self.speaker._output:
            return self._owned() and self.key == key and not self.done

    def hold(self):
        with self.speaker._output:
            if not self._owned():
                return None
            self.epoch += 1
            self.allowed = False
            return self.epoch

    def authorize(self, epoch=0):
        with self.speaker._output:
            if not self._owned() or epoch != self.epoch:
                return False
            self.allowed = True
            return True

    def offer(self, key, *packets):
        if not packets or any(not valid(p.audio) for p in packets):
            raise ValueError("Invalid synthesized packet")
        with self.speaker._output:
            if not self._owned() or key != self.key or self.done:
                return False
            if self.final_packet or any(p.sequence != i for i, p in enumerate(packets, self.sequence)):
                raise ValueError("Stale or unordered speech packet")
            if len(packets) == 2 and not self.sequence and packets[0].text and not packets[1].text:
                self.early = True
            elif len(packets) == 1 and packets[0].text:
                self.final_packet = True
            else:
                raise ValueError("Unexpected sentence and pause structure")
            for p in packets:
                self.player.enqueue(p.audio, p.text)
                self.queued += len(p.audio)
            self.sequence += len(packets)
            now = perf_counter_ns()
            if self.first_ready_ns is None:
                self.first_ready_ns = now
                self.ready.set()
            if self.final_packet:
                self.final_ready_ns = now
            return True

    def complete(self, key):
        with self.speaker._output:
            if self._owned() and self.key == key:
                if not self.final_packet:
                    raise ValueError("Missing final speech packet")
                self.done = True

    def _retire(self, *, failed=False):
        with self.speaker._output:
            if self.speaker._turn is not self or self.revoked:
                return None
            self.revoked = True
            self.allowed = False
            self.failed = self.failed or failed
            stop = self.submitted and not self.done and not failed
            spoken = " ".join(text for text, _, _ in self.player.played[:self.completed] if text)
            self.player.cut()
        if stop:
            self.speaker.voice.cancel()
        return spoken

    def invalidate(self, key, *, failed=False):
        if key != self.key:
            return None
        with self.speaker._change:
            return self._retire(failed=failed)

    def cancel(self):
        return self.invalidate(self.key)

    def confirm(self, text, ready_s=0.0):
        with self.speaker._output:
            if not self._owned():
                return False
            if self.submitted or self.done:
                raise RuntimeError("Reply already submitted")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Expected validated speech text")
            self.submitted = True
        delivery = Delivery(
            self.speaker.voice, self.speaker.pool, "B" if self.speaker.early else "A",
            text, self.style, self.trim, self, route="confirmed_endpoint_audio",
        )
        delivery.run()
        return self.done

    def deliver(self, request: EndpointAudio, reply: AudioReply):
        try:
            request.deliver(reply, lambda: self.active(self.key), self.confirm)
        except BaseException:
            self.invalidate(self.key, failed=True)
            raise
        with self.speaker._output:
            if self._owned() and not self.submitted:
                self.done = True
