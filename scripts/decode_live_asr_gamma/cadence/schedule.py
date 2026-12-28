from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, SimpleQueue

RATE = 16000
PACKET = 512
PERIOD = 32 * PACKET
SPEAKING_PERIOD = 40 * PACKET
MIN_NEW = 16 * PACKET
PAUSE = 8
STOP = 19
MIN_VOICED = 4
MAX_SAMPLES = 15 * RATE


def stock_budget(samples):
    return (samples + PERIOD - RATE) // PERIOD


@dataclass(frozen=True, slots=True)
class Packet:
    end: int
    observed: int
    quiet: int
    refresh: str | None


class Schedule:
    def __init__(self):
        self.received = self.submitted = self.consumed = 0
        self.voiced = self.quiet = self.updates = self.last = 0
        self.closed = False
        self._packets = SimpleQueue()
        self.executed = []

    def _refresh(self, end):
        if not self.updates:
            return "first" if end >= RATE else None
        if self.closed or end + PACKET <= self.received:
            return None
        age = end - self.last
        if self.quiet == 0 and age >= SPEAKING_PERIOD and stock_budget(end) > self.updates:
            return "speaking"
        if self.quiet == PAUSE and self.voiced >= MIN_VOICED and age >= MIN_NEW:
            earliest = self.received + (STOP - self.quiet) * PACKET - 1
            if self.updates < stock_budget(earliest):
                return "pause"
        return None

    def observe(self, received, voiced, quiet):
        if self.closed or any(type(v) is not int for v in (received, voiced, quiet)):
            raise ValueError("Expected an open capture with integer frame counters")
        if not 0 < received <= MAX_SAMPLES or not 0 <= quiet <= STOP:
            raise ValueError("Expected a bounded fixed608 turn")
        if self.received:
            if (
                abs(received - self.received - PACKET) > 1
                or voiced != self.voiced + (quiet == 0)
                or quiet not in (0, self.quiet + 1)
            ):
                raise ValueError("Skipped or revised capture frame")
        elif quiet or voiced != 1 or not PACKET - 1 <= received <= PACKET + 4801:
            raise ValueError("Expected one onset frame and at most 300 ms of prefix")
        self.received, self.voiced, self.quiet = received, voiced, quiet
        self.closed = quiet == STOP
        while self.submitted + PACKET <= received or (self.closed and self.submitted < received):
            self.submitted = min(received, self.submitted + PACKET)
            reason = self._refresh(self.submitted)
            if reason:
                self.last = self.submitted
                self.updates += 1
            self._packets.put(Packet(self.submitted, received, quiet, reason))

    def take(self, count):
        try:
            packet = self._packets.get_nowait()
        except Empty:
            raise ValueError("Audio without a capture observation") from None
        if type(count) is not int or self.consumed + count != packet.end:
            raise ValueError("Capture and decoder packet boundaries disagree")
        self.consumed = packet.end
        return packet

    def complete(self):
        if (
            not self.closed or self.received != self.consumed or self.updates != len(self.executed)
            or self.updates > stock_budget(self.received)
        ):
            raise ValueError("Incomplete turn or too many updates")


class ScheduledStream:
    def __init__(self, stream, schedule):
        self.stream = stream
        self.schedule = schedule

    def start(self):
        self.stream.start()

    def add_audio(self, audio, sample_rate):
        if sample_rate != RATE:
            raise ValueError("Expected 16 kHz PCM")
        packet = self.schedule.take(len(audio))
        self.stream.add_audio(audio, sample_rate=sample_rate)
        if packet.refresh:
            self.stream.update_transcription()
            self.schedule.executed.append(packet)

    def stop(self):
        self.schedule.complete()
        return self.stream.stop()

    def close(self):
        self.stream.close()


class ScheduledEngine:
    def __init__(self, engine, schedule):
        self.engine = engine
        self.schedule = schedule

    def create_stream(self, *, update_interval):
        if update_interval != 1.0:
            raise ValueError("The control period changed")
        stream = self.engine.create_stream(update_interval=30.0)
        return ScheduledStream(stream, self.schedule)
