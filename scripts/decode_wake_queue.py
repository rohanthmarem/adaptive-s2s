from __future__ import annotations

from collections import deque
from queue import Empty, Queue
from threading import Condition

from inkling_duplex.live import MicSource
from inkling_duplex.speech import OUTPUT_RATE

MIN_SAMPLES = 900 * OUTPUT_RATE // 1000


class FrameInbox:
    def __init__(self):
        self.changed = Condition()
        self.pending = deque()
        self.signaled = False

    def put(self, frame):
        with self.changed:
            self.pending.append(frame)
            self.changed.notify()

    def get(self, timeout):
        with self.changed:
            if not self.changed.wait_for(lambda: self.pending or self.signaled, timeout):
                raise Empty
            self.signaled = False
            return self.pending.popleft() if self.pending else False


class Publications:
    def __init__(self, frames: FrameInbox, *, wake=True):
        self.frames = frames
        self.wake = wake
        self.latest = None
        self.long = False
        self.pending = deque()

    def put(self, item):
        reply, revision, audio, _ = item
        with self.frames.changed:
            self.pending.append(item)
            if not self.wake or audio is None:
                return
            key = (revision, reply)
            if self.latest is None or key > self.latest:
                self.latest = key
                self.long = len(audio) >= MIN_SAMPLES
            if key == self.latest and self.long:
                self.frames.signaled = True
                self.frames.changed.notify()

    def empty(self):
        with self.frames.changed:
            return bool(self.frames.pending) or not self.pending

    def get(self):
        with self.frames.changed:
            item = self.pending.popleft()
            if not self.pending:
                self.frames.signaled = False
            return item


def wake_on_audio(source):
    if (
        not isinstance(source, MicSource)
        or hasattr(source, "streams")
        or not isinstance(source.frames, Queue)
        or not source.frames.empty()
    ):
        raise ValueError("A fresh microphone source is required")
    source.frames = FrameInbox()
    return Publications(source.frames)
