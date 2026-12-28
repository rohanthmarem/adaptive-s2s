from __future__ import annotations

from .handoff import FrameInbox, Publications


class ContinuationPublications(Publications):
    def __init__(self, frames: FrameInbox, *, wake=True):
        super().__init__(frames, wake=wake)
        self._claimed = None
        self._ended = None

    def put(self, item):
        reply, revision, audio, _ = item
        key = revision, reply
        with self.frames.changed:
            super().put(item)
            if audio is None:
                if self._ended is None or key > self._ended:
                    self._ended = key
            elif (self.wake and not self.long and self.latest == self._claimed == key
                  and (self._ended is None or key > self._ended) and len(audio)):
                self.frames.signaled = True
                self.frames.changed.notify()

    def get(self):
        with self.frames.changed:
            item = super().get()
            reply, revision, audio, _ = item
            if audio is not None and len(audio) and self.latest == (revision, reply):
                self._claimed = self.latest
            return item


def wake_continuations(source) -> ContinuationPublications:
    from .live import wake_on_audio

    return ContinuationPublications(wake_on_audio(source).frames)
