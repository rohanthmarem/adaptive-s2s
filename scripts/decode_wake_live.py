from __future__ import annotations

import difflib
import inspect
import queue
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from threading import Event
from time import perf_counter_ns
from types import CodeType, FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from decode_wake_queue import wake_on_audio
from spoken_reasoning import git_file

from inkling_duplex import live
from inkling_duplex.engine import Settings

REVISION = "08bdda1d895c1e8f2a19a619192aa4b1dd58e639"
TARGET = "src/inkling_duplex/live.py"
CHANGES = (
    (
        "    components: LiveComponents | None = None,\n",
        "    components: LiveComponents | None = None,\n    *,\n    audio_handoff=None,\n",
    ),
    (
        "    ready_audio: queue.Queue = queue.Queue()",
        "    ready_audio = queue.Queue() if audio_handoff is None else audio_handoff(source)",
    ),
    (
        '                        invalidate("barge_in")\n                        spoken = player.cut()',
        (
            "                        spoken = player.cut() if audio_handoff is not None else None\n"
            '                        invalidate("barge_in")\n'
            "                        if spoken is None:\n"
            "                            spoken = player.cut()"
        ),
    ),
)


def proposed(text, *, inverse=False):
    for old, new in CHANGES:
        before, after = (new, old) if inverse else (old, new)
        if text.count(before) != 1:
            raise ValueError("Live conversation boundary changed")
        text = text.replace(before, after)
    return text


@cache
def baseline():
    source = proposed(inspect.getsource(live.converse), inverse=True)
    compiled = compile(source, "<offline audio handoff>", "exec")
    (code,) = (c for c in compiled.co_consts if isinstance(c, CodeType))
    if code.co_name != "converse" or code.co_kwonlyargcount:
        raise ValueError("Unexpected conversation function")
    return FunctionType(code, vars(live), code.co_name, live.converse.__defaults__)


def diff():
    original = git_file(REVISION, TARGET).decode()
    revised = proposed(original)
    installed = inspect.getsource(live.converse)
    if proposed(installed, inverse=True) not in original or installed not in revised:
        raise ValueError("Proposed patch differs from replay")
    return "".join(
        difflib.unified_diff(original.splitlines(True), revised.splitlines(True), f"a/{TARGET}", f"b/{TARGET}")
    )


class Stream:
    def __init__(self, *, callback, blocksize, **kwargs):
        self.callback = callback
        self.size = blocksize

    def start(self):
        pass


class Source(live.MicSource):
    def __init__(self, frames):
        self.frames = frames
        self.connected = Event()
        self.input = np.zeros((live.VAD_FRAME, 1), dtype=np.float32)
        self.output = np.empty((int(live.FRAME_S * live.OUTPUT_RATE), 1), dtype=np.float32)

    def start(self, player, recorder):
        with patch.dict(sys.modules, sounddevice=SimpleNamespace(InputStream=Stream, OutputStream=Stream)):
            super().start(player, recorder)
        self.mic, self.speaker = self.streams
        if (self.mic.size, self.speaker.size) != (len(self.input), len(self.output)):
            raise ValueError("Unrecognized live callback periods")
        self.connected.set()

    def feed(self, level=0.0):
        self.input.fill(level)
        self.mic.callback(self.input, len(self.input), None, None)

    def pull(self, size):
        out = self.output[:size]
        self.speaker.callback(out, size, None, None)
        return out[:, 0]


class RecordedVoice:
    def __init__(self, clips):
        self.clips = iter(clips)
        self.cancelling = Event()
        self.proceed = Event()
        self.proceed.set()

    def synthesize(self, text):
        expected, pcm = next(self.clips)
        if text != expected:
            raise ValueError("Unmatched phrase in recorded voice")
        return pcm

    def cancel(self):
        self.cancelling.set()
        if not self.proceed.wait(1):
            raise TimeoutError("Cancel was not released")


class Delayed:
    def __init__(self, target):
        self.private = queue.Queue()
        self.put = self.private.put
        self.empty = target.empty
        self.get = target.get


class Session:
    def __init__(self, pieces, clips, *, wake, patience=0.0, recognition="Please change the time."):
        self.wake = wake
        self.offline_candidate = wake
        self.voice = RecordedVoice(clips)
        self.source = Source(queue.Queue())
        self.ready = queue.Queue()
        self.delay = Delayed(self.ready)
        self.player = live.Player()
        self.enqueued = Event()
        self.timestamps = []
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="offline-owner")
        self.packets = []
        self.expected = clips
        self.settings = Settings(
            min_voiced_s=0.032,
            end_silence_s=0.016,
            statement_silence_s=patience,
            turn_check_every_s=0.001,
            barge_in_s=0.032,
        )
        self.components = live.LiveComponents(
            SimpleNamespace(transcribe=lambda audio: recognition),
            SimpleNamespace(feed=lambda frame: float(frame[0])),
            SimpleNamespace(probability=lambda audio: 1.0),
            self.voice,
            SimpleNamespace(stream=lambda prompt, stats: iter(pieces)),
        )

    def _owner(self):
        enqueue = self.player.enqueue

        def publish(pcm, text):
            enqueue(pcm, text)
            self.timestamps.append(perf_counter_ns())
            self.enqueued.set()

        self.player.enqueue = publish

        def handoff(source):
            self.ready = wake_on_audio(source)
            self.delay = Delayed(self.ready)
            return self.delay

        fn = live.converse if self.offline_candidate else baseline()
        context = vars(live) | {
            "queue": SimpleNamespace(Queue=lambda: self.delay, Empty=queue.Empty),
            "print": lambda *args, **kwargs: None,
            "Player": lambda: self.player,
        }
        run = FunctionType(fn.__code__, context, fn.__name__, fn.__defaults__, fn.__closure__)
        run.__kwdefaults__ = fn.__kwdefaults__
        options = {"audio_handoff": handoff} if self.wake else {}
        return run(self.source, self.settings, "", components=self.components, **options)

    def __enter__(self):
        self.result = self.pool.submit(self._owner)
        try:
            if not self.source.connected.wait(1):
                raise TimeoutError("Live source did not connect")
            self.source.feed(1.0)
            self.source.feed()
            self.packets = [self.delay.private.get(timeout=1) for _ in range(len(self.expected) + 1)]
            for (phrase, pcm), (_, _, actual, text) in zip(self.expected, self.packets[:-1], strict=True):
                if text != phrase or actual is not pcm:
                    raise ValueError("Live synthesis changed the recording")
            if self.packets[-1][2:] != (None, ""):
                raise ValueError("Missing synthesis completion")
            return self
        except BaseException:
            self.close()
            raise

    def release(self, index, *, end=True):
        self.ready.put(self.packets[index])
        if end and index == len(self.expected) - 1:
            self.ready.put(self.packets[-1])

    def close(self):
        self.voice.proceed.set()
        self.source.frames.put(None)
        self.pool.shutdown(wait=False)
        return self.result.result(timeout=2)

    def __exit__(self, kind, value, tb):
        self.close()


if __name__ == "__main__":
    sys.stdout.write(diff())
