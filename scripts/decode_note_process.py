from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from adaptive_s2s.note_asr import NoteASR
from adaptive_s2s.types import Transcript, Word

MIN_SAMPLES = 600 * 16000
WORKER = Path(__file__).resolve()


def recognize(model: str, compute_type: str, samples: int):
    if samples < MIN_SAMPLES:
        raise ValueError("Short notes use the local recognizer")
    audio = np.empty(samples, dtype="<f4")
    if sys.stdin.buffer.readinto(memoryview(audio).cast("B")) != audio.nbytes or sys.stdin.buffer.read(1):
        raise ValueError("Incorrect PCM length")
    result = NoteASR(model, device="cpu", compute_type=compute_type).transcribe(audio)
    words = [[w.text, w.start, w.end, w.prob] for w in result.words]
    print(json.dumps([result.text, words], allow_nan=False, ensure_ascii=True, separators=(",", ":")))


def exchange(command, pcm: memoryview) -> bytes:
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            with child.stdin as stream:
                stream.write(pcm)
            data = child.stdout.read()
        except BaseException:
            child.kill()
            raise
        if status := child.wait():
            raise subprocess.CalledProcessError(status, command)
        return data


class ProcessNoteASR(NoteASR):
    def transcribe(self, audio16k: np.ndarray) -> Transcript:
        if self.device != "cpu":
            raise ValueError("Isolated recognition is CPU-only")
        audio = np.ascontiguousarray(audio16k, dtype="<f4")
        if audio.ndim != 1:
            raise ValueError("Expected mono audio")
        if audio.size < MIN_SAMPLES:
            return super().transcribe(audio)
        self._model = None
        result = exchange(
            [
                sys.executable,
                "-B",
                str(WORKER),
                self.model_name,
                self.compute_type,
                str(audio.size),
            ],
            memoryview(audio).cast("B"),
        )
        text, words = json.loads(result)
        return Transcript(text, [Word(*row) for row in words], model=self.model_name)


if __name__ == "__main__":
    model, compute_type, count = sys.argv[1:]
    recognize(model, compute_type, int(count))
