from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from build_synthesis_stream import FEATURES, OUT, SOURCE, SOURCE_WAVE
from spoken_reasoning import GRAPH, KERNELS, VOICES, digest


RATE = 24000
FRAME = 300
FRAMES_PER_SECOND = RATE // FRAME
PAD = 20


@dataclass(frozen=True)
class Window:
    first: int
    fraction: float
    guard: int
    blend: int
    full_tail: bool = False

    def cut(self, frames, durations, tokens, space):
        lower = int(durations[0]) * 2 + self.first
        target = max(lower, round(frames * self.fraction))
        if target + 2 * self.guard + self.blend >= frames:
            return None
        ends = np.cumsum(durations) * 2
        gaps = ends[(tokens == space) & (ends >= target - 4) & (ends <= target + 9)]
        return int(gaps[0]) if gaps.size else target


WINDOWS = {
    "full": None,
    "quick": Window(30, 0.27, 9, 4),
    "context": Window(46, 0.36, 14, 5),
    "restore": Window(40, 0.34, 12, 4, True),
}


def overlap(first, second, start, cut, blend):
    length = blend * FRAME
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, length, dtype=np.float32))
    left, right = cut * FRAME, (cut - start) * FRAME
    mixed = first[left:left + length] * (1 - fade) + second[right:right + length] * fade
    return np.concatenate((first[:left], mixed, second[right + length:]))


class WindowSession:
    def __init__(self, utterance, vocoder):
        self.utterance = utterance
        self.vocoder = vocoder
        self._model_path = utterance._model_path
        self.space = -1
        self.reset("full", None)

    def reset(self, mode, on_audio):
        self.window = WINDOWS[mode]
        self.on_audio = on_audio
        self.events = []

    def get_inputs(self):
        return self.utterance.get_inputs()

    def get_outputs(self):
        return self.vocoder.get_outputs()

    def get_modelmeta(self):
        return self.utterance.get_modelmeta()

    def run(self, output_names, inputs, run_options=None):
        from adaptive_s2s.tts import _active_run
        from kokoro_onnx.trim import trim

        options = run_options or _active_run.get()
        started = perf_counter()
        states, source, durations = self.utterance.run(None, inputs, options)
        frames = states.shape[-1]
        tokens = inputs["tokens"].reshape(-1)
        if (
            frames != 2 * durations.sum()
            or source.shape != (1, frames * FRAME + PAD)
            or durations.shape != tokens.shape
        ):
            raise ValueError(f"Unexpected Kokoro dimensions {states.shape}, {source.shape}, {durations.shape}")
        event = dict(
            durations=durations.tolist(), tokens=tokens.tolist(), speed=inputs["speed"].item(),
            frames=frames, pre_ms=1000 * (perf_counter() - started),
        )

        def synthesize(begin, end):
            feed = {
                "style": inputs["style"],
                FEATURES: states[..., begin:end],
                SOURCE_WAVE: source[:, begin * FRAME:end * FRAME + PAD],
            }
            audio, = self.vocoder.run(None, feed, options)
            if audio.shape != ((end - begin) * FRAME,):
                raise ValueError(f"Unexpected generator length {audio.shape} for {end - begin} frames")
            return audio

        settings = self.window
        split = None if self.events or not settings else settings.cut(frames, durations, tokens, self.space)
        if split is None:
            audio = synthesize(0, frames)
        else:
            end = split + settings.blend + settings.guard
            start = 0 if settings.full_tail else split - settings.guard
            first = synthesize(0, end)
            _, (head, _) = trim(first)
            keep = first[head:split * FRAME]
            event.update(split=split, end=end, start=start, lead_head=int(head), lead_samples=len(keep))
            if len(keep) >= RATE // 6 and np.max(abs(keep)) >= 0.01 and self.on_audio:
                self.on_audio(keep)
            event.update(lead_ms=1000 * (perf_counter() - started))
            second = synthesize(start, frames)
            audio = overlap(first, second, start, split, settings.blend)
        _, (trim_head, trim_end) = trim(audio)
        event.update(trim_head=int(trim_head), trim_end=int(trim_end), total_ms=1000 * (perf_counter() - started))
        self.events.append(event)
        return [audio]


def load_stages(threads=1, directory=OUT / "bundle"):
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    from inkling_duplex.speech import KokoroOnnxVoice

    manifest = json.loads((directory / "manifest.json").read_text())
    library = SOURCE / "synthesis.dylib"
    voice = KokoroOnnxVoice(cpu_bundle=SOURCE, cpu_threads=threads)
    if (
        manifest["input_sha256"] != GRAPH or digest(library) != KERNELS
        or digest(voice.tts.voices_path) != VOICES
        or any(digest(directory / name) != manifest["files"][name] for name in ("utterance.onnx", "vocoder.onnx"))
    ):
        raise ValueError("Unexpected speech model, voices or runtime kernels")

    def session(name):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.register_custom_ops_library(str(library))
        return ort.InferenceSession(str(directory / name), options, providers=["CPUExecutionProvider"])

    stages = WindowSession(session("utterance.onnx"), session("vocoder.onnx"))
    model = Kokoro.from_session(stages, str(voice.tts.voices_path))
    stages.space = model.tokenizer.vocab[" "]
    voice.tts._model = model
    return voice, stages
