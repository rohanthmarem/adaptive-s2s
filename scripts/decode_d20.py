from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_prepared import PreparedVoice


@dataclass(frozen=True, slots=True)
class CompleteVoice:
    speaker: KokoroOnnxVoice | PreparedVoice
    invalidate: Callable[[], None]

    def warm(self):
        self.speaker.warm()

    def synthesize(self, text, style=None):
        return self.speaker.synthesize(text, style=style)

    def cancel(self):
        try:
            self.invalidate()
        finally:
            self.speaker.cancel()


@contextmanager
def complete_voice(voice, invalidate, *, owner):
    from inkling_duplex.synthesis_prepared import prepared_voice

    if type(owner) is not bool or not callable(invalidate) or voice._ready:
        raise ValueError("Expected a fresh session and a cancellation hook")
    manager = prepared_voice(voice) if owner else nullcontext(voice)
    with manager as speaker:
        if not owner:
            voice.warm()
        yield CompleteVoice(speaker, invalidate)


def check_route(args, agent, shared):
    responder = agent.complete
    if (
        args.encoder not in ("native-wide", "native-gated")
        or responder.weights.name != args.encoder
        or args.control != "audio"
        or responder.control != args.control
        or args.backend != "mlx"
        or responder.backend != args.backend
        or args.asr != "stream"
        or responder.source is None
        or shared is not (None if args.replay else responder.source)
        or not callable(agent.invalidate)
    ):
        raise ValueError("Expected the verified native MLX audio reply session")


def run_native(args, record, agent, output, shared):
    from inkling_duplex.live import MicSource, wake_on_audio
    from scripts import v6_audio_call as audio
    from scripts import v6_live as live
    from scripts.v6_dialogue_asr import warmed

    check_route(args, agent, shared)
    if bool(args.mic) == bool(args.file) or (args.mic and output is not None):
        raise ValueError("Choose a single input and never record a microphone session")
    settings = live.Settings(
        speculate=False, end_silence_s=record["profiles"]["batch"]["end_silence_s"]
    )
    voice = live.KokoroOnnxVoice(voice="af_heart", speed=1.0)
    if voice.tts.cpu_bundle != audio.calls.KOKORO.resolve() or voice.tts.cpu_threads != 4 or voice._contour:
        raise ValueError("Expected the pinned Accelerate speech environment")
    source = live.FileSource(args.file, tail_s=12) if args.file else MicSource()
    handoff = {"audio_handoff": wake_on_audio} if args.mic else {}
    with (
        audio.calls.open_source(source),
        warmed(args.fallback) as recognizer,
        complete_voice(voice, agent.invalidate, owner=True) as speaker,
    ):
        parts = live.LiveComponents(
            recognizer, live.SileroStream(), live.StaticTurnEnd(), speaker, None, audio_reply=agent
        )
        return live.converse(
            source, settings, "", output, parts, **handoff,
            **audio.alignment(live, audio.streams(args, record), shared),
        )
