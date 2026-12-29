from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns, process_time_ns, sleep
from types import SimpleNamespace

from scripts import v6_tone_draft as draft
from scripts.v6_tone_draft import FRAME, PANEL, RATE, SILENCE, TICK


PLAN = Path("experiments/decode/tone_draft/plan.json")
PLAN_REVISION = "916bcf5de198491f58ac014998bfa0a382690f98"
FILES = (
    "scripts/v6_tone_draft.py",
    "scripts/v6_tone_draft_passive.py",
    "tests/test_v6_tone_draft.py",
    "tests/test_v6_tone_draft_passive.py",
)
BASE = (
    "experiments/decode/live_asr/assets.json",
    "experiments/encoder_v6/audio_call_plan.json",
    "experiments/encoder_v6/audio_call_predictions.json",
    "experiments/encoder_v6/qwen_lock.json",
    "experiments/encoder_v6/reply_inputs.json",
    "experiments/encoder_v6/reply_plan.json",
    "experiments/encoder_v6/spoken_runtime.json",
    "experiments/encoder_v6/sympatheia_lengths_plan.json",
    "experiments/encoder_v6/tone_readout_inputs.json",
    "experiments/encoder_v6/tone_readout_plan.json",
    "scripts/decode_live_asr_assets.py",
    "scripts/decode_live_asr_gamma/pipeline.py",
    "scripts/decode_live_asr_models.py",
    "scripts/guard_spoken_reasoning.py",
    "scripts/v6_audio_call.py",
    "scripts/v6_audio_playback.py",
    "scripts/v6_audio_report.py",
    "scripts/v6_cache.py",
    "scripts/v6_call.py",
    "scripts/v6_call_host.py",
    "scripts/v6_gated_stream.py",
    "scripts/v6_note_alignment.py",
    "scripts/v6_prosem.py",
    "scripts/v6_prosem_qwen_data.py",
    "scripts/v6_reply_corpus.py",
    "scripts/v6_reply_data.py",
    "scripts/v6_tone_listen.py",
    "scripts/v6_tone_data.py",
    "scripts/v6_tone_reply.py",
    "src/adaptive_s2s/affect_runtime.py",
    "src/adaptive_s2s/gated_stream.py",
    "src/adaptive_s2s/tick_alignment.py",
    "src/inkling_duplex/engine.py",
    "src/inkling_duplex/live.py",
    "src/inkling_duplex/qwen_audio_bridge.py",
    "src/inkling_duplex/qwen_audio_runtime.py",
    "src/inkling_duplex/shared_ticks.py",
    "src/inkling_duplex/speech.py",
    "src/inkling_duplex/streaming_asr.py",
    "src/inkling_duplex/tone_reply.py",
    "src/inkling_duplex/tone_router.py",
    "src/inkling_duplex/turn_capture.py",
    "src/inkling_duplex/turn_encoder.py",
    "src/inkling_duplex/turns.py",
)


def _verify(revision, paths):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a full immutable revision")
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", revision, "--", *paths],
        stdin=subprocess.DEVNULL, text=True, timeout=10,
    )
    objects = {}
    for line in tree.splitlines():
        item, name = line.split("\t")
        objects[name] = item.split()[-1]
    if set(objects) != set(paths):
        raise ValueError("Incomplete source seal")
    for name in paths:
        path = Path(name)
        blob = path.read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(blob) + blob, usedforsecurity=False)
        if path.is_symlink() or digest.hexdigest() != objects[name]:
            raise ValueError("Changed D30 dependency")


def seal(revision):
    _verify(PLAN_REVISION, [str(PLAN)])
    _verify(revision, [str(PLAN), *FILES])
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    _verify(plan["base_revision"], BASE)
    return {
        "study": "D30", "phase": plan["phase"], "revision": revision,
        "plan_sha256": hashlib.sha256(raw).hexdigest(), "planned_pairs": PANEL,
    }


class _ObservedTurn:
    def __init__(self, turn):
        self._turn = turn
        self.finish = turn.finish
        self.last = None

    def push(self, ticks):
        self.last = self._turn.push(ticks)
        return self.last


class ObservedReader:
    def __init__(self, reader):
        self._reader = reader

    def stream(self):
        return _ObservedTurn(self._reader.stream())


class _ObservedListening:
    def __init__(self, turn, clock):
        self._turn = turn
        self._clock = clock
        self.finish_text = turn.finish_text
        self.cancel = turn.cancel

    def push(self, samples):
        item = self._turn
        item.push(samples)
        if item.stream is None:
            raise ValueError("Listener exceeded its sample window")
        if self._clock.observer is not None:
            self._clock.observer.committed(item.size, item.digest.digest(), item.stream.last)

    def finish(self):
        self._clock.final = self._turn.finish()
        return self._clock.final


class ObservedClock:
    def __init__(self, clock, observer):
        self._clock = clock
        self._opened = False
        self.observer = observer
        self.final = None
        self.close = clock.close

    def begin(self):
        if self._opened:
            raise ValueError("Superseded speech stream")
        self._opened = True
        item = self._clock.begin()
        try:
            if self.observer is not None:
                self.observer.attach(item.turn.decoder._stream)
            return _ObservedListening(item, self)
        except BaseException:
            item.cancel()
            raise


class _BorrowedASR:
    def __init__(self, backend):
        self._backend = backend
        self.begin = backend.begin

    def close(self):
        if self._backend.active is not None:
            raise ValueError("Recogniser retained an active turn")


def check_panel(rows, pins, lock):
    digest = pins["full_waveforms"]
    if (
        len(rows) != PANEL or len({row["audio_path"] for row in rows}) != PANEL
        or len({row["speaker"] for row in rows}) != 13 or len({row["script_id"] for row in rows}) != 2
        or any(row["split"] != "val" for row in rows)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or digest != lock["source"]["full_waveforms"]
    ):
        raise ValueError("Public development order or recordings changed")


def stream_status(metrics, samples, accepted):
    status = metrics["status"]
    if (
        metrics["error"] is not None
        or metrics["received"] != samples or metrics["consumed"] != samples
        or status not in ("ok", "empty", "unsupported", "no_path", "no_ticks", "text_only", "invalid")
        or (status == "ok") != accepted
    ):
        raise ValueError("Invalid or unfinished streaming recognition")
    return status


@dataclass(frozen=True, slots=True, repr=False)
class _Endpoint:
    bounds: tuple[int, int, int] | None
    speech: object
    max_lateness_ns: int
    asr_wait_ns: int
    exhausted_last_voice: int = 0


def play(pcm, vad, taker, capture, observer, *, now=monotonic_ns, wait=sleep):
    def span(start, end):
        return pcm[int(start * RATE):int(end * RATE)]

    began = now()
    frame_ns = FRAME * 1_000_000_000 // RATE
    worst = 0
    opened = None
    for end in range(FRAME, len(pcm) + 1, FRAME):
        due = began + end // FRAME * frame_ns
        delay = due - now()
        if delay > 0:
            wait(delay / 1e9)
        worst = max(worst, now() - due)
        t = end / RATE
        prob = vad.feed(pcm[end - FRAME:end])
        events = taker.step(t, prob, FRAME / RATE, False, 0.0)
        at = now()
        last_voice = round(taker.last_voice * RATE)
        if taker.turn_open:
            start = int(taker.turn_start * RATE)
            if opened is not None and opened != start:
                raise ValueError("Superseded turn")
            opened = start
            if observer is not None:
                observer.frame(start, last_voice, end, now)
            capture.advance(taker.turn_start, t, span)
        if events:
            if len(events) != 1 or events[0].kind != "endpoint" or taker.turn_open:
                raise ValueError("Unexpected turn decision")
            event = events[0]
            start, stop = int(event.start * RATE), int(event.end * RATE)
            if opened != start or event.end != t or end - last_voice != SILENCE:
                raise ValueError("Changed endpoint timing")
            if observer is not None:
                observer.seal(at)
            crop = span(event.start, event.end)
            before = now()
            speech = capture.resolve(event.start, event.end, crop)
            return _Endpoint((start, stop, last_voice), speech, worst, now() - before)
        if not taker.turn_open and opened is not None:
            capture.reset()
            opened = None
    if observer is not None:
        observer.seal(now())
    capture.reset()
    return _Endpoint(None, None, worst, 0, round(taker.last_voice * RATE))


def _route(scores):
    from inkling_duplex.tone_router import route_tone

    if scores.shape != (1, 8) or scores.dtype.name != "float32":
        raise ValueError("Expected one float32 gated score vector")
    return int(route_tone(scores).codes[0])


def _evidence(endpoint, turns, source, pcm, render, final=None):
    if endpoint.bounds is None:
        if final is not None or len(turns) > 1:
            raise ValueError("Unexpected capture without endpoint")
        if not turns:
            return draft.Evidence("no_endpoint", 0, 0, 0, b"")
        turn = turns[0]
        if (
            turn["status"] != "cancelled" or turn["error"] is not None
            or turn["consumed"] != turn["received"]
        ):
            raise ValueError("Unexpected stream termination")
        start = turn["start_sample"]
        stop = start + turn["received"]
        return draft.Evidence("no_endpoint", start, stop, endpoint.exhausted_last_voice, pcm[start:stop].tobytes())
    start, stop, voice = endpoint.bounds
    if len(turns) != 1 or turns[0]["start_sample"] != start:
        raise ValueError("Unmatched capture")
    speech = endpoint.speech
    status = stream_status(turns[0], stop - start, speech is not None)
    if final is None or status != final.status or (speech is not None and speech != final.speech):
        raise ValueError("Adapter and recognizer disagree")
    samples = pcm[start:stop]
    fields = status, start, stop, voice, samples.tobytes(), final.speech.text, tuple(final.speech.words)
    if speech is None:
        return draft.Evidence(*fields)
    from inkling_duplex.tone_reply import _usable

    stream, origin = source.take(samples, speech.text)
    if origin != "stream":
        raise ValueError("Streaming score reuse failed")
    scores = stream.finish(samples[len(samples) // TICK * TICK:])
    code = _route(scores)
    prompt = render(speech.text) if _usable(samples, speech.text) else ()
    return draft.Evidence(*fields, scores.tobytes(), code, prompt)


def measure(arm, pcm, reader, backend, settings, render):
    from inkling_duplex.speech import SileroStream, StaticTurnEnd
    from inkling_duplex.streaming_asr import StreamingAdapter
    from inkling_duplex.turn_capture import TurnCapture
    from inkling_duplex.turn_encoder import TurnEncoder
    from inkling_duplex.turns import TurnTaker

    def unavailable(*args):
        raise ValueError("Unexpected batch recognition")

    start, cpu = monotonic_ns(), process_time_ns()
    observer = draft.Observer() if arm == "B" else None
    source = TurnEncoder(ObservedReader(reader) if observer else reader)
    clock = ObservedClock(source.attach(_BorrowedASR(backend)), observer)
    end = StaticTurnEnd()
    taker = TurnTaker(settings, unavailable, lambda a, b: end.probability(pcm[int(a * RATE):int(b * RATE)]))
    with closing(TurnCapture(StreamingAdapter(clock, timeout_s=1.0))) as capture:
        endpoint = play(pcm, SileroStream(), taker, capture, observer)
        proof = _evidence(endpoint, capture.turns, source, pcm, render, clock.final)
        peak = max((turn["peak_pending_samples"] for turn in capture.turns), default=0)
    verdict = observer.grade(proof, _route, render) if observer else None
    return draft.Pass(
        arm, proof, verdict, endpoint.max_lateness_ns, endpoint.asr_wait_ns, peak,
        process_time_ns() - cpu, monotonic_ns() - start,
    )


def _renderer():
    from scripts import v6_prosem as ps
    from scripts import v6_reply_data as data
    from scripts import v6_tone_data as tone

    spec = ps.checked(tone.INPUTS, ps.committed(tone.INPUTS))
    if (
        data.qd.vocabulary_pins() != spec["tokenizer"] or data.FROZEN != tone.CFG["backbone"]
        or ps.committed(tone.census.DESIGN) != tone.CFG["pins"][str(tone.census.DESIGN)]
        or ps.committed(tone.PLAN) != spec["pins"][str(tone.PLAN)]
        or spec["cap"] != 192
    ):
        raise ValueError("Changed tone prompt")
    render, _, stops = data.tokenizer()
    if stops != [248046, 248044] or stops != spec["stops"]:
        raise ValueError("Changed tokenizer stops")

    def ids(text):
        tokens = render(system_prompt=tone.census.CFG["system"], history=[], user_text=text.strip(), num_audio_tokens=0)
        if not 1 <= len(tokens) <= 224:
            return ()
        if any(type(x) is not int or not 0 <= x < 248320 or x in (248044, 248070, 248076, 248071) for x in tokens):
            raise ValueError("Invalid unpadded tone prompt")
        return tuple(tokens)

    return ids


def _inventory():
    import decode_live_asr_assets
    from inkling_duplex.engine import Settings
    from inkling_duplex.speech import INPUT_RATE, VAD_FRAME
    from scripts import v6_audio_call as call
    from scripts import v6_audio_playback as protocol
    from scripts import v6_tone_listen as listen

    rows, record, pins = protocol.inputs()
    ps = protocol.ps
    check_panel(rows, pins, ps.checked(protocol.LOCK, ps.committed(protocol.LOCK)))
    paths = [Path(row["audio_path"]) for row in rows]
    hashes = [ps.digest(p) for p in paths]
    if protocol.corpus.fingerprint(hashes) != pins["full_waveforms"]:
        raise ValueError("Changed raw waveform roster")
    silence = record["profiles"]["batch"]["end_silence_s"]
    if (INPUT_RATE, VAD_FRAME, listen.SAMPLES, silence) != (RATE, FRAME, TICK, SILENCE / RATE):
        raise ValueError("Incompatible speech clock")
    settings = Settings(speculate=False, end_silence_s=silence)
    config = call.streams(SimpleNamespace(asr="stream"), record)
    decode_live_asr_assets.verify()
    clock = {str(config["bundle"] / name) for name in ("readout.pt", "ticks.onnx")}
    if config["native_times"] or {p: record["assets"][p] for p in clock} != protocol.report.SPEC["clock"]:
        raise ValueError("Changed alignment bundle")
    call.calls.verify({p: record["assets"][p] for p in clock | {str(config["head_path"])}})
    return paths, hashes, settings, config


def _collect(totals, reader, render, inputs):
    from decode_live_asr_gamma.pipeline import StreamingASR
    from inkling_duplex.live import FileSource

    paths, hashes, settings, config = inputs
    with closing(StreamingASR.load(**config)) as backend:
        for i, (path, expected) in enumerate(zip(paths, hashes, strict=True)):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Changed playback input")
            pcm = FileSource(io.BytesIO(raw), tail_s=12).audio
            pcm.flags.writeable = False
            totals.collect(i, lambda arm: measure(arm, pcm, reader, backend, settings, render))


def run(totals):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / p) for p in ("src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib")]
    from guard_spoken_reasoning import environment

    os.environ.update(environment())
    os.environ["MLX_ENABLE_TF32"] = "0"
    import torch
    from scripts import v6_call as call
    from scripts import v6_tone_listen as listen

    torch.set_num_threads(1)
    with call.speech_environment():
        inputs = _inventory()
    render = _renderer()
    reader = listen.load("gated")
    with call.speech_environment():
        _collect(totals, reader, render, inputs)


def _write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, sort_keys=True, allow_nan=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def execute(out, identity, task):
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "start.json", identity)
    totals = draft.Totals()
    begin, cpu = monotonic_ns(), process_time_ns()
    try:
        task(totals)
        if totals.attempted != 2 * PANEL or totals.completed != totals.attempted:
            raise ValueError("Incomplete D30 passes")
        result = totals.summary()
    except BaseException as exc:
        _write(out / "failure.json", {
            "error": type(exc).__name__, "complete_pairs": totals.pairs,
            "attempted_passes": totals.attempted, "completed_passes": totals.completed,
            "gate_passed": False, "promotion": False,
        })
        raise
    result.update(
        attempted_passes=totals.attempted, completed_passes=totals.completed,
        total_wall_ns=monotonic_ns() - begin, total_cpu_ns=process_time_ns() - cpu,
    )
    _write(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="D30 passive CPU opportunity screen under a separate host guard")
    parser.add_argument("--guarded", action="store_true", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            result = execute(args.out, seal(args.revision), run)
    except BaseException as exc:
        print("D30 stopped", type(exc).__name__, file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
