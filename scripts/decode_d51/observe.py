from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import wave
from pathlib import Path
from time import perf_counter_ns as now, process_time_ns as cpu, sleep, thread_time_ns

from . import API, LIB, MOONSHINE, RUNTIME, SPEED, TICK, WHEEL, digest, encode, read, require, sha

AUDIO = Path("data/conversation/ami_scenario/audio_samples")
RECORDINGS = Path("experiments/decode/live_asr/gamma/recordings.json")
MODEL = WHEEL.parent / "medium-streaming-en/quantized_26_11_02"
BUNDLE = Path("out/encoder_v6/gamma232")
HEAD = Path("out/encoder_v6/alignment/fit_gamma232/ami.npz")


def recording(row):
    path = AUDIO / (row["meeting"] + ".Mix-Headset.wav")
    require(path.resolve().parent == AUDIO.resolve(), "AMI root")
    return path


def assets(plan):
    runtime = read(RUNTIME)
    batch = runtime["profiles"]["batch"]
    require(batch["affect_encoder"] == str(BUNDLE) and batch["word_timing"] == str(HEAD), "D48 profile")
    for path in (BUNDLE / "readout.pt", BUNDLE / "ticks.onnx", HEAD):
        require(digest(path) == runtime["assets"][str(path)], "ASR timing pin")
    for name, pin in read(MOONSHINE)["model"].items():
        require(digest(MODEL / name) == pin, "Moonshine asset")
    pins = read(RECORDINGS)
    for row in plan["qualification"]["ordered"]:
        require(digest(recording(row)) == pins[row["meeting"]]["sha256"], "AMI recording")


def payload(row, forbidden):
    import numpy as np

    with wave.open(str(recording(row)), "rb") as wav:
        require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) ==
                (1, 2, SPEED, read(RECORDINGS)[row["meeting"]]["frames"]), "AMI format")
        wav.setpos(row["start"])
        n = row["stop"] - row["start"]
        raw = wav.readframes(n)
    require(len(raw) == n * 2 and sha(raw) == row["pcm"], "AMI PCM")
    pcm = (np.frombuffer(raw, dtype="<i2").astype("<f4") / np.float32(32768)).tobytes()
    require(len(pcm) == n * 4 and sha(pcm) != forbidden, "input extent or calibration reuse")
    return pcm


def select(arm):
    import decode_live_asr_assets as pins

    require("moonshine_voice" not in sys.modules and "MOONSHINE_ORT_SINGLE_THREAD" not in os.environ,
            "fresh stock process")
    default = WHEEL if arm == "wheel" else API
    pins.API = default.resolve(strict=True)
    pins.MODEL = MODEL.resolve(strict=True)
    sys.path.insert(0, str(pins.API))
    return pins.API


def loaded(api, plan, arm):
    from moonshine_voice.moonshine_api import _MoonshineLib

    lib = _MoonshineLib().lib
    require(Path(lib._name).resolve(strict=True) == api / LIB and hasattr(lib, "d51_arm") == (arm != "wheel"),
            "Moonshine library")
    dyld = ctypes.CDLL(None)
    name = dyld._dyld_get_image_name
    name.argtypes, name.restype = [ctypes.c_uint32], ctypes.c_char_p
    images = [Path(os.fsdecode(p)) for i in range(dyld._dyld_image_count()) if (p := name(i))]
    ort = plan["native"]["ort"]
    for target in (api / LIB, api / "moonshine_voice" / ort):
        require([p.resolve() for p in images if p.name == target.name] == [target], "dyld image")
    return {"library": digest(api / LIB), "ort": digest(api / "moonshine_voice" / ort)}


class Observed:
    def __init__(self, engine, arm, evidence):
        self.engine, self.arm, self.evidence = engine, arm, evidence
        self.lib = engine.decoder.engine._lib
        self.turn = self.stream = None
        self.ending = False
        self.received = 0
        self.updates = evidence["updates"] = []
        if arm != "wheel":
            self.lib.d51_arm.argtypes = (ctypes.c_int,)
            self.lib.d51_arm.restype = ctypes.c_int
            self.lib.d51_read.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
            self.lib.d51_read.restype = ctypes.c_size_t
            require(self.lib.d51_arm({"rebuilt": 1, "staged": 2}[arm]) == 1, "native admission")

    def begin(self):
        self.turn = self.engine.begin()
        self.stream = self.turn.decoder._stream
        require(self.stream._update_interval == 1.0, "changed interval")
        self.original = self.stream.update_transcription
        self.stream.update_transcription = self.update
        return self

    def update(self, flags=0):
        start, before = now(), cpu()
        result = self.original(flags)
        end, cost = now(), cpu() - before
        lines = [[sha(line.text.encode()), line.is_complete] for line in result.lines]
        self.updates.append(dict(received=self.received, stop=self.ending, lines=lines,
                                 start=start, end=end, cpu=cost))
        return result

    def push(self, samples):
        self.received += len(samples)
        self.turn.push(samples)

    def finish(self):
        self.ending = True
        final = self.turn.finish()
        self.evidence.update(status=final.status, text=sha(final.speech.text.encode()),
                             words=sha(encode(final.speech.words)), count=len(final.speech.words))
        return final

    def cancel(self):
        self.turn.cancel()

    def close(self):
        self.engine.close()
        if self.stream is not None:
            del self.stream.update_transcription
            self.original = self.stream = self.turn = None
        for field in ("active", "decoder", "runtime", "head"):
            setattr(self, field, getattr(self.engine, field))
        if self.arm != "wheel":
            events = (ctypes.c_uint64 * 512)()
            n = self.lib.d51_read(events, len(events))
            require(n and n % 5 == 0 and n <= len(events) and not self.lib.d51_read(events, len(events)), "native trace")
            self.evidence["native"] = [events[i:i + 5] for i in range(0, n, 5)]


def owner(length):
    spec = importlib.util.spec_from_file_location("d51_d48_owner", "scripts/decode_d48_lane.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SIZES = tuple(min(length - start, TICK) for start in range(0, length, TICK))
    require(module.CAPACITY == 4, "D48 reservation")
    return module.Lane


def capture(arm, row, plan, trace):
    import numpy as np
    from decode_live_asr_gamma.pipeline import StreamingASR
    from scripts.reasoning_audio_repair.common import Rejected

    start = now()
    pcm = payload(row, plan["source"]["exclude_prior_float32_sha256"])
    n = len(pcm) // 4
    lane_type = owner(n)
    expected = sha(pcm)
    trace.update(id=row["id"], arm=arm, samples=n, input_ns=now() - start, blocks=[], pcm=expected, error=None)
    before, thread, setup = cpu(), thread_time_ns(), now()

    def load():
        engine = StreamingASR.load(bundle=BUNDLE, head_path=HEAD, native_times=False)
        try:
            return Observed(engine, arm, trace)
        except BaseException:
            engine.close()
            raise

    lane = lane_type("worker", load, expected, trace)
    try:
        turn = lane.begin()
        origin = now()
        trace["setup_ns"] = origin - setup
        for offset in range(0, n, TICK):
            stop = min(offset + TICK, n)
            due = stop * 10**9 // SPEED
            while (remaining := origin + due - now()) > 0:
                sleep(remaining / 10**9)
            arrived = now()
            block = np.frombuffer(pcm[4 * offset:4 * stop], dtype="<f4")
            turn.push(block)
            trace["blocks"].append([due, arrived - origin, now() - origin])
        trace["finish_begin"] = now() - origin
        try:
            turn.finish()
        except Rejected as error:
            if str(error) not in ("unusable_alignment", "alignment_text", "alignment_extent"):
                raise
            trace["error"] = str(error)
        trace["recognized"] = now() - origin
    finally:
        lane.close()
    trace.update(closed=now() - origin, turn_cpu=cpu() - before, foreground_cpu=thread_time_ns() - thread)
    lane.relative(origin)
    for update in trace["updates"]:
        update["start"] -= origin
        update["end"] -= origin
