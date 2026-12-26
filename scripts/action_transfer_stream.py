import hashlib
import json
import math
import wave
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from action_transfer_icsi import CONFIG, RULE, digest

TICK = RULE["frame_samples"]
RATE = RULE["sample_rate"]
FRAME_MS = 1000 * TICK // RATE
QUIET = RULE["silence_frames"]
SILENCE_MS = QUIET * FRAME_MS
HISTORY = round(5000 / FRAME_MS)
CUE_FRAMES = 10
ON = round(RULE["on"] * 200)
OFF = round(RULE["off"] * 200)
RMS_ON = RULE["rms_diagnostic_onset_dbfs"]
RMS_OFF = RULE["rms_diagnostic_release_dbfs"]


@dataclass(frozen=True, slots=True)
class Event:
    cut: int
    burst: int
    recent_voice: int
    recent_level: int
    prediction: tuple | None = None

    @property
    def wait(self):
        if self.prediction is None:
            return None
        return self.prediction[-2] + self.prediction[-1] >= 0


class Gate:
    def __init__(self):
        self.history = deque(maxlen=HISTORY)
        self.binary = deque(maxlen=HISTORY)
        self.frame = self.last = self.start = self.voiced = 0

    def feed(self, level):
        self.frame += 1
        active = level >= ON or (self.voiced and self.last == self.frame - 1 and level >= OFF)
        self.history.append(level)
        self.binary.append(int(active))
        if active:
            if not self.voiced:
                self.start = self.frame
            self.last = self.frame
            self.voiced += 1
        elif self.voiced and self.frame - self.last == QUIET:
            enough = self.voiced >= RULE["minimum_voiced_frames"]
            self.voiced = 0
            if enough:
                return (self.last - self.start + 1) * FRAME_MS
        return 0

    def event(self, burst, prediction):
        return Event(self.frame * FRAME_MS, burst, sum(self.binary), sum(self.history), prediction)


@dataclass(frozen=True, slots=True)
class Branches:
    recognize: Callable[[bytes], str]
    text: Callable[[str], float]
    binary: Callable[[bytes], float]
    continuous: Callable[[bytes], float]
    base: Callable[[str, bytes], float]
    acoustic: Callable[[bytes], float]

    def score(self, gate, recent):
        pcm = b"".join(recent)
        transcript = self.recognize(pcm)
        levels = bytes(gate.history)
        cue = pcm[-(CUE_FRAMES + QUIET) * 2 * TICK : -QUIET * 2 * TICK].rjust(CUE_FRAMES * 2 * TICK, b"\0")
        return [
            self.text(transcript),
            self.binary(bytes(gate.binary)),
            self.continuous(levels),
            self.base(transcript, levels),
            self.acoustic(cue),
        ]


def fixed_rms(frame):
    from audioop import rms

    db = 20 * math.log10(max(1, rms(frame, 2)) / 32768)
    return min(1.0, max(0.0, RULE["on"] + (db - RMS_ON) * (RULE["on"] - RULE["off"]) / (RMS_ON - RMS_OFF)))


class StreamingEndpoint:
    def __init__(self, detect, branches=None):
        self.detect = detect
        self.branches = branches
        self.gate = Gate()
        self.pcm = deque(maxlen=HISTORY)
        self.level = 0

    def push(self, frame):
        if len(frame) != 2 * TICK:
            raise ValueError("Expected one mono little-endian PCM16 frame")
        frame = bytes(frame)
        value = self.detect(frame)
        if not 0 <= value <= 1:
            raise ValueError("Detector level must be finite in [0,1]")
        self.level = int(200 * value)
        if self.branches:
            self.pcm.append(frame)
        burst = self.gate.feed(self.level)
        if not burst:
            return None
        values = None
        if self.branches:
            values = tuple(float(x) for x in self.branches.score(self.gate, self.pcm))
            if not all(map(math.isfinite, values)) or not math.isfinite(values[-2] + values[-1]):
                raise ValueError("Non-finite model score")
        return self.gate.event(burst, values)


def capture(frames, detect, branches=None):
    endpoint = StreamingEndpoint(detect, branches)
    levels = bytearray()
    scores = [] if branches else None
    for frame in frames:
        event = endpoint.push(frame)
        levels.append(endpoint.level)
        if event and branches:
            scores.append([event.cut, *event.prediction])
    return bytes(levels), scores


def events(levels, scores):
    if max(levels, default=0) > 200:
        raise ValueError("Invalid voice score")
    gate = Gate()
    seen = 0
    for level in levels:
        burst = gate.feed(level)
        if not burst:
            continue
        cut = gate.frame * FRAME_MS
        prediction = None
        if scores is not None:
            if seen >= len(scores):
                raise ValueError("Missing decision")
            row = scores[seen]
            if (
                len(row) != 6
                or row[0] != cut
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in row[1:])
                or not math.isfinite(row[-2] + row[-1])
            ):
                raise ValueError("Invalid or mistimed decision")
            prediction = tuple(row[1:])
        seen += 1
        yield gate.event(burst, prediction)
    if scores is not None and seen != len(scores):
        raise ValueError("Surplus decisions")


class HashReader:
    def __init__(self, source):
        self.source = source
        self.hash = hashlib.sha256()

    def read(self, n):
        chunk = self.source.read(n)
        self.hash.update(chunk)
        return chunk


def frames(source, record, check):
    reader = HashReader(source)
    with wave.open(reader, "rb") as wav:
        if wav.getparams()[:4] != (1, 2, RATE, record["samples"]) or wav.getcomptype() != "NONE":
            raise ValueError("Unexpected mixture format or duration")
        for offset in range(0, wav.getnframes(), TICK):
            if offset % (2048 * TICK) == 0:
                check()
            pcm = wav.readframes(TICK)
            if len(pcm) != 2 * min(wav.getnframes() - offset, TICK):
                raise ValueError("Truncated recording")
            if len(pcm) == 2 * TICK:
                yield pcm
    while reader.read(65536):
        pass
    if reader.hash.hexdigest() != record["sha256"]:
        raise ValueError("Changed audio fingerprint")


def header(manifest, system):
    return {"protocol": digest(CONFIG), "system": system, "recordings": manifest}


def seal(output, manifest, open_audio, new_stream, system, check=lambda: None):
    if output.tell() != 0 or not manifest:
        raise ValueError("Expected a new output and a complete recording manifest")
    fingerprint = hashlib.sha256()

    def put(row):
        data = json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False).encode() + b"\n"
        fingerprint.update(data)
        output.write(data)

    put(header(manifest, system))
    for name, record in sorted(manifest.items()):
        detector, branches = new_stream()
        if (branches is None) != (system == "fixed_rms"):
            raise ValueError("Only the pilot RMS inventory can omit predictions")
        with open_audio(name) as source:
            levels, scores = capture(frames(source, record, check), detector, branches)
        put([name, levels.hex(), scores])
    return fingerprint.hexdigest()


def read_seal(stream, manifest, fingerprint, system):
    stream.seek(0)
    if hashlib.file_digest(stream, "sha256").hexdigest() != fingerprint:
        raise ValueError("Prediction fingerprint mismatch")
    stream.seek(0)
    if json.loads(stream.readline()) != header(manifest, system):
        raise ValueError("Different protocol, recording manifest or system")
    for name, record in sorted(manifest.items()):
        key, encoded, scores = json.loads(stream.readline())
        levels = bytes.fromhex(encoded)
        if (
            name != key
            or len(levels) != record["samples"] // TICK
            or (scores is None) != (system == "fixed_rms")
        ):
            raise ValueError("Incomplete recording coverage")
        yield name, list(events(levels, scores))
    if stream.read(1):
        raise ValueError("Surplus recording data")
