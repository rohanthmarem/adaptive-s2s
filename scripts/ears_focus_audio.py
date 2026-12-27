from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from itertools import chain, groupby
from pathlib import Path

import numpy as np

from scripts.ears_focus_data import digest

RATE = 16000
STEP = 160
TICK = 1280
ASR = Path("models--Xenova--wav2vec2-base-960h/snapshots/a19f851b3d42865797e410752b4c570c871e4825")
GAMMA = Path("out/encoder_v6/gamma232")
PROFILE = GAMMA.parent / "libri_prom/profiles/gamma232"
ALIGNER = GAMMA.parent / "alignment/fit_gamma232/ami.npz"
TEXT = Path("out/maptask/turn_text")
WEIGHTS = {
    "asr": {
        str(ASR / "onnx/model_quantized.onnx"): "cd5040c147381580ed73258143dd8e0c28e800a09e74ee42ee2b3e8cb4d760a3",
        str(ASR / "vocab.json"): "4178db26b3c7570f6a47f14ac6a1c7b32950b8c2800fb097287e53776934f1c5",
    },
    "gamma": {
        str(GAMMA / "ticks.onnx"): "4945786501ed495eb39702c1e08961b756b6419ad54031ba4be6eae01f64b644",
        str(GAMMA / "readout.pt"): "655cd0ce5f4bba3f1f5a19e141cd23f62478624642d83a6277cc878e61607871",
        str(PROFILE / "focus.npz"): "25c3ed69d38d5bbc61f2ab921cfd9e370af3e94342d4537778971fd26e7ffa91",
        str(PROFILE / "timing.npz"): "6213c443f77660d98543be91a4c6483d8bc6daaaf2894ced2b65207654339b65",
        str(ALIGNER): "e02abf7158a7eeff8a0e0a16bb27ecfdcf0d308a3f3679586faf16bf7aa0904b",
    },
    "text": {
        str(TEXT / "model.onnx"): "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
        str(TEXT / "tokenizer.json"): "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    },
}


def check_weights(stage, root=Path(".")):
    for name, expected in WEIGHTS[stage].items():
        if digest(root / name) != expected:
            raise ValueError(f"Changed local artifact {name}")


def cpu_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def container_audio(data):
    import av

    with av.open(io.BytesIO(data), mode="r") as source:
        if len(source.streams.audio) != 1:
            raise ValueError("Expected one speech track")
        stream = source.streams.audio[0]
        stream.codec_context.thread_count = 1
        convert = av.AudioResampler(format="fltp", layout="mono", rate=RATE, threads=1)
        frames = chain(source.decode(stream), [None])
        samples = [part.to_ndarray().reshape(-1) for frame in frames for part in convert.resample(frame)]
    return np.concatenate(samples)


def waveform(data):
    import soundfile as sf
    import soxr

    if not data:
        raise ValueError("Expected a nonempty audio payload")
    try:
        wave, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        wave = container_audio(data)
    else:
        wave = wave.mean(axis=1)
        if rate != RATE:
            wave = soxr.resample(wave, rate, RATE)
    if len(wave) < 1600 or not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError("Unusable audio")
    return wave


def pause_cut(power):
    power = np.asarray(power)
    if len(power) < 20 or not np.isfinite(power).all() or power.max() <= 0:
        raise ValueError("Missing energy envelope")
    high = np.quantile(power, .94)
    quiet = power < max(high * .003, np.quantile(power, .1) * 2)
    active = np.nonzero(~quiet)[0]
    if len(active) < 10:
        raise ValueError("Insufficient active speech")
    left, right = int(active[0]), int(active[-1] + 1)
    total = right - left
    middle = (left + right) / 2
    edges = np.diff(np.r_[False, quiet, False].astype(int))
    pauses = []
    for start, end in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0], strict=True):
        offset = (start + end) / 2
        if start - left < .14 * total or right - end < .14 * total:
            continue
        distance = abs(offset - middle) / total
        pauses.append(((end - start) / (1 + 8 * distance**2), int(offset)))
    if pauses:
        return max(pauses)[1]
    width = max(1, min(8, total // 4))
    start, end = int(middle - .15 * total), int(middle + .15 * total)
    smooth = np.convolve(power, np.ones(width), mode="same")
    return start + int(smooth[start:end].argmin())


def split_pair(wave):
    frames = wave[:len(wave) // STEP * STEP].reshape(-1, STEP)
    cut = STEP * pause_cut(np.mean(frames**2, axis=1))
    return wave[:cut], wave[cut:]


def greedy_words(path, alphabet, seconds):
    letters, words, bounds = [], [], []
    start = end = cursor = 0
    for label, run in groupby(path):
        count = sum(1 for _ in run)
        letter = alphabet.get(int(label))
        if letter == "|" and letters:
            words.append("".join(letters))
            bounds.append((start, end))
            letters.clear()
        elif letter and letter != "|":
            if not letters:
                start = cursor
            letters.append(letter)
            end = cursor + count
        cursor += count
    if letters:
        words.append("".join(letters))
        bounds.append((start, end))
    tokens, spans = [], []
    for i, (word, (a, b)) in enumerate(zip(words, bounds, strict=True)):
        word = re.sub("'+", "'", word).strip("'")
        if not word:
            continue
        left = (bounds[i - 1][1] + a) / 2 if i else 0
        right = (b + bounds[i + 1][0]) / 2 if i + 1 < len(words) else seconds * 50
        tokens.append(word)
        spans.append((max(a - 3, left) / 50, min(b + 3, right) / 50))
    return tokens, spans


class Recognizer:
    def __init__(self):
        from huggingface_hub.constants import HF_HUB_CACHE

        root = Path(HF_HUB_CACHE)
        check_weights("asr", root)
        self.engine = cpu_session(root / ASR / "onnx/model_quantized.onnx")
        vocab = json.loads((root / ASR / "vocab.json").read_bytes())
        self.alphabet = {v: k.lower() for k, v in vocab.items() if len(k) == 1}

    def __call__(self, wave):
        if not 400 <= len(wave) <= RATE * 15:
            raise ValueError("Outside the alignment window")
        normalized = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
        scores = self.engine.run(None, {"input_values": normalized[None]})[0][0]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite ASR output")
        return greedy_words(scores.argmax(1), self.alphabet, len(wave) / RATE)


@dataclass
class Trace:
    t: np.ndarray
    pitch: np.ndarray
    level: np.ndarray

    @classmethod
    def measure(cls, wave):
        import parselmouth

        size = 1 << (len(wave) + RATE - 1).bit_length()
        response = .03 ** (np.fft.rfftfreq(size, 1 / RATE) / 800) ** 2
        filtered = np.fft.irfft(np.fft.rfft(wave, n=size) * response, n=size)[:len(wave)]
        pitch = parselmouth.Sound(filtered, sampling_frequency=RATE).to_pitch_ac(
            time_step=.01, pitch_floor=50, pitch_ceiling=800, silence_threshold=.09,
            voicing_threshold=.50, octave_cost=.055, octave_jump_cost=.35, voiced_unvoiced_cost=.14,
        )
        t = pitch.xs()
        hz = pitch.selected_array["frequency"]
        semitones = 12 * np.log2(np.maximum(hz, 1))
        if np.any(hz > 0):
            median = np.median(semitones[hz > 0])
            semitones[np.abs(semitones - median) > 13] = 0
        centers = np.rint(t * RATE).astype(int)
        energy = np.r_[0., np.cumsum(np.square(wave, dtype=np.float64))]
        power = (energy[centers + 200] - energy[centers - 200]) / 400
        return cls(t, semitones, 10 * np.log10(power + 1e-12))

    def store(self):
        return [a.tolist() for a in (self.t, self.pitch, self.level)]

    @classmethod
    def load(cls, values):
        return cls(*(np.asarray(a) for a in values))

    def endings(self):
        voiced = self.pitch > 0
        active = self.level > np.quantile(self.level, .9) - 22
        result = {}
        if active.sum() >= 8:
            levels = self.level[active]
            result["energy"] = float(np.median(levels[-7:]) - np.median(levels))
        if voiced.sum() < 7:
            return result
        t, pitch = self.t[voiced], self.pitch[voiced]
        age = t[-1] - t
        n = min(6, max(2, len(pitch) // 4))
        tail = float(np.median(pitch[-n:]))
        previous = pitch[(age > .105) & (age <= .33)]
        prior = previous if len(previous) >= 3 else pitch[-3 * n:-n]
        delta = tail - np.median(prior)
        register = tail - np.median(pitch)
        final = pitch[age <= .40]
        floor = np.quantile(final, .18)
        rise = tail - floor
        recoil = np.quantile(final, .9) - tail
        trend = tail - np.median(pitch[-2 * n:-n])
        motion = .46 * delta + .30 * register + .24 * trend + .23 * (rise - recoil)
        result.update(simple=float(delta), question=float(motion - .65), continuation=float(motion + .45))
        return result

    def words(self, tokens, spans):
        def scaled(values, floor):
            x = np.asarray(values)
            return np.clip((x - np.median(x)) / max(np.std(x), floor), -2.5, 2.5)

        voiced = self.pitch > 0
        center = np.median(self.pitch[voiced]) if voiced.any() else 0
        peaks, ranges, drops, loudness, duration, residual = [], [], [], [], [], []
        for i, (word, (a, b)) in enumerate(zip(tokens, spans, strict=True)):
            mask = (self.t >= a) & (self.t < b)
            if not mask.any():
                mask[np.argmin(np.abs(self.t - (a + b) / 2))] = True
            samples = self.pitch[mask & voiced]
            high = np.quantile(samples, .85) if len(samples) >= 2 else center
            after = self.pitch[voiced & (self.t >= b + .04) & (self.t < b + .54)]
            peaks.append(high)
            ranges.append(high - np.quantile(samples, .15) if len(samples) >= 3 else 0.)
            drops.append(high - np.quantile(after, .7) if len(after) >= 4 else high - center)
            loudness.append(np.quantile(self.level[mask], .80))
            duration.append(np.log(b - a + .025))
            syllables = max(1, len(re.findall("[aeiouy]+", re.sub("e$", "", word))))
            expected = .085 + .027 * len(word) + .063 * syllables
            residual.append(duration[-1] - np.log(expected) - .14 * (i == len(tokens) - 1))
        level, pitch, length = scaled(loudness, 2.8), scaled(peaks, 1.5), scaled(duration, .33)
        simple = (level + pitch + length) / 3
        rich = (.22 * level + .29 * pitch + .22 * scaled(residual, .25)
                + .15 * scaled(ranges, 1.5) + .12 * scaled(drops, 1.8))
        return {"energy": level.tolist(), "baseline": simple.tolist(), "acoustic": rich.tolist()}


class Gamma:
    def __init__(self):
        import torch
        from adaptive_s2s.affect_runtime import AffectRuntime
        from adaptive_s2s.tick_alignment import TickAlignment
        from adaptive_s2s.word_focus import FEATURES, WordFocus, encoder_digest

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        check_weights("gamma")
        self.clock = TickAlignment.load(ALIGNER, encoder_digest(GAMMA))
        self.runtime = AffectRuntime.load(GAMMA)
        self.head = WordFocus.load(PROFILE / "focus.npz", GAMMA)
        self.timing = WordFocus.load(PROFILE / "timing.npz", GAMMA)
        if self.head.lag != 2 or self.timing.lag != 2 or self.timing.weights[FEATURES:].any():
            raise ValueError("Wrong lookahead or timing ablation")

    def states(self, wave):
        if len(wave) > RATE * 15:
            raise ValueError("Outside the gamma window")
        stream = self.runtime.stream()
        stream.push(np.pad(wave, (0, -len(wave) % TICK + self.head.lag * TICK)))
        return np.asarray(stream.segments[0][0], dtype=np.float32)

    def align(self, hidden, tokens, duration):
        return self.clock.align(hidden[:int(duration * RATE + .5) // TICK], tokens, duration)

    @staticmethod
    def codes(head, hidden, tokens, spans):
        trace = {"delay_ms": head.lag * 80, "audio_ms": len(hidden) * 80,
                 "words": [{"text": token, "start": a, "end": b}
                           for token, (a, b) in zip(tokens, spans, strict=True)]}
        head.attach(trace, hidden)
        return [word.get("focus_id", 0) for word in trace["words"]]
