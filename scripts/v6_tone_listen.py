from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ARMS = ("gated", "wide", "small", "late", "pair")
SAMPLES = 1280


def _pcm(samples, *, allow_empty=False):
    if not isinstance(samples, np.ndarray) or np.ma.isMaskedArray(samples):
        raise ValueError("Expected unmasked NumPy PCM")
    x = np.asarray(samples)
    if (
        x.ndim != 1
        or x.dtype != np.float32
        or not (allow_empty or x.size)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite mono 16 kHz float32 PCM")
    return np.require(x, requirements=["C", "W"])


def _mean(scores):
    if scores.shape != (3, 8) or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise ValueError("Expected three calibrated eight-class score vectors")
    result = scores.mean(axis=0, keepdims=True)
    if not np.isfinite(result).all():
        raise ValueError("Invalid ensemble logits")
    return result


class Turn:
    def __init__(self, stream):
        self._stream = stream
        self._last = None

    def _open(self):
        if self._stream is None:
            raise ValueError("Closed speech turn")
        return self._stream

    def push(self, ticks: np.ndarray) -> np.ndarray:
        stream = self._open()
        try:
            x = _pcm(ticks)
            if len(x) % SAMPLES:
                raise ValueError("Push whole 80 ms ticks and pass the residual to finish")
            stream.push(x)
            self._last = _mean(stream.scores().numpy())
            return self._last.copy()
        except Exception:
            self.cancel()
            raise

    def finish(self, tail: np.ndarray | None = None) -> np.ndarray:
        self._open()
        try:
            if tail is not None:
                x = _pcm(tail, allow_empty=True)
                if len(x) >= SAMPLES:
                    raise ValueError("A final residual must be shorter than 80 ms")
                if len(x):
                    return self.push(np.pad(x, (0, SAMPLES - len(x))))
            if self._last is None:
                raise ValueError("Cannot score an empty turn")
            return self._last
        finally:
            self.cancel()

    def cancel(self):
        self._stream = None
        self._last = None


@dataclass(frozen=True, slots=True, eq=False)
class Reader:
    arm: str
    model: object

    def stream(self) -> Turn:
        return Turn(self.model.stream())


def read(reader: Reader, pcm: np.ndarray) -> np.ndarray:
    x = _pcm(pcm)
    end = len(x) - len(x) % SAMPLES
    turn = reader.stream()
    if end:
        turn.push(x[:end])
    return turn.finish(x[end:])


@dataclass(frozen=True, slots=True, eq=False)
class _Small:
    anchor: object
    bases: dict
    power: float
    heads: tuple
    names = ("small",) * 5

    def stream(self):
        return _SmallTurn(self)


class _SmallTurn:
    def __init__(self, model):
        from adaptive_s2s.causal_prosody import CausalAcousticState
        from adaptive_s2s.speaker_stream import Moments

        self.model = model
        self.acoustic = CausalAcousticState()
        self.cache = None
        self.moments = Moments(model.anchor.cfg.width)

    def push(self, samples):
        import torch
        from adaptive_s2s.causal_prosody import extract_causal_frames

        with torch.inference_mode():
            for tick in samples.reshape(-1, SAMPLES):
                frames, _, self.acoustic = extract_causal_frames(tick, self.acoustic)
                x = torch.from_numpy(frames)[None]
                hidden, self.cache = self.model.anchor.encode(x, self.cache)
                self.moments.add(hidden[0])

    def scores(self):
        import torch
        from adaptive_s2s.speaker_views import project

        one = project(self.model.bases["small"], self.moments.pooled()[None], self.model.power)
        with torch.inference_mode():
            row = torch.from_numpy(np.tile(one, (1, len(self.model.names))))
            empty = torch.zeros_like(row)
            return torch.stack([head(row, empty)[0][0] * scale for head, scale in self.model.heads])


def _small():
    from scripts import v6_innovation_seal as seal
    from scripts import v6_long_speech_readout as frozen

    if frozen.layout("small") != _Small.names:
        raise ValueError("Expected the matched five-view small listener")
    bases, power, heads = frozen.resolve("small")
    anchor = seal.anchor_model(seal.job.design())
    if (
        set(bases) != {"small"}
        or len(bases["small"].mean) != 2 * anchor.cfg.width
        or len(heads) != 3
        or any(not 0.25 <= scale <= 3 or head.training for head, scale in heads)
    ):
        raise ValueError("Changed small listener or calibration")
    return _Small(anchor, bases, power, tuple(heads))


def _late():
    from scripts import v6_gated_stream as gated

    names = tuple(gated.fit.ARMS["late"])
    if names != ("small", "wide_delta", "wf8", "wf12", "wf16"):
        raise ValueError("Changed late listener layout")
    trained = gated.committed(gated.pool.FIT)
    meta = trained["metadata"]
    record = trained["models"]["late"]
    index = record["selected"]
    if (
        meta != gated.fit.signature() | {"projection": meta["projection"]}
        or type(index) is not int
        or not 0 <= index < len(gated.fit.CFG["exponents"])
        or index != gated.fit.chosen(record)
    ):
        raise ValueError("Changed gated listener provenance")
    power = gated.fit.CFG["exponents"][index]
    bases = {
        k: gated.previous.basis(gated.pool.ROOT / "pca" / f"{k}.npz", meta["projection"][k])
        for k in names
    }
    heads = gated.fit.readers("late", record, meta)
    layers = (8, 12, 16)
    reader = gated.live.reader(names, bases, power, heads, layers)
    anchor = gated.pool.existing.previous.seal.load_encoder("wide_delta")
    wave = gated.live.GatedSpeech(*gated.pool.model_for("wf"), layers=layers)
    return gated.live.stream(anchor, wave, reader)


def load(arm: str) -> Reader:
    if type(arm) is not str or arm not in ARMS:
        raise ValueError("Unknown speech listener")
    import torch
    from adaptive_s2s import causal_prosody, delivery_model
    from inkling_duplex.tone_router import AFFECT_LABELS

    if (
        delivery_model.RATE != 16000
        or delivery_model.SAMPLES != SAMPLES
        or causal_prosody.AFFECT_LABELS != AFFECT_LABELS
    ):
        raise ValueError("Incompatible speech clock or source class order")
    torch.set_num_threads(1)
    if arm == "small":
        model = _small()
    elif arm == "late":
        model = _late()
    elif arm == "pair":
        from scripts import v6_deep_voice_stream as deep

        model = deep.build(deep.reader())
    elif arm == "wide":
        from scripts import v6_speaker_stream as speaker

        model = speaker.build(arm, speaker.reader(arm))
    else:
        from scripts import v6_gated_stream as gated

        model = gated.build(arm, gated.reader(arm))
    return Reader(arm, model)


def batch_reference(reader: Reader, pcm: np.ndarray) -> np.ndarray:
    import torch
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.listener_reference import pool
    from adaptive_s2s.speaker_stream import TAPS
    from adaptive_s2s.speaker_views import project

    x = _pcm(pcm)
    if len(x) % SAMPLES:
        x = np.pad(x, (0, -len(x) % SAMPLES))
    model = reader.model
    with torch.inference_mode():
        frames = extract_causal_frames(x)[0]
        encoded, _ = model.anchor.encode(torch.from_numpy(frames)[None])
        hidden = encoded[0].numpy()
        if reader.arm == "small":
            head = model
            states = {"small": hidden}
        else:
            head = model.reader
            width = model.widths["small"]
            states = {"small": hidden[:, :width], "wide_delta": hidden[:, width:]}
            stem, _ = model.wave.stem.features(torch.from_numpy(x)[None])
            taps = model.wave.context(stem)
            for name, values in zip(TAPS, taps, strict=True):
                states[name] = values[0].numpy()
        projected = {}
        for name, basis in head.bases.items():
            values = states[name]
            pooled = pool(values, np.array([len(values)]))
            projected[name] = project(basis, pooled, head.power)
        vector = torch.from_numpy(np.concatenate([projected[k] for k in head.names], axis=1))
        rows = [net(vector, torch.zeros_like(vector))[0] * alpha for net, alpha in head.heads]
        return _mean(torch.cat(rows).numpy())
