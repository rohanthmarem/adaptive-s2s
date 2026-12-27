import hashlib

import numpy as np

from .turn_codes import TurnCodec, TurnStream
from .utterance_tokens import ProductVocabulary, equal_time_slots

N = 8
EDGE = 25


def _trajectory(f0, indices):
    values = f0[indices].copy()
    if len(values) > 2:
        lower, middle, upper = values[:-2], values[1:-1], values[2:]
        expected = (lower + upper) * 0.5
        isolated = (
            (indices[2:] - indices[:-2] <= 6)
            & (np.abs(upper - lower) <= 3)
            & (np.abs(middle - expected) > 8)
        )
        values[1:-1] = np.where(isolated, expected, middle)
    return np.clip(values - np.median(values), -14.0, 14.0)


def curves(frames):
    data = np.asarray(frames)
    if (
        data.ndim != 2
        or data.shape[1] != 42
        or not len(data)
        or data.dtype.kind != "f"
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected finite 20 ms features")
    voiced = np.flatnonzero(data[:, 36] > 0)
    if not len(voiced):
        return np.zeros((N, 4), dtype=np.uint8)
    f0 = 9.0 * data[:, 33].astype(np.float64)
    initial = voiced[voiced - voiced[0] < EDGE]
    final = voiced[voiced[-1] - voiced < EDGE]
    relative = _trajectory(f0, voiced)
    span = max(3.0, float(np.ptp(np.percentile(relative, [10, 90]))))
    offset = np.linspace(0.0, EDGE - 1, N)
    grid = np.linspace(0.0, 1.0, N)
    tracks = np.column_stack(
        (
            np.interp(initial[0] + offset, initial, _trajectory(f0, initial)),
            np.interp(final[-1] + offset - (EDGE - 1), final, _trajectory(f0, final)),
            np.interp(voiced[0] + grid * (voiced[-1] - voiced[0]), voiced, relative),
            np.interp(grid, np.linspace(0.0, 1.0, len(voiced)), relative) * 6.0 / span,
        )
    )
    return np.clip(64 + np.rint(np.round(4 * tracks, 5)), 1, 127).astype(np.uint8)


def _basis(width):
    pitch = (np.arange(128) - 64) * 0.25
    phase = pitch[:, None] * np.pi / np.geomspace(8.0, 80.0, width // 2)
    basis = np.column_stack((np.sin(phase), np.cos(phase))).astype(np.float32)
    basis[0] = 0
    return basis


class IntonationCodec:
    def __init__(self, vocabulary: ProductVocabulary):
        self.learned = TurnCodec(vocabulary)
        source = self.learned.table
        width = source.vectors.shape[-1]
        if width % 2 or width < 4:
            raise ValueError("Expected an even number of features per code")
        keep = source.permutation[: 4 * width]
        vectors = np.concatenate((source.vectors[:4], np.stack([_basis(width)] * 4)))
        table = ProductVocabulary(
            np.concatenate((source.mean[keep], np.zeros(len(keep), dtype=np.float32))),
            np.concatenate((source.scale[keep], np.ones(len(keep), dtype=np.float32))),
            np.arange(len(source.mean)),
            vectors,
        )
        self.wire = TurnCodec(table)
        self.wire.identity = hashlib.sha256(
            b"s2s-intonation-v1" + self.learned.identity + self.wire.identity
        ).digest()

    @property
    def table(self):
        return self.wire.table

    def export(self):
        return ProductVocabulary(**{k: x.copy() for k, x in self.table.state().items()})

    def combine(self, learned, frames):
        learned = np.asarray(learned)
        if learned.shape != (N, N) or learned.dtype != np.uint8 or np.any(learned >= 128):
            raise ValueError("Expected eight groups of eight seven-bit sound codes")
        return np.column_stack((learned[:, :4], curves(frames)))

    def pack(self, ids):
        return self.wire.pack(ids)

    def unpack(self, packet):
        return self.wire.unpack(packet)

    def encode(self, hidden, frames):
        if len(frames) != 4 * len(hidden):
            raise ValueError("Expected four acoustic frames per encoder tick")
        x = np.asarray(hidden)
        if x.ndim != 2 or x.dtype.kind != "f" or x.shape[1] != len(self.learned.table.mean):
            raise ValueError("Expected causal encoder ticks")
        codes = self.learned.table.encode(equal_time_slots(x, [len(x)], N)[0])
        return self.pack(self.combine(codes, frames))


class IntonationStream:
    def __init__(self, runtime, codec: IntonationCodec):
        self.codec = codec
        self.turn = TurnStream(runtime, codec.learned)

    def reset(self):
        self.turn.reset()

    @property
    def pending(self):
        return self.turn.pending

    def push(self, pcm):
        self.turn.push(pcm)

    def finish(self):
        from .causal_prosody import extract_causal_frames

        current = self.turn.stream
        packet = self.turn.finish()
        frames, _, _ = extract_causal_frames(np.concatenate(current.audio))
        codes = self.codec.learned.unpack(packet)
        return self.codec.pack(self.codec.combine(codes, frames))
