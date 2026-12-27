import hashlib

import numpy as np

from .utterance_tokens import ProductVocabulary, equal_time_slots


class TurnCodec:
    slots = 8
    blocks = 8
    centers = 128
    bytes_per_turn = 64

    def __init__(self, vocabulary: ProductVocabulary):
        if vocabulary.vectors.shape[:2] != (self.blocks, self.centers):
            raise ValueError("Expected 8 codebooks with 128 entries each")
        identity = hashlib.sha256(b"s2s-turn-v1")
        arrays = {}
        for name, source in vocabulary.state().items():
            dtype = "<i8" if name == "permutation" else "<f4"
            array = np.array(source, order="C", dtype=dtype, copy=True)
            array.flags.writeable = False
            arrays[name] = array
            identity.update(array.tobytes())
        self.table = ProductVocabulary(**arrays)
        self.identity = identity.digest()

    def pack(self, indices):
        ids = np.asarray(indices)
        if (
            ids.shape != (self.slots, self.blocks)
            or ids.dtype != np.uint8
            or ids.max() >= self.centers
        ):
            raise ValueError("Expected eight groups of eight 7-bit indices")
        bits = np.unpackbits(ids.reshape(-1, 1), axis=1)[:, 1:]
        data = np.packbits(bits).tobytes()
        return hashlib.blake2b(self.identity + data, digest_size=8).digest() + data

    def unpack(self, packet: bytes) -> np.ndarray:
        if type(packet) is not bytes or len(packet) != self.bytes_per_turn:
            raise ValueError("Expected one 64-byte delivery record")
        check, data = packet[:8], packet[8:]
        if hashlib.blake2b(self.identity + data, digest_size=8).digest() != check:
            raise ValueError("Damaged record or mismatched vocabulary")
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).reshape(-1, 7)
        ids = np.packbits(bits, axis=1) >> 1
        return ids.reshape(self.slots, self.blocks)

    def encode(self, hidden) -> bytes:
        x = np.asarray(hidden)
        if x.ndim != 2 or x.shape[1] != self.table.mean.size or x.dtype.kind != "f":
            raise ValueError("Expected causal encoder ticks")
        slots = equal_time_slots(x, [len(x)], self.slots)
        return self.pack(self.table.encode(slots[0]))


class TurnStream:
    def __init__(self, runtime, codec: TurnCodec):
        self.runtime = runtime
        self.codec = codec
        self.reset()

    def reset(self):
        self.stream = self.runtime.stream()
        self.tail = np.empty(0, dtype=np.float32)
        self.peak = 0.0
        self.length = 0

    @property
    def pending(self):
        return self.tail.size

    def push(self, pcm):
        try:
            x = np.asarray(pcm)
            if x.ndim != 1 or x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError("Expected mono floating point PCM at 16 kHz")
            if not x.size:
                return
            self.length += len(x)
            self.peak = max(self.peak, float(np.abs(x).max()))
            y = np.concatenate((self.tail, x.astype(np.float32, copy=False)))
            width = self.stream.tick_samples
            stop = len(y) - len(y) % width
            for tick in y[:stop].reshape(-1, width):
                self.stream.push(tick)
            self.tail = y[stop:].copy()
        except Exception:
            self.reset()
            raise

    def finish(self) -> bytes:
        try:
            width = self.stream.tick_samples
            if self.length < width or self.peak < 1e-5:
                raise ValueError("Expected at least one complete non-silent tick")
            if self.pending:
                self.stream.push(np.pad(self.tail, (0, width - self.pending)))
            return self.codec.encode(self.stream.bridge_ticks().hidden)
        finally:
            self.reset()
