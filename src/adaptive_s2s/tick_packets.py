from dataclasses import dataclass

import numpy as np


def cuts(flags):
    hit = np.asarray(flags)
    if hit.ndim != 1 or hit.dtype != np.bool_ or not len(hit):
        raise ValueError("Expected nonempty Boolean cut decisions")
    n = len(hit)
    slots = np.pad(hit[2:], (0, -len(hit[2:]) % 4)).reshape(-1, 4)
    slots[:, -1] = True
    chosen = 2 + 4 * np.arange(len(slots)) + slots.argmax(axis=1)
    return np.append(chosen[chosen < n], n)


def half_precision(mean):
    if not np.isfinite(mean).all() or np.max(np.abs(mean)) > np.finfo(np.float16).max:
        raise ValueError("Unrepresentable packet vector")
    return mean.astype(np.float16)


@dataclass(frozen=True)
class Packet:
    vector: np.ndarray
    end: int
    release: int


class PacketClock:
    def __init__(self):
        self.ticks = 0
        self.start = 0
        self.closed = False
        self.total = None

    def _emit(self, release):
        value = half_precision(self.total / (self.ticks - self.start))
        self.total = None
        self.start = self.ticks
        return Packet(value, self.ticks, release)

    def push(self, vector, hit):
        x = np.asarray(vector, dtype=np.float32)
        if (
            x.ndim != 1
            or not x.size
            or not np.isfinite(x).all()
            or (self.total is not None and self.total.shape != x.shape)
            or not isinstance(hit, (bool, np.bool_))
        ):
            raise ValueError("Expected one compatible tick and a Boolean cut decision")
        output = None
        slot = (self.ticks - 2) % 4
        if slot == 0:
            self.closed = False
        if self.ticks >= 2 and not self.closed and (hit or slot == 3):
            output = self._emit(self.ticks)
            self.closed = True
        if self.total is None:
            self.total = x.copy()
        else:
            self.total += x
        self.ticks += 1
        return output

    def flush(self):
        if not self.ticks:
            return None
        packet = self._emit(self.ticks - 1)
        self.ticks = self.start = 0
        self.closed = False
        return packet


@dataclass(frozen=True)
class TickPackets:
    vectors: np.ndarray
    lengths: np.ndarray
    released: np.ndarray

    def __post_init__(self):
        if (
            self.vectors.ndim != 2
            or not self.vectors.size
            or self.vectors.dtype != np.float16
            or not np.isfinite(self.vectors).all()
            or self.lengths.shape != (len(self.vectors),)
            or self.lengths.dtype != np.uint8
            or (self.lengths == 0).any()
            or self.released.shape != self.lengths.shape
            or self.released.dtype.kind != "i"
        ):
            raise ValueError("Inconsistent packet payload")
        ends = self.ends
        if (
            (self.released < ends - 1).any()
            or (self.released > ends).any()
            or self.released[-1] != ends[-1] - 1
        ):
            raise ValueError("Packet release violates the tick clock")

    @property
    def ends(self):
        return self.lengths.cumsum(dtype=np.int64)

    def decode(self):
        return np.repeat(self.vectors.astype(np.float32), self.lengths, axis=0)


def pack(hidden, ends, *, delayed):
    x = np.asarray(hidden, dtype=np.float32)
    stops = np.asarray(ends)
    if (
        x.ndim != 2
        or not x.size
        or stops.ndim != 1
        or stops.dtype.kind not in "iu"
        or not stops.size
        or stops[-1] != len(x)
        or not isinstance(delayed, bool)
    ):
        raise ValueError("Expected complete packet boundaries and tick vectors")
    stops = stops.astype(np.int64)
    starts = np.concatenate(([0], stops[:-1]))
    lengths = stops - starts
    if (lengths < 1).any() or (lengths > 255).any():
        raise ValueError("Invalid packet width")
    totals = x[starts]
    for offset in range(1, lengths.max()):
        active = lengths > offset
        totals[active] += x[starts[active] + offset]
    means = totals / lengths.astype(np.float32)[:, None]
    releases = np.minimum(stops, len(x) - 1) if delayed else stops - 1
    return TickPackets(half_precision(means), lengths.astype(np.uint8), releases)


def read_by(packets, scores, extra):
    ends = packets.ends
    if (
        not isinstance(extra, int)
        or extra < 0
        or scores.ndim != 2
        or len(scores) != ends[-1]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid tick scores or deadline")
    target = np.arange(len(scores))
    count = packets.released.searchsorted(target + extra, side="right")
    available = np.concatenate(([0], ends))[count]
    use = np.minimum(target + 1, available)
    padded = np.pad(scores, ((1, 0), (0, 0)))
    return padded[use]
