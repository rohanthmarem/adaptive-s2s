import numpy as np

from adaptive_s2s import speaker_views as sv
from scripts import v6_gated_pool as pool
from scripts.v6_cache import digest, save

CFG = pool.PLAN["selection"]


def basis(path, rows, train, source, build, rank):
    if (
        rows.ndim != 2
        or rows.dtype != np.float32
        or not np.isfinite(rows).all()
        or train.dtype.kind != "b"
        or train.shape != (len(rows),)
        or not 0 < rank <= min(rows.shape[1], train.sum() - 1)
    ):
        raise ValueError("Invalid training mask, rank or input")
    meta = {
        "source": source,
        "rank": rank,
        "mask": pool.audio.src.array_hash(train),
        "training": pool.audio.src.array_hash(rows[train]),
    }
    info = pool.audio.block(path, meta, build)
    if info is None:
        save(path, meta, sv.fit_projection(rows, train, rank)._asdict())
        info = pool.audio.block(path, meta, False)
    if set(info) != set(sv.Projection._fields) or info["variance"].shape != (rank,):
        raise ValueError("Incomplete projection")
    result = sv.Projection(**info)
    sv.project(result, rows[:1], 0)
    return result, digest(path)


def reduce(fitted, rows, power, group=512):
    if not len(rows) or group <= 0:
        raise ValueError("Empty projection block")
    out = np.empty((len(rows), len(fitted.variance)), dtype=np.float32)
    for first in range(0, len(rows), group):
        out[first : first + group] = sv.project(fitted, rows[first : first + group], power)
    return out


def join(values, arm, rank=CFG["rank"]):
    if arm not in pool.PLAN["views"] or set(values) != set(pool.WIDTHS):
        raise ValueError("Unknown arm or missing speech views")
    count = len(values["small"])
    if not count or any(
        v.shape != (count, rank) or v.dtype != np.float32 or not np.isfinite(v).all()
        for v in values.values()
    ):
        raise ValueError("Invalid aligned speaker views")
    return np.concatenate([values[name] for name in pool.PLAN["views"][arm]], axis=1)


def transform(data, bases):
    if set(data) != set(pool.WIDTHS) or set(bases) != set(data):
        raise ValueError("Missing acoustic projection")
    return [
        {key: reduce(bases[key], x, power) for key, x in data.items()} for power in CFG["exponents"]
    ]


def development(train, stamp, build):
    data = pool.development()
    projected = [{} for _ in CFG["exponents"]]
    bases, records = {}, {}
    for key in pool.WIDTHS:
        x = data.pop(key)
        path = pool.ROOT / "pca" / f"{key}.npz"
        base, records[key] = basis(path, x, train, stamp | {"view": key}, build, CFG["rank"])
        bases[key] = base
        for power, mapped in zip(CFG["exponents"], projected, strict=True):
            mapped[key] = reduce(base, x, power)
        del x
    return projected, bases, records
