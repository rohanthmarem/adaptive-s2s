import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import ears_protocol as ep
from scripts import ears_voice_data as data
from scripts.v6_cache import digest

SPAN = 32
PITCH = 3
TOP = 32
THRESHOLD = 0.92
BASE = ep.BASE / "exposure.json"
DETAIL = ep.WORK / "exposure_matches.json"


def centered(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 42 or not np.isfinite(x).all():
        raise ValueError("Expected finite acoustic frames")
    y = x[:, :32]
    return y - y.mean(axis=1, keepdims=True)


def signature(x):
    f = centered(x)
    f -= f.mean(axis=0)
    return f / max(float(np.linalg.norm(f)), 1e-6)


def anchor(x):
    s = centered(x)
    if len(s) < SPAN:
        return None
    delta = np.linalg.norm(np.diff(s, axis=0), axis=1)
    score = np.convolve(np.minimum(delta, 2.0), np.ones(SPAN - 1), "valid")
    start = int(score.argmax())
    if score[start] < 6.0 or np.sum(delta[start : start + SPAN - 1] > 0.1) < 12:
        return None
    return start


def sketch(b):
    y = b.reshape(-1, 8, 4, 8, 4).mean(axis=(2, 4))
    y -= y.mean(axis=1, keepdims=True)
    flat = y.reshape(-1, 64)
    return flat / np.maximum(1e-5, np.linalg.norm(flat, axis=1, keepdims=True))


def windows(refs, start):
    offsets = []
    rows = []
    source = []
    for j, x in enumerate(refs, start):
        if len(x) < SPAN:
            continue
        steps = np.arange(0, len(x) - SPAN + 1, PITCH, dtype=np.int32)
        source.append(np.full(len(steps), j, np.int32))
        offsets.append(steps)
        rows.append(
            np.lib.stride_tricks.sliding_window_view(centered(x), SPAN, axis=0)[
                ::PITCH
            ].transpose(0, 2, 1)
        )
    if not rows:
        return None
    return sketch(np.concatenate(rows)), np.concatenate(source), np.concatenate(offsets)


def candidates(needles, refs, block_size):
    shape = len(needles), TOP
    best = np.full(shape, -2.0, dtype=np.float32)
    owners = np.full(shape, -1, np.int32)
    offsets = np.zeros(shape, dtype=np.int32)
    for start in range(0, len(refs), block_size):
        bundle = windows(refs[start : start + block_size], start)
        if bundle is None:
            continue
        matrix, who, where = bundle
        for left in range(0, len(needles), 64):
            sl = slice(left, left + 64)
            grid = needles[sl] @ matrix.T
            hits = np.concatenate([best[sl], grid], axis=1)
            idx = np.argpartition(hits, -TOP, axis=1)[:, -TOP:]
            best[sl] = np.take_along_axis(hits, idx, axis=1)
            for old, new in ((owners, who), (offsets, where)):
                rows = np.concatenate(
                    [old[sl], np.broadcast_to(new, grid.shape)], axis=1
                )
                old[sl] = np.take_along_axis(rows, idx, axis=1)
    return owners, offsets


def search(queries, refs, block_size=200):
    positions = [(i, s) for i, x in enumerate(queries) if (s := anchor(x)) is not None]
    result = [None] * len(queries)
    if not positions:
        return result
    blocks = [signature(queries[i][s : s + SPAN]) for i, s in positions]
    owners, offsets = candidates(sketch(np.stack(blocks)), refs, block_size)
    for (i, s), q, who, where in zip(positions, blocks, owners, offsets, strict=True):
        sites = sorted(
            {
                (int(j), int(index) + d)
                for j, index in zip(who, where, strict=True)
                if j >= 0
                for d in range(1 - PITCH, PITCH)
                if 0 <= index + d <= len(refs[j]) - SPAN
            }
        )
        if not sites:
            raise ValueError("No complete reference window")
        a = np.stack([refs[j][p : p + SPAN, :32] for j, p in sites]).astype(np.float32)
        a -= a.mean(axis=2, keepdims=True)
        a -= a.mean(axis=1, keepdims=True)
        scores = np.einsum("ijk,jk->i", a, q) / np.maximum(
            1e-6, np.linalg.norm(a, axis=(1, 2))
        )
        idx = int(scores.argmax())
        best, offset = sites[idx]
        result[i] = {
            "source": best,
            "delta": offset - s,
            "score": float(scores[idx]),
            "n": len(sites),
        }
    return result


def cached_bank(name):
    rows, frames, lengths = data.unpack(data.ROOT, name, data.signature(name))
    sections = np.split(frames, np.cumsum(lengths[:-1]))
    return rows, sections


def references():
    root = Path("out/causal_prosody_v4/cache")
    cache = [
        data.validated(root / f"affect_{name}")
        for name in ("meta.json", "x20_f16.npy", "mask.npy")
    ]
    rows = json.loads(cache[0].read_bytes())
    x, valid = (np.load(p, mmap_mode="r") for p in cache[1:])
    if (
        len(rows) != 8882
        or len(x) != len(rows)
        or valid.shape != (len(rows), x.shape[1] // 4)
    ):
        raise ValueError("Changed affect bank")
    refs = []
    tags = []
    for row, matrix, mask in zip(rows, x, valid, strict=True):
        ticks = row["n_ticks"]
        if not np.array_equal(mask, np.arange(len(mask)) < ticks):
            raise ValueError("Misaligned affect cache")
        group = {-1: "test", 4: "validation", **dict.fromkeys(range(4), "train")}[
            row["fold"]
        ]
        tags.append(f"{row['corpus']}_{group}")
        refs.append(matrix[: 4 * ticks])
    for name in data.SOURCES:
        if name == "ravdess":
            continue
        _, parts = cached_bank(name)
        refs.extend(parts)
        tags.extend([name] * len(parts))
    return refs, np.asarray(tags)


def cropped_controls(refs, tags, seed=263):
    rng = np.random.default_rng(seed)
    controls = []
    for label in np.unique(tags):
        count = 0
        for j in rng.permutation(np.flatnonzero(tags == label)):
            x = refs[j].astype(np.float32)
            if len(x) < SPAN + 10:
                continue
            start = int(rng.integers(1, min(len(x) - SPAN - 2, 20)))
            shifted = x[start:-1]
            altered = (
                0.83 * shifted
                + rng.normal(0, 0.15, (1, 42))
                + rng.normal(0, 0.07, (len(shifted), 1))
            )
            altered += rng.normal(0, 0.02, shifted.shape)
            if anchor(altered) is None:
                continue
            controls.append((int(j), start, altered.astype(np.float16)))
            count += 1
            if count == 32:
                break
    return controls


def audit():
    refs, tags = references()
    rows, targets = cached_bank(data.TEST)
    if len(targets) != 800:
        raise ValueError("Unexpected delivery set")
    controls = cropped_controls(refs, tags)
    matches = search(targets + [x for _, _, x in controls], refs)
    n = len(targets)
    found = matches[:n]
    checks = matches[n:]
    recovered = [
        m["source"] == j and m["delta"] == shift and m["score"] >= THRESHOLD
        for m, (j, shift, _) in zip(checks, controls, strict=True)
    ]
    ep.write(DETAIL, {"matches": found, "controls": checks})
    groups = {}
    for key in ["all", *sorted({r["set"] for r in rows})]:
        ids = [i for i, row in enumerate(rows) if key == "all" or row["set"] == key]
        subset = [found[i] for i in ids if found[i]]
        scores = np.array([m["score"] for m in subset])
        groups[key] = {
            "pieces": len(ids),
            "scored": len(subset),
            "maximum": float(scores.max()),
            "quantiles_50_95_99": np.quantile(scores, [0.5, 0.95, 0.99]).tolist(),
            "above": {
                str(t): int((scores >= t).sum())
                for t in (0.7, 0.8, 0.85, THRESHOLD, 0.98)
            },
            "flagged_sources": dict(
                Counter(
                    str(tags[m["source"]]) for m in subset if m["score"] >= THRESHOLD
                )
            ),
        }
    return {
        "scope": "exploratory_acoustic_excerpt_overlap_screen",
        "reference": dict(Counter(tags.tolist())),
        "config": {
            "band_range": [0, 32],
            "step_ms": 20,
            "query_span": SPAN,
            "retrieval_stride": PITCH,
            "retrieval_top": TOP,
            "cutoff": THRESHOLD,
        },
        "perturbations": [
            "crop_integer_frames",
            "scaled_log_bands",
            "per_frame_gain",
            "stationary_filter",
            "additive_feature_noise",
        ],
        "positive_controls": {
            "n": len(checks),
            "correct_row_offset_above_threshold": sum(recovered),
            "min_score": min(m["score"] for m in checks),
        },
        "groups": groups,
        "limitations": [
            "approximate_search",
            "subframe_offsets",
            "resynthesized_audio",
            "short_clips",
            "unknown_speaker_and_other_training_overlap",
        ],
        "source": digest(Path(__file__)),
        "bank_plan": digest(data.PLAN),
        "matches": digest(DETAIL),
    }


if __name__ == "__main__":
    results = audit()
    ep.write(BASE, results)
    print(results["groups"]["all"], results["positive_controls"])
