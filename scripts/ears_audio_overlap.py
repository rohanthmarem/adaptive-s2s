import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import ears_exposure as audit
from scripts import ears_protocol as ep
from scripts import ears_results as results
from scripts import ears_voice_data as data
from scripts.v6_cache import digest

STEP = 160
SIZE = 80
TOP = 4
MIN = 10240
CUTOFF = 0.85
COVER = 0.85
SIGNATURE = ep.BASE / "crema_overlap.json"
DETAILS = ep.WORK / "crema_lags.json"


def reused(hit):
    return (
        hit["covered"] >= COVER
        and hit["correlation"] >= CUTOFF
        and hit["overlap"] >= MIN
    )


def agreement(query, reference):
    from scipy.signal import correlate, correlation_lags

    a, b = (np.asarray(s, np.float32) for s in (query, reference))
    if any(x.ndim != 1 or not np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Invalid waveform")
    empty = {"lag": 0, "correlation": 0.0, "overlap": 0, "covered": 0.0}
    if min(len(a), len(b)) < MIN or not np.ptp(a) or not np.ptp(b):
        return empty
    a = a - a.mean()
    b = b - b.mean()
    weights = correlate(b, a, method="fft")
    offset = int(correlation_lags(len(b), len(a))[np.abs(weights).argmax()])
    start = max(0, -offset)
    other = max(0, offset)
    span = min(len(a) - start, len(b) - other)
    if span < MIN:
        return empty
    x = a[start : start + span].astype(float)
    y = b[other : other + span].astype(float)
    x -= x.mean()
    y -= y.mean()
    correlation = abs(np.dot(x, y)) / max(1e-10, np.linalg.norm(x) * np.linalg.norm(y))
    return {
        "lag": offset,
        "correlation": min(1.0, float(correlation)),
        "overlap": span,
        "covered": span / len(a),
    }


def normalized(a):
    a = a - a.mean(axis=1, keepdims=True)
    return a / np.maximum(1e-5, np.linalg.norm(a, axis=1, keepdims=True))


def envelopes(x):
    y = x[: len(x) // STEP * STEP].reshape(-1, STEP)
    if len(y) < SIZE:
        return np.empty((0, SIZE), np.float32)
    e = np.sqrt(np.mean(y**2, axis=1))
    env = np.log(np.maximum(e, max(1e-7, e.max() * 0.005)))
    return np.lib.stride_tricks.sliding_window_view(env, SIZE)


def retrieve(queries, references, block=96):
    qids = []
    patches = []
    count = 0
    for i, x in enumerate(queries):
        count += 1
        e = envelopes(x)
        if len(e):
            qids.append(i)
            patches.append(e[np.argmax(e.mean(axis=1))])
    chosen = np.full((count, TOP), -1, np.int32)
    if not qids:
        return chosen
    q = normalized(np.stack(patches))
    scores = np.full((len(q), TOP), -2.0, np.float32)
    best = chosen[qids].copy()
    for start in range(0, len(references), block):
        bank = [envelopes(x) for x in references[start : start + block]]
        indices = np.array([i for i, x in enumerate(bank) if len(x)])
        if not len(indices):
            continue
        matrix = normalized(np.concatenate(bank))
        offsets = np.cumsum([0] + [len(bank[i]) for i in indices[:-1]])
        for lo in range(0, len(q), 48):
            sl = slice(lo, lo + 48)
            dot = q[sl] @ matrix.T
            values = np.maximum.reduceat(dot, offsets, axis=1)
            ids = np.broadcast_to(indices + start, values.shape)
            combined = np.concatenate((scores[sl], values), axis=1)
            rank = np.argsort(-combined, axis=1, kind="stable")[:, :TOP]
            scores[sl] = np.take_along_axis(combined, rank, axis=1)
            best[sl] = np.take_along_axis(
                np.concatenate((best[sl], ids), axis=1), rank, axis=1
            )
    chosen[qids] = best
    return chosen


class Bank:
    def __init__(self):
        from functools import lru_cache

        self.meta = data.validated(Path("out/causal_prosody_v4/cache/affect_meta.json"))
        rows = json.loads(self.meta.read_bytes())
        original = [i for i, r in enumerate(rows) if r["corpus"] == "cremad"]
        self.rows = [rows[i] for i in original]
        self.original = {i: j for j, i in enumerate(original)}
        if len(self.rows) != 7442:
            raise ValueError("Unexpected CREMA-D bank")
        self.manifest = [None] * len(self.rows)
        self.cached = lru_cache(maxsize=128)(self.audio)

    def __len__(self):
        return len(self.rows)

    def audio(self, i):
        blob = Path(self.rows[i]["path"]).read_bytes()
        fingerprint = hashlib.sha256(blob).hexdigest()
        if self.manifest[i] not in (None, fingerprint):
            raise ValueError("CREMA-D recording changed")
        self.manifest[i] = fingerprint
        return data.read(blob)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self.cached(k) for k in range(*idx.indices(len(self)))]
        return self.cached(int(idx))

    def fold(self, idx):
        return {-1: "test", 4: "validation", **dict.fromkeys(range(4), "train")}[
            self.rows[idx]["fold"]
        ]


def pieces():
    for name in ep.PLAN["source"]:
        for q, blobs in ep.questions(name):
            parts = [data.read(blob) for blob in blobs]
            if q.task == "style_clip" and len(parts) == 1:
                parts = data.split(parts[0])
            for j, wav in enumerate(parts):
                yield (*q.key, j), wav


def candidates(bank):
    rows, _ = audit.cached_bank(data.TEST)
    prior = json.loads(audit.BASE.read_bytes())
    if digest(audit.DETAIL) != prior["matches"]:
        raise ValueError("Different spectral screen")
    hits = json.loads(audit.DETAIL.read_bytes())["matches"]
    return {
        (r["set"], r["row"], r["position"]): bank.original.get(m["source"])
        for r, m in zip(rows, hits, strict=True)
        if m is not None
    }


def measurements(bank):
    keys = []

    def waves():
        for k, x in pieces():
            keys.append(k)
            yield x

    spectral = candidates(bank)
    guesses = retrieve(waves(), bank)
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated question keys")
    print("retrieved", len(keys), flush=True)
    checks = []
    for key, ranks, (copy, wave) in zip(keys, guesses, pieces(), strict=True):
        if key != copy:
            raise ValueError("Changed order")
        options = {int(j) for j in ranks if j >= 0}
        if spectral.get(key) is not None:
            options.add(spectral[key])
        scored = [
            agreement(wave, bank[idx])
            | {
                "idx": idx,
                "fold": bank.fold(idx),
                "from_envelope": bool(idx in ranks),
                "from_spectrum": spectral.get(key) == idx,
            }
            for idx in sorted(options)
        ]
        best = max(scored, key=lambda s: (reused(s), s["correlation"]), default=None)
        checks.append({"piece": key, "best": best, "samples": len(wave)})
        if len(checks) % 250 == 0:
            print(len(checks), flush=True)
    return checks


def summarize(checks, bank):
    receipt = json.loads(ep.SEAL.read_bytes())
    rows = ep.inventory()
    roles = {k: list(v["sha256"]) for k, v in receipt["parts"].items()}
    latest, values = ep.verify(rows, roles)
    if latest != receipt or {r.key for r in rows} != {
        tuple(m["piece"][:2]) for m in checks
    }:
        raise ValueError("Assessment records changed")
    combined = results.combine(rows, values, ep.PLAN["paired"])
    truth = results.answers(rows)
    keep = [m for m in checks if m["best"] and reused(m["best"])]
    seen = {tuple(m["piece"][:2]) for m in keep}
    trained = {tuple(m["piece"][:2]) for m in keep if m["best"]["fold"] != "test"}

    def report(excluded):
        sel = [i for i, r in enumerate(rows) if r.key not in excluded]
        return results.measure(
            [rows[i] for i in sel],
            [truth[i] for i in sel],
            {k: [v[i] for i in sel] for k, v in combined.items()},
        )

    return {
        "scope": "posthoc_CREMA_D_waveform_overlap",
        "input": {
            "lock": digest(ep.SEAL),
            "probe": digest(audit.BASE),
            "corpus": digest(bank.meta),
            "reference_ordered_sha": hashlib.sha256(
                "".join(bank.manifest).encode()
            ).hexdigest(),
        },
        "scorer": digest(Path(__file__)),
        "config": {
            "whole_waveform_correlation": CUTOFF,
            "minimum_samples": MIN,
            "query_coverage": COVER,
            "probe_ms": SIZE * 10,
            "top_envelopes": TOP,
            "plus_spectral_candidate": True,
        },
        "screen": {
            "pieces": len(checks),
            "matched_pieces": len(keep),
            "matched_questions": len(seen),
            "by_task": dict(Counter(r.task for r in rows if r.key in seen)),
            "by_fold": dict(Counter(m["best"]["fold"] for m in keep)),
            "envelope": sum(bool(m["best"]["from_envelope"]) for m in keep),
            "spectral": sum(m["best"]["from_spectrum"] for m in keep),
        },
        "all": report(set()),
        "without_detected_train_validation": report(trained),
        "without_detected": report(seen),
        "omit_all_vocal_affect": report(
            {r.key for r in rows if r.name == "vocal_affect"} | seen
        ),
        "limitations": [
            "approximate_retrieval",
            "waveform_changes",
            "other_corpora",
            "undetected_speakers",
            "encoder_pretraining",
        ],
        "details": digest(DETAILS),
    }


if __name__ == "__main__":
    bank = Bank()
    hits = measurements(bank)
    ep.write(DETAILS, hits)
    summary = summarize(hits, bank)
    ep.write(SIGNATURE, summary)
    print(summary["screen"], summary["without_detected"]["primary_minus"]["baseline"])
