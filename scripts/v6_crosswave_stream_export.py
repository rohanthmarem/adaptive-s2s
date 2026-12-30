from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import listener_reference as features
from adaptive_s2s.affect_runtime import SAMPLES
from adaptive_s2s.crosswave_stream import CrosswaveReadout
from scripts import v6_crosswave_reader as fit
from scripts import v6_gated_lineage as lineage
from scripts import v6_gated_stream as wf
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

base = wf.fit
trace = wf.previous
bank = fit.bank
pool = bank.pool
PLAN = bank.SPEC.with_name("crosswave_stream_plan.json")
PLAN_SHA = "7c3eef82e4518c8070de1a860a2c01d0bad82299db5856b5c1c30615e532ed32"
AMENDMENT = PLAN.with_name("crosswave_stream_aligned_plan.json")
AMENDMENT_SHA = "9c05d1a84133d8c20e1735d5ec560adb1ed0ca84c6c1b209c8313e23eb1644d5"
WINDOWS = PLAN.with_name("crosswave_stream_window_plan.json")
WINDOWS_SHA = "43b77f2f08b58dfb9166a30a82b8f9a6eaf35cdaaaf9f8b0244a2660bb422a4e"
EXPORT = PLAN.with_name("crosswave_stream_export.json")
OUT = PLAN.with_name("crosswave_stream_test.json")
ROOT = bank.ROOT / "stream"
REFERENCE = ROOT / "reference"
VERIFIED = ROOT / "verified.json"
CAPTURE = ROOT / "capture"
ARM = "cross"
VIEWS = ("small", "wide_delta", "x8", "x15", "x18")
CODE = (
    str(AMENDMENT),
    str(WINDOWS),
    "src/adaptive_s2s/crosswave_stream.py",
    "scripts/v6_crosswave_stream.py",
    "scripts/v6_crosswave_stream_export.py",
    "scripts/v6_crosswave_stream_trace.py",
    "scripts/v6_chunk_runtime.py",
    "scripts/v6_gated_lineage.py",
    "scripts/v6_speaker_history.py",
    "src/adaptive_s2s/listener_reference.py",
    "src/adaptive_s2s/causal_prosody.py",
    "src/adaptive_s2s/innovation.py",
    "src/adaptive_s2s/streaming_affect.py",
)


def dependencies(cfg):
    patch = committed(AMENDMENT)
    name = "scripts/v6_crosswave_bank.py"
    if (
        pin(AMENDMENT) != AMENDMENT_SHA
        or patch["base"] != PLAN_SHA
        or patch["original"] != {name: cfg["pins"][name]}
        or set(patch["replace"]) != {name}
        or set(patch["add"]).intersection(cfg["pins"])
    ):
        raise ValueError("Changed D44B feature source")
    aligned = cfg["pins"] | patch["replace"] | patch["add"]
    windows = committed(WINDOWS)
    if (
        pin(WINDOWS) != WINDOWS_SHA
        or windows["base"] != PLAN_SHA
        or windows["after"] != AMENDMENT_SHA
        or windows["original"] != patch["replace"]
        or set(windows["replace"]) != {name}
        or set(windows["add"]).intersection(aligned)
    ):
        raise ValueError("Changed D44C window transport")
    return aligned | windows["replace"] | windows["add"]


def protocol():
    cfg = committed(PLAN)
    if pin(PLAN) != PLAN_SHA or any(pin(Path(k)) != v for k, v in dependencies(cfg).items()):
        raise ValueError("Changed D44 preregistration or frozen dependency")
    prior = wf.protocol()["verification"]
    design = cfg["properties"]
    if (
        tuple(design["order"]) != VIEWS
        or tuple(fit.CONFIG["views"] + fit.ARMS[ARM]) != VIEWS
        or design["seeds"] != fit.CONFIG["seeds"]
        or cfg["verification"]["draws"] != base.prior.src.prior.PANEL["salts"]
        or tuple(cfg["verification"]["controls"]) != fit.NAMES
        or cfg["verification"]["limits"] != prior["limits"]
        or prior["corpora"] != cfg["cohort"]["order"]
        or cfg["cohort"]["order"] != list(base.DOMAINS)
        or design["samples_per_tick"] != SAMPLES
        or design["rank"] != fit.RANK
    ):
        raise ValueError("Unsupported listener or replay protocol")
    for path, arms in ((wf.OUT, "baseline_arms"), (trace.OUT, "earlier_arms")):
        earlier = committed(path)["arms"]
        for name in cfg["cohort"][arms]:
            groups = earlier[name]["corpora"]
            for domain, ticks in cfg["cohort"]["ticks"].items():
                if groups[domain]["ticks"] != ticks:
                    raise ValueError("Different historical recording sequence")
    return cfg


def provenance():
    return {
        "plan": pin(PLAN),
        "fit": pin(fit.FIT),
        "predictions": pin(fit.PRED),
        "development": pin(bank.FEATURES),
        "code": {name: pin(Path(name)) for name in CODE},
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def reader():
    trained = fit.verify_fit()
    meta, choice = trained["metadata"], trained["models"][ARM]
    index = base.chosen(choice)
    if (
        type(choice["selected"]) is not int
        or meta != fit.signature(base) | {"projection": meta["projection"]}
        or tuple(fit.CONFIG["views"] + fit.ARMS[ARM]) != VIEWS
    ):
        raise ValueError("Changed Crosswave development selection")
    bases = {}
    for name in VIEWS:
        root = base.pool.ROOT if name in bank.SHARED else bank.ROOT
        bases[name] = trace.basis(root / "pca" / f"{name}.npz", meta["projection"][name])
    heads = []
    for row in choice["cases"][index]:
        net, info = fit.restore(base.prior, ARM, index, row["seed"], meta, base.CFG)
        if info != row:
            raise ValueError("Different Crosswave weights or calibration")
        heads.append((net, info["inverse_temperature"]))
    head = CrosswaveReadout(bases, fit.CONFIG["exponents"][index], heads)
    if head.rank != fit.RANK or head.keys != VIEWS:
        raise ValueError("Wrong live projection layout")
    return head


def save(path, values):
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite evidence")
    with path.open("xb") as f:
        np.savez(f, **values)
    return digest(path)


def read(path, sha):
    bank.portable.audio.require_file(path, sha)
    with np.load(path, allow_pickle=False) as z:
        if not z.files or len(set(z.files)) != len(z.files):
            raise ValueError("Empty or ambiguous archive")
        return dict(z)


def validate(data, layout):
    pool._structure(data, layout)
    for key, (dtype, shape) in layout.items():
        pool._array(data[key], dtype, shape)


def check_reference(data, ticks, rows):
    n, w = len(ticks), fit.RANK * len(VIEWS)
    validate(data, {
        "positions": (np.int64, (n,)),
        "ticks": (np.int64, (n,)),
        "pcm_sha256": (np.uint8, (n, 32)),
        "vectors": (np.float32, (n, w)),
        "scores": (np.float32, (n, 3, 8)),
        "history": (np.float32, (2, 4, n, w)),
        "held": (np.float32, (4, 4, n, 3, 8)),
    })
    positions = data["positions"]
    if (
        not n or positions[0] != 0 or positions[-1] >= rows
        or (np.diff(positions) <= 0).any()
        or data["ticks"].tolist() != ticks
    ):
        raise ValueError("Unexpected positions or durations")


def recordings(domain, positions, lengths, rows):
    result = []
    with base.pool.audio.panel(domain) as groups:
        [(ready, (ids, counts, load))] = groups
        if ready or len(ids) != rows or len(counts) != rows:
            raise ValueError("Expected the original held recording set")
        for idx, n in zip(positions.tolist(), lengths, strict=True):
            if int(counts[idx]) != n:
                raise ValueError("Different recorded tick count")
            [pcm] = load(idx, idx + 1)
            pool._array(pcm, np.float32, (n * SAMPLES,))
            result.append(pcm.copy())
    hashes = np.stack([
        np.frombuffer(bytes.fromhex(bank.hash_array(x)), dtype=np.uint8) for x in result
    ])
    return result, hashes


def histories(values, part, index):
    return np.stack([
        np.stack([features.reference(values, h)[index] for h in part[key]])
        for key in ("self", "foreign")
    ])


@torch.inference_mode()
def exported(domain, part, head, source, stamp, expected, ticks):
    actors = part["actors"]
    index = wf.old.select(actors, 10).astype(np.int64)
    actual, columns = bank.verified(domain)
    donors, singletons = fit.permutation(actors)
    actual = actual | {"singletons": singletons, "donors": base.pool.audio.src.array_hash(donors)}
    if source != actual or source["rows"] != len(actors) or len(index) != len(ticks):
        raise ValueError("Mismatched P66 features or selected recordings")
    bases = dict(zip(head.keys, head.names, strict=True))
    projected = {}
    for name, matrix in columns:
        if name in bases:
            projected[name] = base.pca.reduce(head.bases[bases[name]], matrix, head.power)
        del matrix
    x = np.concatenate([projected[k] for k in VIEWS], axis=1)
    outputs = []
    for model, alpha in head.heads:
        scores = base.prior.estimate(model, torch.from_numpy(x), part, alpha)
        outputs.append(np.stack([scores[name] for name in fit.NAMES]))
    logits = np.stack(outputs)
    meta = stamp | {"domain": domain, "features": source, "arm": ARM}
    if base.seal(fit.path_for(ARM, domain), meta, logits, False) != expected:
        raise ValueError("Different P66 predictions or history order")
    batch = x[index]
    data = {
        "positions": index,
        "ticks": np.asarray(ticks, np.int64),
        "pcm_sha256": recordings(domain, index, ticks, len(actors))[1],
        "vectors": batch,
        "scores": trace.baseline(batch, head.heads),
        "history": histories(x, part, index),
        "held": np.take(logits.transpose(1, 2, 3, 0, 4), index, axis=2),
    }
    check_reference(data, ticks, len(actors))
    return data


def export(cfg, verify):
    if not verify and (EXPORT.exists() or ROOT.exists()):
        raise ValueError("Existing D44 export or attempt")
    prior = committed(EXPORT) if verify else None
    stamp = provenance()
    parts = base.prior.src.prior.panel(False)
    source = committed(fit.PRED)
    frozen = lineage.deep(parts, stamp["fit"])
    lineage.require(frozen, source)
    head = reader()
    if not verify:
        REFERENCE.mkdir(parents=True, exist_ok=False, mode=0o700)
    records = {}
    for d in cfg["cohort"]["order"]:
        path = REFERENCE / f"{d}.npz"
        rows = source["sources"][d]["rows"]
        ticks = cfg["cohort"]["ticks"][d]
        data = exported(d, parts[d], head, source["sources"][d], frozen, source["arrays"][ARM][d], ticks)
        sha = prior["records"][d]["sha"] if verify else save(path, data)
        fingerprint = pool.fingerprint(data)
        if pool.fingerprint(read(path, sha)) != fingerprint:
            raise ValueError("Batch replay differs from D44 export")
        records[d] = {"sha": sha, "fingerprint": fingerprint, "rows": rows}
    result = {"inputs": stamp, "records": records}
    if provenance() != stamp or (verify and prior != result):
        raise ValueError("Changed batch evidence or source")
    if verify:
        write_once(VERIFIED, {"receipt": pin(EXPORT)})
    else:
        write_once(EXPORT, result)


def references(cfg):
    frozen = committed(EXPORT)
    stamp = provenance()
    if (
        frozen["inputs"] != stamp or stamp["plan"] != PLAN_SHA
        or VERIFIED.is_symlink()
        or json.loads(VERIFIED.read_bytes()) != {"receipt": pin(EXPORT)}
        or set(frozen["records"]) != set(cfg["cohort"]["order"])
    ):
        raise ValueError("Missing or changed independent export replay")
    data = {}
    for d, ticks in cfg["cohort"]["ticks"].items():
        record = frozen["records"][d]
        batch = read(REFERENCE / f"{d}.npz", record["sha"])
        check_reference(batch, ticks, record["rows"])
        if pool.fingerprint(batch) != record["fingerprint"]:
            raise ValueError("Wrong projection or history evidence")
        data[d] = batch
    return frozen, data
